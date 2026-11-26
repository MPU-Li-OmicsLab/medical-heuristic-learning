from __future__ import annotations

import argparse
import os
import sys
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

repo_root = Path(__file__).resolve().parents[2]
script_dir = Path(__file__).resolve().parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from experiment.mhl import DATASETS as ALL_DATASETS, DatasetSpec, run_tabular_mhl
from experiment.modeling.config import EXPERIMENT_SEEDS
from experiment.runtime import (
    METRIC_COLUMNS, MHL_ITERATIONS, CsvReport, add_output_options, add_seed_options, run_jobs, selected_seeds,
)
from hl.config import LLMConfig, RunConfig


FIELDNAMES = ("大模型", "数据集", *METRIC_COLUMNS, "status", "error", "out_dir")


@dataclass(frozen=True)
class ModelSpec:
    display_name: str
    base_url: str
    api_key_env: str
    model_name: str
    temperature: float | None
    extra_body: dict | None = None
    thinking_mode: bool | None = None
    thinking_strength: str | None = None



def _build_model_specs() -> tuple[ModelSpec, ...]:
    deepseek_base = os.getenv("CONTRAST0_DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    deepseek_key_env = os.getenv("CONTRAST0_DEEPSEEK_KEY_ENV", "DEEPSEEK_API_KEY")

    router_base = os.getenv("CONTRAST0_ROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    router_key_env = os.getenv("CONTRAST0_ROUTER_KEY_ENV", "OPENROUTER_API_KEY")

    vveai_base = os.getenv("CONTRAST0_VVEAI_BASE_URL", "https://api.vveai.com").rstrip("/")
    if not vveai_base.endswith("/v1"):
        vveai_base = vveai_base + "/v1"
    vveai_gemini_key_env = os.getenv("CONTRAST0_VVEAI_GEMINI_KEY_ENV", "VVEAI_GEMINI_API_KEY")
    vveai_gpt55_key_env = os.getenv("CONTRAST0_VVEAI_GPT55_KEY_ENV", "VVEAI_GPT55_API_KEY")

    gpt62_base = os.getenv("CONTRAST0_GPT62_BASE_URL", "http://127.0.0.1:55143/v1")
    gpt62_key_env = os.getenv("CONTRAST0_GPT62_KEY_ENV", "MHL_API_KEY")

    return (
        ModelSpec(
            display_name="deepseek-v4-pro-high",
            base_url=deepseek_base,
            api_key_env=deepseek_key_env,
            model_name="deepseek-v4-pro",
            temperature=0.0,
            thinking_mode=True,
            thinking_strength="high",
        ),
        ModelSpec(
            display_name="deepseek-v4-pro-max",
            base_url=deepseek_base,
            api_key_env=deepseek_key_env,
            model_name="deepseek-v4-pro",
            temperature=0.0,
            thinking_mode=True,
            thinking_strength="max",
        ),
        ModelSpec(
            display_name="deepseek-v4-flash-high",
            base_url=deepseek_base,
            api_key_env=deepseek_key_env,
            model_name="deepseek-v4-flash",
            temperature=0.0,
            thinking_mode=True,
            thinking_strength="high",
        ),
        ModelSpec(
            display_name="deepseek-v4-flash-max",
            base_url=deepseek_base,
            api_key_env=deepseek_key_env,
            model_name="deepseek-v4-flash",
            temperature=0.0,
            thinking_mode=True,
            thinking_strength="max",
        ),
        ModelSpec(
            display_name="qwen/qwen3.7-max",
            base_url=router_base,
            api_key_env=router_key_env,
            model_name="qwen/qwen3.7-max",
            temperature=0.0,
        ),
        ModelSpec(
            display_name="gemini-3.1-pro-preview",
            base_url=vveai_base,
            api_key_env=vveai_gemini_key_env,
            model_name="gemini-3.1-pro-preview",
            temperature=0.0,
        ),
        ModelSpec(
            display_name="gpt-5.5",
            base_url=vveai_base,
            api_key_env=vveai_gpt55_key_env,
            model_name="gpt-5.5",
            temperature=0.0,
        ),
        *(
            ModelSpec(
                display_name=f"gpt-6.2-sol-{strength}",
                base_url=gpt62_base,
                api_key_env=gpt62_key_env,
                model_name="gpt-6.2-sol",
                temperature=None,
                thinking_strength=strength,
            )
            for strength in ("low", "medium", "high", "xhigh")
        ),
        ModelSpec(
            display_name="gpt-6.2-astra-medium",
            base_url=gpt62_base,
            api_key_env=gpt62_key_env,
            model_name="gpt-6.2-astra",
            temperature=None,
            thinking_strength="medium",
        ),
    )


def parse_model_names(value: str, specs: tuple[ModelSpec, ...]) -> tuple[ModelSpec, ...]:
    """Parse the --models CLI value while keeping the configured model order."""
    by_name = {ms.display_name: ms for ms in specs}
    if value.strip().lower() == "all":
        requested = list(by_name)
    else:
        requested = [name.strip() for name in value.split(",") if name.strip()]
    unknown = sorted(set(requested) - set(by_name))
    if unknown:
        raise ValueError(f"Unknown model names: {unknown}; expected one of {list(by_name)}")
    selected = set(requested)
    return tuple(ms for ms in specs if ms.display_name in selected)



def _report_path(output_root: Path, seed: int) -> Path:
    path = output_root / f"contrast0_seed{seed}.csv"
    if output_root == (script_dir / "log").resolve() and not path.exists():
        previous_path = script_dir / f"contrast0_rerun_seed{seed}.csv"
        if previous_path.is_file():
            return previous_path
    return path


def _run_one(
    *, ds: DatasetSpec, ms: ModelSpec, seed: int, output_root: Path, rerun_existing: bool,
) -> Path:
    train_total = 1000
    row_key = {"大模型": ms.display_name, "数据集": ds.name}
    report = CsvReport(_report_path(output_root, seed), FIELDNAMES, tuple(row_key))
    llm_params = asdict(ms)
    del llm_params["display_name"]
    run_tabular_mhl(
        directory=output_root / f"seed{seed}" / ds.name / ms.display_name.replace("/", "_"),
        dataset=ds,
        seed=seed,
        train_total=train_total,
        sample_seed=seed + train_total,
        ratio=(1, 1),
        run_cfg=RunConfig(
            iterations=MHL_ITERATIONS,
            task_description=f"Contrast0. Dataset={ds.name}. Model={ms.display_name}. TrainTotal=1000 balanced 1:1.",
            random_seed=seed,
        ),
        llm_cfg=LLMConfig(**llm_params),
        report=report,
        row_key=row_key,
        rerun_existing=rerun_existing,
    )
    return report.path


def run_contrast0_seeds(
    *,
    seeds: tuple[int, ...],
    model_specs: tuple[ModelSpec, ...],
    datasets: tuple[str, ...],
    workers: int = 1,
    output_root: Path = script_dir / "log",
    rerun_existing: bool = False,
) -> tuple[Path, ...]:
    output_root = output_root.resolve()
    jobs = (
        partial(_run_one, ds=ds, ms=ms, seed=seed, output_root=output_root, rerun_existing=rerun_existing)
        for ms in model_specs
        for ds in ALL_DATASETS if ds.name in datasets
        for seed in dict.fromkeys(seeds)
    )
    return tuple(sorted(set(run_jobs(jobs, workers))))


def run_contrast0(
    *,
    seed: int,
    model_specs: tuple[ModelSpec, ...],
    datasets: tuple[str, ...],
    resume: bool = True,
    retry_errors: bool = True,
    rerun_existing: bool = False,
    workers: int = 1,
    output_root: Path = script_dir / "log",
) -> Path:
    run_contrast0_seeds(
        seeds=(seed,), model_specs=model_specs, datasets=datasets,
        workers=workers, output_root=output_root, rerun_existing=rerun_existing,
    )
    return _report_path(output_root.resolve(), seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the MHL LLM-backend contrast.")
    parser.add_argument("--models", default="all", help="all or comma-separated model display names")
    parser.add_argument("--datasets", nargs="+", choices=[ds.name for ds in ALL_DATASETS], default=[ds.name for ds in ALL_DATASETS])
    parser.add_argument("--workers", type=int, default=5, help="Maximum concurrent MHL tasks (default: %(default)s)")
    add_seed_options(parser, EXPERIMENT_SEEDS)
    add_output_options(parser, script_dir / "log")
    args = parser.parse_args()
    paths = run_contrast0_seeds(
        seeds=selected_seeds(args),
        model_specs=parse_model_names(args.models, _build_model_specs()),
        datasets=tuple(args.datasets),
        workers=args.workers,
        output_root=args.output_root,
        rerun_existing=args.rerun_existing,
    )
    for path in paths:
        print(f"contrast0_csv={path}", flush=True)


if __name__ == "__main__":
    main()
