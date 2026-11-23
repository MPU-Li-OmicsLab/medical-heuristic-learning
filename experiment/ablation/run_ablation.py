from __future__ import annotations

import argparse
import secrets
import sys
from functools import partial
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiment.mhl import DATASETS, DatasetSpec, add_llm_options, resolve_llm_config, run_tabular_mhl
from experiment.runtime import (
    METRIC_COLUMNS, MHL_ITERATIONS, CsvReport, add_output_options, add_seed_options, file_lock, read_json,
    run_jobs, selected_seeds, write_json,
)
from hl.config import LLMConfig, RunConfig


LLM_ENV_PREFIX = "ABLATION_HL"
ABLATIONS = {"U1_K1": (True, True), "U1_K0": (True, False), "U0_K1": (False, True), "U0_K0": (False, False)}
TRAIN_SIZES = (3000, 1000, 100, 10)
FIELDNAMES = ("数据集", "U", "K", "训练集规模", *METRIC_COLUMNS, "final_version", "status", "out_dir", "error")


def _run_one(
    *, dataset: DatasetSpec, ablation: str, size: int, seed: int,
    output_root: Path, llm_cfg: LLMConfig, rerun_existing: bool,
) -> Path:
    univariate, knowledge = ABLATIONS[ablation]
    row_key = {"数据集": dataset.name, "U": int(univariate), "K": int(knowledge), "训练集规模": size}
    report = CsvReport(
        output_root / f"ablation_balanced_seed{seed}.csv", FIELDNAMES, tuple(row_key),
        order=lambda row: (row["数据集"], row["U"], row["K"], int(row["训练集规模"])),
    )
    task_description = (
        f"Dataset={dataset.name}. Ablation={ablation}. "
        "Binary classification on a clinical/tabular dataset with balanced splits. "
        "Training set is 1:1 balanced by sampling."
    )
    run_tabular_mhl(
        directory=output_root / f"seed{seed}" / "balanced" / dataset.name / ablation / f"train{size}",
        dataset=dataset,
        seed=seed,
        train_total=size,
        sample_seed=seed + size,
        ratio=(1, 1),
        run_cfg=RunConfig(
            iterations=MHL_ITERATIONS,
            run_univariate_probe=univariate,
            run_knowledge_probe=knowledge,
            task_description=task_description,
            random_seed=seed,
        ),
        llm_cfg=llm_cfg,
        row_key=row_key,
        report=report,
        rerun_existing=rerun_existing,
    )
    return report.path


def run_ablation(
    *,
    output_root: Path = SCRIPT_DIR / "log",
    seeds: tuple[int, ...] = (42,),
    workers: int = 1,
    dataset: str | None = None,
    ablation: str | None = None,
    train_size: int | None = None,
    rerun_existing: bool = False,
    llm_model: str | None = None,
    llm_base_url: str | None = None,
    llm_api_key: str | None = None,
    llm_thinking_strength: str | None = None,
) -> tuple[Path, ...]:
    output_root = output_root.resolve()
    llm_cfg = resolve_llm_config(
        LLM_ENV_PREFIX, llm_model, base_url=llm_base_url, api_key=llm_api_key, thinking_strength=llm_thinking_strength,
    )
    jobs = (
        partial(
            _run_one, dataset=ds, ablation=cfg, size=size, seed=seed,
            output_root=output_root, llm_cfg=llm_cfg, rerun_existing=rerun_existing,
        )
        for ds in DATASETS if dataset is None or ds.name == dataset
        for cfg in ABLATIONS if ablation is None or cfg == ablation
        for size in TRAIN_SIZES if train_size is None or size == train_size
        for seed in dict.fromkeys(seeds)
    )
    return tuple(sorted(set(run_jobs(jobs, workers))))


def run_all(
    *,
    base_output_dir: Path,
    seed: int,
    workers: int,
    dataset: str | None = None,
    ablation: str | None = None,
    train_size: int | None = None,
    llm_model: str | None = None,
    llm_base_url: str | None = None,
    llm_api_key: str | None = None,
    llm_thinking_strength: str | None = None,
) -> None:
    run_ablation(
        output_root=base_output_dir, seeds=(seed,), workers=workers,
        dataset=dataset, ablation=ablation, train_size=train_size,
        llm_model=llm_model, llm_base_url=llm_base_url, llm_api_key=llm_api_key,
        llm_thinking_strength=llm_thinking_strength,
    )


def _random_seeds(count: int, root: Path) -> tuple[int, ...]:
    path = root / f"random_seeds_{count}.json"
    with file_lock(path.with_suffix(".lock")):
        if path.is_file():
            return tuple(read_json(path))
        seeds: dict[int, None] = {}
        while len(seeds) < count:
            seeds[secrets.randbelow(2**31 - 1)] = None
        write_json(path, list(seeds))
        return tuple(seeds)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the MHL probe ablations with 1:1 class-balanced splits.")
    parser.add_argument("--workers", type=int, default=1, help="Maximum concurrent MHL tasks")
    parser.add_argument("--dataset", choices=[ds.name for ds in DATASETS])
    parser.add_argument("--ablation", choices=ABLATIONS)
    parser.add_argument("--train-size", type=int, choices=TRAIN_SIZES)
    parser.add_argument("--runs", type=int, help="Generate and persist this many random seeds under the output root")
    add_llm_options(parser, LLM_ENV_PREFIX)
    add_seed_options(parser, ())
    add_output_options(parser, SCRIPT_DIR / "log")
    args = parser.parse_args()
    seeds = selected_seeds(args)
    if args.runs is not None:
        if not 0 < args.runs <= 2**31 - 1 or seeds:
            parser.error("--runs must be positive and used without --seed or --seeds")
        seeds = _random_seeds(args.runs, args.output_root)
    for path in run_ablation(
        output_root=args.output_root, seeds=seeds or (42,), workers=args.workers,
        dataset=args.dataset, ablation=args.ablation, train_size=args.train_size,
        rerun_existing=args.rerun_existing,
        llm_model=args.llm_model, llm_base_url=args.llm_base_url, llm_api_key=args.llm_api_key,
        llm_thinking_strength=args.llm_thinking_strength,
    ):
        print(f"ablation_csv={path}", flush=True)


if __name__ == "__main__":
    main()
