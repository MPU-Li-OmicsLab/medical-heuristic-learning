from __future__ import annotations

import argparse
import sys
from functools import partial
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiment.contrast1.run_contrast1_balance import TRAIN_SIZES
from experiment.mhl import DATASETS, DatasetSpec, add_llm_options, resolve_llm_config, run_tabular_mhl
from experiment.runtime import (
    METRIC_COLUMNS, MHL_ITERATIONS, CsvReport, add_output_options, add_seed_options, run_jobs, selected_seeds,
)
from hl.config import LLMConfig, RunConfig


LLM_ENV_PREFIX = "CONTRAST1_HL"
FIELDNAMES = (
    "模型", "数据集", "训练集数据量", *METRIC_COLUMNS, "best_epoch", "checkpoint", "status", "error", "out_dir",
)


def _run_one(
    *, dataset: DatasetSpec, seed: int, train_size: int, output_root: Path, llm_cfg: LLMConfig, rerun_existing: bool,
) -> Path:
    row_key = {"模型": "HL", "数据集": dataset.name, "训练集数据量": train_size}
    report = CsvReport(
        output_root / f"contrast1_balance_hl_seed{seed}.csv", FIELDNAMES, tuple(row_key),
        order=lambda row: (row["数据集"], int(row["训练集数据量"])),
    )
    run_tabular_mhl(
        directory=output_root / f"seed{seed}" / dataset.name / f"train{train_size}" / "MHL",
        dataset=dataset,
        seed=seed,
        train_total=train_size,
        sample_seed=seed + train_size,
        ratio=(1, 1),
        run_cfg=RunConfig(
            iterations=MHL_ITERATIONS,
            task_description=(
                f"contrast1_balance_hl. Dataset={dataset.name}. Probes=U1_K1. "
                f"TrainSize={train_size} balanced 1:1. Val/Test balanced."
            ),
            random_seed=seed,
        ),
        llm_cfg=llm_cfg,
        row_key=row_key,
        report=report,
        rerun_existing=rerun_existing,
    )
    return report.path


def run_contrast1_balance_hl_seeds(
    *,
    seeds: tuple[int, ...],
    workers: int = 1,
    output_root: Path = SCRIPT_DIR / "log",
    datasets: tuple[str, ...] = ("UKB", "YHD"),
    train_sizes: tuple[int, ...] = TRAIN_SIZES,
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
            _run_one, dataset=dataset, seed=seed, train_size=size, output_root=output_root,
            llm_cfg=llm_cfg, rerun_existing=rerun_existing,
        )
        for dataset in DATASETS if dataset.name in datasets
        for size in dict.fromkeys(train_sizes)
        for seed in dict.fromkeys(seeds)
    )
    return tuple(sorted(set(run_jobs(jobs, workers))))


def run_contrast1_balance_hl(
    seed: int = 42,
    workers: int = 1,
    output_root: str = "",
    *,
    llm_model: str | None = None,
    llm_base_url: str | None = None,
    llm_api_key: str | None = None,
    llm_thinking_strength: str | None = None,
) -> Path:
    root = Path(output_root) if output_root else SCRIPT_DIR / "log"
    return run_contrast1_balance_hl_seeds(
        seeds=(seed,), workers=workers, output_root=root,
        llm_model=llm_model, llm_base_url=llm_base_url, llm_api_key=llm_api_key,
        llm_thinking_strength=llm_thinking_strength,
    )[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the balanced training-size MHL contrast.")
    parser.add_argument("--workers", type=int, default=1, help="Maximum concurrent MHL tasks")
    parser.add_argument("--datasets", nargs="+", choices=[ds.name for ds in DATASETS], default=[ds.name for ds in DATASETS])
    parser.add_argument("--train-sizes", nargs="+", type=int, choices=TRAIN_SIZES, default=TRAIN_SIZES)
    add_llm_options(parser, LLM_ENV_PREFIX)
    add_seed_options(parser, (42,))
    add_output_options(parser, SCRIPT_DIR / "log")
    args = parser.parse_args()
    for path in run_contrast1_balance_hl_seeds(
        seeds=selected_seeds(args), workers=args.workers, output_root=args.output_root,
        datasets=tuple(args.datasets), train_sizes=tuple(args.train_sizes), rerun_existing=args.rerun_existing,
        llm_model=args.llm_model, llm_base_url=args.llm_base_url, llm_api_key=args.llm_api_key,
        llm_thinking_strength=args.llm_thinking_strength,
    ):
        print(f"contrast1_balance_hl_csv={path}", flush=True)


if __name__ == "__main__":
    main()
