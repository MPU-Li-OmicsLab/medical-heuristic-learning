from __future__ import annotations

import argparse
import sys
from functools import partial
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiment.contrast2.run_contrast2 import RATIOS, TRAIN_TOTALS, RatioSpec
from experiment.mhl import DATASETS, DatasetSpec, add_llm_options, resolve_llm_config, run_tabular_mhl
from experiment.runtime import (
    CONFUSION_COLUMNS, METRIC_COLUMNS, MHL_ITERATIONS, CsvReport, add_output_options, add_seed_options,
    run_jobs, selected_seeds,
)
from hl.config import LLMConfig, RunConfig


LLM_ENV_PREFIX = "CONTRAST2_HL"
FIELDNAMES = (
    "模型", "数据集", "训练集数据量", "训练集正负比", *METRIC_COLUMNS, *CONFUSION_COLUMNS, "status", "error", "out_dir",
)
RATIO_ORDER = {ratio.name: index for index, ratio in enumerate(RATIOS)}


def _run_one(
    *, dataset: DatasetSpec, seed: int, total: int, ratio: RatioSpec,
    output_root: Path, llm_cfg: LLMConfig, rerun_existing: bool,
) -> Path:
    row_key = {
        "模型": f"HL({ratio.name})", "数据集": dataset.name, "训练集数据量": total, "训练集正负比": ratio.name,
    }
    report = CsvReport(
        output_root / f"contrast2_hl_seed{seed}.csv", FIELDNAMES, tuple(row_key),
        order=lambda row: (row["数据集"], int(row["训练集数据量"]), RATIO_ORDER.get(row["训练集正负比"], 999)),
    )
    run_tabular_mhl(
        directory=output_root / f"seed{seed}" / dataset.name / f"train{total}" / f"ratio{ratio.pos}_{ratio.neg}" / "MHL",
        dataset=dataset,
        seed=seed,
        train_total=total,
        sample_seed=seed + total + ratio.pos * 1000 + ratio.neg,
        ratio=(ratio.pos, ratio.neg),
        run_cfg=RunConfig(
            iterations=MHL_ITERATIONS,
            task_description=(
                f"Dataset={dataset.name}. Probes=U1_K1. TrainTotal={total}. TrainRatio={ratio.name}. "
                "Binary classification on a clinical/tabular dataset with balanced val/test splits."
            ),
            random_seed=seed,
        ),
        llm_cfg=llm_cfg,
        row_key=row_key,
        report=report,
        rerun_existing=rerun_existing,
    )
    return report.path


def run_contrast2_hl(
    *,
    seeds: tuple[int, ...],
    workers: int = 1,
    output_root: Path = SCRIPT_DIR / "log",
    datasets: tuple[str, ...] = ("UKB", "YHD"),
    train_totals: tuple[int, ...] = TRAIN_TOTALS,
    ratios: tuple[RatioSpec, ...] = RATIOS,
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
            _run_one, dataset=dataset, seed=seed, total=total, ratio=ratio, output_root=output_root,
            llm_cfg=llm_cfg, rerun_existing=rerun_existing,
        )
        for dataset in DATASETS if dataset.name in datasets
        for total in dict.fromkeys(train_totals)
        for ratio in dict.fromkeys(ratios)
        for seed in dict.fromkeys(seeds)
    )
    return tuple(sorted(set(run_jobs(jobs, workers))))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the MHL class-ratio contrast.")
    parser.add_argument("--workers", type=int, default=1, help="Maximum concurrent MHL tasks")
    parser.add_argument("--datasets", nargs="+", choices=[ds.name for ds in DATASETS], default=[ds.name for ds in DATASETS])
    parser.add_argument("--train-totals", nargs="+", type=int, choices=TRAIN_TOTALS, default=TRAIN_TOTALS)
    ratio_map = {ratio.name: ratio for ratio in RATIOS}
    parser.add_argument("--ratios", nargs="+", choices=ratio_map, default=tuple(ratio_map))
    add_llm_options(parser, LLM_ENV_PREFIX)
    add_seed_options(parser, (42,))
    add_output_options(parser, SCRIPT_DIR / "log")
    args = parser.parse_args()
    for path in run_contrast2_hl(
        seeds=selected_seeds(args), workers=args.workers, output_root=args.output_root,
        datasets=tuple(args.datasets), train_totals=tuple(args.train_totals),
        ratios=tuple(ratio_map[name] for name in args.ratios), rerun_existing=args.rerun_existing,
        llm_model=args.llm_model, llm_base_url=args.llm_base_url, llm_api_key=args.llm_api_key,
        llm_thinking_strength=args.llm_thinking_strength,
    ):
        print(f"contrast2_hl_csv={path}", flush=True)


if __name__ == "__main__":
    main()
