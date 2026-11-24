from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_ROOT = SCRIPT_DIR / "log"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiment.modeling.config import CONTRAST2_MODEL_NAMES, EXPERIMENT_SEEDS, parse_model_names
from experiment.modeling.contrast import (
    DATASETS, ROW_ID_COL, DatasetSpec, holdout_manifest, load_dataset, row_hash, run_baseline_case, split_balanced,
)
from experiment.runtime import (
    CONFUSION_COLUMNS, METRIC_COLUMNS, CsvReport, add_output_options, add_seed_options, dataset_identity, run_jobs, selected_seeds,
)


@dataclass(frozen=True)
class RatioSpec:
    pos: int
    neg: int

    @property
    def name(self) -> str:
        return f"{self.pos}:{self.neg}"


TRAIN_TOTALS = (1000, 3000)
RATIOS = (
    RatioSpec(1, 1), RatioSpec(1, 2), RatioSpec(2, 1), RatioSpec(1, 5), RatioSpec(5, 1),
    RatioSpec(1, 10), RatioSpec(10, 1), RatioSpec(1, 50), RatioSpec(50, 1),
)
FIELDNAMES = (
    "模型", "数据集", "训练集数据量", "训练集正负比", *METRIC_COLUMNS, *CONFUSION_COLUMNS,
    "status", "error", "out_dir",
)
MODEL_ORDER = {name: index for index, name in enumerate(CONTRAST2_MODEL_NAMES)}
RATIO_ORDER = {ratio.name: index for index, ratio in enumerate(RATIOS)}


def _counts_from_ratio(total: int, ratio: RatioSpec) -> tuple[int, int]:
    positive = round(total * ratio.pos / (ratio.pos + ratio.neg))
    positive = max(1, min(int(positive), int(total) - 1))
    return positive, int(total) - positive


def _sample_train(
    train_pool: pd.DataFrame,
    spec: DatasetSpec,
    total: int,
    ratio: RatioSpec,
    seed: int,
) -> tuple[pd.DataFrame, dict]:
    positive_target, negative_target = _counts_from_ratio(total, ratio)
    positive = train_pool.loc[train_pool[spec.label_col] == 1]
    negative = train_pool.loc[train_pool[spec.label_col] == 0]
    if positive.empty or negative.empty:
        raise ValueError(f"{spec.name}: training pool is missing one class")
    pos_replace = len(positive) < positive_target
    neg_replace = len(negative) < negative_target
    sampled = pd.concat(
        [
            positive.sample(positive_target, replace=pos_replace, random_state=seed + 11),
            negative.sample(negative_target, replace=neg_replace, random_state=seed + 23),
        ],
        ignore_index=True,
    ).sample(frac=1.0, random_state=seed + 97).reset_index(drop=True)
    actual_pos = int((sampled[spec.label_col] == 1).sum())
    actual_neg = int((sampled[spec.label_col] == 0).sum())
    if (actual_pos, actual_neg) != (positive_target, negative_target):
        raise AssertionError(f"Class count mismatch: target={(positive_target, negative_target)}, actual={(actual_pos, actual_neg)}")
    return sampled, {
        "requested_rows": int(total),
        "ratio": ratio.name,
        "positive_target": positive_target,
        "negative_target": negative_target,
        "positive_replace": bool(pos_replace),
        "negative_replace": bool(neg_replace),
        "unique_source_rows": int(sampled[ROW_ID_COL].nunique()),
        "source_row_hash": row_hash(sampled),
    }



def run_contrast2(
    seed: int,
    *,
    models: tuple[str, ...] = CONTRAST2_MODEL_NAMES,
    train_totals: tuple[int, ...] = TRAIN_TOTALS,
    ratios: tuple[RatioSpec, ...] = RATIOS,
    datasets: tuple[str, ...] = ("UKB", "YHD"),
    resume: bool = True,
    retry_errors: bool = True,
    rerun_existing: bool = False,
    output_root: Path = OUTPUT_ROOT,
) -> Path:
    """Run the selected baselines for a seed, using artifacts to resume."""
    output_root = output_root.resolve()
    report = CsvReport(
        output_root / f"contrast2_seed{seed}.csv",
        FIELDNAMES,
        ("模型", "数据集", "训练集数据量", "训练集正负比"),
        order=lambda row: (
            MODEL_ORDER.get(row["模型"], 999), row["数据集"], int(row["训练集数据量"]),
            RATIO_ORDER.get(row["训练集正负比"], 999),
        ),
    )
    for spec in DATASETS:
        if spec.name not in datasets:
            continue
        source = dataset_identity(spec.csv_path)
        train_pool, val_raw, test_raw = split_balanced(load_dataset(spec), spec, seed)
        split = holdout_manifest(spec, seed, val_raw, test_raw)
        val_df = val_raw.drop(columns=[ROW_ID_COL])
        for total in dict.fromkeys(train_totals):
            for ratio in dict.fromkeys(ratios):
                sample_seed = seed + total + ratio.pos * 1000 + ratio.neg
                train_raw, sampling = _sample_train(train_pool, spec, total, ratio, sample_seed)
                train_df = train_raw.drop(columns=[ROW_ID_COL])
                case_dir = output_root / f"seed{seed}" / spec.name / f"train{total}" / f"ratio{ratio.pos}_{ratio.neg}"
                for model_name in dict.fromkeys(models):
                    run_baseline_case(
                        artifact_dir=case_dir / model_name,
                        model_name=model_name,
                        train_df=train_df,
                        val_df=val_df,
                        test_raw=test_raw,
                        label_col=spec.label_col,
                        seed=seed,
                        source=source,
                        split={**split, "train_total": total, "ratio": ratio.name, "train_sampling": sampling},
                        row_key={
                            "模型": model_name, "数据集": spec.name, "训练集数据量": total, "训练集正负比": ratio.name,
                        },
                        report=report,
                        rerun_existing=rerun_existing,
                    )
    return report.path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the class-ratio baseline contrast.")
    parser.add_argument("--models", default="all", help="all (including Balance variants) or comma-separated model names")
    parser.add_argument("--train-totals", nargs="+", type=int, default=TRAIN_TOTALS)
    ratio_map = {ratio.name: ratio for ratio in RATIOS}
    parser.add_argument("--ratios", nargs="+", choices=ratio_map, default=tuple(ratio_map))
    parser.add_argument("--datasets", nargs="+", choices=[spec.name for spec in DATASETS], default=[spec.name for spec in DATASETS])
    parser.add_argument("--workers", type=int, default=1, help="Maximum concurrent seeds")
    add_seed_options(parser, EXPERIMENT_SEEDS)
    add_output_options(parser, OUTPUT_ROOT)
    args = parser.parse_args()
    models = parse_model_names(args.models, available=CONTRAST2_MODEL_NAMES)
    train_totals = tuple(dict.fromkeys(args.train_totals))
    ratios = tuple(ratio_map[name] for name in dict.fromkeys(args.ratios))
    datasets = tuple(dict.fromkeys(args.datasets))
    jobs = (
        partial(
            run_contrast2, seed, models=models, train_totals=train_totals, ratios=ratios,
            datasets=datasets, output_root=args.output_root, rerun_existing=args.rerun_existing,
        )
        for seed in selected_seeds(args)
    )
    tasks_per_seed = len(datasets) * len(train_totals) * len(ratios) * len(models)
    for path in run_jobs(jobs, args.workers, tasks_per_job=tasks_per_seed):
        print(f"contrast2_csv={path}", flush=True)


if __name__ == "__main__":
    main()
