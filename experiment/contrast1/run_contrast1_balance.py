from __future__ import annotations

import argparse
import sys
from functools import partial
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_ROOT = SCRIPT_DIR / "log"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiment.modeling.config import ALL_MODEL_NAMES, EXPERIMENT_SEEDS, parse_model_names
from experiment.modeling.contrast import (
    DATASETS, ROW_ID_COL, DatasetSpec, holdout_manifest, load_dataset, row_hash, run_baseline_case, split_balanced,
)
from experiment.runtime import (
    METRIC_COLUMNS, CsvReport, add_output_options, add_seed_options, dataset_identity, run_jobs, selected_seeds,
)


TRAIN_SIZES = (3000, 1000, 500, 100, 50, 10)
FIELDNAMES = (
    "模型", "数据集", "训练集数据量", *METRIC_COLUMNS, "best_epoch", "checkpoint",
    "status", "error", "out_dir",
)
MODEL_ORDER = {name: index for index, name in enumerate(ALL_MODEL_NAMES)}


def _sample_train(train_pool: pd.DataFrame, spec: DatasetSpec, train_size: int, seed: int) -> tuple[pd.DataFrame, dict]:
    if train_size <= 0 or train_size % 2:
        raise ValueError("contrast1 train_size must be a positive even integer")
    each = train_size // 2
    positive = train_pool.loc[train_pool[spec.label_col] == 1]
    negative = train_pool.loc[train_pool[spec.label_col] == 0]
    if positive.empty or negative.empty:
        raise ValueError(f"{spec.name}: training pool is missing one class")
    pos_replace = len(positive) < each
    neg_replace = len(negative) < each
    sampled = pd.concat(
        [
            positive.sample(each, replace=pos_replace, random_state=seed + 11),
            negative.sample(each, replace=neg_replace, random_state=seed + 23),
        ],
        ignore_index=True,
    ).sample(frac=1.0, random_state=seed + 97).reset_index(drop=True)
    meta = {
        "requested_rows": int(train_size),
        "positive": int((sampled[spec.label_col] == 1).sum()),
        "negative": int((sampled[spec.label_col] == 0).sum()),
        "positive_replace": bool(pos_replace),
        "negative_replace": bool(neg_replace),
        "unique_source_rows": int(sampled[ROW_ID_COL].nunique()),
        "source_row_hash": row_hash(sampled),
    }
    return sampled, meta



def run_contrast_balance(
    seed: int,
    *,
    models: tuple[str, ...] = ALL_MODEL_NAMES,
    train_sizes: tuple[int, ...] = TRAIN_SIZES,
    datasets: tuple[str, ...] = ("UKB", "YHD"),
    resume: bool = True,
    retry_errors: bool = True,
    rerun_existing: bool = False,
    output_root: Path = OUTPUT_ROOT,
) -> Path:
    """Run the selected baselines for a seed, using artifacts to resume."""
    output_root = output_root.resolve()
    report = CsvReport(
        output_root / f"contrast1_balance_seed{seed}.csv",
        FIELDNAMES,
        ("模型", "数据集", "训练集数据量"),
        order=lambda row: (
            MODEL_ORDER.get(row["模型"], 999), row["数据集"], int(row["训练集数据量"]) * -1,
        ),
    )
    for spec in DATASETS:
        if spec.name not in datasets:
            continue
        source = dataset_identity(spec.csv_path)
        train_pool, val_raw, test_raw = split_balanced(load_dataset(spec), spec, seed)
        split = holdout_manifest(spec, seed, val_raw, test_raw)
        val_df = val_raw.drop(columns=[ROW_ID_COL])
        for size in dict.fromkeys(train_sizes):
            train_raw, sampling = _sample_train(train_pool, spec, size, seed + size)
            train_df = train_raw.drop(columns=[ROW_ID_COL])
            case_dir = output_root / f"seed{seed}" / spec.name / f"train{size}"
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
                    split={**split, "train_size": size, "train_sampling": sampling},
                    row_key={"模型": model_name, "数据集": spec.name, "训练集数据量": size},
                    report=report,
                    rerun_existing=rerun_existing,
                )
    return report.path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the balanced training-size baseline contrast.")
    parser.add_argument("--models", default="all", help="all or comma-separated canonical model names")
    parser.add_argument("--train-sizes", nargs="+", type=int, default=TRAIN_SIZES)
    parser.add_argument("--datasets", nargs="+", choices=[spec.name for spec in DATASETS], default=[spec.name for spec in DATASETS])
    parser.add_argument("--workers", type=int, default=1, help="Maximum concurrent seeds")
    add_seed_options(parser, EXPERIMENT_SEEDS)
    add_output_options(parser, OUTPUT_ROOT)
    args = parser.parse_args()
    models = parse_model_names(args.models)
    train_sizes = tuple(dict.fromkeys(args.train_sizes))
    datasets = tuple(dict.fromkeys(args.datasets))
    jobs = (
        partial(
            run_contrast_balance, seed, models=models, train_sizes=train_sizes,
            datasets=datasets, output_root=args.output_root, rerun_existing=args.rerun_existing,
        )
        for seed in selected_seeds(args)
    )
    tasks_per_seed = len(datasets) * len(train_sizes) * len(models)
    for path in run_jobs(jobs, args.workers, tasks_per_job=tasks_per_seed):
        print(f"contrast1_balance_csv={path}", flush=True)


if __name__ == "__main__":
    main()
