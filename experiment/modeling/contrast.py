"""Train or restore one ordinary baseline in a contrast experiment."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from experiment.runtime import CsvReport, TaskArtifacts, metric_cells, read_json, write_json
from hl.metrics import compute_metrics

from .config import BALANCE_METHODS, DEEPTAB_PARAMS, DEEPTAB_TRAINER_PARAMS, STANDARD_MODEL_PARAMS, model_base_name
from .train_eval import fit_model, load_fitted_model, model_artifact_names, predict_positive_probability, save_fitted_model


ROW_ID_COL = "__source_row_id__"


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    csv_path: Path
    label_col: str
    holdout_total: int


_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DATASETS = (
    DatasetSpec("UKB", _DATA_DIR / "UKB.csv", "label", 1000),
    DatasetSpec("YHD", _DATA_DIR / "YHD_bicarbonate.csv", "hospital_expire_flag", 1000),
)


def load_dataset(spec: DatasetSpec) -> pd.DataFrame:
    frame = pd.read_csv(spec.csv_path)
    if spec.label_col not in frame:
        raise ValueError(f"{spec.name}: label column not found: {spec.label_col}")
    if ROW_ID_COL in frame:
        raise ValueError(f"Reserved column already exists: {ROW_ID_COL}")
    frame[spec.label_col] = frame[spec.label_col].astype(int)
    frame[ROW_ID_COL] = np.arange(len(frame), dtype=int)
    return frame


def split_balanced(frame: pd.DataFrame, spec: DatasetSpec, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    each = spec.holdout_total // 2
    y = frame[spec.label_col]
    pos_ids = frame.index[y == 1].to_numpy()
    neg_ids = frame.index[y == 0].to_numpy()
    if len(pos_ids) < 2 * each or len(neg_ids) < 2 * each:
        raise ValueError(
            f"{spec.name}: balanced val/test need {2 * each} rows per class, "
            f"got positive={len(pos_ids)}, negative={len(neg_ids)}"
        )
    rng = np.random.default_rng(seed)
    pos_ids = rng.permutation(pos_ids)
    neg_ids = rng.permutation(neg_ids)
    test_ids = np.concatenate([pos_ids[:each], neg_ids[:each]])
    val_ids = np.concatenate([pos_ids[each : 2 * each], neg_ids[each : 2 * each]])
    used = np.concatenate([test_ids, val_ids])
    test_df = frame.loc[test_ids].sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)
    val_df = frame.loc[val_ids].sample(frac=1.0, random_state=seed + 2).reset_index(drop=True)
    train_pool = frame.loc[~frame.index.isin(used)].reset_index(drop=True)
    return train_pool, val_df, test_df


def row_hash(frame: pd.DataFrame) -> str:
    values = ",".join(str(int(row_id)) for row_id in frame[ROW_ID_COL])
    return hashlib.sha256(values.encode("utf-8")).hexdigest()


def holdout_manifest(spec: DatasetSpec, seed: int, val: pd.DataFrame, test: pd.DataFrame) -> dict:
    return {
        "dataset": spec.name,
        "seed": seed,
        "label_col": spec.label_col,
        "validation_rows": len(val),
        "test_rows": len(test),
        "validation_source_row_hash": row_hash(val),
        "test_source_row_hash": row_hash(test),
        "validation_class_counts": val[spec.label_col].value_counts().sort_index().to_dict(),
        "test_class_counts": test[spec.label_col].value_counts().sort_index().to_dict(),
    }


def run_baseline_case(
    *,
    artifact_dir: Path,
    model_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_raw: pd.DataFrame,
    label_col: str,
    seed: int,
    source: dict,
    split: dict,
    row_key: dict,
    report: CsvReport,
    rerun_existing: bool,
) -> None:
    base_name = model_base_name(model_name)
    model_files = model_artifact_names(model_name)
    task = TaskArtifacts(
        artifact_dir,
        {
            "protocol": "contrast_baseline",
            "source": source,
            "split": split,
            "condition": row_key,
            "parameters": STANDARD_MODEL_PARAMS.get(base_name),
            "deeptab": DEEPTAB_PARAMS.get(base_name),
            "deeptab_trainer": DEEPTAB_TRAINER_PARAMS if base_name in DEEPTAB_PARAMS else None,
            "balance_method": BALANCE_METHODS[base_name] if base_name != model_name else None,
        },
        (*model_files, "split_manifest.json", "run_manifest.json"),
        ("predictions.csv", "metrics.json"),
    )
    fitted = None

    def train(out_dir: Path) -> None:
        nonlocal fitted
        started = time.perf_counter()
        fitted = fit_model(
            model_name, train_df, val_df, label_col, seed, checkpoint_dir=out_dir / "checkpoints"
        )
        model_path = save_fitted_model(fitted, out_dir)
        write_json(out_dir / "split_manifest.json", split)
        write_json(
            out_dir / "run_manifest.json",
            {
                **split,
                "model": model_name,
                "dataset_file": source,
                "feature_columns": fitted.feature_names,
                "training_summary": fitted.training_summary,
                "model_path": str(model_path),
                "elapsed_seconds_total": time.perf_counter() - started,
            },
        )

    def evaluate(out_dir: Path) -> list[dict]:
        model = fitted if fitted is not None else load_fitted_model(out_dir)
        features = test_raw.drop(columns=[ROW_ID_COL, label_col])
        y_true = test_raw[label_col].astype(int).to_numpy()
        probabilities = predict_positive_probability(model, features)
        if len(probabilities) != len(y_true) or not np.isfinite(probabilities).all():
            raise ValueError("Invalid predictions for the held-out test set")
        y_pred = (probabilities >= 0.5).astype(int)
        metrics = compute_metrics(y_true, y_pred)
        if sum(metrics[key] for key in ("TP", "FP", "FN", "TN")) != len(test_raw):
            raise ValueError("Confusion counts do not sum to the test size")
        pd.DataFrame(
            {
                ROW_ID_COL: test_raw[ROW_ID_COL].to_numpy(dtype=int),
                "y_true": y_true,
                "y_pred": y_pred,
                "positive_probability": probabilities,
            }
        ).to_csv(out_dir / "predictions.csv", index=False)
        write_json(out_dir / "metrics.json", metrics)
        manifest = read_json(out_dir / "run_manifest.json")
        return [
            {
                **row_key,
                **metric_cells(metrics, confusion=True),
                "best_epoch": model.training_summary.get("best_epoch", ""),
                "checkpoint": manifest["model_path"] if model.family == "deeptab" else "",
                "status": "ok",
                "error": "",
                "out_dir": str(out_dir),
            }
        ]

    task.run(
        train=train, evaluate=evaluate, report=report, row_keys=[row_key], rerun_existing=rerun_existing
    )
