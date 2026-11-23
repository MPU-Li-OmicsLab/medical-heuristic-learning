"""Shared LLM configuration, data preparation and evaluation for MHL experiments."""

from __future__ import annotations

import hashlib
import json
import os
from argparse import ArgumentParser
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from experiment.runtime import CsvReport, TaskArtifacts, dataset_identity, metric_cells, read_json, write_json
from hl.config import THINKING_STRENGTH_LEVELS, LLMConfig, RunConfig
from hl.metrics import compute_metrics
from hl.model import load_model
from hl.orchestrator import run_heuristic_learning
from hl.utils.io import write_text


REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_LLM = LLMConfig(temperature=0.0)
ROW_ID_COL = "__source_row_id__"
MODEL_FILE = "final_heuristic_model.py"
MHL_FILES = (MODEL_FILE, "iteration_log.json")


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    csv_path: Path
    label_col: str


@dataclass(frozen=True)
class SplitSpec:
    val_total: int = 1000
    test_total: int = 1000


DATASETS = (
    DatasetSpec("UKB", REPO_ROOT / "data" / "UKB.csv", "label"),
    DatasetSpec("YHD", REPO_ROOT / "data" / "YHD_bicarbonate.csv", "hospital_expire_flag"),
)


def add_llm_options(parser: ArgumentParser, env_prefix: str) -> None:
    options = parser.add_argument_group("LLM API")
    options.add_argument(
        "--llm-base-url", "--base-url", metavar="URL", help=f"API base URL, overriding {env_prefix}_BASE_URL"
    )
    options.add_argument("--llm-model", metavar="MODEL", help=f"LLM API model name, overriding {env_prefix}_MODEL")
    options.add_argument(
        "--llm-api-key", "--api-key", metavar="KEY", help=f"API key, overriding the key read via {env_prefix}_KEY_ENV"
    )
    options.add_argument(
        "--llm-thinking-strength", "--thinking-strength", choices=THINKING_STRENGTH_LEVELS,
        help=f"Reasoning effort, overriding {env_prefix}_THINKING_STRENGTH",
    )


def resolve_llm_config(
    env_prefix: str,
    model_name: str | None = None,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    thinking_strength: str | None = None,
) -> LLMConfig:
    if model_name is None:
        model_name = os.getenv(f"{env_prefix}_MODEL", _DEFAULT_LLM.model_name)
    model_name = model_name.strip()
    if not model_name:
        raise ValueError(f"Specify a nonempty model name via --llm-model or {env_prefix}_MODEL")
    if base_url is None:
        base_url = os.getenv(f"{env_prefix}_BASE_URL", _DEFAULT_LLM.base_url)
    base_url = base_url.strip()
    if not base_url:
        raise ValueError(f"Specify a nonempty API base URL via --llm-base-url or {env_prefix}_BASE_URL")
    if api_key is not None and not api_key.strip():
        raise ValueError("Specify a nonempty API key via --llm-api-key")
    if thinking_strength is None:
        thinking_strength = os.getenv(f"{env_prefix}_THINKING_STRENGTH", _DEFAULT_LLM.thinking_strength)
    if thinking_strength is not None:
        thinking_strength = thinking_strength.strip().lower()
        if thinking_strength not in THINKING_STRENGTH_LEVELS:
            allowed = ", ".join(THINKING_STRENGTH_LEVELS)
            raise ValueError(
                f"Set --llm-thinking-strength or {env_prefix}_THINKING_STRENGTH to one of {allowed}"
            )
    return replace(
        _DEFAULT_LLM,
        base_url=base_url,
        api_key=api_key,
        api_key_env=os.getenv(f"{env_prefix}_KEY_ENV", _DEFAULT_LLM.api_key_env),
        model_name=model_name,
        temperature=float(os.getenv(f"{env_prefix}_TEMPERATURE", str(_DEFAULT_LLM.temperature))),
        thinking_strength=thinking_strength,
    )


def mhl_configuration(run_cfg, llm_cfg: LLMConfig) -> dict:
    run = asdict(run_cfg)
    del run["output_dir"]
    llm = asdict(llm_cfg)
    del llm["api_key"]
    return {"run": run, "llm": llm}


@lru_cache(maxsize=1)
def _split(
    dataset: DatasetSpec, spec: SplitSpec, seed: int, source_digest: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frame = pd.read_csv(dataset.csv_path)
    if dataset.label_col not in frame:
        raise ValueError(f"{dataset.name}: label column not found: {dataset.label_col}")
    if ROW_ID_COL in frame:
        raise ValueError(f"Reserved column already exists: {ROW_ID_COL}")
    frame[dataset.label_col] = frame[dataset.label_col].astype(int)
    frame[ROW_ID_COL] = np.arange(len(frame), dtype=int)
    y = frame[dataset.label_col]
    positives = frame.index[y == 1].to_numpy()
    negatives = frame.index[y == 0].to_numpy()
    n_test, n_val = spec.test_total // 2, spec.val_total // 2
    need = n_test + n_val
    if len(positives) < need or len(negatives) < need:
        raise ValueError(f"{dataset.name}: val/test need {need} rows per class")
    rng = np.random.default_rng(seed)
    pos_ids = rng.permutation(positives)
    neg_ids = rng.permutation(negatives)
    test_ids = np.concatenate([pos_ids[:n_test], neg_ids[:n_test]])
    val_ids = np.concatenate([pos_ids[n_test:need], neg_ids[n_test:need]])
    test = frame.loc[test_ids].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    val = frame.loc[val_ids].sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)
    train_pool = frame.loc[~frame.index.isin(np.concatenate([test_ids, val_ids]))].reset_index(drop=True)
    return train_pool, val, test


def _sample(
    pool: pd.DataFrame, label_col: str, total: int, seed: int, ratio: tuple[int, int],
) -> tuple[pd.DataFrame, dict]:
    pos, neg = ratio
    pos_target = max(1, min(round(total * (pos / (pos + neg))), total - 1))
    neg_target = total - pos_target
    positives = pool.loc[pool[label_col] == 1]
    negatives = pool.loc[pool[label_col] == 0]
    if positives.empty or negatives.empty:
        raise ValueError("The training pool must contain both classes")
    pos_replace = len(positives) < pos_target
    neg_replace = len(negatives) < neg_target
    sampled = pd.concat(
        [
            positives.sample(n=pos_target, replace=pos_replace, random_state=seed + 11),
            negatives.sample(n=neg_target, replace=neg_replace, random_state=seed + 23),
        ]
    ).sample(frac=1.0, random_state=seed + 97).reset_index(drop=True)
    return sampled, {
        "train_total": total,
        "ratio": f"{pos}:{neg}",
        "pos_target": pos_target,
        "neg_target": neg_target,
        "pos_available": len(positives),
        "neg_available": len(negatives),
        "pos_replace": pos_replace,
        "neg_replace": neg_replace,
        "unique_source_rows": int(sampled[ROW_ID_COL].nunique()),
    }


def _split_details(raw: pd.DataFrame, label_col: str) -> dict:
    row_ids = ",".join(str(row_id) for row_id in raw[ROW_ID_COL])
    return {
        "rows": len(raw),
        "class_counts": {str(label): int(count) for label, count in raw[label_col].value_counts().items()},
        "source_row_hash": hashlib.sha256(row_ids.encode("utf-8")).hexdigest(),
    }


def predict_labels(predict, frame: pd.DataFrame, label_col: str) -> np.ndarray:
    features = frame.drop(columns=[label_col])
    labels = np.asarray([int(predict(row.to_dict())) for _, row in features.iterrows()], dtype=int)
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("MHL predictions must be binary")
    return labels


def final_version(model_path: Path) -> str:
    for line in model_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("FINAL_VERSION"):
            return str(json.loads(line.split("=", 1)[1].strip()))
    return ""


def run_tabular_mhl(
    *,
    directory: Path,
    dataset: DatasetSpec,
    seed: int,
    train_total: int,
    sample_seed: int,
    ratio: tuple[int, int],
    run_cfg: RunConfig,
    llm_cfg: LLMConfig,
    report: CsvReport,
    row_key: dict,
    rerun_existing: bool,
    split_spec: SplitSpec = SplitSpec(),
) -> list[dict]:
    source = dataset_identity(dataset.csv_path)
    label = dataset.label_col
    config = {
        "protocol": "tabular_mhl",
        "dataset": dataset.name,
        "source": source,
        "label_col": label,
        "seed": seed,
        "split": asdict(split_spec),
        "train_total": train_total,
        "sample_seed": sample_seed,
        "train_ratio": ratio,
        **mhl_configuration(run_cfg, llm_cfg),
    }
    task = TaskArtifacts(
        directory, config, (*MHL_FILES, "split_manifest.json"),
        ("predictions.csv", "metrics.json", "heldout_test_summary.json", "heldout_test_summary.txt"),
    )

    def train(out_dir: Path) -> None:
        pool, val_raw, test_raw = _split(dataset, split_spec, seed, source["sha256"])
        train_raw, sampling = _sample(pool, label, train_total, sample_seed, ratio)
        write_json(
            out_dir / "split_manifest.json",
            {
                "train": _split_details(train_raw, label),
                "validation": _split_details(val_raw, label),
                "test": _split_details(test_raw, label),
                "train_sampling": sampling,
            },
        )
        run_heuristic_learning(
            train_df=train_raw.drop(columns=[ROW_ID_COL]),
            val_df=val_raw.drop(columns=[ROW_ID_COL]),
            label_col=label,
            run_cfg=replace(run_cfg, output_dir=out_dir),
            llm_cfg=llm_cfg,
        )

    def evaluate(out_dir: Path) -> list[dict]:
        _pool, _val, test_raw = _split(dataset, split_spec, seed, source["sha256"])
        split = read_json(out_dir / "split_manifest.json")
        if _split_details(test_raw, label) != split["test"]:
            raise ValueError("The test split differs from the saved split manifest")
        model_path = out_dir / MODEL_FILE
        y_true = test_raw[label].to_numpy(dtype=int)
        y_pred = predict_labels(load_model(model_path), test_raw.drop(columns=[ROW_ID_COL]), label)
        metrics = compute_metrics(y_true, y_pred)
        pd.DataFrame(
            {ROW_ID_COL: test_raw[ROW_ID_COL], "y_true": y_true, "y_pred": y_pred}
        ).to_csv(out_dir / "predictions.csv", index=False)
        write_json(out_dir / "metrics.json", metrics)
        version = final_version(model_path)
        summary = {
            "dataset": dataset.name,
            "label_col": label,
            "seed": seed,
            "condition": row_key,
            "iterations": run_cfg.iterations,
            "iterations_executed": len(read_json(out_dir / "iteration_log.json")),
            "train_sampling": split["train_sampling"],
            "final_version": version,
            "heldout_test_metrics": metrics,
        }
        write_json(out_dir / "heldout_test_summary.json", summary)
        write_text(
            out_dir / "heldout_test_summary.txt",
            "\n".join(f"{name}={value}" for name, value in summary.items()) + "\n",
        )
        return [
            {
                **row_key,
                **metric_cells(metrics, confusion=True),
                "status": "ok",
                "error": "",
                "out_dir": str(out_dir),
                "final_version": version,
            }
        ]

    return task.run(
        train=train, evaluate=evaluate, report=report, row_keys=[row_key], rerun_existing=rerun_existing
    )
