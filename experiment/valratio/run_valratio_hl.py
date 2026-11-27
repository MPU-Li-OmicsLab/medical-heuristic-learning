"""UKB 验证集类别比例扫描。每个种子训练一次 MHL，再评估七个独立的验证集。"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiment.mhl import (
    MHL_FILES, MODEL_FILE, add_llm_options, final_version, mhl_configuration, predict_labels, resolve_llm_config,
)
from experiment.runtime import (
    METRIC_COLUMNS, MHL_ITERATIONS, CsvReport, TaskArtifacts, add_output_options, add_seed_options, artifact_hashes,
    artifacts_match, dataset_identity, file_lock, metric_cells, read_json, run_jobs, selected_seeds, write_json,
)
from hl.config import RunConfig
from hl.metrics import compute_metrics
from hl.model import load_model
from hl.orchestrator import run_heuristic_learning
from hl.utils.io import write_text


ROW_ID_COL = "__mhl_row_id__"
DATASET_NAME = "UKB"
CSV_PATH = REPO_ROOT / "data" / "UKB.csv"
LABEL_COL = "label"
LLM_ENV_PREFIX = "VALRATIO_HL"

FIELD_NAMES = [
    "种子",
    "数据集",
    "验证集比例",
    "验证集总量",
    "正例数",
    "负例数",
    *METRIC_COLUMNS,
    "TP",
    "FP",
    "FN",
    "TN",
    "status",
    "error",
    "out_dir",
]


@dataclass(frozen=True)
class RatioSpec:
    """正类:负类比例，例如 1:2 表示 1 个正例对应 2 个负例。"""

    pos: int
    neg: int

    @property
    def name(self) -> str:
        return f"{self.pos}:{self.neg}"

    @property
    def slug(self) -> str:
        return f"{self.pos}_{self.neg}"

    def __str__(self) -> str:
        return self.name


DEFAULT_RATIOS = (
    RatioSpec(1, 1),
    RatioSpec(1, 2),
    RatioSpec(2, 1),
    RatioSpec(1, 4),
    RatioSpec(4, 1),
    RatioSpec(1, 8),
    RatioSpec(8, 1),
)


def _load_dataset() -> pd.DataFrame:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {CSV_PATH}")
    frame = pd.read_csv(CSV_PATH)
    if LABEL_COL not in frame.columns:
        raise ValueError(f"Label column not found: {LABEL_COL}")
    if ROW_ID_COL in frame.columns:
        raise ValueError(f"Reserved column already exists: {ROW_ID_COL}")
    frame = frame.copy()
    frame[LABEL_COL] = frame[LABEL_COL].astype(int)
    frame[ROW_ID_COL] = np.arange(len(frame), dtype=int)
    return frame


def _counts_from_ratio(total: int, ratio: RatioSpec) -> tuple[int, int]:
    """按 total 和 pos:neg 比例求正/负样本目标数，保证二者之和为 total。"""
    denominator = ratio.pos + ratio.neg
    pos = int(round(total * ratio.pos / denominator))
    pos = max(1, min(pos, total - 1))
    return pos, total - pos


def _row_ids_hash(row_ids: list[int]) -> str:
    payload = ",".join(str(int(i)) for i in row_ids)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _block_meta(raw: pd.DataFrame, label_col: str) -> dict:
    ids = raw[ROW_ID_COL].astype(int).tolist()
    y = raw[label_col].astype(int)
    return {
        "rows": int(len(raw)),
        "pos": int((y == 1).sum()),
        "neg": int((y == 0).sum()),
        "source_row_hash": _row_ids_hash(ids),
    }


def _build_split(ids: np.ndarray, source: pd.DataFrame, rand_state: int) -> pd.DataFrame:
    """按原始索引收集行，并打乱后重置索引。"""
    raw = source.loc[ids].copy().sample(frac=1.0, random_state=rand_state)
    return raw.reset_index(drop=True)


def _build_frozen_splits(
    frame: pd.DataFrame,
    *,
    label_col: str,
    seed: int,
    train_total: int,
    test_total: int,
    mhl_val_total: int,
    val_ratio_total: int,
    ratios: tuple[RatioSpec, ...],
) -> dict:
    """构建全部互不重叠的冻结数据划分。

    返回 dict，包含：
    - train_raw / test_raw / mhl_val_raw：带 ROW_ID_COL 的原始 DataFrame；
    - ratio_raw：{ratio.name: DataFrame}；
    - manifest：划分元数据（数量、哈希、无交集校验）。
    """
    if any(total < 2 or total % 2 for total in (train_total, test_total, mhl_val_total)):
        raise ValueError("train_total/test_total/mhl_val_total must be positive even numbers")
    if val_ratio_total < 2:
        raise ValueError("val_ratio_total must be at least 2")

    y = frame[label_col].astype(int)
    pos_df = frame.loc[y == 1].copy()
    neg_df = frame.loc[y == 0].copy()

    train_each = train_total // 2
    test_each = test_total // 2
    mhl_val_each = mhl_val_total // 2
    ratio_counts = [(r, *_counts_from_ratio(val_ratio_total, r)) for r in ratios]

    pos_needed = (
        train_each
        + test_each
        + mhl_val_each
        + sum(p for _, p, _n in ratio_counts)
    )
    neg_needed = (
        train_each
        + test_each
        + mhl_val_each
        + sum(n for _, _p, n in ratio_counts)
    )
    if len(pos_df) < pos_needed or len(neg_df) < neg_needed:
        raise ValueError(
            f"Not enough samples: need pos>={pos_needed}, neg>={neg_needed}; "
            f"got pos={len(pos_df)}, neg={len(neg_df)}"
        )

    rng = np.random.default_rng(seed)
    pos_order = rng.permutation(pos_df.index.to_numpy())
    neg_order = rng.permutation(neg_df.index.to_numpy())
    pos_cursor = [0]
    neg_cursor = [0]

    def take_pos(n: int) -> np.ndarray:
        start = pos_cursor[0]
        pos_cursor[0] = start + n
        return pos_order[start : start + n]

    def take_neg(n: int) -> np.ndarray:
        start = neg_cursor[0]
        neg_cursor[0] = start + n
        return neg_order[start : start + n]

    train_raw = _build_split(take_pos(train_each), pos_df, seed + 101)
    train_raw = pd.concat([train_raw, _build_split(take_neg(train_each), neg_df, seed + 102)], axis=0).sample(
        frac=1.0, random_state=seed + 103
    ).reset_index(drop=True)

    test_raw = _build_split(take_pos(test_each), pos_df, seed + 201)
    test_raw = pd.concat([test_raw, _build_split(take_neg(test_each), neg_df, seed + 202)], axis=0).sample(
        frac=1.0, random_state=seed + 203
    ).reset_index(drop=True)

    mhl_val_raw = _build_split(take_pos(mhl_val_each), pos_df, seed + 301)
    mhl_val_raw = pd.concat([mhl_val_raw, _build_split(take_neg(mhl_val_each), neg_df, seed + 302)], axis=0).sample(
        frac=1.0, random_state=seed + 303
    ).reset_index(drop=True)

    ratio_raw: dict[str, pd.DataFrame] = {}
    for idx, (ratio, p_n, n_n) in enumerate(ratio_counts):
        part = _build_split(take_pos(p_n), pos_df, seed + 400 + idx * 10 + 1)
        part = pd.concat([part, _build_split(take_neg(n_n), neg_df, seed + 400 + idx * 10 + 2)], axis=0).sample(
            frac=1.0, random_state=seed + 400 + idx * 10 + 3
        ).reset_index(drop=True)
        ratio_raw[ratio.name] = part

    # 校验所有划分互不重叠
    named_blocks = {
        "train": train_raw,
        "test": test_raw,
        "mhl_val": mhl_val_raw,
        **{f"ratio_{ratio.slug}": ratio_raw[ratio.name] for ratio in ratios},
    }
    all_ids: dict[str, set[int]] = {
        name: set(raw[ROW_ID_COL].astype(int).tolist()) for name, raw in named_blocks.items()
    }
    names = list(all_ids.keys())
    overlaps: dict[str, int] = {}
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            inter = all_ids[left] & all_ids[right]
            if inter:
                overlaps[f"{left}∩{right}"] = len(inter)
    if overlaps:
        raise ValueError(f"Frozen splits overlap unexpectedly: {overlaps}")

    manifest = {
        "dataset": DATASET_NAME,
        "csv_path": str(CSV_PATH),
        "label_col": label_col,
        "seed": int(seed),
        "train_total": int(train_total),
        "test_total": int(test_total),
        "mhl_val_total": int(mhl_val_total),
        "val_ratio_total": int(val_ratio_total),
        "ratios": [r.name for r in ratios],
        "blocks": {name: _block_meta(raw, label_col) for name, raw in named_blocks.items()},
        "all_disjoint": True,
        "overlap_count": len(overlaps),
    }
    return {
        "train_raw": train_raw,
        "test_raw": test_raw,
        "mhl_val_raw": mhl_val_raw,
        "ratio_raw": ratio_raw,
        "manifest": manifest,
    }



SPLIT_MANIFEST = "data_splits/split_manifest.json"
EVALUATIONS = ("test", *(f"ratio_{ratio.slug}" for ratio in DEFAULT_RATIOS))
SPLIT_TABLES = ("train", "mhl_val", *EVALUATIONS)
RATIO_ORDER = {ratio.name: index for index, ratio in enumerate(DEFAULT_RATIOS)}


def _save_split_tables(out_dir: Path, splits: dict) -> None:
    data_dir = out_dir / "data_splits"
    data_dir.mkdir(parents=True, exist_ok=True)
    for block in ("train", "test", "mhl_val"):
        splits[f"{block}_raw"].to_csv(data_dir / f"{block}.csv", index=False)
    for ratio in DEFAULT_RATIOS:
        splits["ratio_raw"][ratio.name].to_csv(data_dir / f"ratio_{ratio.slug}.csv", index=False)


def _evaluate_split(name: str, raw: pd.DataFrame, model, out_dir: Path) -> dict:
    predictions_name = f"predictions_{name}.csv"
    metrics_path = out_dir / f"metrics_{name}.json"
    try:
        record = read_json(metrics_path)
        if all(metric in record["metrics"] for metric in METRIC_COLUMNS) and artifacts_match(
            out_dir, (predictions_name,), record["artifacts"]
        ):
            return record["metrics"]
    except (OSError, ValueError, TypeError, KeyError):
        pass

    y_true = raw[LABEL_COL].to_numpy(dtype=int)
    y_pred = predict_labels(model(), raw.drop(columns=[ROW_ID_COL]), LABEL_COL)
    metrics = compute_metrics(y_true, y_pred)
    pd.DataFrame({ROW_ID_COL: raw[ROW_ID_COL], "y_true": y_true, "y_pred": y_pred}).to_csv(
        out_dir / predictions_name, index=False
    )
    write_json(metrics_path, {"metrics": metrics, "artifacts": artifact_hashes(out_dir, (predictions_name,))})
    return metrics


def _run_seed(
    *,
    seed: int,
    output_root: Path,
    csv_out: Path | None,
    split_sizes: dict,
    iterations: int,
    model_path: Path | None,
    check_split: bool,
    rerun_existing: bool,
    llm_model: str | None = None,
    llm_base_url: str | None = None,
    llm_api_key: str | None = None,
    llm_thinking_strength: str | None = None,
) -> Path:
    @lru_cache(maxsize=1)
    def splits() -> dict:
        return _build_frozen_splits(
            _load_dataset(), label_col=LABEL_COL, seed=seed, ratios=DEFAULT_RATIOS, **split_sizes
        )

    seed_root = output_root / f"seed{seed}"
    if check_split:
        check_dir = seed_root / "split-check"
        with file_lock(check_dir / ".lock"):
            data = splits()
            _save_split_tables(check_dir, data)
            write_json(check_dir / SPLIT_MANIFEST, data["manifest"])
        return check_dir

    llm_cfg = None
    if model_path is None:
        llm_cfg = resolve_llm_config(
            LLM_ENV_PREFIX, llm_model, base_url=llm_base_url, api_key=llm_api_key,
            thinking_strength=llm_thinking_strength,
        )
    run_cfg = RunConfig(
        iterations=iterations,
        task_description=(
            f"Dataset={DATASET_NAME}. Probes=U1_K1. "
            f"TrainSize={split_sizes['train_total']} balanced 1:1. "
            f"TestSize={split_sizes['test_total']} balanced 1:1. "
            f"MHL internal validation set {split_sizes['mhl_val_total']} balanced 1:1. "
            "After training, the final white-box rule model is evaluated on "
            "validation sets with different positive:negative ratios (1:1,1:2,2:1,1:4,4:1,1:8,8:1)."
        ),
        random_seed=seed,
    )
    source_model = dataset_identity(model_path) if model_path is not None else None
    report = CsvReport(
        csv_out or output_root / f"valratio_{'eval' if model_path else 'hl'}_seed{seed}.csv",
        FIELD_NAMES,
        ("种子", "数据集", "验证集比例"),
        order=lambda row: (int(row["种子"]), RATIO_ORDER[row["验证集比例"]]),
    )
    row_keys = [{"种子": seed, "数据集": DATASET_NAME, "验证集比例": ratio.name} for ratio in DEFAULT_RATIOS]
    task = TaskArtifacts(
        seed_root / DATASET_NAME / ("evaluate" if model_path else "MHL"),
        {
            "protocol": "validation_ratio_sweep", "seed": seed, "source": dataset_identity(CSV_PATH),
            "label_col": LABEL_COL, "split_sizes": split_sizes, "ratios": [ratio.name for ratio in DEFAULT_RATIOS],
            "source_model": source_model,
            **(mhl_configuration(run_cfg, llm_cfg) if llm_cfg is not None else {}),
        },
        (*(MHL_FILES if model_path is None else (MODEL_FILE,)), SPLIT_MANIFEST),
        (
            *(f"data_splits/{name}.csv" for name in SPLIT_TABLES),
            *(f"predictions_{name}.csv" for name in EVALUATIONS),
            *(f"metrics_{name}.json" for name in EVALUATIONS),
            "validation_ratio_summary.json", "validation_ratio_summary.txt",
        ),
    )

    def train(out_dir: Path) -> None:
        data = splits()
        write_json(out_dir / SPLIT_MANIFEST, data["manifest"])
        if model_path is not None:
            copyfile(model_path, out_dir / MODEL_FILE)
            return
        assert llm_cfg is not None
        run_heuristic_learning(
            train_df=data["train_raw"].drop(columns=[ROW_ID_COL]),
            val_df=data["mhl_val_raw"].drop(columns=[ROW_ID_COL]),
            label_col=LABEL_COL,
            run_cfg=replace(run_cfg, output_dir=out_dir),
            llm_cfg=llm_cfg,
        )

    def evaluate(out_dir: Path) -> list[dict]:
        data = splits()
        if read_json(out_dir / SPLIT_MANIFEST) != data["manifest"]:
            raise ValueError("The regenerated splits differ from the saved split manifest")
        _save_split_tables(out_dir, data)

        @lru_cache(maxsize=1)
        def model():
            return load_model(out_dir / MODEL_FILE)

        rows = []
        for ratio, key in zip(DEFAULT_RATIOS, row_keys, strict=True):
            name = f"ratio_{ratio.slug}"
            raw = data["ratio_raw"][ratio.name]
            metrics = _evaluate_split(name, raw, model, out_dir)
            block = data["manifest"]["blocks"][name]
            rows.append(
                {
                    **key, "验证集总量": block["rows"], "正例数": block["pos"], "负例数": block["neg"],
                    **metric_cells(metrics, confusion=True), "status": "ok", "error": "", "out_dir": str(out_dir),
                }
            )
        test_metrics = _evaluate_split("test", data["test_raw"], model, out_dir)
        version = final_version(out_dir / MODEL_FILE)
        summary = {
            "dataset": DATASET_NAME, "label_col": LABEL_COL, "seed": seed, **split_sizes,
            "iterations": iterations if model_path is None else None,
            "iterations_executed": len(read_json(out_dir / "iteration_log.json")) if model_path is None else None,
            "model_path": str(out_dir / MODEL_FILE), "source_model": source_model, "final_version": version,
            "data_manifest": data["manifest"], "test_metrics": test_metrics, "ratio_results": rows,
        }
        write_json(out_dir / "validation_ratio_summary.json", summary)
        write_text(
            out_dir / "validation_ratio_summary.txt",
            "\n".join([f"seed={seed}", f"final_version={version}", f"test_metrics={test_metrics}", *map(str, rows)]) + "\n",
        )
        return rows

    task.run(
        train=train, evaluate=evaluate, report=report, row_keys=row_keys,
        rerun_existing=rerun_existing, trains_model=model_path is None,
    )
    return report.path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MHL on UKB and evaluate frozen validation sets of different class ratios.")
    parser.add_argument("--train-total", type=int, default=3000)
    parser.add_argument("--test-total", type=int, default=1000)
    parser.add_argument("--mhl-val-total", type=int, default=3000)
    parser.add_argument("--val-ratio-total", type=int, default=3000)
    parser.add_argument("--iterations", type=int, default=MHL_ITERATIONS, help="MHL iteration limit (default 15)")
    parser.add_argument("--model-path", type=Path, help="Evaluate a supplied final_heuristic_model.py")
    parser.add_argument("--check-split", action="store_true", help="Build and verify the frozen splits")
    parser.add_argument("--csv-out", type=Path, help="Write results to a custom CSV")
    parser.add_argument("--workers", type=int, default=1, help="Maximum concurrent seeds")
    add_llm_options(parser, LLM_ENV_PREFIX)
    add_seed_options(parser, (42,))
    add_output_options(parser, SCRIPT_DIR / "log")
    args = parser.parse_args()
    if args.iterations < 0:
        parser.error("--iterations must be nonnegative")
    jobs = (
        partial(
            _run_seed, seed=seed, output_root=args.output_root.resolve(),
            csv_out=args.csv_out.resolve() if args.csv_out else None,
            split_sizes={
                "train_total": args.train_total, "test_total": args.test_total,
                "mhl_val_total": args.mhl_val_total, "val_ratio_total": args.val_ratio_total,
            },
            iterations=args.iterations, model_path=args.model_path.resolve() if args.model_path else None,
            check_split=args.check_split, rerun_existing=args.rerun_existing,
            llm_model=args.llm_model, llm_base_url=args.llm_base_url, llm_api_key=args.llm_api_key,
            llm_thinking_strength=args.llm_thinking_strength,
        )
        for seed in selected_seeds(args)
    )
    for path in sorted(set(run_jobs(jobs, args.workers))):
        print(f"valratio_output={path}", flush=True)


if __name__ == "__main__":
    main()
