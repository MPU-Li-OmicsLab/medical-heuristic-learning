from __future__ import annotations

import argparse
import sys
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiment.continuous_learning.continuous_baseline_v2 import (
    BOOSTING_PATIENCE, DEEPTAB_TARGET_LR_FACTOR, MLP_MAX_EPOCHS, MLP_PATIENCE, frames_for_model, train_model_trio,
)
from experiment.continuous_learning.continuous_learning_experiment_common import (
    BASELINE_MODEL_NAMES, DEFAULT_SEEDS, OUTPUT_ROOT, REGIME_ORDER, RESULTS_FILENAME, ROW_ID_COL,
    STAGE1_DIRECT, STAGE2_CONTINUAL, STAGE2_DIRECT, ModelStageResult, get_default_experiment_settings,
    prepare_seed, result_row, results_report, seed_configuration,
)
from experiment.modeling.config import CONTINUOUS_MODEL_PARAMS, DEEPTAB_PARAMS, DEEPTAB_TRAINER_PARAMS
from experiment.modeling.train_eval import (
    load_fitted_model, model_artifact_names, predict_positive_probability, save_fitted_model,
)
from experiment.runtime import (
    METRIC_COLUMNS, TaskArtifacts, add_output_options, add_seed_options, artifact_hashes, artifacts_match,
    read_json, run_jobs, selected_seeds, write_json,
)
from hl.metrics import compute_metrics


RESULTS_PATH = OUTPUT_ROOT / RESULTS_FILENAME
EVAL_FILES = ("predictions.csv", "metrics.json")


def _manifest_name(stage: str) -> str:
    return "continuation_manifest.json" if stage == STAGE2_CONTINUAL else "run_manifest.json"


def _parse_models(value: str) -> tuple[str, ...]:
    if value.strip().lower() == "all":
        return BASELINE_MODEL_NAMES
    requested = {item.strip() for item in value.split(",") if item.strip()}
    unknown = sorted(requested - set(BASELINE_MODEL_NAMES))
    if unknown:
        raise ValueError(f"Unknown baseline models: {unknown}; expected {BASELINE_MODEL_NAMES}")
    return tuple(name for name in BASELINE_MODEL_NAMES if name in requested)


def _run_seed(
    *, seed: int, models: tuple[str, ...], output_root: Path, rerun_existing: bool,
) -> None:
    settings = get_default_experiment_settings()
    configuration = seed_configuration(settings, seed)
    report = results_report(output_root)

    @lru_cache(maxsize=1)
    def data():
        return prepare_seed(settings, seed)

    for name in models:
        _run_model(
            name=name, data=data, configuration=configuration, seed=seed, report=report,
            seed_root=output_root / f"seed{seed}" / settings.dataset.name, rerun_existing=rerun_existing,
        )


def _run_model(*, name, data, configuration, seed, report, seed_root, rerun_existing) -> None:
    row_keys = [
        {"模型": name, "数据集": configuration["dataset"], "seed": seed, "阶段": stage} for stage in REGIME_ORDER
    ]
    model_files = (*model_artifact_names(name), "training_manifest.json")
    task = TaskArtifacts(
        seed_root / name,
        {
            "protocol": "continuous_baseline_v2",
            "frozen_data": configuration,
            "model": name,
            "parameters": CONTINUOUS_MODEL_PARAMS.get(name),
            "deeptab": DEEPTAB_PARAMS.get(name),
            "deeptab_trainer": DEEPTAB_TRAINER_PARAMS if name in DEEPTAB_PARAMS else None,
            "deeptab_target_lr_factor": DEEPTAB_TARGET_LR_FACTOR,
            "mlp_max_epochs": MLP_MAX_EPOCHS,
            "mlp_patience": MLP_PATIENCE,
            "boosting_patience": BOOSTING_PATIENCE,
        },
        ("stage_data_manifest.json", *(f"{stage}/{file}" for stage in REGIME_ORDER for file in model_files)),
        tuple(
            f"{stage}/{file}"
            for stage in REGIME_ORDER
            for file in (*EVAL_FILES, _manifest_name(stage), "evaluation.json")
        ),
    )

    def train(attempt: Path) -> None:
        stage1, stage2, frozen = data()
        write_json(attempt / "stage_data_manifest.json", frozen)
        trio = train_model_trio(name, stage1, stage2, work_dir=attempt / "lightning_runtime")
        frames = frames_for_model(name, stage1, stage2)
        models = {STAGE1_DIRECT: trio.stage1, STAGE2_CONTINUAL: trio.continual, STAGE2_DIRECT: trio.stage2_direct}
        for stage, fitted in models.items():
            out_dir = attempt / stage
            model_path = save_fitted_model(fitted, out_dir)
            frame = frames[stage]
            features = frame.drop(columns=[stage1.label_col])
            expected = predict_positive_probability(fitted, features)
            actual = predict_positive_probability(load_fitted_model(out_dir), features)
            reload_diff = float(np.max(np.abs(expected - actual)))
            tolerance = 1e-6 if fitted.family == "deeptab" else 1e-12
            if not np.isfinite(reload_diff) or reload_diff > tolerance:
                raise AssertionError(f"Reloaded {name} prediction mismatch: {reload_diff} > {tolerance}")
            write_json(
                out_dir / "training_manifest.json",
                {
                    **trio.manifests[stage],
                    "model_path": str(model_path),
                    "training_summary": fitted.training_summary,
                    "prediction_threshold": 0.5,
                    "test_rows": len(frame),
                    "reload_max_abs_probability_diff": reload_diff,
                },
            )

    @lru_cache(maxsize=1)
    def evaluation_data():
        stage1, stage2, _ = data()
        return stage1, stage2, frames_for_model(name, stage1, stage2)

    def evaluate(attempt: Path) -> list[dict]:
        return [
            _evaluate_endpoint(attempt, stage, key, evaluation_data)
            for stage, key in zip(REGIME_ORDER, row_keys, strict=True)
        ]

    task.run(train=train, evaluate=evaluate, report=report, row_keys=row_keys, rerun_existing=rerun_existing)


def _evaluate_endpoint(attempt: Path, stage: str, key: dict, data) -> dict:
    out_dir = attempt / stage
    files = (*EVAL_FILES, _manifest_name(stage))
    try:
        record = read_json(out_dir / "evaluation.json")
        if all(record["row"].get(name) not in (None, "") for name in METRIC_COLUMNS) and artifacts_match(
            out_dir, files, record["artifacts"]
        ):
            return record["row"]
    except (OSError, ValueError, TypeError, KeyError):
        pass

    stage1, stage2, frames = data()
    bundle = stage1 if stage == STAGE1_DIRECT else stage2
    frame = frames[stage]
    model = load_fitted_model(out_dir)
    probabilities = predict_positive_probability(model, frame.drop(columns=[bundle.label_col]))
    ids = bundle.split_meta["test_source_row_ids_ordered"]
    data_stage = "stage1" if stage == STAGE1_DIRECT else "stage2"
    saved = read_json(attempt / "stage_data_manifest.json")
    if ids != saved[data_stage]["split"]["test_source_row_ids_ordered"]:
        raise ValueError(f"The regenerated {data_stage} test rows differ from the saved split manifest")
    if len(probabilities) != len(ids) or not np.isfinite(probabilities).all():
        raise ValueError("Invalid predictions for the frozen test set")
    y_true = frame[bundle.label_col].astype(int).to_numpy()
    y_pred = (probabilities >= 0.5).astype(int)
    metrics = compute_metrics(y_true, y_pred)
    pd.DataFrame(
        {ROW_ID_COL: ids, "y_true": y_true, "y_pred": y_pred, "positive_probability": probabilities}
    ).to_csv(out_dir / "predictions.csv", index=False)
    write_json(out_dir / "metrics.json", metrics)
    write_json(out_dir / _manifest_name(stage), read_json(out_dir / "training_manifest.json"))
    row = result_row(key, stage, metrics, out_dir)
    write_json(out_dir / "evaluation.json", {"row": row, "artifacts": artifact_hashes(out_dir, files)})
    return row


def run_baseline_experiments_v2(
    *,
    models: tuple[str, ...] = BASELINE_MODEL_NAMES,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    resume: bool = True,
    retry_errors: bool = True,
    output_root: Path = OUTPUT_ROOT,
    workers: int = 1,
    rerun_existing: bool = False,
) -> list[ModelStageResult]:
    output_root = output_root.resolve()
    models = tuple(dict.fromkeys(models))
    jobs = (
        partial(
            _run_seed, seed=seed, models=models, output_root=output_root,
            rerun_existing=rerun_existing,
        )
        for seed in dict.fromkeys(seeds)
    )
    for _ in run_jobs(jobs, workers, tasks_per_job=len(models)):
        pass
    return [ModelStageResult.from_row(row) for row in results_report(output_root).read()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the three-branch continual-learning baseline experiment.")
    parser.add_argument("--models", default="all", help="all or comma-separated baseline names")
    parser.add_argument("--workers", type=int, default=1, help="Maximum concurrent seeds")
    add_seed_options(parser, DEFAULT_SEEDS)
    add_output_options(parser, OUTPUT_ROOT)
    args = parser.parse_args()
    run_baseline_experiments_v2(
        models=_parse_models(args.models), seeds=selected_seeds(args),
        output_root=args.output_root, workers=args.workers, rerun_existing=args.rerun_existing,
    )
    print(f"continuous_results_csv={results_report(args.output_root.resolve()).path}", flush=True)


if __name__ == "__main__":
    main()
