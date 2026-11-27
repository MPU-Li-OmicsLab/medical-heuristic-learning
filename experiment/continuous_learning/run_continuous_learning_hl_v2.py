from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from functools import lru_cache, partial
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiment.continuous_learning.continuous_learning_experiment_common import (
    DEFAULT_SEEDS, OUTPUT_ROOT, REGIME_ORDER, RESULTS_FILENAME, ROW_ID_COL, STAGE1_DIRECT,
    STAGE2_CONTINUAL, STAGE2_DIRECT, ModelStageResult, build_stage2_drift_template, get_default_experiment_settings,
    make_stage2_drift, prepare_seed, result_row, results_report, seed_configuration, stage_bundle_manifest,
)
from experiment.mhl import (
    MHL_FILES, MODEL_FILE, add_llm_options, mhl_configuration, predict_labels, resolve_llm_config,
)
from experiment.runtime import (
    METRIC_COLUMNS, MHL_ITERATIONS, TaskArtifacts, add_output_options, add_seed_options, artifact_hashes,
    file_lock, read_json, run_jobs, selected_seeds, write_json,
)
from hl.config import LLMConfig, RunConfig
from hl.continuous_learning import ContinuousLearningConfig, run_continuous_learning
from hl.metrics import compute_metrics
from hl.model import load_model
from hl.orchestrator import run_heuristic_learning


RESULTS_PATH = OUTPUT_ROOT / RESULTS_FILENAME
LLM_ENV_PREFIX = "CONTINUOUS_LEARNING_HL"
STAGE1_PROBES = ("probe_univariate_results.csv", "probe_knowledge.md")

STAGE_ALIASES = {
    "stage1": STAGE1_DIRECT,
    "stage1-direct": STAGE1_DIRECT,
    STAGE1_DIRECT: STAGE1_DIRECT,
    "stage1-to-stage2": STAGE2_CONTINUAL,
    "stage1->2": STAGE2_CONTINUAL,
    "continual": STAGE2_CONTINUAL,
    STAGE2_CONTINUAL: STAGE2_CONTINUAL,
    "stage2": STAGE2_DIRECT,
    "stage2-direct": STAGE2_DIRECT,
    STAGE2_DIRECT: STAGE2_DIRECT,
}



def _stage1_task_description() -> str:
    return (
        "You are building a prediction model for 28-day mortality. The data are derived from baseline "
        "information collected when patients are admitted to the ICU in the MIMIC database. The prediction "
        "target is 28-day death, and the rule should be designed to capture clinically meaningful risk "
        "patterns present at ICU admission."
    )


def _continual_task_description() -> str:
    return (
        "Due to changes in sepsis assessment guidelines, the SIRS index has been replaced by the SOFA "
        "index. Continue the existing prediction model for 28-day mortality under this feature shift. "
        "The data still describe baseline information collected at ICU admission in the MIMIC database, "
        "and the updated rule should adapt the Stage 1 rule rather than train an unrelated rule from scratch."
    )


def _direct_task_description() -> str:
    return (
        "You are building a prediction model for 28-day mortality from scratch. The data are derived from "
        "baseline information collected when patients are admitted to the ICU in the MIMIC database. The "
        "available admission features include the SOFA score; SIRS is not available. Design a clinically "
        "meaningful rule using only the supplied Stage 2 training and validation data."
    )



def _parse_stages(values: list[str]) -> tuple[str, ...]:
    tokens = [token.strip() for value in values for token in value.split(",") if token.strip()]
    if not tokens or tokens == ["all"]:
        return REGIME_ORDER
    if "all" in tokens:
        raise ValueError("--stages all cannot be combined with individual stages")
    unknown = sorted(set(tokens) - set(STAGE_ALIASES))
    if unknown:
        valid = "stage1, stage1-to-stage2, stage2, all"
        raise ValueError(f"Unknown HL stages: {unknown}; expected one or more of: {valid}")
    requested = {STAGE_ALIASES[token] for token in tokens}
    return tuple(stage for stage in REGIME_ORDER if stage in requested)


def _validate_run_id(run_id: str) -> str:
    if not run_id or run_id in {".", ".."} or Path(run_id).name != run_id:
        raise ValueError("--run-id must be a non-empty single path component")
    return run_id



def _run_seed(
    *, seed: int, stages: tuple[str, ...], output_root: Path, llm_cfg: LLMConfig,
    rerun_existing: bool, run_label: str,
) -> None:
    settings = get_default_experiment_settings()
    configuration = seed_configuration(settings, seed)
    seed_root = output_root / f"seed{seed}" / settings.dataset.name / "HL"
    report = results_report(output_root)

    @lru_cache(maxsize=1)
    def data():
        return prepare_seed(settings, seed)

    def stage_task(stage: str, cfg, source: dict | None) -> TaskArtifacts:
        training = (*MHL_FILES, "stage_data_manifest.json")
        if stage == STAGE1_DIRECT:
            training += STAGE1_PROBES
        return TaskArtifacts(
            seed_root / stage,
            {
                "protocol": "continuous_mhl_v2", "frozen_data": configuration, "stage": stage,
                "stage1_source": source, **mhl_configuration(cfg, llm_cfg),
            },
            training,
            ("predictions.csv", "metrics.json", _manifest_name(stage)),
        )

    stage1_cfg = RunConfig(
        iterations=MHL_ITERATIONS, task_description=_stage1_task_description(), random_seed=seed
    )
    stage1_task = stage_task(STAGE1_DIRECT, stage1_cfg, None)
    with file_lock(seed_root / ".stages.lock"):
        scheduled_stages = stages
        if STAGE2_CONTINUAL in stages and STAGE1_DIRECT not in stages:
            # Repair a compatible Stage 1 report from its trained model before using it as a source.
            previous = stage1_task.completed()
            if previous and any(row.get(metric) in (None, "") for row in previous[1] for metric in METRIC_COLUMNS):
                scheduled_stages = (STAGE1_DIRECT, *stages)
        for stage in scheduled_stages:
            source = None
            if stage == STAGE1_DIRECT:
                cfg = stage1_cfg
                task = stage1_task
            elif stage == STAGE2_CONTINUAL:
                previous = stage1_task.completed(METRIC_COLUMNS)
                drift = build_stage2_drift_template(settings)
                if previous is not None:
                    source_path, source_rows = previous
                    report.update(source_rows)
                    drift = make_stage2_drift(settings, source_path)
                    source = {
                        "out_dir": str(source_path),
                        "artifacts": artifact_hashes(source_path, (MODEL_FILE, *STAGE1_PROBES)),
                    }
                cfg = ContinuousLearningConfig(
                    drift=drift, iterations=MHL_ITERATIONS, task_description=_continual_task_description(),
                    random_seed=seed,
                )
                task = stage_task(stage, cfg, source)
            else:
                cfg = RunConfig(
                    iterations=MHL_ITERATIONS, task_description=_direct_task_description(), random_seed=seed
                )
                task = stage_task(stage, cfg, None)
            row_key = {"模型": "HL", "数据集": settings.dataset.name, "seed": seed, "阶段": stage}
            task.run(
                train=partial(_train_stage, stage=stage, cfg=cfg, data=data, llm_cfg=llm_cfg),
                evaluate=partial(
                    _evaluate_stage, stage=stage, cfg=cfg, data=data, key=row_key, source=source, llm_cfg=llm_cfg,
                ),
                report=report,
                row_keys=[row_key],
                rerun_existing=rerun_existing and stage in stages,
                count_progress=stage in stages,
                run_label=run_label,
            )


def _manifest_name(stage: str) -> str:
    return "continuation_manifest.json" if stage == STAGE2_CONTINUAL else "run_manifest.json"


def _train_stage(out_dir: Path, *, stage: str, cfg, data, llm_cfg: LLMConfig) -> None:
    if stage == STAGE2_CONTINUAL and cfg.drift.prev_hl_out_dir is None:
        raise FileNotFoundError(
            f"Missing compatible Stage 1 artifacts for seed={cfg.random_seed}. "
            "Run --stages stage1 with the same LLM configuration first."
        )
    stage1, stage2, frozen = data()
    bundle = stage1 if stage == STAGE1_DIRECT else stage2
    write_json(out_dir / "stage_data_manifest.json", frozen)
    if stage == STAGE2_CONTINUAL:
        run_continuous_learning(
            train_df=bundle.train_df, val_df=bundle.val_df, label_col=bundle.label_col,
            continuous_cfg=replace(cfg, output_dir=out_dir), llm_cfg=llm_cfg,
        )
    else:
        run_heuristic_learning(
            train_df=bundle.train_df, val_df=bundle.val_df, label_col=bundle.label_col,
            run_cfg=replace(cfg, output_dir=out_dir), llm_cfg=llm_cfg,
        )


def _evaluate_stage(
    out_dir: Path, *, stage: str, cfg, data, key: dict, source: dict | None, llm_cfg: LLMConfig,
) -> list[dict]:
    stage1, stage2, frozen = data()
    saved = read_json(out_dir / "stage_data_manifest.json")
    data_stage = "stage1" if stage == STAGE1_DIRECT else "stage2"
    if saved[data_stage]["split"] != frozen[data_stage]["split"]:
        raise ValueError(f"The regenerated {data_stage} split differs from the saved split manifest")
    bundle = stage1 if stage == STAGE1_DIRECT else stage2
    model_path = out_dir / MODEL_FILE
    y_true = bundle.test_df[bundle.label_col].to_numpy(dtype=int)
    y_pred = predict_labels(load_model(model_path), bundle.test_df, bundle.label_col)
    ids = bundle.split_meta["test_source_row_ids_ordered"]
    if len(ids) != len(y_pred):
        raise ValueError("MHL prediction/test row ID count mismatch")
    metrics = compute_metrics(y_true, y_pred)
    pd.DataFrame(
        {ROW_ID_COL: ids, "y_true": y_true, "y_pred": y_pred, "positive_probability": y_pred.astype(float)}
    ).to_csv(out_dir / "predictions.csv", index=False)
    write_json(out_dir / "metrics.json", metrics)
    continual = stage == STAGE2_CONTINUAL
    if continual:
        bundle = replace(bundle, drift=cfg.drift, drift_meta={**bundle.drift_meta, "prev_hl_out_dir": source["out_dir"]})
    manifest = {
        **stage_bundle_manifest(bundle),
        "reported_stage": stage,
        "task_description": cfg.task_description,
        "executor": (
            "hl.continuous_learning.run_continuous_learning" if continual else "hl.orchestrator.run_heuristic_learning"
        ),
        "model_reloaded_for_test": True,
        "prediction_output": "hard_binary_label",
        "positive_probability_column": "hard_label_cast_to_float_not_calibrated_probability",
        "prediction_threshold": 0.5,
        "test_rows": len(y_pred),
        "final_model_path": str(model_path),
        "llm": mhl_configuration(cfg, llm_cfg)["llm"],
        "iterations": cfg.iterations,
        "iterations_executed": len(read_json(out_dir / "iteration_log.json")),
        "continuation_strategy": "hl_drift_aware_rule_adaptation" if continual else "none_random_initialization",
        "stage1_state_accessed": continual,
        "stage1_model_accessed": continual,
        "stage1_training_rows_consumed": 0,
    }
    if continual:
        manifest.update(source_stage=STAGE1_DIRECT, source_stage1_out_dir=source["out_dir"], source_stage1=source)
    write_json(out_dir / _manifest_name(stage), manifest)
    return [result_row(key, stage, metrics, out_dir)]


def run_hl_experiments_v2(
    *,
    stages: tuple[str, ...] = REGIME_ORDER,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    resume: bool = True,
    retry_errors: bool = True,
    run_id: str | None = None,
    workers: int = 1,
    output_root: Path = OUTPUT_ROOT,
    rerun_existing: bool = False,
    llm_model: str | None = None,
    llm_base_url: str | None = None,
    llm_api_key: str | None = None,
    llm_thinking_strength: str | None = None,
) -> list[ModelStageResult]:
    output_root = output_root.resolve()
    run_label = _validate_run_id(run_id) if run_id is not None else ""
    stages = _parse_stages(list(stages))
    llm_cfg = resolve_llm_config(
        LLM_ENV_PREFIX, llm_model, base_url=llm_base_url, api_key=llm_api_key, thinking_strength=llm_thinking_strength,
    )
    jobs = (
        partial(
            _run_seed, seed=seed, stages=stages, output_root=output_root,
            llm_cfg=llm_cfg, rerun_existing=rerun_existing, run_label=run_label,
        )
        for seed in dict.fromkeys(seeds)
    )
    for _ in run_jobs(jobs, workers, tasks_per_job=len(stages)):
        pass
    return [ModelStageResult.from_row(row) for row in results_report(output_root).read()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MHL endpoints on the frozen continuous-learning data splits.")
    parser.add_argument(
        "--stages", nargs="+", default=["all"],
        help="all, stage1, stage1-to-stage2, stage2 (aliases and comma-separated values accepted)",
    )
    parser.add_argument("--workers", type=int, default=1, help="Maximum concurrent seeds")
    parser.add_argument("--run-id", help="Optional label appended to new attempt directories")
    add_llm_options(parser, LLM_ENV_PREFIX)
    add_seed_options(parser, DEFAULT_SEEDS)
    add_output_options(parser, OUTPUT_ROOT)
    args = parser.parse_args()
    run_hl_experiments_v2(
        stages=_parse_stages(args.stages), seeds=selected_seeds(args), run_id=args.run_id,
        workers=args.workers, output_root=args.output_root, rerun_existing=args.rerun_existing,
        llm_model=args.llm_model, llm_base_url=args.llm_base_url, llm_api_key=args.llm_api_key,
        llm_thinking_strength=args.llm_thinking_strength,
    )
    print(f"continuous_results_csv={results_report(args.output_root.resolve()).path}", flush=True)


if __name__ == "__main__":
    main()
