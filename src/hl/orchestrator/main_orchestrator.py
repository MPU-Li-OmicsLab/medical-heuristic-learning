from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from hl.agent.client import LLMClient
from hl.config import LLMConfig, RunConfig
from hl.metrics import generate_metric_description
from hl.orchestrator.iteration_step import IterationRecord, run_iterations_task
from hl.orchestrator.knowledge_probe_step import run_knowledge_probe_task
from hl.orchestrator.univariate_probe_step import run_univariate_probe_task
from hl.orchestrator.v0_generation_step import generate_v0_task
from hl.result import RunResult
from hl.utils.io import ensure_dir, write_json, write_text
from hl.utils.progress import log_progress


def _pick_best_record(records: list[IterationRecord], metric_priority: tuple[str, ...]) -> IterationRecord:
    def key_fn(r: IterationRecord) -> tuple:
        return tuple(float(r.metrics.get(m, float("-inf"))) for m in metric_priority)

    return max(records, key=key_fn)


def _export_final_model(out_dir: Path, heuristic_path: Path, final_version: str) -> Path:
    code_all = heuristic_path.read_text(encoding="utf-8")
    exported = (
        f"FINAL_VERSION = {json.dumps(final_version)}\n\n"
        + code_all
        + "\n\n"
        + "def predict(features: dict) -> int:\n"
        + f"    fn = globals().get('predict_{final_version}')\n"
        + "    if fn is None:\n"
        + "        raise RuntimeError('final predictor not found')\n"
        + "    return int(fn(features))\n"
    )
    final_model_path = out_dir / "final_heuristic_model.py"
    write_text(final_model_path, exported)
    return final_model_path


def run_heuristic_learning(
    train_df: pd.DataFrame, val_df: pd.DataFrame, label_col: str, run_cfg: RunConfig, llm_cfg: LLMConfig
) -> RunResult:
    log_progress("HL", "Starting heuristic learning run.")
    if run_cfg.output_dir is None:
        base = Path.cwd() / "out"
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = base / stamp
    else:
        out_dir = run_cfg.output_dir

    ensure_dir(out_dir)
    log_progress("HL", f"Using output directory: {out_dir}")
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    if label_col not in train_df.columns or label_col not in val_df.columns:
        raise ValueError(f"label_col={label_col} must exist in both train_df and val_df.")

    train_cols = [c for c in train_df.columns if c != label_col]
    val_cols = [c for c in val_df.columns if c != label_col]
    if set(train_cols) != set(val_cols):
        raise ValueError("train_df and val_df must have the same set of feature columns.")
    feature_cols = train_cols

    heuristic_path = out_dir / "heuristic_system.py"
    evolution_results_path = out_dir / "evolution_results.txt"
    iteration_log_path = out_dir / "iteration_log.json"
    final_comparison_path = out_dir / "final_comparison.txt"
    knowledge_path = out_dir / "probe_knowledge.md"
    univariate_path = out_dir / "probe_univariate_results.csv"

    metric_desc = generate_metric_description(run_cfg.metric_priority)

    client: LLMClient | None = None
    if run_cfg.llm_enabled:
        log_progress(
            "HL",
            f"Initializing LLM client with model={llm_cfg.model_name}, "
            f"thinking_strength={llm_cfg.thinking_strength}, thinking_mode={llm_cfg.thinking_mode}.",
        )
        client = LLMClient(
            base_url=llm_cfg.base_url,
            api_key_env=llm_cfg.api_key_env,
            model_name=llm_cfg.model_name,
            temperature=llm_cfg.temperature,
            api_key=llm_cfg.api_key,
            extra_body=llm_cfg.extra_body,
            thinking_mode=llm_cfg.thinking_mode,
            thinking_strength=llm_cfg.thinking_strength,
        )
    else:
        log_progress("HL", "LLM is disabled; reusable artifacts must already exist on disk.")

    log_progress("HL", "Step 1/4: Running univariate probe.")
    _top_features, report_features, univariate_summary = run_univariate_probe_task(
        train_df=train_df,
        label_col=label_col,
        run_cfg=run_cfg,
        univariate_path=univariate_path,
        feature_cols=feature_cols,
    )
    log_progress("HL", "Step 1/4 completed.")
    log_progress("HL", "Step 2/4: Running knowledge probe.")
    knowledge_table = run_knowledge_probe_task(
        client=client,
        feature_cols=feature_cols,
        label_col=label_col,
        run_cfg=run_cfg,
        knowledge_path=knowledge_path,
    )
    log_progress("HL", "Step 2/4 completed.")
    log_progress("HL", "Step 3/4: Generating v0 heuristic.")
    generate_v0_task(
        client=client,
        run_cfg=run_cfg,
        heuristic_path=heuristic_path,
        univariate_summary=univariate_summary,
        knowledge_table=knowledge_table,
        metric_desc=metric_desc,
    )
    log_progress("HL", "Step 3/4 completed.")
    log_progress("HL", "Step 4/4: Running iterative optimization.")
    records, iteration_log = run_iterations_task(
        client=client,
        train_df=train_df,
        val_df=val_df,
        label_col=label_col,
        run_cfg=run_cfg,
        heuristic_path=heuristic_path,
        evolution_results_path=evolution_results_path,
        metric_desc=metric_desc,
        report_features=report_features,
        univariate_summary=univariate_summary,
        knowledge_table=knowledge_table,
    )
    log_progress("HL", "Step 4/4 completed.")

    write_json(iteration_log_path, iteration_log)

    if not records:
        raise RuntimeError("No version records were generated.")

    best = _pick_best_record(records, run_cfg.metric_priority)
    last = records[-1]
    v0 = records[0]

    final_model_path = _export_final_model(out_dir, heuristic_path, best.version)
    log_progress("HL", f"Exported final model with version={best.version}.")

    comparison = (
        f"METRIC_PRIORITY={run_cfg.metric_priority}\n"
        f"V0={v0.metrics}\n"
        f"FINAL({best.version})={best.metrics}\n"
        f"LAST({last.version})={last.metrics}\n"
    )
    write_text(final_comparison_path, comparison)
    log_progress("HL", "Heuristic learning run finished.")

    return RunResult(
        out_dir=out_dir,
        heuristic_path=heuristic_path,
        final_model_path=final_model_path,
    )
