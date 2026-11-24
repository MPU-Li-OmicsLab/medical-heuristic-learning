from __future__ import annotations

import os
import sys
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiment import mhl
from experiment.ablation import run_ablation
from experiment.continuous_learning import run_continuous_learning_hl_v2 as continual
from experiment.contrast1 import run_contrast1_balance_hl as contrast1_mhl
from experiment.contrast2 import run_contrast2 as contrast2
from experiment.contrast2 import run_contrast2_hl as contrast2_mhl
from experiment.modeling import contrast as baseline
from experiment.modeling.config import CONTRAST2_MODEL_NAMES, DEEPTAB_TRAINER_PARAMS, STANDARD_MODEL_PARAMS
from experiment.modeling.train_eval import fit_model, load_fitted_model, predict_positive_probability, save_fitted_model
from experiment.runtime import CsvReport, TaskArtifacts, read_json, run_jobs, write_json
from experiment.valratio import run_valratio_hl as valratio


def test_task_recovers_or_retrains_from_artifacts(tmp_path, capsys):
    report = CsvReport(tmp_path / "results.csv", ("model", "status", "error", "out_dir"), ("model",))
    key = {"model": "MHL"}
    task = TaskArtifacts(tmp_path / "MHL", {"iterations": 15}, ("model.txt",), ("metrics.json",))
    calls = []

    def train(out_dir):
        calls.append("train")
        (out_dir / "model.txt").write_text("saved model")

    def evaluate(out_dir):
        calls.append("evaluate")
        write_json(out_dir / "metrics.json", {"ACC": 1.0})
        return [{**key, "status": "ok", "out_dir": str(out_dir)}]

    def run(current=task, **kwargs):
        return current.run(train=train, evaluate=evaluate, report=report, row_keys=[key], **kwargs)

    legacy = run(replace(task, configuration={"iterations": 10}))
    capsys.readouterr()
    rows = run()
    attempt = Path(rows[0]["out_dir"])
    assert rows != legacy
    assert calls == ["train", "evaluate", "train", "evaluate"]
    assert "[experiment] train match=none train=yes" in capsys.readouterr().out
    calls.clear()

    report.path.unlink()
    report.update([{"model": "Other", "status": "ok"}])
    assert run() == rows
    assert calls == []
    assert "[experiment] reuse match=complete train=no" in capsys.readouterr().out
    assert {row["model"] for row in report.read()} == {"MHL", "Other"}

    (attempt / "metrics.json").unlink()
    assert run() == rows
    assert calls == ["evaluate"]
    assert "[experiment] resume evaluation match=trained train=no" in capsys.readouterr().out
    calls.clear()

    def interrupted(out_dir):
        (out_dir / "model.txt").write_text("partially written")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        task.run(
            train=interrupted, evaluate=evaluate, report=report, row_keys=[key], rerun_existing=True,
        )
    assert "[experiment] train match=trained train=yes reason=rerun_existing" in capsys.readouterr().out
    assert run() == rows
    assert calls == []

    (attempt / "model.txt").write_text("modified")
    assert run()[0]["out_dir"] != str(attempt)
    assert calls == ["train", "evaluate"]


def _seed_probe(root: Path, seed: int, other: int) -> tuple[int, int]:
    def train(_):
        (root / str(seed)).touch()
        deadline = time.monotonic() + 10
        while not (root / str(other)).exists():
            if time.monotonic() > deadline:
                raise AssertionError("The other seed did not start while this seed was running")
            time.sleep(0.01)

    key = {"seed": seed}
    report = CsvReport(root / "results.csv", ("seed", "status"), ("seed",))
    task = TaskArtifacts(root / f"seed{seed}", {}, (), ())
    task.run(train=train, evaluate=lambda _: [{**key, "status": "ok"}], report=report, row_keys=[key])
    return seed, os.getpid()


def test_seed_jobs_run_in_different_processes_at_the_same_time(tmp_path, capfd):
    jobs = [partial(_seed_probe, tmp_path, 36, 38), partial(_seed_probe, tmp_path, 38, 36)]
    results = dict(run_jobs(jobs, workers=2))
    assert set(results) == {36, 38}
    assert results[36] != results[38]
    rows = pd.read_csv(tmp_path / "results.csv")
    assert set(rows["seed"]) == {36, 38}
    assert set(rows["status"]) == {"ok"}
    logs = capfd.readouterr().out.splitlines()
    assert [line.rsplit(" ", 1)[-1] for line in logs if line.startswith("[experiment] train ")] == [
        "progress=0/2", "progress=0/2",
    ]
    assert [line.rsplit(" ", 1)[-1] for line in logs if line.startswith("[experiment] finished ")] == [
        "progress=1/2", "progress=2/2",
    ]


@pytest.mark.parametrize(
    ("name", "dependency"),
    [("DecisionTree", None), ("LogisticRegression", None), ("LightGBM", "lightgbm"), ("XGBoost", "xgboost")],
)
def test_contrast2_balance_pairs_share_splits_and_restore_predictions(tmp_path, monkeypatch, capsys, name, dependency):
    if dependency:
        pytest.importorskip(dependency)
        monkeypatch.setitem(STANDARD_MODEL_PARAMS[name], "n_estimators", 4)
    source = tmp_path / "data.csv"
    pd.DataFrame({"feature": np.arange(80), "label": np.tile([0, 1], 40)}).to_csv(source, index=False)
    monkeypatch.setattr(contrast2, "DATASETS", (baseline.DatasetSpec("UKB", source, "label", 20),))
    out = tmp_path / "log"
    balanced = name + "-Balance"
    ratios = (contrast2.RatioSpec(1, 1), contrast2.RatioSpec(1, 10), contrast2.RatioSpec(10, 1))
    assert balanced in CONTRAST2_MODEL_NAMES
    kwargs = {"models": (name, balanced), "train_totals": (66,), "ratios": ratios, "output_root": out}
    report = contrast2.run_contrast2(36, **kwargs)
    rows = pd.read_csv(report)
    assert len(rows) == 6
    assert set(rows["status"]) == {"ok"}
    for ratio in ratios:
        pair = rows.loc[rows["训练集正负比"] == ratio.name].set_index("模型")
        plain = Path(pair.loc[name, "out_dir"])
        weighted = Path(pair.loc[balanced, "out_dir"])
        config_plain = read_json(plain / "run_manifest.json")
        config_weighted = read_json(weighted / "run_manifest.json")
        for field in ("train_sampling", "validation_source_row_hash", "test_source_row_hash"):
            assert config_plain[field] == config_weighted[field]
        summary = config_weighted["training_summary"]
        assert config_plain["training_summary"]["automatic_balance"] is False
        assert summary["automatic_balance"] is True
        counts = summary["class_counts"]
        if name == "XGBoost":
            assert summary["balance_parameters"] == {"scale_pos_weight": counts["0"] / counts["1"]}
        elif name == "LightGBM":
            assert summary["balance_parameters"] == {"is_unbalance": True}
            params = read_json(weighted / "resolved_model_config.json")["parameters"]
            assert params["is_unbalance"] is True
            assert "scale_pos_weight" not in params
        else:
            assert summary["balance_parameters"] == {"class_weight": "balanced"}

    def fail_fit(*args, **options):
        pytest.fail("An existing training artifact should be reused")

    monkeypatch.setattr(baseline, "fit_model", fail_fit)
    prediction_path = Path(rows.loc[0, "out_dir"]) / "predictions.csv"
    original = prediction_path.read_bytes()
    prediction_path.unlink()
    report.unlink()
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", [
        contrast2.__file__, "--seed", "36", "--output-root", str(out), "--models", f"{name},{balanced}",
        "--datasets", "UKB", "UKB", "--train-totals", "66", "66", "--ratios", "1:1", "1:10", "10:1", "1:1",
    ])
    contrast2.main()
    pd.testing.assert_frame_equal(pd.read_csv(report), rows)
    assert prediction_path.read_bytes() == original
    logs = capsys.readouterr().out.splitlines()
    assert any(line.startswith("[experiment] resume evaluation ") for line in logs)
    assert [
        line.rsplit(" ", 1)[-1] for line in logs if line.startswith(("[experiment] reuse ", "[experiment] finished "))
    ] == [f"progress={current}/6" for current in range(1, 7)]


@pytest.mark.parametrize("name", ["FT-Transformer", "ResNet"])
def test_deeptab_balance_uses_native_sampler_and_serializes(tmp_path, monkeypatch, name):
    pytest.importorskip("deeptab")
    import torch

    train = pd.DataFrame({"feature": np.arange(36, dtype=float), "label": [0] * 27 + [1] * 9})
    val = pd.DataFrame({"feature": np.arange(16, dtype=float) + 0.5, "label": [0] * 8 + [1] * 8})
    monkeypatch.setitem(DEEPTAB_TRAINER_PARAMS, "max_epochs", 1)
    torch_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        fitted = fit_model(name + "-Balance", train, val, "label", 36, checkpoint_dir=tmp_path / "checkpoints")
        sampler = fitted.estimator._data_module.train_dataloader().sampler
        assert isinstance(sampler, torch.utils.data.WeightedRandomSampler)
        assert torch.isclose(sampler.weights[:27].sum(), sampler.weights[27:].sum())
        assert fitted.training_summary["balance_parameters"] == {"balanced_sampler": True}
        save_fitted_model(fitted, tmp_path)
        restored = load_fitted_model(tmp_path)
        assert restored.estimator._trainer.num_devices == 1
        inputs = val.drop(columns=["label"])
        np.testing.assert_allclose(
            predict_positive_probability(restored, inputs), predict_positive_probability(fitted, inputs)
        )
    finally:
        torch.set_num_threads(torch_threads)


def _fake_mhl(cfg):
    assert cfg.iterations == 15
    out_dir = cfg.output_dir
    (out_dir / "final_heuristic_model.py").write_text(
        'FINAL_VERSION = "v0"\n\ndef predict(features):\n    return 0\n', encoding="utf-8"
    )
    (out_dir / "probe_univariate_results.csv").write_text("feature\n")
    (out_dir / "probe_knowledge.md").write_text("knowledge\n")
    write_json(out_dir / "iteration_log.json", [{"version": f"v{i}"} for i in range(1, 16)])


@pytest.fixture
def experiment_llm_models(monkeypatch):
    models = {
        "CONTRAST1_HL": "test/contrast1",
        "CONTRAST2_HL": "test/contrast2",
        "ABLATION_HL": "test/ablation",
        "CONTINUOUS_LEARNING_HL": "test/continual",
        "VALRATIO_HL": "test/valratio",
    }
    for prefix, model in models.items():
        monkeypatch.setenv(f"{prefix}_MODEL", model)
    return models


@pytest.mark.parametrize(
    ("runner", "prefix", "filters"),
    [
        (contrast1_mhl, "CONTRAST1_HL", ["--datasets", "UKB", "--train-sizes", "10"]),
        (contrast2_mhl, "CONTRAST2_HL", ["--datasets", "UKB", "--train-totals", "1000", "--ratios", "1:1"]),
        (run_ablation, "ABLATION_HL", ["--dataset", "UKB", "--ablation", "U1_K0", "--train-size", "10"]),
    ],
)
def test_mhl_runner_uses_its_own_env_or_cli_api_config(
    tmp_path, monkeypatch, capsys, experiment_llm_models, runner, prefix, filters,
):
    source = tmp_path / "data.csv"
    pd.DataFrame({"feature": np.arange(2200), "label": np.tile([0, 1], 1100)}).to_csv(source, index=False)
    monkeypatch.setattr(runner, "DATASETS", (mhl.DatasetSpec("UKB", source, "label"),))
    env_url = "https://experiment.example.invalid/v1"
    cli_url = "https://cli.example.invalid/v1"
    cli_key = "test-cli-api-key"
    monkeypatch.setenv(f"{prefix}_BASE_URL", env_url)
    monkeypatch.setenv(f"{prefix}_KEY_ENV", "TEST_EXPERIMENT_API_KEY")
    monkeypatch.setenv(f"{prefix}_TEMPERATURE", "0.25")
    monkeypatch.setenv(f"{prefix}_THINKING_STRENGTH", " Low ")
    trained = []

    def train(*, run_cfg, llm_cfg, **kwargs):
        trained.append(llm_cfg)
        assert llm_cfg.api_key_env == "TEST_EXPERIMENT_API_KEY"
        assert llm_cfg.temperature == 0.25
        _fake_mhl(run_cfg)

    monkeypatch.setattr(mhl, "run_heuristic_learning", train)
    root = tmp_path / "log"
    command = [runner.__file__, "--output-root", str(root), *filters]
    monkeypatch.setattr(sys, "argv", command)
    runner.main()
    command += ["--llm-model", "test/cli-override"]
    monkeypatch.setattr(sys, "argv", [
        *command, "--llm-base-url", cli_url, "--llm-api-key", cli_key, "--llm-thinking-strength", "high",
    ])
    runner.main()
    monkeypatch.setattr(sys, "argv", [
        *command, "--base-url", cli_url, "--api-key", "rotated-test-api-key", "--thinking-strength", "high",
    ])
    runner.main()
    monkeypatch.setattr(sys, "argv", [
        *command, "--base-url", cli_url, "--api-key", cli_key, "--thinking-strength", "max",
    ])
    runner.main()

    assert [(cfg.base_url, cfg.model_name, cfg.api_key, cfg.thinking_strength) for cfg in trained] == [
        (env_url, experiment_llm_models[prefix], None, "low"),
        (cli_url, "test/cli-override", cli_key, "high"),
        (cli_url, "test/cli-override", cli_key, "max"),
    ]
    completed = list(root.rglob("completed.json"))
    assert len(completed) == 3
    configs = [read_json(p.with_name("task_config.json"))["llm"] for p in completed]
    assert {(cfg["base_url"], cfg["model_name"], cfg["thinking_strength"]) for cfg in configs} == {
        (env_url, experiment_llm_models[prefix], "low"),
        (cli_url, "test/cli-override", "high"),
        (cli_url, "test/cli-override", "max"),
    }
    assert all("api_key" not in cfg for cfg in configs)
    assert cli_key not in capsys.readouterr().out
    assert all(cli_key not in path.read_text(encoding="utf-8") for path in root.rglob("*.json"))


def test_ablation_defaults_to_balanced_disjoint_splits(tmp_path, monkeypatch, capsys):
    source = tmp_path / "imbalanced.csv"
    labels = [0] * 1200 + [1] * 1002
    pd.DataFrame({"sample_id": range(len(labels)), "label": labels}).to_csv(source, index=False)
    monkeypatch.setattr(run_ablation, "DATASETS", (mhl.DatasetSpec("UKB", source, "label"),))
    fit_rows = []

    def train(*, run_cfg, label_col, train_df, val_df, **kwargs):
        assert train_df[label_col].value_counts().to_dict() == {0: 5, 1: 5}
        assert val_df[label_col].value_counts().to_dict() == {0: 500, 1: 500}
        fit_rows.append((set(train_df["sample_id"]), set(val_df["sample_id"])))
        _fake_mhl(run_cfg)

    monkeypatch.setattr(mhl, "run_heuristic_learning", train)
    output = tmp_path / "log"
    monkeypatch.setattr(
        sys, "argv",
        ["run_ablation.py", "--dataset", "UKB", "--ablation", "U1_K0", "--train-size", "10",
         "--output-root", str(output)],
    )
    run_ablation.main()
    logs = capsys.readouterr().out.splitlines()
    assert any(line.startswith("[experiment] train ") and line.endswith("progress=0/1") for line in logs)
    assert any(line.startswith("[experiment] finished ") and line.endswith("progress=1/1") for line in logs)
    result = pd.read_csv(output / "ablation_balanced_seed42.csv").iloc[0]
    assert result["status"] == "ok"
    out_dir = Path(result["out_dir"])
    assert out_dir.parent == output / "seed42" / "balanced" / "UKB" / "U1_K0" / "train10"
    manifest = read_json(out_dir / "split_manifest.json")
    assert manifest["test"]["class_counts"] == {"0": 500, "1": 500}
    assert manifest["train_sampling"]["pos_replace"] is True
    train_ids, val_ids = fit_rows[0]
    test_ids = set(pd.read_csv(out_dir / "predictions.csv")[mhl.ROW_ID_COL])
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    run_ablation.main()
    assert len(fit_rows) == 1
    logs = capsys.readouterr().out.splitlines()
    assert any(line.startswith("[experiment] reuse ") and line.endswith("progress=1/1") for line in logs)


def test_valratio_trains_once_and_only_repairs_the_missing_evaluation(
    tmp_path, monkeypatch, capsys, experiment_llm_models,
):
    src = tmp_path / "data.csv"
    pd.DataFrame({"feature": np.arange(160), "label": np.tile([0, 1], 80)}).to_csv(src, index=False)
    monkeypatch.setattr(valratio, "CSV_PATH", src)
    training, evaluated = [], []
    base_url = "https://valratio.example.invalid/v1"
    api_key = "test-valratio-api-key"

    def train(*, run_cfg, llm_cfg, **kwargs):
        assert llm_cfg.model_name == experiment_llm_models["VALRATIO_HL"]
        assert llm_cfg.base_url == base_url
        assert llm_cfg.api_key == api_key
        assert llm_cfg.thinking_strength == "medium"
        training.append(run_cfg.random_seed)
        _fake_mhl(run_cfg)

    predict = valratio.predict_labels

    def count_eval(*args):
        evaluated.append(True)
        return predict(*args)

    monkeypatch.setattr(valratio, "run_heuristic_learning", train)
    monkeypatch.setattr(valratio, "predict_labels", count_eval)
    root = tmp_path / "log"
    monkeypatch.setattr(sys, "argv", [
        valratio.__file__, "--output-root", str(root), "--seed", "38",
        "--train-total", "12", "--test-total", "8", "--mhl-val-total", "12", "--val-ratio-total", "8",
        "--llm-base-url", base_url, "--llm-api-key", api_key, "--llm-thinking-strength", "medium",
    ])
    valratio.main()
    report = root / "valratio_hl_seed38.csv"
    out_dir = Path(pd.read_csv(report).loc[0, "out_dir"])
    assert training == [38]
    assert len(evaluated) == 8
    evaluated.clear()

    (out_dir / "predictions_ratio_1_8.csv").unlink()
    report.unlink()
    valratio.main()
    assert training == [38]
    assert len(evaluated) == 1
    assert len(pd.read_csv(report)) == 7

    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--model-path", str(out_dir / mhl.MODEL_FILE)])
    valratio.main()
    assert training == [38]
    assert "[experiment] evaluate existing model match=none train=no" in capsys.readouterr().out


@pytest.fixture
def small_continual_data(tmp_path):
    settings = continual.get_default_experiment_settings()
    source = tmp_path / "data.csv"
    cols = dict.fromkeys(column for stage in settings.stages for column in stage.feature_cols)
    rows = 80
    frame = pd.DataFrame({column: np.arange(rows) for column in cols})
    frame[settings.dataset.label_col] = np.tile([0, 1], rows // 2)
    frame.to_csv(source, index=False)
    return replace(
        settings,
        dataset=replace(settings.dataset, csv_path=source),
        split_spec=replace(settings.split_spec, val_total=8, test_total=8),
        stages=(replace(settings.stages[0], train_total=12), replace(settings.stages[1], train_total=8)),
    )


def test_continual_mhl_uses_the_current_stage1_for_its_seed(
    tmp_path, monkeypatch, capsys, small_continual_data, experiment_llm_models,
):
    settings = small_continual_data
    monkeypatch.setattr(continual, "get_default_experiment_settings", lambda: settings)
    base_url = "https://continual.example.invalid/v1"
    api_key = "test-continual-api-key"
    trained = []

    def train(*, run_cfg, llm_cfg, **kwargs):
        assert llm_cfg.model_name == experiment_llm_models["CONTINUOUS_LEARNING_HL"]
        assert llm_cfg.base_url == base_url
        assert llm_cfg.api_key == api_key
        assert llm_cfg.thinking_strength == "high"
        trained.append(run_cfg.output_dir.parent.name)
        _fake_mhl(run_cfg)

    def continue_training(*, continuous_cfg, llm_cfg, **kwargs):
        assert llm_cfg.model_name == experiment_llm_models["CONTINUOUS_LEARNING_HL"]
        assert llm_cfg.base_url == base_url
        assert llm_cfg.api_key == api_key
        assert llm_cfg.thinking_strength == "high"
        trained.append(continuous_cfg.output_dir.parent.name)
        source_dir = continuous_cfg.drift.prev_hl_out_dir
        assert f"seed{continuous_cfg.random_seed}" in source_dir.parts
        assert (source_dir / "completed.json").is_file()
        _fake_mhl(continuous_cfg)

    monkeypatch.setattr(continual, "run_heuristic_learning", train)
    monkeypatch.setattr(continual, "run_continuous_learning", continue_training)
    root = tmp_path / "log"
    llm_options = {"llm_base_url": base_url, "llm_api_key": api_key, "llm_thinking_strength": "high"}
    kwargs = {"output_root": root, "seeds": (36, 38), **llm_options}
    monkeypatch.setattr(sys, "argv", [
        continual.__file__, "--output-root", str(root), "--stages", "stage2", "--seeds", "36", "38",
        "--base-url", base_url, "--api-key", api_key, "--thinking-strength", "high",
    ])
    continual.main()
    assert len(continual.results_report(root).read()) == 2
    assert trained == [continual.STAGE2_DIRECT, continual.STAGE2_DIRECT]
    trained.clear()
    capsys.readouterr()
    result = continual.run_hl_experiments_v2(**kwargs)
    assert len(result) == 6
    assert trained == [continual.STAGE1_DIRECT, continual.STAGE2_CONTINUAL] * 2
    logs = capsys.readouterr().out.splitlines()
    assert [
        line.rsplit(" ", 1)[-1] for line in logs if line.startswith(("[experiment] reuse ", "[experiment] finished "))
    ] == [f"progress={current}/6" for current in range(1, 7)]
    original = next(row.out_dir for row in result if row.stage == continual.STAGE2_CONTINUAL and row.seed == 36)
    trained.clear()
    (root / continual.RESULTS_FILENAME).unlink()
    continual.run_hl_experiments_v2(**kwargs)
    assert trained == []
    continual.run_hl_experiments_v2(
        stages=("stage1",), output_root=root, seeds=(36,), rerun_existing=True, **llm_options,
    )
    result = continual.run_hl_experiments_v2(**kwargs)
    assert trained == [continual.STAGE1_DIRECT, continual.STAGE2_CONTINUAL]
    assert next(row.out_dir for row in result if row.stage == continual.STAGE2_CONTINUAL and row.seed == 36) != original

    trained.clear()
    capsys.readouterr()
    mismatched_options = llm_options | {"llm_thinking_strength": "max"}
    result = continual.run_hl_experiments_v2(
        stages=("stage1-to-stage2",), seeds=(36,), output_root=root, **mismatched_options,
    )
    mismatched = next(row for row in result if row.stage == continual.STAGE2_CONTINUAL and row.seed == 36)
    assert mismatched.status == "error"
    assert "same LLM configuration" in mismatched.error
    assert trained == []
    assert any(
        line.startswith("[experiment] error ") and line.endswith("progress=1/1")
        for line in capsys.readouterr().out.splitlines()
    )


def test_continual_baseline_repairs_one_endpoint_without_training_again(tmp_path, monkeypatch, small_continual_data):
    pytest.importorskip("lightning")
    from experiment.continuous_learning import continuous_baseline_v2 as transfer
    from experiment.continuous_learning import run_continuous_learning_baselines_v2 as runner

    monkeypatch.setattr(runner, "get_default_experiment_settings", lambda: small_continual_data)
    monkeypatch.setattr(transfer, "MLP_MAX_EPOCHS", 2)
    monkeypatch.setattr(runner, "MLP_MAX_EPOCHS", 2)
    root = tmp_path / "log"
    kwargs = {"models": ("MLP",), "seeds": (36,), "output_root": root}
    result = runner.run_baseline_experiments_v2(**kwargs)
    assert [row.status for row in result] == ["ok", "continued", "ok"]
    missing = Path(result[1].out_dir) / "predictions.csv"
    contents = missing.read_bytes()
    missing.unlink()
    direct_predictions = Path(result[2].out_dir) / "predictions.csv"
    timestamp = direct_predictions.stat().st_mtime_ns

    def fail_fit(*args, **kwargs):
        pytest.fail("Saved three-endpoint models should be reused")

    monkeypatch.setattr(runner, "train_model_trio", fail_fit)
    assert runner.run_baseline_experiments_v2(**kwargs) == result
    assert missing.read_bytes() == contents
    assert direct_predictions.stat().st_mtime_ns == timestamp
