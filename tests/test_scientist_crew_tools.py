"""Tests for the Data Scientist Crew's custom tools (crews/scientist_crew/tools.py).

No LLM or CrewAI agent execution happens in these tests — they call the
plain "_impl" functions and helper functions directly, and separately check
that the @tool-wrapped versions return valid JSON. Some tests are pure unit
tests using temporary/fabricated data; others are integration tests that run
the real, already-validated pipeline scripts (still no network/LLM calls
involved).
"""

import json

import pytest

from crews.scientist_crew import tools


# --------------------------------------------------------- unit tests: _verify_artifacts --

def test_verify_artifacts_reports_existing_and_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "PROJECT_ROOT", tmp_path)

    existing_file = tmp_path / "exists.txt"
    existing_file.write_text("some content")
    missing_file = tmp_path / "missing.txt"

    result = tools._verify_artifacts([existing_file, missing_file])

    assert result["artifacts_verified"] == ["exists.txt"]
    assert result["artifacts_missing"] == ["missing.txt"]


def test_verify_artifacts_treats_empty_file_as_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "PROJECT_ROOT", tmp_path)

    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("")

    result = tools._verify_artifacts([empty_file])

    assert result["artifacts_verified"] == []
    assert result["artifacts_missing"] == ["empty.txt"]


# ------------------------------------------------------------ unit tests: _run_script --

def test_run_script_missing_script_returns_clear_failure():
    result = tools._run_script("this_script_does_not_exist.py")

    assert result["success"] is False
    assert result["returncode"] is None
    assert "not found" in result["stderr"].lower()


def test_run_script_reports_nonzero_exit_code(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(tools, "SCRIPTS_DIR", tmp_path)
    failing_script = tmp_path / "failing_script.py"
    failing_script.write_text("import sys\nprint('boom')\nsys.exit(3)\n")

    result = tools._run_script("failing_script.py")

    assert result["success"] is False
    assert result["returncode"] == 3
    assert "boom" in result["stdout"]


def test_run_script_reports_success_for_zero_exit(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(tools, "SCRIPTS_DIR", tmp_path)
    ok_script = tmp_path / "ok_script.py"
    ok_script.write_text("print('all good')\n")

    result = tools._run_script("ok_script.py")

    assert result["success"] is True
    assert result["returncode"] == 0
    assert "all good" in result["stdout"]


# -------------------------------------------------------- unit tests: _structured_result --

def test_structured_result_fails_when_script_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "PROJECT_ROOT", tmp_path)
    run_result = {"success": False, "returncode": 1, "stdout": "", "stderr": "error"}

    result = tools._structured_result("some_tool", run_result, expected_artifacts=[])

    assert result["success"] is False
    assert "FAILED" in result["message"]


def test_structured_result_fails_when_expected_artifact_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "PROJECT_ROOT", tmp_path)
    run_result = {"success": True, "returncode": 0, "stdout": "ok", "stderr": ""}
    missing_path = tmp_path / "output_that_never_appears.csv"

    result = tools._structured_result("some_tool", run_result, expected_artifacts=[missing_path])

    assert result["success"] is False
    assert result["artifacts_missing"] == ["output_that_never_appears.csv"]


def test_structured_result_succeeds_when_script_ok_and_artifacts_present(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "PROJECT_ROOT", tmp_path)
    output_file = tmp_path / "output.csv"
    output_file.write_text("col_a,col_b\n1,2\n")
    run_result = {"success": True, "returncode": 0, "stdout": "ok", "stderr": ""}

    result = tools._structured_result("some_tool", run_result, expected_artifacts=[output_file])

    assert result["success"] is True
    assert result["artifacts_verified"] == ["output.csv"]
    assert result["artifacts_missing"] == []


# ---------------------------------------------------------- unit tests: scientist outputs --

def test_validate_scientist_outputs_impl_reports_missing_files(tmp_path, monkeypatch):
    fake_required = [tmp_path / "a.csv", tmp_path / "b.joblib"]
    monkeypatch.setattr(tools, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(tools, "REQUIRED_SCIENTIST_OUTPUTS", fake_required)

    result = tools.validate_scientist_outputs_impl()

    assert result["success"] is False
    assert set(result["artifacts_missing"]) == {"a.csv", "b.joblib"}


def test_validate_scientist_outputs_impl_reports_success_when_all_present(tmp_path, monkeypatch):
    a = tmp_path / "a.csv"
    a.write_text("data")
    b = tmp_path / "b.joblib"
    b.write_text("fake-binary")
    monkeypatch.setattr(tools, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(tools, "REQUIRED_SCIENTIST_OUTPUTS", [a, b])

    result = tools.validate_scientist_outputs_impl()

    assert result["success"] is True
    assert result["artifacts_missing"] == []


# ------------------------------------------------------- unit tests: validate_model_metrics --

def _write_fake_metrics(tmp_path, monkeypatch, metrics: dict):
    monkeypatch.setattr(tools, "PROJECT_ROOT", tmp_path)
    metrics_path = tmp_path / "model_metrics.json"
    metrics_path.write_text(json.dumps(metrics))
    monkeypatch.setattr(tools, "METRICS_PATH", metrics_path)
    return metrics_path


VALID_MODEL_METRICS = {
    "accuracy": 0.8,
    "precision": 0.6,
    "recall": 0.5,
    "f1_score": 0.55,
    "roc_auc": 0.8,
    "confusion_matrix": {
        "true_negative": 900,
        "false_positive": 100,
        "false_negative": 150,
        "true_positive": 259,
    },
}


def test_validate_model_metrics_impl_passes_for_valid_metrics(tmp_path, monkeypatch):
    other = dict(VALID_MODEL_METRICS)
    other["roc_auc"] = 0.75
    metrics = {
        "random_state": 42,
        "numeric_features": ["tenure", "MonthlyCharges"],
        "categorical_features": ["Contract"],
        "models": {"Logistic Regression": VALID_MODEL_METRICS, "Random Forest": other},
        "chosen_model": "Logistic Regression",
    }
    _write_fake_metrics(tmp_path, monkeypatch, metrics)

    result = tools.validate_model_metrics_impl()

    assert result["success"] is True
    assert result["issues"] == []


def test_validate_model_metrics_impl_detects_missing_model(tmp_path, monkeypatch):
    metrics = {
        "random_state": 42,
        "numeric_features": [],
        "categorical_features": [],
        "models": {"Logistic Regression": VALID_MODEL_METRICS},
        "chosen_model": "Logistic Regression",
    }
    _write_fake_metrics(tmp_path, monkeypatch, metrics)

    result = tools.validate_model_metrics_impl()

    assert result["success"] is False
    assert any("Random Forest" in issue for issue in result["issues"])


def test_validate_model_metrics_impl_detects_wrong_chosen_model(tmp_path, monkeypatch):
    better = dict(VALID_MODEL_METRICS)
    better["roc_auc"] = 0.95
    worse = dict(VALID_MODEL_METRICS)
    worse["roc_auc"] = 0.60
    metrics = {
        "random_state": 42,
        "numeric_features": [],
        "categorical_features": [],
        "models": {"Logistic Regression": worse, "Random Forest": better},
        "chosen_model": "Logistic Regression",  # wrong: Random Forest has higher roc_auc
    }
    _write_fake_metrics(tmp_path, monkeypatch, metrics)

    result = tools.validate_model_metrics_impl()

    assert result["success"] is False
    assert result["best_by_roc_auc"] == "Random Forest"
    assert any("does not match the highest ROC-AUC" in issue for issue in result["issues"])


def test_validate_model_metrics_impl_detects_row_id_as_feature(tmp_path, monkeypatch):
    metrics = {
        "random_state": 42,
        "numeric_features": ["row_id", "tenure"],
        "categorical_features": [],
        "models": {"Logistic Regression": VALID_MODEL_METRICS, "Random Forest": VALID_MODEL_METRICS},
        "chosen_model": "Logistic Regression",
    }
    _write_fake_metrics(tmp_path, monkeypatch, metrics)

    result = tools.validate_model_metrics_impl()

    assert result["success"] is False
    assert any("row_id" in issue for issue in result["issues"])


def test_validate_model_metrics_impl_missing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(tools, "METRICS_PATH", tmp_path / "does_not_exist.json")

    result = tools.validate_model_metrics_impl()

    assert result["success"] is False
    assert "does not exist" in result["message"]


# ------------------------------------------------------------------- crewai tool wrappers --

def test_crewai_tools_are_registered_with_expected_names():
    assert tools.validate_modeling_inputs_tool.name == "Validate Modeling Inputs"
    assert tools.run_training_pipeline_tool.name == "Run Training Pipeline"
    assert tools.validate_features_csv_tool.name == "Validate Features CSV"
    assert tools.validate_model_metrics_tool.name == "Validate Model Metrics"
    assert tools.validate_and_load_model_tool.name == "Validate And Load Model"
    assert tools.validate_scientist_outputs_tool.name == "Validate Scientist Outputs"


def test_validate_scientist_outputs_tool_returns_valid_json_string():
    raw_output = tools.validate_scientist_outputs_tool.run()
    parsed = json.loads(raw_output)
    assert "success" in parsed
    assert "artifacts_verified" in parsed
    assert "artifacts_missing" in parsed


# ------------------------------------------------------------- integration tests: real pipeline --
# These call the real project scripts/outputs end-to-end. No network/LLM calls are made.

@pytest.mark.integration
def test_validate_modeling_inputs_impl_passes_against_real_contract():
    result = tools.validate_modeling_inputs_impl()
    assert result["success"] is True
    assert result["issues"] == []
    assert result["n_feature_columns"] > 0


@pytest.mark.integration
def test_run_training_pipeline_impl_produces_expected_artifacts():
    result = tools.run_training_pipeline_impl()
    assert result["success"] is True
    for expected in [
        "data/processed/features.csv",
        "artifacts/model.joblib",
        "artifacts/evaluation_report.md",
        "artifacts/model_card.md",
        "artifacts/model_metrics.json",
    ]:
        assert expected in result["artifacts_verified"]


@pytest.mark.integration
def test_validate_features_csv_impl_confirms_no_leakage_on_real_model():
    result = tools.validate_features_csv_impl()
    assert result["success"] is True
    assert result["issues"] == []
    assert result["deterministic_split"] is True
    assert result["stratified_split"] is True


@pytest.mark.integration
def test_validate_model_metrics_impl_passes_on_real_metrics():
    result = tools.validate_model_metrics_impl()
    assert result["success"] is True
    assert result["issues"] == []
    assert result["chosen_model"] == result["best_by_roc_auc"]
    assert set(result["model_names_found"]) == tools.REQUIRED_MODEL_NAMES


@pytest.mark.integration
def test_validate_and_load_model_impl_passes_on_real_model():
    result = tools.validate_and_load_model_impl()
    assert result["success"] is True
    assert len(result["sample_predictions"]) > 0
    assert all(p in (0, 1) for p in result["sample_predictions"])


@pytest.mark.integration
def test_validate_scientist_outputs_impl_all_present_after_full_pipeline():
    result = tools.validate_scientist_outputs_impl()
    assert result["success"] is True
    assert result["artifacts_missing"] == []
