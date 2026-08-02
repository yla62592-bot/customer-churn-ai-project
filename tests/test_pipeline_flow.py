"""Tests for the end-to-end pipeline Flow (flow/pipeline_flow.py, flow/validators.py).

No LLM or CrewAI agent execution happens in these tests (except the one
integration test explicitly marked as running the full dry-run, which still
makes no LLM calls — it only runs the existing pipeline tools directly).
Most tests monkeypatch specific crews.*.tools module attributes or
flow.pipeline_flow's imported validator functions to deterministically
exercise a single failure mode in isolation.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from flow import pipeline_flow as pf
from flow import validators
from flow.state import StageStatus

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_runner_module():
    """Loads scripts/run_pipeline_flow.py as a module (scripts/ has no
    __init__.py, so it isn't a normal importable package)."""
    path = REPO_ROOT / "scripts" / "run_pipeline_flow.py"
    spec = importlib.util.spec_from_file_location("run_pipeline_flow_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASE_CSV = (
    "row_id,tenure,MonthlyCharges,TotalCharges,Contract,Churn\n"
    "0,1,29.85,29.85,Month-to-month,No\n"
    "1,34,56.95,1889.5,One year,No\n"
    "2,2,53.85,108.15,Month-to-month,Yes\n"
    "3,45,42.3,1840.75,Two year,No\n"
    "4,2,70.7,151.65,Month-to-month,Yes\n"
)


def _base_contract(**overrides) -> dict:
    contract = {
        "dataset": {"name": "test", "version": "1.0.0", "row_count": 5, "column_count": 6},
        "columns": [
            {"name": "row_id", "role": "identifier", "data_type": "integer"},
            {"name": "tenure", "role": "feature", "data_type": "integer"},
            {"name": "MonthlyCharges", "role": "feature", "data_type": "float"},
            {"name": "TotalCharges", "role": "feature", "data_type": "float"},
            {"name": "Contract", "role": "feature", "data_type": "string"},
            {"name": "Churn", "role": "target", "data_type": "string"},
        ],
        "validation_constraints": {
            "expected_row_count": 5,
            "required_columns": ["tenure", "MonthlyCharges", "TotalCharges", "Contract", "Churn"],
            "forbidden_model_features": ["row_id"],
            "no_missing_values": True,
            "total_charges_must_be_numeric": True,
            "tenure_minimum": 0,
            "monthly_charges_minimum": 0,
            "total_charges_minimum": 0,
            "churn_allowed_values": ["Yes", "No"],
        },
    }
    contract.update(overrides)
    return contract


def _write_synthetic_pair(tmp_path, monkeypatch, csv_text: str, contract: dict):
    from crews.scientist_crew import tools as scientist_tools

    clean_path = tmp_path / "clean_data.csv"
    clean_path.write_text(csv_text)
    contract_path = tmp_path / "dataset_contract.json"
    contract_path.write_text(json.dumps(contract))

    monkeypatch.setattr(scientist_tools, "CLEAN_DATA_PATH", clean_path)
    monkeypatch.setattr(scientist_tools, "CONTRACT_PATH", contract_path)
    return clean_path, contract_path


# ============================================================= B: modeling-input checks ==

def test_handoff_check_passes_on_valid_synthetic_pair(tmp_path, monkeypatch):
    from crews.scientist_crew.tools import validate_modeling_inputs_impl

    _write_synthetic_pair(tmp_path, monkeypatch, BASE_CSV, _base_contract())

    result = validate_modeling_inputs_impl()

    assert result["success"] is True
    assert result["issues"] == []


def test_handoff_check_fails_when_clean_data_missing(tmp_path, monkeypatch):
    from crews.scientist_crew import tools as scientist_tools
    from crews.scientist_crew.tools import validate_modeling_inputs_impl

    contract_path = tmp_path / "dataset_contract.json"
    contract_path.write_text(json.dumps(_base_contract()))
    monkeypatch.setattr(scientist_tools, "CONTRACT_PATH", contract_path)
    # Must stay under PROJECT_ROOT so the tool's own relative_to() call succeeds.
    monkeypatch.setattr(
        scientist_tools, "CLEAN_DATA_PATH", scientist_tools.PROJECT_ROOT / "___test_missing_clean_data.csv"
    )

    result = validate_modeling_inputs_impl()

    assert result["success"] is False
    assert "does not exist" in result["message"]


def test_handoff_check_fails_on_invalid_contract_json(tmp_path, monkeypatch):
    from crews.scientist_crew import tools as scientist_tools

    clean_path = tmp_path / "clean_data.csv"
    clean_path.write_text(BASE_CSV)
    bad_contract_path = tmp_path / "dataset_contract.json"
    bad_contract_path.write_text("{ this is not valid json ")

    monkeypatch.setattr(scientist_tools, "CLEAN_DATA_PATH", clean_path)
    monkeypatch.setattr(scientist_tools, "CONTRACT_PATH", bad_contract_path)

    # validate_modeling_inputs_impl itself doesn't catch JSON errors, so we
    # go through the validators._safe_call wrapper, exactly as the flow does.
    result = validators._safe_call(
        "validate_modeling_inputs", scientist_tools.validate_modeling_inputs_impl
    )

    assert result["success"] is False
    assert "unexpected error" in result["message"].lower()


def test_handoff_check_fails_on_contract_row_count_mismatch(tmp_path, monkeypatch):
    from crews.scientist_crew.tools import validate_modeling_inputs_impl

    bad_contract = _base_contract()
    bad_contract["validation_constraints"]["expected_row_count"] = 999
    _write_synthetic_pair(tmp_path, monkeypatch, BASE_CSV, bad_contract)

    result = validate_modeling_inputs_impl()

    assert result["success"] is False
    assert any("Row count mismatch" in issue for issue in result["issues"])


def test_handoff_check_fails_on_missing_required_feature_column(tmp_path, monkeypatch):
    from crews.scientist_crew.tools import validate_modeling_inputs_impl

    csv_without_contract_col = (
        "row_id,tenure,MonthlyCharges,TotalCharges,Churn\n"
        "0,1,29.85,29.85,No\n"
        "1,34,56.95,1889.5,No\n"
    )
    _write_synthetic_pair(tmp_path, monkeypatch, csv_without_contract_col, _base_contract())

    result = validate_modeling_inputs_impl()

    assert result["success"] is False
    assert any("Feature columns missing" in issue or "Missing required columns" in issue for issue in result["issues"])


def test_handoff_check_fails_when_row_id_not_forbidden(tmp_path, monkeypatch):
    from crews.scientist_crew.tools import validate_modeling_inputs_impl

    bad_contract = _base_contract()
    bad_contract["validation_constraints"]["forbidden_model_features"] = []
    _write_synthetic_pair(tmp_path, monkeypatch, BASE_CSV, bad_contract)

    result = validate_modeling_inputs_impl()

    assert result["success"] is False
    assert any("forbidden model feature" in issue for issue in result["issues"])


def test_handoff_check_fails_when_churn_has_unexpected_values(tmp_path, monkeypatch):
    from crews.scientist_crew.tools import validate_modeling_inputs_impl

    csv_with_bad_churn = BASE_CSV.replace("No\n", "Maybe\n", 1)
    _write_synthetic_pair(tmp_path, monkeypatch, csv_with_bad_churn, _base_contract())

    result = validate_modeling_inputs_impl()

    assert result["success"] is False
    assert any("unexpected values" in issue for issue in result["issues"])


# ==================================================== A: real-artifact validator tests ==

@pytest.mark.integration
def test_validate_handoff_succeeds_with_real_artifacts():
    result = validators.validate_analyst_to_scientist_handoff()
    assert result["success"] is True
    assert result["issues"] == []


@pytest.mark.integration
def test_validate_final_outputs_succeeds_with_real_artifacts():
    result = validators.validate_final_outputs()
    assert result["success"] is True
    assert result["issues"] == []


# =========================================================== C: final-output failures ==

def test_final_validation_fails_when_scientist_artifact_missing(tmp_path, monkeypatch):
    from crews.scientist_crew import tools as scientist_tools

    fake_required = [tmp_path / "features.csv"]  # deliberately never created
    monkeypatch.setattr(scientist_tools, "REQUIRED_SCIENTIST_OUTPUTS", fake_required)

    result = validators.validate_final_outputs()

    assert result["success"] is False
    assert any("Scientist outputs incomplete" in issue for issue in result["issues"])


def test_final_validation_fails_when_model_fails_to_load(tmp_path, monkeypatch):
    from crews.scientist_crew import tools as scientist_tools

    monkeypatch.setattr(scientist_tools, "MODEL_PATH", tmp_path / "does_not_exist.joblib")

    result = validators.validate_final_outputs()

    assert result["success"] is False
    assert result["model_load"]["success"] is False


# ================================================================ D: flow orchestration ==

def test_flow_stops_before_scientist_crew_when_handoff_fails(monkeypatch):
    monkeypatch.setattr(
        pf,
        "validate_analyst_to_scientist_handoff",
        lambda: {
            "stage": "validate_handoff",
            "success": False,
            "message": "forced failure for test",
            "issues": ["forced failure for test"],
            "analyst_outputs": {},
            "modeling_inputs": {},
        },
    )

    scientist_crew_called = {"value": False}

    def _should_not_be_called():
        scientist_crew_called["value"] = True
        raise AssertionError("Scientist crew must not run when handoff validation fails")

    from crews.scientist_crew import tools as scientist_tools

    monkeypatch.setattr(scientist_tools, "run_training_pipeline_impl", _should_not_be_called)

    flow = pf.PipelineFlow()
    summary = flow.kickoff(inputs={"dry_run": True})

    assert scientist_crew_called["value"] is False
    assert summary["success"] is False
    assert summary["failed_stage"] == "validate_handoff"
    assert summary["scientist_status"] == StageStatus.SKIPPED.value
    assert summary["analyst_status"] == StageStatus.SUCCESS.value or summary["analyst_status"] == StageStatus.FAILED.value


def test_flow_records_error_and_fails_gracefully_when_analyst_raises(monkeypatch):
    from crews.analyst_crew import tools as analyst_tools

    def _boom():
        raise RuntimeError("simulated analyst tool crash")

    monkeypatch.setattr(analyst_tools, "inspect_dataset_impl", _boom)

    flow = pf.PipelineFlow()
    summary = flow.kickoff(inputs={"dry_run": True})  # must not raise

    assert summary["success"] is False
    assert summary["analyst_status"] == StageStatus.FAILED.value
    assert summary["failed_stage"] == "execute_analyst_crew"
    assert "simulated analyst tool crash" in summary["error_message"]
    # Since analyst execution failed, the scientist crew should not have run.
    assert summary["scientist_status"] == StageStatus.SKIPPED.value


def test_flow_records_error_when_final_validation_raises(monkeypatch):
    monkeypatch.setattr(
        pf,
        "validate_final_outputs",
        lambda: (_ for _ in ()).throw(RuntimeError("simulated final validation crash")),
    )

    flow = pf.PipelineFlow()
    summary = flow.kickoff(inputs={"dry_run": True})  # must not raise

    assert summary["success"] is False
    assert summary["final_validation_status"] == StageStatus.FAILED.value
    assert "simulated final validation crash" in summary["error_message"]


@pytest.mark.integration
def test_flow_success_end_to_end_dry_run():
    """Runs the full real dry-run pipeline (no LLM calls) and confirms a
    clean success, all artifacts present, summary files written, and both
    raw and cleaned dataset checksums are unchanged before vs. after."""
    flow = pf.PipelineFlow()
    summary = flow.kickoff(inputs={"dry_run": True})

    assert summary["success"] is True
    assert summary["analyst_status"] == StageStatus.SUCCESS.value
    assert summary["handoff_validation_status"] == StageStatus.SUCCESS.value
    assert summary["scientist_status"] == StageStatus.SUCCESS.value
    assert summary["final_validation_status"] == StageStatus.SUCCESS.value

    checks = summary["dataset_checksums"]
    assert checks["raw_unchanged"] is True
    assert checks["clean_unchanged"] is True

    from flow import config

    assert config.FLOW_SUMMARY_JSON_PATH.exists()
    assert config.FLOW_SUMMARY_MD_PATH.exists()
    with config.FLOW_SUMMARY_JSON_PATH.open() as f:
        json.load(f)  # must be valid JSON

    for path in {**config.REQUIRED_ANALYST_ARTIFACTS, **config.REQUIRED_SCIENTIST_ARTIFACTS}.values():
        assert path.exists()


# ================================================================== E: runner behavior ==

def test_runner_fails_without_api_key_in_real_mode(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    module = _load_runner_module()

    exit_code = module.run(dry_run=False)

    assert exit_code == 1


def test_runner_returns_nonzero_when_flow_reports_failure(monkeypatch):
    module = _load_runner_module()

    monkeypatch.setattr(
        pf,
        "validate_analyst_to_scientist_handoff",
        lambda: {
            "stage": "validate_handoff",
            "success": False,
            "message": "forced failure for runner test",
            "issues": ["forced failure for runner test"],
            "analyst_outputs": {},
            "modeling_inputs": {},
        },
    )

    exit_code = module.run(dry_run=True)

    assert exit_code == 1
