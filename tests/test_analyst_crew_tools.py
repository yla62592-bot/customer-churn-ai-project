"""Tests for the Data Analyst Crew's custom tools (crews/analyst_crew/tools.py).

No LLM or CrewAI agent execution happens in these tests — they call the
plain "_impl" functions and helper functions directly, and separately check
that the @tool-wrapped versions return valid JSON. Some tests are pure unit
tests using temporary paths; others are integration tests that run the real,
already-validated pipeline scripts (still no network/LLM calls involved).
"""

import json
from pathlib import Path

import pytest

from crews.analyst_crew import tools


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
    assert "missing" in result["message"].lower()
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


# ---------------------------------------------------------------- unit test: validate_analyst_outputs --

def test_validate_analyst_outputs_impl_reports_missing_files(tmp_path, monkeypatch):
    fake_required = [tmp_path / "a.csv", tmp_path / "b.html"]
    monkeypatch.setattr(tools, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(tools, "REQUIRED_ANALYST_OUTPUTS", fake_required)

    result = tools.validate_analyst_outputs_impl()

    assert result["success"] is False
    assert set(result["artifacts_missing"]) == {"a.csv", "b.html"}


def test_validate_analyst_outputs_impl_reports_success_when_all_present(tmp_path, monkeypatch):
    a = tmp_path / "a.csv"
    a.write_text("data")
    b = tmp_path / "b.html"
    b.write_text("<html></html>")
    monkeypatch.setattr(tools, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(tools, "REQUIRED_ANALYST_OUTPUTS", [a, b])

    result = tools.validate_analyst_outputs_impl()

    assert result["success"] is True
    assert result["artifacts_missing"] == []


# ------------------------------------------------------------------- crewai tool wrappers --

def test_crewai_tools_are_registered_with_expected_names():
    assert tools.inspect_dataset_tool.name == "Inspect Raw Dataset"
    assert tools.clean_dataset_tool.name == "Clean Dataset"
    assert tools.create_dataset_contract_tool.name == "Create Dataset Contract"
    assert tools.validate_cleaned_dataset_against_contract_tool.name == "Validate Cleaned Dataset Against Contract"
    assert tools.run_eda_tool.name == "Run EDA"
    assert tools.validate_analyst_outputs_tool.name == "Validate Analyst Outputs"


def test_validate_analyst_outputs_tool_returns_valid_json_string():
    raw_output = tools.validate_analyst_outputs_tool.run()
    parsed = json.loads(raw_output)
    assert "success" in parsed
    assert "artifacts_verified" in parsed
    assert "artifacts_missing" in parsed


# ------------------------------------------------------------- integration tests: real pipeline --
# These call the real project scripts end-to-end. No network/LLM calls are made.

@pytest.mark.integration
def test_inspect_dataset_impl_runs_against_real_raw_dataset():
    result = tools.inspect_dataset_impl()
    assert result["success"] is True
    assert "Shape" in result["stdout"]


@pytest.mark.integration
def test_clean_dataset_impl_produces_expected_artifacts():
    result = tools.clean_dataset_impl()
    assert result["success"] is True
    assert "data/processed/clean_data.csv" in result["artifacts_verified"]
    assert "data/processed/customer_ids.csv" in result["artifacts_verified"]
    assert "artifacts/cleaning_report.md" in result["artifacts_verified"]


@pytest.mark.integration
def test_create_dataset_contract_impl_produces_valid_json():
    result = tools.create_dataset_contract_impl()
    assert result["success"] is True
    assert "artifacts/dataset_contract.json" in result["artifacts_verified"]


@pytest.mark.integration
def test_validate_cleaned_dataset_against_contract_impl_passes():
    result = tools.validate_cleaned_dataset_against_contract_impl()
    assert result["success"] is True
    assert result["issues"] == []


@pytest.mark.integration
def test_run_eda_impl_produces_expected_artifacts():
    result = tools.run_eda_impl()
    assert result["success"] is True
    assert "artifacts/eda_report.html" in result["artifacts_verified"]
    assert "artifacts/insights.md" in result["artifacts_verified"]
    for chart_name in tools.EXPECTED_CHART_FILENAMES:
        assert f"artifacts/charts/{chart_name}" in result["artifacts_verified"]


@pytest.mark.integration
def test_validate_analyst_outputs_impl_all_present_after_full_pipeline():
    # Assumes the pipeline stages above (or a prior full run) already produced
    # every required output file.
    result = tools.validate_analyst_outputs_impl()
    assert result["success"] is True
    assert result["artifacts_missing"] == []
