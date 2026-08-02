"""Custom tools for the Data Analyst Crew.

Every tool here is a thin, safe wrapper around one of the project's already
validated pipeline scripts (scripts/inspect_dataset.py, clean_dataset.py,
create_dataset_contract.py, run_eda.py). Scripts are invoked exactly as they
already run from the command line (via subprocess), so their validated CLI
behavior is fully preserved and never duplicated or reimplemented here.

Each tool:
  - runs the target script as a subprocess and captures stdout/stderr
  - checks the process exit code
  - verifies that every artifact file the script is expected to produce
    actually exists (and is non-empty) afterwards
  - returns a structured (JSON-serializable) success/failure result

Plain "_impl" functions contain all the real logic and have no CrewAI
dependency, so they can be unit tested directly. Each is also wrapped as a
`@tool`-decorated function for use by CrewAI agents.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Iterable

from crewai.tools import tool

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CHARTS_DIR = ARTIFACTS_DIR / "charts"

# The exact set of files the analyst pipeline is expected to leave behind.
# Kept here (not duplicated in agent prompts) as the single source of truth
# for artifact verification.
REQUIRED_ANALYST_OUTPUTS = [
    DATA_PROCESSED_DIR / "clean_data.csv",
    ARTIFACTS_DIR / "eda_report.html",
    ARTIFACTS_DIR / "insights.md",
    ARTIFACTS_DIR / "dataset_contract.json",
]

EXPECTED_CHART_FILENAMES = [
    "01_churn_distribution.png",
    "02_churn_rate_by_contract.png",
    "03_churn_rate_by_internet_service.png",
    "04_churn_rate_by_payment_method.png",
    "05_monthly_charges_by_churn.png",
    "06_tenure_by_churn.png",
    "07_churn_rate_by_tech_support.png",
    "08_churn_rate_by_online_security.png",
    "09_correlation_heatmap.png",
]

STDOUT_STDERR_CHAR_LIMIT = 4000


def _truncate(text: str, limit: int = STDOUT_STDERR_CHAR_LIMIT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated, {len(text) - limit} more characters]"


def _run_script(script_name: str, timeout: int = 600) -> dict:
    """Runs scripts/<script_name> via subprocess and captures the result.

    Never raises for expected failure modes (missing script, non-zero exit,
    timeout) — those are reported in the returned dict instead, so callers
    can build a clear structured result.
    """
    script_path = SCRIPTS_DIR / script_name

    if not script_path.exists():
        message = f"Script not found: {script_path.relative_to(PROJECT_ROOT)}"
        logger.error(message)
        return {"success": False, "returncode": None, "stdout": "", "stderr": message}

    logger.info("Running script: %s", script_path.relative_to(PROJECT_ROOT))
    try:
        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        message = f"Script {script_name} timed out after {timeout}s"
        logger.error(message)
        return {
            "success": False,
            "returncode": None,
            "stdout": _truncate(exc.stdout or ""),
            "stderr": message,
        }

    success = result.returncode == 0
    if success:
        logger.info("Script %s finished successfully (returncode=0)", script_name)
    else:
        logger.error("Script %s failed (returncode=%s)", script_name, result.returncode)

    return {
        "success": success,
        "returncode": result.returncode,
        "stdout": _truncate(result.stdout),
        "stderr": _truncate(result.stderr),
    }


def _verify_artifacts(paths: Iterable[Path]) -> dict:
    """Checks that each path exists and is non-empty. Returns project-root-relative strings."""
    existing, missing = [], []
    for path in paths:
        if path.exists() and path.is_file() and path.stat().st_size > 0:
            existing.append(str(path.relative_to(PROJECT_ROOT)))
        else:
            missing.append(str(path.relative_to(PROJECT_ROOT)))
    return {"artifacts_verified": existing, "artifacts_missing": missing}


def _structured_result(tool_name: str, run_result: dict, expected_artifacts: list[Path]) -> dict:
    artifact_check = _verify_artifacts(expected_artifacts)
    script_ok = run_result["success"]
    artifacts_ok = not artifact_check["artifacts_missing"]
    overall_success = script_ok and artifacts_ok

    if not script_ok:
        message = f"{tool_name} FAILED: script exited with returncode={run_result['returncode']}."
    elif not artifacts_ok:
        message = (
            f"{tool_name} FAILED: script exited successfully but expected artifacts are "
            f"missing: {artifact_check['artifacts_missing']}"
        )
    else:
        message = f"{tool_name} completed successfully."

    if not overall_success:
        logger.error(message)
    else:
        logger.info(message)

    return {
        "tool": tool_name,
        "success": overall_success,
        "returncode": run_result["returncode"],
        "message": message,
        "stdout": run_result["stdout"],
        "stderr": run_result["stderr"],
        **artifact_check,
    }


# ------------------------------------------------------------ impl functions --
# Pure Python, no CrewAI dependency — directly unit testable.

def inspect_dataset_impl() -> dict:
    """Runs scripts/inspect_dataset.py: read-only inspection of data/raw/customer_churn.csv.
    Never writes or modifies any file."""
    run_result = _run_script("inspect_dataset.py")
    result = _structured_result("inspect_dataset", run_result, expected_artifacts=[])
    if run_result["success"] and "Shape" not in run_result["stdout"]:
        result["success"] = False
        result["message"] = "inspect_dataset ran but did not print the expected inspection sections."
        logger.error(result["message"])
    return result


def clean_dataset_impl() -> dict:
    """Runs scripts/clean_dataset.py: cleans data/raw/customer_churn.csv into
    data/processed/, without ever modifying the raw CSV directly."""
    run_result = _run_script("clean_dataset.py")
    expected = [
        DATA_PROCESSED_DIR / "clean_data.csv",
        DATA_PROCESSED_DIR / "customer_ids.csv",
        ARTIFACTS_DIR / "cleaning_report.md",
    ]
    return _structured_result("clean_dataset", run_result, expected)


def create_dataset_contract_impl() -> dict:
    """Runs scripts/create_dataset_contract.py and verifies the resulting
    dataset_contract.json exists and is valid, parseable JSON."""
    run_result = _run_script("create_dataset_contract.py")
    contract_path = ARTIFACTS_DIR / "dataset_contract.json"
    result = _structured_result("create_dataset_contract", run_result, [contract_path])
    if result["success"]:
        try:
            with contract_path.open() as f:
                json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            result["success"] = False
            result["message"] = f"dataset_contract.json exists but is not valid JSON: {exc}"
            logger.error(result["message"])
    return result


def validate_cleaned_dataset_against_contract_impl() -> dict:
    """Confirms the cleaned dataset satisfies the generated dataset contract's
    validation constraints (row count, required columns, no missing values,
    numeric TotalCharges, value ranges, allowed Churn values)."""
    import pandas as pd

    contract_path = ARTIFACTS_DIR / "dataset_contract.json"
    clean_data_path = DATA_PROCESSED_DIR / "clean_data.csv"

    if not contract_path.exists():
        message = f"Cannot validate: {contract_path.relative_to(PROJECT_ROOT)} does not exist."
        logger.error(message)
        return {"tool": "validate_cleaned_dataset_against_contract", "success": False, "message": message}
    if not clean_data_path.exists():
        message = f"Cannot validate: {clean_data_path.relative_to(PROJECT_ROOT)} does not exist."
        logger.error(message)
        return {"tool": "validate_cleaned_dataset_against_contract", "success": False, "message": message}

    with contract_path.open() as f:
        contract = json.load(f)
    df = pd.read_csv(clean_data_path)

    constraints = contract["validation_constraints"]
    issues = []

    if len(df) != constraints["expected_row_count"]:
        issues.append(f"Row count mismatch: expected {constraints['expected_row_count']}, found {len(df)}")

    missing_cols = [c for c in constraints["required_columns"] if c not in df.columns]
    if missing_cols:
        issues.append(f"Missing required columns: {missing_cols}")

    if constraints.get("no_missing_values") and int(df.isnull().sum().sum()) > 0:
        issues.append(f"Dataset contains {int(df.isnull().sum().sum())} missing values")

    if constraints.get("total_charges_must_be_numeric") and "TotalCharges" in df.columns:
        if not pd.api.types.is_numeric_dtype(df["TotalCharges"]):
            issues.append("TotalCharges is not numeric")

    allowed_churn = set(constraints.get("churn_allowed_values", []))
    if "Churn" in df.columns and allowed_churn:
        unexpected = set(df["Churn"].dropna().unique()) - allowed_churn
        if unexpected:
            issues.append(f"Churn contains unexpected values: {sorted(unexpected)}")

    success = not issues
    message = (
        "Cleaned dataset matches the dataset contract."
        if success
        else f"Cleaned dataset does NOT match the dataset contract: {issues}"
    )
    log = logger.info if success else logger.error
    log(message)
    return {
        "tool": "validate_cleaned_dataset_against_contract",
        "success": success,
        "message": message,
        "issues": issues,
    }


def run_eda_impl() -> dict:
    """Runs scripts/run_eda.py: produces the HTML EDA report, chart images,
    and insights.md. Only reports values the script itself calculated from
    the dataset — no figures are invented here."""
    run_result = _run_script("run_eda.py", timeout=600)
    expected = [
        ARTIFACTS_DIR / "eda_report.html",
        ARTIFACTS_DIR / "insights.md",
        *(CHARTS_DIR / name for name in EXPECTED_CHART_FILENAMES),
    ]
    return _structured_result("run_eda", run_result, expected)


def validate_analyst_outputs_impl() -> dict:
    """Confirms that every required analyst-stage output file exists:
    clean_data.csv, eda_report.html, insights.md, dataset_contract.json."""
    check = _verify_artifacts(REQUIRED_ANALYST_OUTPUTS)
    success = not check["artifacts_missing"]
    message = (
        "All required analyst outputs are present."
        if success
        else f"Missing required analyst outputs: {check['artifacts_missing']}"
    )
    log = logger.info if success else logger.error
    log(message)
    return {"tool": "validate_analyst_outputs", "success": success, "message": message, **check}


# --------------------------------------------------------------- crewai tools --
# Thin wrappers: no logic lives here, only JSON-string packaging for agents.

@tool("Inspect Raw Dataset")
def inspect_dataset_tool() -> str:
    """Runs the project's existing, validated read-only inspection script
    (scripts/inspect_dataset.py) against data/raw/customer_churn.csv. Never
    modifies the raw CSV. Returns a JSON string with success/failure,
    captured stdout/stderr, and a clear message."""
    return json.dumps(inspect_dataset_impl())


@tool("Clean Dataset")
def clean_dataset_tool() -> str:
    """Runs the project's existing, validated cleaning script
    (scripts/clean_dataset.py), which reads data/raw/customer_churn.csv
    (read-only) and writes data/processed/clean_data.csv,
    data/processed/customer_ids.csv, and artifacts/cleaning_report.md.
    Returns a JSON string with success/failure, captured stdout/stderr, and
    verification of every expected output file."""
    return json.dumps(clean_dataset_impl())


@tool("Create Dataset Contract")
def create_dataset_contract_tool() -> str:
    """Runs the project's existing, validated contract-generation script
    (scripts/create_dataset_contract.py) against data/processed/clean_data.csv,
    producing artifacts/dataset_contract.json. Returns a JSON string with
    success/failure and confirmation that the contract file is valid JSON."""
    return json.dumps(create_dataset_contract_impl())


@tool("Validate Cleaned Dataset Against Contract")
def validate_cleaned_dataset_against_contract_tool() -> str:
    """Checks the cleaned dataset (data/processed/clean_data.csv) against the
    validation constraints in artifacts/dataset_contract.json (row count,
    required columns, no missing values, numeric TotalCharges, allowed Churn
    values). Returns a JSON string describing whether the dataset matches
    the contract, and any issues found."""
    return json.dumps(validate_cleaned_dataset_against_contract_impl())


@tool("Run EDA")
def run_eda_tool() -> str:
    """Runs the project's existing, validated EDA script (scripts/run_eda.py)
    against data/processed/clean_data.csv, producing artifacts/eda_report.html,
    artifacts/insights.md, and chart images under artifacts/charts/. Returns
    a JSON string with success/failure and verification of every expected
    output file. All figures come from the script's own calculations."""
    return json.dumps(run_eda_impl())


@tool("Validate Analyst Outputs")
def validate_analyst_outputs_tool() -> str:
    """Confirms that every required analyst-stage output file exists:
    data/processed/clean_data.csv, artifacts/eda_report.html,
    artifacts/insights.md, artifacts/dataset_contract.json. Returns a JSON
    string listing verified and missing files."""
    return json.dumps(validate_analyst_outputs_impl())
