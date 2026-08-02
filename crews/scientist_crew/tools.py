"""Custom tools for the Data Scientist Crew.

Every tool here is a thin, safe wrapper that either shells out to the
already-validated scripts/train_models.py (via subprocess, preserving its
exact CLI behavior) or re-derives verification facts directly from its
outputs (clean_data.csv, dataset_contract.json, features.csv,
model_metrics.json, model.joblib). No preprocessing or model-training logic
is duplicated here.

Each tool:
  - returns a structured (JSON-serializable) success/failure result
  - captures stdout/stderr for the scripts it runs
  - validates that expected output files exist
  - gives a clear, specific error message on failure

Plain "_impl" functions contain all real logic and have no CrewAI
dependency, so they can be unit/integration tested directly. Each is also
wrapped as a `@tool`-decorated function for use by CrewAI agents.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Iterable

import joblib
import pandas as pd
from crewai.tools import tool
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

CLEAN_DATA_PATH = DATA_PROCESSED_DIR / "clean_data.csv"
CONTRACT_PATH = ARTIFACTS_DIR / "dataset_contract.json"
FEATURES_PATH = DATA_PROCESSED_DIR / "features.csv"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "model_metrics.json"
EVAL_REPORT_PATH = ARTIFACTS_DIR / "evaluation_report.md"
MODEL_CARD_PATH = ARTIFACTS_DIR / "model_card.md"

TRACEABILITY_COLUMN = "row_id"
TARGET_COLUMN = "Churn"
REQUIRED_MODEL_NAMES = {"Logistic Regression", "Random Forest"}
REQUIRED_METRIC_FIELDS = {"accuracy", "precision", "recall", "f1_score", "roc_auc", "confusion_matrix"}
REQUIRED_CONFUSION_MATRIX_FIELDS = {"true_negative", "false_positive", "false_negative", "true_positive"}

# The exact set of files the Data Scientist pipeline is expected to leave
# behind. Single source of truth for artifact verification.
REQUIRED_SCIENTIST_OUTPUTS = [
    FEATURES_PATH,
    MODEL_PATH,
    EVAL_REPORT_PATH,
    MODEL_CARD_PATH,
    METRICS_PATH,
]

STDOUT_STDERR_CHAR_LIMIT = 4000
LEAKAGE_TOLERANCE = 1e-6
STRATIFICATION_TOLERANCE = 0.02  # 2 percentage points


def _truncate(text: str, limit: int = STDOUT_STDERR_CHAR_LIMIT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated, {len(text) - limit} more characters]"


def _run_script(script_name: str, timeout: int = 600) -> dict:
    """Runs scripts/<script_name> via subprocess and captures the result.

    Never raises for expected failure modes (missing script, non-zero exit,
    timeout) — those are reported in the returned dict instead.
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

    log = logger.info if overall_success else logger.error
    log(message)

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
# Pure Python, no CrewAI dependency — directly unit/integration testable.

def validate_modeling_inputs_impl() -> dict:
    """Validates data/processed/clean_data.csv against artifacts/dataset_contract.json
    and confirms feature requirements: every contract feature column exists
    in the cleaned dataset, and row_id is excluded from the feature role
    (listed as an identifier and as a forbidden model feature)."""
    if not CONTRACT_PATH.exists():
        message = f"Cannot validate: {CONTRACT_PATH.relative_to(PROJECT_ROOT)} does not exist."
        logger.error(message)
        return {"tool": "validate_modeling_inputs", "success": False, "message": message, "issues": [message]}
    if not CLEAN_DATA_PATH.exists():
        message = f"Cannot validate: {CLEAN_DATA_PATH.relative_to(PROJECT_ROOT)} does not exist."
        logger.error(message)
        return {"tool": "validate_modeling_inputs", "success": False, "message": message, "issues": [message]}

    with CONTRACT_PATH.open() as f:
        contract = json.load(f)
    df = pd.read_csv(CLEAN_DATA_PATH)

    issues = []
    constraints = contract["validation_constraints"]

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

    if "tenure" in df.columns and (df["tenure"] < constraints.get("tenure_minimum", 0)).any():
        issues.append("tenure contains values below the contract minimum")
    if "MonthlyCharges" in df.columns and (df["MonthlyCharges"] < constraints.get("monthly_charges_minimum", 0)).any():
        issues.append("MonthlyCharges contains values below the contract minimum")
    if "TotalCharges" in df.columns and (df["TotalCharges"] < constraints.get("total_charges_minimum", 0)).any():
        issues.append("TotalCharges contains values below the contract minimum")

    allowed_churn = set(constraints.get("churn_allowed_values", []))
    if TARGET_COLUMN in df.columns and allowed_churn:
        unexpected = set(df[TARGET_COLUMN].dropna().unique()) - allowed_churn
        if unexpected:
            issues.append(f"Churn contains unexpected values: {sorted(unexpected)}")

    # --- feature requirement checks ---
    forbidden = set(constraints.get("forbidden_model_features", []))
    if TRACEABILITY_COLUMN not in forbidden:
        issues.append(f"Dataset contract does not list '{TRACEABILITY_COLUMN}' as a forbidden model feature")

    feature_specs = [c for c in contract["columns"] if c["role"] == "feature"]
    feature_names = [c["name"] for c in feature_specs]
    if not feature_names:
        issues.append("No feature columns found in the dataset contract")
    if TRACEABILITY_COLUMN in feature_names:
        issues.append(f"'{TRACEABILITY_COLUMN}' is listed with role 'feature' in the contract")

    missing_feature_cols = [c for c in feature_names if c not in df.columns]
    if missing_feature_cols:
        issues.append(f"Feature columns missing from cleaned dataset: {missing_feature_cols}")

    success = not issues
    message = (
        "Cleaned dataset and feature requirements match the dataset contract."
        if success
        else f"Modeling input validation FAILED: {issues}"
    )
    log = logger.info if success else logger.error
    log(message)
    return {
        "tool": "validate_modeling_inputs",
        "success": success,
        "message": message,
        "issues": issues,
        "n_feature_columns": len(feature_names),
    }


def run_training_pipeline_impl() -> dict:
    """Runs scripts/train_models.py (feature engineering + training +
    evaluation for Logistic Regression and Random Forest) and verifies every
    expected output file was produced."""
    run_result = _run_script("train_models.py", timeout=900)
    expected = REQUIRED_SCIENTIST_OUTPUTS
    result = _structured_result("run_training_pipeline", run_result, expected)
    if result["success"] and "Chosen Model" not in run_result["stdout"]:
        result["success"] = False
        result["message"] = "train_models.py ran but did not report a chosen model in stdout."
        logger.error(result["message"])
    return result


def validate_features_csv_impl() -> dict:
    """Validates data/processed/features.csv and proves three things:
    (1) row_id is present only for traceability, never as a model feature,
    (2) the train/test split is deterministic and stratified, and
    (3) preprocessing was fit only on the training split (no data leakage),
    by comparing the saved pipeline's fitted scaler statistics against a
    recomputed training-set mean."""
    issues = []

    for path, label in [
        (FEATURES_PATH, "features.csv"),
        (METRICS_PATH, "model_metrics.json"),
        (MODEL_PATH, "model.joblib"),
        (CLEAN_DATA_PATH, "clean_data.csv"),
    ]:
        if not path.exists():
            message = f"Cannot validate: {label} does not exist at {path.relative_to(PROJECT_ROOT)}"
            logger.error(message)
            return {"tool": "validate_features_csv", "success": False, "message": message, "issues": [message]}

    features_df = pd.read_csv(FEATURES_PATH)
    with METRICS_PATH.open() as f:
        metrics = json.load(f)
    clean_df = pd.read_csv(CLEAN_DATA_PATH)

    numeric_features = metrics.get("numeric_features", [])
    categorical_features = metrics.get("categorical_features", [])
    all_model_features = set(numeric_features) | set(categorical_features)

    # (1) row_id: present for traceability, never a model feature
    if TRACEABILITY_COLUMN not in features_df.columns:
        issues.append(f"{FEATURES_PATH.name} is missing the '{TRACEABILITY_COLUMN}' traceability column")
    if TRACEABILITY_COLUMN in all_model_features:
        issues.append(f"'{TRACEABILITY_COLUMN}' appears in the trained model's feature lists")

    if len(features_df) != metrics.get("total_rows"):
        issues.append(
            f"{FEATURES_PATH.name} row count ({len(features_df)}) does not match "
            f"total_rows in model_metrics.json ({metrics.get('total_rows')})"
        )

    # (2) recompute the split to verify determinism & stratification
    y = clean_df[TARGET_COLUMN].map({"No": 0, "Yes": 1})
    feature_cols = numeric_features + categorical_features
    X = clean_df[feature_cols]
    random_state = metrics.get("random_state")
    test_size = metrics.get("test_size")

    X_train_a, X_test_a, y_train_a, y_test_a = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    X_train_b, X_test_b, _, _ = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    deterministic = X_train_a.index.equals(X_train_b.index) and X_test_a.index.equals(X_test_b.index)
    if not deterministic:
        issues.append("train_test_split is NOT deterministic with the recorded random_state")

    overall_rate = float(y.mean())
    train_rate = float(y_train_a.mean())
    test_rate = float(y_test_a.mean())
    stratified = (
        abs(train_rate - overall_rate) < STRATIFICATION_TOLERANCE
        and abs(test_rate - overall_rate) < STRATIFICATION_TOLERANCE
    )
    if not stratified:
        issues.append(
            f"train/test split does not appear stratified "
            f"(overall={overall_rate:.3f}, train={train_rate:.3f}, test={test_rate:.3f})"
        )

    # (3) no data leakage: fitted scaler mean must match the TRAIN-set mean
    try:
        pipeline = joblib.load(MODEL_PATH)
        scaler = pipeline.named_steps["preprocessor"].named_transformers_["num"].named_steps["scaler"]
        train_mean = X_train_a[numeric_features].mean().to_numpy()
        full_mean = X[numeric_features].mean().to_numpy()
        fitted_mean = scaler.mean_
        matches_train = bool((abs(fitted_mean - train_mean) < LEAKAGE_TOLERANCE).all())
        matches_full_only = bool((abs(fitted_mean - full_mean) < LEAKAGE_TOLERANCE).all()) and not matches_train
        if not matches_train:
            issues.append(
                "Fitted preprocessor statistics do NOT match the training-set mean "
                "(possible data leakage or a split/seed mismatch)"
            )
        if matches_full_only:
            issues.append(
                "Fitted preprocessor statistics match the FULL dataset mean — preprocessing "
                "appears to have been fit on all data, not just the training split"
            )
    except (AttributeError, KeyError) as exc:
        issues.append(f"Could not verify no-leakage: unexpected pipeline structure ({exc})")

    success = not issues
    message = (
        "features.csv validated: row_id excluded from model features, split is "
        "deterministic and stratified, and no data leakage was detected."
        if success
        else f"Feature/leakage validation FAILED: {issues}"
    )
    log = logger.info if success else logger.error
    log(message)
    return {
        "tool": "validate_features_csv",
        "success": success,
        "message": message,
        "issues": issues,
        "deterministic_split": deterministic,
        "stratified_split": stratified,
        "overall_churn_rate": overall_rate,
        "train_churn_rate": train_rate,
        "test_churn_rate": test_rate,
    }


def validate_model_metrics_impl() -> dict:
    """Validates artifacts/model_metrics.json: both Logistic Regression and
    Random Forest results are present, every required metric field exists
    for each, row_id is absent from the trained feature lists, and the
    chosen_model matches the model with the highest ROC-AUC."""
    if not METRICS_PATH.exists():
        message = f"Cannot validate: {METRICS_PATH.relative_to(PROJECT_ROOT)} does not exist."
        logger.error(message)
        return {"tool": "validate_model_metrics", "success": False, "message": message, "issues": [message]}

    with METRICS_PATH.open() as f:
        metrics = json.load(f)

    issues = []
    models = metrics.get("models", {})

    missing_models = REQUIRED_MODEL_NAMES - set(models.keys())
    if missing_models:
        issues.append(f"Missing model results: {sorted(missing_models)}")

    for name, model_metrics in models.items():
        missing_fields = REQUIRED_METRIC_FIELDS - set(model_metrics.keys())
        if missing_fields:
            issues.append(f"{name} is missing metric fields: {sorted(missing_fields)}")
        cm = model_metrics.get("confusion_matrix", {})
        missing_cm_fields = REQUIRED_CONFUSION_MATRIX_FIELDS - set(cm.keys())
        if missing_cm_fields:
            issues.append(f"{name} confusion_matrix is missing fields: {sorted(missing_cm_fields)}")

    chosen_model = metrics.get("chosen_model")
    best_by_roc_auc = None
    if chosen_model not in models:
        issues.append(f"chosen_model '{chosen_model}' not found among trained models")
    elif models:
        best_by_roc_auc = max(models, key=lambda n: models[n]["roc_auc"])
        if chosen_model != best_by_roc_auc:
            issues.append(
                f"chosen_model '{chosen_model}' does not match the highest ROC-AUC "
                f"model '{best_by_roc_auc}'"
            )

    all_features = set(metrics.get("numeric_features", [])) | set(metrics.get("categorical_features", []))
    if TRACEABILITY_COLUMN in all_features:
        issues.append(f"'{TRACEABILITY_COLUMN}' found among the trained model's features")

    if metrics.get("random_state") is None:
        issues.append("random_state missing from model_metrics.json (cannot confirm determinism)")

    success = not issues
    message = (
        f"model_metrics.json validated: both models present with all required metrics, "
        f"chosen_model '{chosen_model}' matches the highest ROC-AUC."
        if success
        else f"model_metrics.json validation FAILED: {issues}"
    )
    log = logger.info if success else logger.error
    log(message)
    return {
        "tool": "validate_model_metrics",
        "success": success,
        "message": message,
        "issues": issues,
        "chosen_model": chosen_model,
        "best_by_roc_auc": best_by_roc_auc,
        "model_names_found": sorted(models.keys()),
    }


def validate_and_load_model_impl() -> dict:
    """Loads artifacts/model.joblib and confirms it produces valid
    predictions and probabilities on a small real sample from clean_data.csv."""
    if not MODEL_PATH.exists():
        message = f"Cannot validate: {MODEL_PATH.relative_to(PROJECT_ROOT)} does not exist."
        logger.error(message)
        return {"tool": "validate_and_load_model", "success": False, "message": message}

    try:
        pipeline = joblib.load(MODEL_PATH)
    except Exception as exc:  # noqa: BLE001 - surfaced to the caller, not swallowed
        message = f"Failed to load {MODEL_PATH.relative_to(PROJECT_ROOT)}: {exc}"
        logger.error(message)
        return {"tool": "validate_and_load_model", "success": False, "message": message}

    if not CLEAN_DATA_PATH.exists():
        message = f"Cannot test predictions: {CLEAN_DATA_PATH.relative_to(PROJECT_ROOT)} does not exist."
        logger.error(message)
        return {"tool": "validate_and_load_model", "success": False, "message": message}

    df = pd.read_csv(CLEAN_DATA_PATH)
    drop_cols = [c for c in (TRACEABILITY_COLUMN, TARGET_COLUMN) if c in df.columns]
    sample = df.drop(columns=drop_cols).head(5)

    try:
        preds = pipeline.predict(sample)
        probs = pipeline.predict_proba(sample)[:, 1]
    except Exception as exc:  # noqa: BLE001
        message = f"Loaded model failed to predict on a real sample: {exc}"
        logger.error(message)
        return {"tool": "validate_and_load_model", "success": False, "message": message}

    valid_preds = all(int(p) in (0, 1) for p in preds)
    valid_probs = all(0.0 <= float(p) <= 1.0 for p in probs)
    success = valid_preds and valid_probs
    message = (
        "model.joblib loads successfully and produces valid predictions."
        if success
        else "model.joblib loaded but produced invalid predictions/probabilities."
    )
    log = logger.info if success else logger.error
    log(message)
    return {
        "tool": "validate_and_load_model",
        "success": success,
        "message": message,
        "sample_predictions": [int(p) for p in preds],
        "sample_probabilities": [round(float(p), 4) for p in probs],
    }


def validate_scientist_outputs_impl() -> dict:
    """Confirms every required Data Scientist-stage output file exists:
    features.csv, model.joblib, evaluation_report.md, model_card.md,
    model_metrics.json."""
    check = _verify_artifacts(REQUIRED_SCIENTIST_OUTPUTS)
    success = not check["artifacts_missing"]
    message = (
        "All required Data Scientist outputs are present."
        if success
        else f"Missing required Data Scientist outputs: {check['artifacts_missing']}"
    )
    log = logger.info if success else logger.error
    log(message)
    return {"tool": "validate_scientist_outputs", "success": success, "message": message, **check}


# --------------------------------------------------------------- crewai tools --
# Thin wrappers: no logic lives here, only JSON-string packaging for agents.

@tool("Validate Modeling Inputs")
def validate_modeling_inputs_tool() -> str:
    """Validates data/processed/clean_data.csv against artifacts/dataset_contract.json
    and confirms feature requirements: every required feature column exists,
    and row_id is excluded from the modeling feature set (listed as an
    identifier and a forbidden model feature in the contract). Returns a
    JSON string with success/failure and a list of any issues found."""
    return json.dumps(validate_modeling_inputs_impl())


@tool("Run Training Pipeline")
def run_training_pipeline_tool() -> str:
    """Runs the project's existing, validated training script
    (scripts/train_models.py), which builds the preprocessing pipeline,
    trains and compares Logistic Regression and Random Forest with
    deterministic random seeds, and writes features.csv, model.joblib,
    evaluation_report.md, model_card.md, and model_metrics.json. Returns a
    JSON string with success/failure and verification of every expected
    output file."""
    return json.dumps(run_training_pipeline_impl())


@tool("Validate Features CSV")
def validate_features_csv_tool() -> str:
    """Validates data/processed/features.csv and proves row_id is excluded
    from model features, the train/test split is deterministic and
    stratified, and preprocessing was fit only on the training split (no
    data leakage) — by comparing the saved model's fitted scaler statistics
    against a recomputed training-set mean. Returns a JSON string with
    success/failure and details of each check."""
    return json.dumps(validate_features_csv_impl())


@tool("Validate Model Metrics")
def validate_model_metrics_tool() -> str:
    """Validates artifacts/model_metrics.json: confirms both Logistic
    Regression and Random Forest results are present with every required
    metric (accuracy, precision, recall, f1_score, roc_auc, confusion
    matrix), and that the chosen_model matches whichever model has the
    highest ROC-AUC. Returns a JSON string with success/failure and details."""
    return json.dumps(validate_model_metrics_impl())


@tool("Validate And Load Model")
def validate_and_load_model_tool() -> str:
    """Loads artifacts/model.joblib and runs it on a small real sample from
    data/processed/clean_data.csv to confirm it produces valid predictions
    and probabilities. Returns a JSON string with success/failure and the
    sample predictions."""
    return json.dumps(validate_and_load_model_impl())


@tool("Validate Scientist Outputs")
def validate_scientist_outputs_tool() -> str:
    """Confirms that every required Data Scientist-stage output file
    exists: data/processed/features.csv, artifacts/model.joblib,
    artifacts/evaluation_report.md, artifacts/model_card.md, and
    artifacts/model_metrics.json. Returns a JSON string listing verified and
    missing files."""
    return json.dumps(validate_scientist_outputs_impl())
