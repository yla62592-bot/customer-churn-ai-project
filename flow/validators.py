"""Validation logic for Flow stage transitions.

Every check here reuses the existing, already-tested validation tools from
the analyst and scientist crews (crews/analyst_crew/tools.py,
crews/scientist_crew/tools.py) rather than reimplementing any cleaning,
contract, feature, or model-validation logic. This module only aggregates
their results into two clear stage results (handoff / final) and adds
graceful exception handling so a malformed artifact (e.g. invalid JSON)
fails the flow cleanly instead of raising an unhandled exception mid-run.
"""

from __future__ import annotations

import logging
from typing import Callable

logger = logging.getLogger(__name__)


def _safe_call(label: str, fn: Callable[[], dict]) -> dict:
    """Calls an existing tool impl function, converting any unexpected
    exception (e.g. malformed JSON, unreadable CSV, missing pipeline
    structure) into a structured failure result instead of letting it
    propagate and crash the flow."""
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 - any tool failure must degrade gracefully, not crash the flow
        message = f"{label} raised an unexpected error: {exc}"
        logger.error(message)
        return {"tool": label, "success": False, "message": message, "issues": [message]}


def validate_analyst_to_scientist_handoff() -> dict:
    """Confirms the Analyst -> Scientist handoff is safe.

    Confirms: clean_data.csv exists and is readable, dataset_contract.json
    exists and is valid JSON, the cleaned dataset matches the contract, all
    required columns exist, Churn contains only Yes/No, TotalCharges is
    numeric, no missing values exist, and row_id is documented as a
    forbidden modeling feature.
    """
    from crews.analyst_crew.tools import validate_analyst_outputs_impl
    from crews.scientist_crew.tools import validate_modeling_inputs_impl

    outputs_result = _safe_call("validate_analyst_outputs", validate_analyst_outputs_impl)
    contract_result = _safe_call("validate_modeling_inputs", validate_modeling_inputs_impl)

    issues: list[str] = []
    if not outputs_result["success"]:
        issues.append(
            f"Analyst outputs incomplete: missing {outputs_result.get('artifacts_missing', [])} "
            f"({outputs_result.get('message', '')})"
        )
    issues.extend(contract_result.get("issues", []))
    if not contract_result["success"] and not contract_result.get("issues"):
        issues.append(contract_result.get("message", "Modeling input validation failed"))

    success = bool(outputs_result["success"] and contract_result["success"])
    message = (
        "Analyst -> Scientist handoff validated: all analyst artifacts exist and the "
        "cleaned dataset matches the dataset contract."
        if success
        else f"Analyst -> Scientist handoff validation FAILED: {issues}"
    )
    log = logger.info if success else logger.error
    log(message)
    return {
        "stage": "validate_handoff",
        "success": success,
        "message": message,
        "issues": issues,
        "analyst_outputs": outputs_result,
        "modeling_inputs": contract_result,
    }


def validate_final_outputs() -> dict:
    """Confirms all final pipeline outputs are present and correct.

    Confirms: all required analyst artifacts exist, all required scientist
    artifacts exist, model_metrics.json contains both Logistic Regression
    and Random Forest with the chosen model matching the highest ROC-AUC,
    and model.joblib loads and predicts successfully.
    """
    from crews.analyst_crew.tools import validate_analyst_outputs_impl
    from crews.scientist_crew.tools import (
        validate_and_load_model_impl,
        validate_model_metrics_impl,
        validate_scientist_outputs_impl,
    )

    analyst_result = _safe_call("validate_analyst_outputs", validate_analyst_outputs_impl)
    scientist_result = _safe_call("validate_scientist_outputs", validate_scientist_outputs_impl)
    metrics_result = _safe_call("validate_model_metrics", validate_model_metrics_impl)
    model_result = _safe_call("validate_and_load_model", validate_and_load_model_impl)

    issues: list[str] = []
    if not analyst_result["success"]:
        issues.append(f"Analyst outputs incomplete: {analyst_result.get('artifacts_missing', [])}")
    if not scientist_result["success"]:
        issues.append(f"Scientist outputs incomplete: {scientist_result.get('artifacts_missing', [])}")
    issues.extend(metrics_result.get("issues", []))
    if not model_result["success"]:
        issues.append(model_result.get("message", "model.joblib failed to load/predict"))

    success = bool(
        analyst_result["success"]
        and scientist_result["success"]
        and metrics_result["success"]
        and model_result["success"]
    )
    message = (
        "Final validation PASSED: all analyst and scientist artifacts exist, both models "
        "are present with the chosen model justified by ROC-AUC, and the saved model loads "
        "and predicts successfully."
        if success
        else f"Final validation FAILED: {issues}"
    )
    log = logger.info if success else logger.error
    log(message)
    return {
        "stage": "validate_final_outputs",
        "success": success,
        "message": message,
        "issues": issues,
        "analyst_outputs": analyst_result,
        "scientist_outputs": scientist_result,
        "model_metrics": metrics_result,
        "model_load": model_result,
    }
