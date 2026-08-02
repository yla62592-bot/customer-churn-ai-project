"""Reusable rendering + pure-logic functions for the Streamlit app.

Pure functions (risk_category, normalize_dependent_fields,
build_prediction_dataframe, parse_markdown_sections, build_dry_run_command)
have no Streamlit dependency and are directly unit tested. The render_*
functions do the actual Streamlit UI rendering for each tab and are thin
wrappers around the pure functions + data_loader.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from app import data_loader as DL

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUN_PIPELINE_FLOW_SCRIPT = PROJECT_ROOT / "scripts" / "run_pipeline_flow.py"

RISK_LOW_THRESHOLD = 0.30
RISK_HIGH_THRESHOLD = 0.60

TARGET_COLUMN = "Churn"
TRACEABILITY_COLUMN = "row_id"

INTERNET_DEPENDENT_FIELDS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


# ------------------------------------------------------------- pure logic --

def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def risk_category(probability: float) -> str:
    """Low: under 30%. Medium: 30% to under 60%. High: 60% or higher."""
    if probability < RISK_LOW_THRESHOLD:
        return "Low"
    if probability < RISK_HIGH_THRESHOLD:
        return "Medium"
    return "High"


def business_recommendation_for_risk(risk: str) -> str:
    recommendations = {
        "Low": (
            "This customer shows a low predicted risk of churn. Continue standard "
            "engagement — no urgent retention action is needed right now."
        ),
        "Medium": (
            "This customer shows a moderate predicted risk of churn. Consider proactive "
            "engagement, such as a check-in call, a loyalty perk, or a modest retention offer."
        ),
        "High": (
            "This customer shows a high predicted risk of churn. Prioritize for immediate "
            "retention outreach — for example, a personalized offer, a contract-upgrade "
            "incentive, or a review of their current pricing and service issues."
        ),
    }
    return recommendations.get(risk, "No recommendation available for this risk category.")


def normalize_dependent_fields(inputs: dict) -> dict:
    """Enforces the dataset's structural logical relationships:
    - If PhoneService is 'No', MultipleLines must be 'No phone service'.
    - If InternetService is 'No', every internet-dependent service field
      must be 'No internet service'.
    Returns a new dict; does not mutate the input."""
    normalized = dict(inputs)

    if normalized.get("PhoneService") == "No":
        normalized["MultipleLines"] = "No phone service"

    if normalized.get("InternetService") == "No":
        for field in INTERNET_DEPENDENT_FIELDS:
            if field in normalized:
                normalized[field] = "No internet service"

    return normalized


def build_prediction_dataframe(
    inputs: dict, numeric_features: list[str], categorical_features: list[str]
) -> pd.DataFrame:
    """Builds a one-row DataFrame with exactly the feature names/order the
    saved pipeline expects (numeric_features + categorical_features, as
    recorded in model_metrics.json) — never row_id, customerID, or Churn."""
    feature_columns = numeric_features + categorical_features
    forbidden = {TRACEABILITY_COLUMN, "customerID", TARGET_COLUMN}
    missing = [c for c in feature_columns if c not in inputs]
    if missing:
        raise ValueError(f"Missing required prediction inputs: {missing}")
    row = {col: inputs[col] for col in feature_columns if col not in forbidden}
    return pd.DataFrame([row], columns=[c for c in feature_columns if c not in forbidden])


def parse_markdown_sections(markdown_text: str) -> dict[str, str]:
    """Splits a markdown document into {section_title: body} on '## ' headers."""
    sections: dict[str, str] = {}
    current_title = None
    current_lines: list[str] = []
    for line in markdown_text.splitlines():
        if line.startswith("## "):
            if current_title is not None:
                sections[current_title] = "\n".join(current_lines).strip()
            current_title = line[3:].strip()
            current_lines = []
        elif current_title is not None:
            current_lines.append(line)
    if current_title is not None:
        sections[current_title] = "\n".join(current_lines).strip()
    return sections


def build_dry_run_command() -> list[str]:
    """Builds the subprocess command for a pipeline dry-run. Always includes
    --dry-run and has no code path that can ever invoke real mode — there is
    no branch, flag, or environment variable in this function that changes
    that."""
    return [sys.executable, str(RUN_PIPELINE_FLOW_SCRIPT), "--dry-run"]


def run_pipeline_dry_run(timeout: int = 600) -> dict:
    """Runs the dry-run command safely: fixed argv list (no shell=True, no
    string interpolation of user input), inherits the current environment
    unchanged (never injects or requires an API key), and captures
    stdout/stderr instead of streaming to the terminal."""
    command = build_dry_run_command()
    try:
        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=os.environ.copy(),
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "success": False,
            "returncode": None,
            "stdout": exc.stdout or "",
            "stderr": f"Dry-run timed out after {timeout}s.",
        }
    except OSError as exc:
        return {"success": False, "returncode": None, "stdout": "", "stderr": str(exc)}

    return {
        "success": result.returncode == 0,
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }


# ------------------------------------------------------------ error helper --

def _show_missing_artifact(exc: DL.MissingArtifactError) -> None:
    st.error(f"⚠️ {exc}")
    st.info(
        "This tab needs pipeline artifacts that haven't been generated yet. "
        "Run the Data Analyst Crew and Data Scientist Crew (or the pipeline Flow) "
        "to produce them, then reload this page."
    )


# --------------------------------------------------------------- Overview --

def render_overview_tab() -> None:
    try:
        df = DL.load_clean_data()
        metrics = DL.load_model_metrics()
    except DL.MissingArtifactError as exc:
        _show_missing_artifact(exc)
        return

    total_customers = len(df)
    churned = int((df[TARGET_COLUMN] == "Yes").sum())
    retained = total_customers - churned
    churn_rate = churned / total_customers if total_customers else 0.0

    chosen_model = metrics.get("chosen_model", "N/A")
    chosen_metrics = metrics.get("models", {}).get(chosen_model, {})
    roc_auc = chosen_metrics.get("roc_auc")
    accuracy = chosen_metrics.get("accuracy")

    st.subheader("Customer Base Snapshot")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", f"{total_customers:,}")
    col2.metric("Churned Customers", f"{churned:,}")
    col3.metric("Retained Customers", f"{retained:,}")
    col4.metric("Churn Rate", pct(churn_rate))

    st.subheader("Deployed Model")
    col1, col2, col3 = st.columns(3)
    col1.metric("Chosen Model", chosen_model)
    col2.metric("ROC-AUC", f"{roc_auc:.3f}" if roc_auc is not None else "N/A")
    col3.metric("Accuracy", pct(accuracy) if accuracy is not None else "N/A")

    st.subheader("How This Project Works")
    st.markdown(
        """
This dashboard sits on top of an automated, multi-stage data pipeline:

1. **Data Analyst Crew** — inspects, cleans, and validates the raw customer data against a
   formal dataset contract, then runs exploratory data analysis to produce business insights.
2. **Data Scientist Crew** — engineers features, trains and compares Logistic Regression and
   Random Forest models with deterministic settings, and selects the best model by ROC-AUC.
3. **Pipeline Flow** — coordinates both crews end-to-end, validating the handoff between them
   and the final outputs before anything is considered "done."
4. **This app** — reuses those already-computed, already-validated artifacts to power the
   dashboard and live predictions below. It never retrains the model or modifies any data.
        """
    )


# ---------------------------------------------------------- Business Insights --

def render_business_insights_tab() -> None:
    try:
        insights_text = DL.load_text_artifact(str(DL.INSIGHTS_PATH))
    except DL.MissingArtifactError as exc:
        _show_missing_artifact(exc)
        return

    sections = parse_markdown_sections(insights_text)

    st.subheader("Executive Summary")
    st.markdown(sections.get("Executive Summary", "_Not available._"))

    st.subheader("Strongest Business Insights")
    st.markdown(sections.get("Business Insights", "_Not available._"))

    st.subheader("Recommended Business Actions")
    st.markdown(sections.get("Recommended Business Actions", "_Not available._"))

    st.warning(
        "⚠️ **Correlation, not causation:** "
        + sections.get(
            "Correlation vs. Causation",
            "These findings describe patterns observed in historical data, not proven causes of churn.",
        )
    )

    with st.expander("Data Limitations"):
        st.markdown(sections.get("Data Limitations", "_Not available._"))

    st.subheader("Charts")
    chart_paths = DL.list_chart_paths()
    if not chart_paths:
        st.info("No charts found under `artifacts/charts/`. Run the EDA stage to generate them.")
        return

    columns = st.columns(3)
    for i, chart_path in enumerate(chart_paths):
        title = chart_path.stem.split("_", 1)[1].replace("_", " ").title() if "_" in chart_path.stem else chart_path.stem
        with columns[i % 3]:
            st.image(str(chart_path), caption=title, width='stretch')


# ------------------------------------------------------- Churn Prediction --

def _widget_for_column(name: str, spec: dict, key_prefix: str = "predict") -> Any:
    """Renders the appropriate widget for a single feature column, based on
    its dataset_contract.json spec, and returns the selected value."""
    key = f"{key_prefix}_{name}"
    data_type = spec.get("data_type")
    allowed_values = spec.get("allowed_values")

    # SeniorCitizen is stored as int 0/1 in the contract (no allowed_values
    # list), but it is semantically binary — a Yes/No selectbox reads far
    # better than a 0-1 slider. Converted back to 0/1 before prediction.
    if name == "SeniorCitizen":
        return st.selectbox("Senior Citizen", options=["No", "Yes"], key=key)

    if allowed_values:
        return st.selectbox(name, options=allowed_values, key=key)

    if data_type in ("integer", "float"):
        min_value = spec.get("min_value", 0)
        max_value = spec.get("max_value", 100)
        default = (min_value + max_value) / 2
        if data_type == "integer":
            return st.slider(
                name, min_value=int(min_value), max_value=int(max_value), value=int(default), key=key
            )
        return st.number_input(
            name, min_value=float(min_value), max_value=float(max_value), value=round(float(default), 2), step=0.5, key=key
        )

    return st.text_input(name, key=key)


def render_prediction_tab() -> None:
    try:
        model = DL.load_model()
        metrics = DL.load_model_metrics()
        contract = DL.load_dataset_contract()
    except DL.MissingArtifactError as exc:
        _show_missing_artifact(exc)
        return

    numeric_features, categorical_features = DL.get_feature_lists(metrics)
    column_specs = DL.get_column_specs(contract)
    feature_columns = numeric_features + categorical_features

    st.subheader("Customer Profile")
    st.caption(
        "Fill in a customer's profile below. Fields with logical dependencies "
        "(e.g. phone/internet add-ons) are automatically corrected if inconsistent."
    )

    inputs: dict = {}
    with st.form("prediction_form"):
        col_a, col_b, col_c = st.columns(3)
        for i, feature in enumerate(feature_columns):
            spec = column_specs.get(feature, {})
            target_col = [col_a, col_b, col_c][i % 3]
            with target_col:
                inputs[feature] = _widget_for_column(feature, spec)
        submitted = st.form_submit_button("Predict Churn Risk", type="primary")

    if not submitted:
        return

    original_inputs = dict(inputs)
    normalized_inputs = normalize_dependent_fields(inputs)

    corrected_fields = {
        k: (original_inputs[k], normalized_inputs[k])
        for k in normalized_inputs
        if original_inputs.get(k) != normalized_inputs.get(k)
    }
    if corrected_fields:
        corrections_text = ", ".join(f"**{k}**: '{old}' → '{new}'" for k, (old, new) in corrected_fields.items())
        st.info(f"ℹ️ Auto-corrected inconsistent fields based on service dependencies: {corrections_text}")

    # SeniorCitizen is displayed as Yes/No but the model expects 0/1.
    if "SeniorCitizen" in normalized_inputs and normalized_inputs["SeniorCitizen"] in ("Yes", "No"):
        normalized_inputs["SeniorCitizen"] = 1 if normalized_inputs["SeniorCitizen"] == "Yes" else 0

    row_df = build_prediction_dataframe(normalized_inputs, numeric_features, categorical_features)

    prediction = int(model.predict(row_df)[0])
    probability = float(model.predict_proba(row_df)[0, 1])
    risk = risk_category(probability)

    st.subheader("Prediction Result")
    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted Result", "Likely to Churn" if prediction == 1 else "Unlikely to Churn")
    col2.metric("Churn Probability", pct(probability))
    risk_emoji = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}[risk]
    col3.metric("Risk Category", f"{risk_emoji} {risk}")

    st.markdown(f"**Recommended action:** {business_recommendation_for_risk(risk)}")
    st.caption(
        "ℹ️ This prediction is decision support based on historical patterns, not a certainty — "
        "use it alongside human judgment, not as an automatic decision."
    )


# ------------------------------------------------------- Model Performance --

def render_model_performance_tab() -> None:
    try:
        metrics = DL.load_model_metrics()
        model_card_text = DL.load_text_artifact(str(DL.MODEL_CARD_PATH))
    except DL.MissingArtifactError as exc:
        _show_missing_artifact(exc)
        return

    models = metrics.get("models", {})
    chosen_model = metrics.get("chosen_model")
    criterion = metrics.get("chosen_model_selection_criterion", "roc_auc")

    st.subheader("Metric Comparison")
    rows = []
    for name, m in models.items():
        rows.append(
            {
                "Model": name,
                "Accuracy": pct(m["accuracy"]),
                "Precision": pct(m["precision"]),
                "Recall": pct(m["recall"]),
                "F1 Score": f"{m['f1_score']:.3f}",
                "ROC-AUC": f"{m['roc_auc']:.3f}",
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')

    st.subheader("Chosen Model & Rationale")
    chosen_recall = models.get(chosen_model, {}).get("recall")
    st.markdown(
        f"**{chosen_model}** was selected based on the highest **{criterion.replace('_', '-').upper()}** "
        f"among the compared models."
    )
    if chosen_recall is not None:
        st.markdown(
            f"Its churn recall on the test set is currently approximately **{pct(chosen_recall)}** — "
            "meaning roughly this share of customers who actually churn are correctly flagged. "
            "The remainder are false negatives (see below)."
        )

    st.subheader("Confusion Matrix (Chosen Model)")
    cm = models.get(chosen_model, {}).get("confusion_matrix", {})
    if cm:
        cm_df = pd.DataFrame(
            [
                ["Actual: No", cm.get("true_negative"), cm.get("false_positive")],
                ["Actual: Yes", cm.get("false_negative"), cm.get("true_positive")],
            ],
            columns=["", "Predicted: No", "Predicted: Yes"],
        )
        st.dataframe(cm_df, hide_index=True, width='stretch')

    sections = parse_markdown_sections(model_card_text)
    st.subheader("False Positives & False Negatives")
    st.markdown(sections.get("Risks of False Positives and False Negatives", "_Not available._"))

    with st.expander("Model Limitations (from Model Card)"):
        st.markdown(sections.get("Limitations", "_Not available._"))


# ------------------------------------------------------- AI Pipeline Status --

def render_pipeline_status_tab() -> None:
    summary = DL.load_flow_summary()

    if summary is None:
        st.info(
            "The pipeline Flow hasn't been run yet, so no run summary is available. "
            "Use the button below to run a dry-run, or run "
            "`scripts/run_pipeline_flow.py` from the command line."
        )
    else:
        st.subheader("Stage Statuses")
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Analyst Crew", summary.get("analyst_status", "unknown"))
        col2.metric("Handoff Validation", summary.get("handoff_validation_status", "unknown"))
        col3.metric("Scientist Crew", summary.get("scientist_status", "unknown"))
        col4.metric("Final Validation", summary.get("final_validation_status", "unknown"))
        col5.metric("Overall Success", "✅ Yes" if summary.get("success") else "❌ No")

        if not summary.get("success"):
            st.error(
                f"Failed stage: **{summary.get('failed_stage')}** — {summary.get('error_message')}"
            )

        st.subheader("Stage Timeline")
        records = summary.get("stage_records", [])
        if records:
            st.dataframe(pd.DataFrame(records), hide_index=True, width='stretch')

        st.subheader("Required Artifact Checklist")
        artifact_paths = summary.get("artifact_paths", {})
        for name, rel_path in artifact_paths.items():
            exists = (DL.PROJECT_ROOT / rel_path).exists()
            st.markdown(f"- {'✅' if exists else '❌'} `{rel_path}`")

    st.subheader("Run Pipeline Dry-Run")
    st.caption(
        "Runs `scripts/run_pipeline_flow.py --dry-run` — executes the real pipeline tools "
        "directly, with no LLM API calls and no API key required."
    )
    if st.button("▶️ Run pipeline dry-run"):
        with st.status("Running pipeline dry-run...", expanded=True) as status:
            result = run_pipeline_dry_run()
            if result["success"]:
                status.update(label="Dry-run completed successfully.", state="complete")
                st.success("✅ Dry-run completed successfully.")
            else:
                status.update(label="Dry-run failed.", state="error")
                st.error(f"❌ Dry-run failed (return code: {result['returncode']}).")

            with st.expander("stdout"):
                st.code(result["stdout"] or "(empty)")
            with st.expander("stderr"):
                st.code(result["stderr"] or "(empty)")

        if result["success"]:
            DL.load_flow_summary.clear()
            st.rerun()
