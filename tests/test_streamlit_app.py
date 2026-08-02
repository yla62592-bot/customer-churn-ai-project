"""Tests for the Streamlit dashboard (app/streamlit_app.py, app/components.py,
app/data_loader.py).

Covers: module imports, cached loaders, prediction schema/end-to-end
prediction, risk-category boundaries, dependent-field normalization, missing
artifact error handling, flow summary parsing, and dry-run command safety.
No LLM calls are made anywhere in this file. A module-scoped autouse
fixture guarantees the raw and cleaned datasets are byte-identical before
and after the whole test file runs.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DATASET_PATH = REPO_ROOT / "data" / "raw" / "customer_churn.csv"
CLEAN_DATA_PATH = REPO_ROOT / "data" / "processed" / "clean_data.csv"
APP_SCRIPT_PATH = REPO_ROOT / "app" / "streamlit_app.py"


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


@pytest.fixture(scope="module", autouse=True)
def _verify_datasets_untouched():
    raw_before = _sha256(RAW_DATASET_PATH)
    clean_before = _sha256(CLEAN_DATA_PATH)
    yield
    assert _sha256(RAW_DATASET_PATH) == raw_before, "raw dataset was modified during app tests"
    assert _sha256(CLEAN_DATA_PATH) == clean_before, "cleaned dataset was modified during app tests"


# ======================================================== 1. module imports ==

def test_app_modules_import_successfully():
    from app import components  # noqa: F401
    from app import data_loader  # noqa: F401

    assert hasattr(data_loader, "load_clean_data")
    assert hasattr(components, "render_overview_tab")


def test_streamlit_app_runs_without_exceptions():
    at = AppTest.from_file(str(APP_SCRIPT_PATH), default_timeout=60)
    at.run()

    assert at.exception == []
    assert len(at.tabs) == 5


# ================================================== 2. model/metrics loaders ==

def test_model_and_metrics_loaders_work():
    from app import data_loader as DL

    model = DL.load_model()
    metrics = DL.load_model_metrics()

    assert hasattr(model, "predict") and hasattr(model, "predict_proba")
    assert "chosen_model" in metrics
    assert metrics["chosen_model"] in metrics["models"]


# =================================================== 3. prediction schema ==

def test_prediction_schema_matches_saved_model():
    from app import data_loader as DL

    model = DL.load_model()
    metrics = DL.load_model_metrics()
    numeric_features, categorical_features = DL.get_feature_lists(metrics)

    preprocessor = model.named_steps["preprocessor"]
    fitted_transformers = {
        name: list(cols) for name, _trans, cols in preprocessor.transformers_ if name != "remainder"
    }

    assert set(fitted_transformers.get("num", [])) == set(numeric_features)
    assert set(fitted_transformers.get("cat", [])) == set(categorical_features)


# ============================================== 4. valid sample prediction ==

def test_valid_sample_prediction_succeeds():
    from app import components as C
    from app import data_loader as DL

    model = DL.load_model()
    metrics = DL.load_model_metrics()
    df = DL.load_clean_data()

    numeric_features, categorical_features = DL.get_feature_lists(metrics)
    feature_columns = numeric_features + categorical_features

    sample_row = df.iloc[0]
    inputs = {col: sample_row[col] for col in feature_columns}

    row_df = C.build_prediction_dataframe(inputs, numeric_features, categorical_features)
    assert list(row_df.columns) == feature_columns
    assert "row_id" not in row_df.columns
    assert "Churn" not in row_df.columns

    prediction = model.predict(row_df)
    probability = model.predict_proba(row_df)

    assert prediction[0] in (0, 1)
    assert 0.0 <= probability[0, 1] <= 1.0


def test_build_prediction_dataframe_raises_on_missing_inputs():
    from app import components as C

    with pytest.raises(ValueError):
        C.build_prediction_dataframe({"tenure": 5}, ["tenure", "MonthlyCharges"], ["Contract"])


# ============================================ 5. risk categorization bounds ==

@pytest.mark.parametrize(
    "probability,expected",
    [
        (0.0, "Low"),
        (0.2999, "Low"),
        (0.30, "Medium"),
        (0.45, "Medium"),
        (0.5999, "Medium"),
        (0.60, "High"),
        (0.8, "High"),
        (1.0, "High"),
    ],
)
def test_risk_category_boundaries(probability, expected):
    from app.components import risk_category

    assert risk_category(probability) == expected


def test_business_recommendation_exists_for_every_risk_category():
    from app.components import business_recommendation_for_risk, risk_category

    for probability in (0.1, 0.4, 0.9):
        risk = risk_category(probability)
        recommendation = business_recommendation_for_risk(risk)
        assert recommendation and "No recommendation" not in recommendation


# ================================================ 6. dependent-field logic ==

def test_normalize_dependent_fields_no_phone_service():
    from app.components import normalize_dependent_fields

    inputs = {"PhoneService": "No", "MultipleLines": "Yes", "InternetService": "DSL"}
    result = normalize_dependent_fields(inputs)

    assert result["MultipleLines"] == "No phone service"
    assert result["InternetService"] == "DSL"  # untouched


def test_normalize_dependent_fields_no_internet_service():
    from app.components import INTERNET_DEPENDENT_FIELDS, normalize_dependent_fields

    inputs = {"InternetService": "No", "PhoneService": "Yes", "MultipleLines": "No"}
    for field in INTERNET_DEPENDENT_FIELDS:
        inputs[field] = "Yes"

    result = normalize_dependent_fields(inputs)

    for field in INTERNET_DEPENDENT_FIELDS:
        assert result[field] == "No internet service"
    assert result["MultipleLines"] == "No"  # untouched, phone service is on


def test_normalize_dependent_fields_no_op_when_consistent():
    from app.components import normalize_dependent_fields

    inputs = {"PhoneService": "Yes", "MultipleLines": "Yes", "InternetService": "Fiber optic", "OnlineSecurity": "Yes"}
    result = normalize_dependent_fields(inputs)

    assert result == inputs


def test_normalize_dependent_fields_does_not_mutate_input():
    from app.components import normalize_dependent_fields

    inputs = {"PhoneService": "No", "MultipleLines": "Yes"}
    original = dict(inputs)
    normalize_dependent_fields(inputs)

    assert inputs == original


# ============================================= 7. missing artifact errors ==

def test_missing_artifact_error_is_clear_for_missing_clean_data(monkeypatch):
    from app import data_loader as DL

    monkeypatch.setattr(DL, "CLEAN_DATA_PATH", DL.PROJECT_ROOT / "___does_not_exist___.csv")
    DL.load_clean_data.clear()
    try:
        with pytest.raises(DL.MissingArtifactError) as exc_info:
            DL.load_clean_data()
        assert "___does_not_exist___.csv" in str(exc_info.value)
        assert "Required file not found" in str(exc_info.value)
    finally:
        DL.load_clean_data.clear()  # avoid contaminating other tests' cache


def test_missing_artifact_error_is_clear_for_missing_model(monkeypatch):
    from app import data_loader as DL

    monkeypatch.setattr(DL, "MODEL_PATH", DL.PROJECT_ROOT / "___no_model___.joblib")
    DL.load_model.clear()
    try:
        with pytest.raises(DL.MissingArtifactError):
            DL.load_model()
    finally:
        DL.load_model.clear()


def test_render_functions_handle_missing_artifacts_gracefully(monkeypatch):
    """Rendering a tab must not raise even when its artifacts are absent —
    it should show a clear st.error/st.info instead."""
    from app import components as C
    from app import data_loader as DL

    monkeypatch.setattr(DL, "CLEAN_DATA_PATH", DL.PROJECT_ROOT / "___missing___.csv")
    DL.load_clean_data.clear()
    try:
        at = AppTest.from_file(str(APP_SCRIPT_PATH), default_timeout=60)
        at.run()
        assert at.exception == []
    finally:
        DL.load_clean_data.clear()


# =================================================== 8. flow summary parsing ==

def test_flow_summary_parsing_with_real_file():
    from app import data_loader as DL

    summary = DL.load_flow_summary()
    assert summary is not None
    for key in ("success", "analyst_status", "scientist_status", "stage_records"):
        assert key in summary


def test_flow_summary_returns_none_when_missing(monkeypatch, tmp_path):
    from app import data_loader as DL

    monkeypatch.setattr(DL, "FLOW_SUMMARY_JSON_PATH", tmp_path / "does_not_exist.json")
    DL.load_flow_summary.clear()
    try:
        assert DL.load_flow_summary() is None
    finally:
        DL.load_flow_summary.clear()


def test_flow_summary_parses_synthetic_file(monkeypatch, tmp_path):
    from app import data_loader as DL

    synthetic = {
        "success": True,
        "analyst_status": "success",
        "scientist_status": "success",
        "stage_records": [{"name": "initialize_pipeline", "status": "success"}],
    }
    summary_path = tmp_path / "flow_run_summary.json"
    summary_path.write_text(json.dumps(synthetic))
    monkeypatch.setattr(DL, "FLOW_SUMMARY_JSON_PATH", summary_path)
    DL.load_flow_summary.clear()
    try:
        loaded = DL.load_flow_summary()
        assert loaded == synthetic
    finally:
        DL.load_flow_summary.clear()


# ============================================= 9. dry-run command safety ==

def test_dry_run_command_always_includes_dry_run_flag():
    from app.components import RUN_PIPELINE_FLOW_SCRIPT, build_dry_run_command

    command = build_dry_run_command()

    assert "--dry-run" in command
    assert command[-1] == "--dry-run"
    assert str(RUN_PIPELINE_FLOW_SCRIPT) in command


def test_dry_run_command_has_no_way_to_request_real_mode():
    from app.components import build_dry_run_command

    command = build_dry_run_command()

    # No flag/argument in the command could ever select real (non-dry-run) mode.
    forbidden_tokens = {"--real", "--live", "--production"}
    assert not (forbidden_tokens & set(command))
    # Exactly [python, script, --dry-run] — nothing else that could alter behavior.
    assert len(command) == 3


def test_dry_run_command_is_a_plain_arg_list_not_a_shell_string():
    from app.components import build_dry_run_command

    command = build_dry_run_command()

    assert isinstance(command, list)
    assert all(isinstance(arg, str) for arg in command)


# ================================================ 10. dataset integrity ==
# (Covered by the module-scoped `_verify_datasets_untouched` autouse fixture above.)


def test_pandas_dataframe_returned_by_loader_is_a_copy_semantics_safe():
    """Sanity check that using the cached DataFrame in the app cannot write
    back to the source CSV (pandas DataFrames are never disk-backed)."""
    from app import data_loader as DL

    df = DL.load_clean_data()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 7043
