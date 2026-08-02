"""Cached data/model loaders for the Streamlit app.

All paths are resolved relative to the project root via pathlib, so the app
works regardless of the current working directory it's launched from.

Every loader raises MissingArtifactError with a clear, user-facing message
if its file is absent — callers (in components.py) are expected to catch
this and show st.error(). This module never writes to, modifies, or
retrains anything; it only reads existing project artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CHARTS_DIR = ARTIFACTS_DIR / "charts"

CLEAN_DATA_PATH = DATA_PROCESSED_DIR / "clean_data.csv"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
MODEL_METRICS_PATH = ARTIFACTS_DIR / "model_metrics.json"
MODEL_CARD_PATH = ARTIFACTS_DIR / "model_card.md"
EVALUATION_REPORT_PATH = ARTIFACTS_DIR / "evaluation_report.md"
INSIGHTS_PATH = ARTIFACTS_DIR / "insights.md"
EDA_REPORT_PATH = ARTIFACTS_DIR / "eda_report.html"
DATASET_CONTRACT_PATH = ARTIFACTS_DIR / "dataset_contract.json"
FLOW_SUMMARY_JSON_PATH = ARTIFACTS_DIR / "flow_run_summary.json"
FLOW_SUMMARY_MD_PATH = ARTIFACTS_DIR / "flow_run_summary.md"


class MissingArtifactError(Exception):
    """Raised when a required project artifact file is missing on disk."""

    def __init__(self, path: Path, hint: str = ""):
        self.path = path
        message = f"Required file not found: `{_relative(path)}`."
        if hint:
            message += f" {hint}"
        super().__init__(message)


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _require(path: Path, hint: str = "") -> None:
    if not path.exists():
        raise MissingArtifactError(path, hint)


@st.cache_data(show_spinner=False)
def load_clean_data() -> pd.DataFrame:
    _require(CLEAN_DATA_PATH, "Run the Data Analyst Crew / cleaning pipeline first.")
    return pd.read_csv(CLEAN_DATA_PATH)


@st.cache_resource(show_spinner="Loading trained model...")
def load_model() -> Any:
    _require(MODEL_PATH, "Run the Data Scientist Crew / training pipeline first.")
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_model_metrics() -> dict:
    _require(MODEL_METRICS_PATH, "Run the Data Scientist Crew / training pipeline first.")
    with MODEL_METRICS_PATH.open() as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_dataset_contract() -> dict:
    _require(DATASET_CONTRACT_PATH, "Run the Data Analyst Crew first.")
    with DATASET_CONTRACT_PATH.open() as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_text_artifact(path_str: str) -> str:
    """Loads a text/markdown/html artifact. Takes a str (not Path) so
    Streamlit's cache key hashing works reliably across reruns."""
    path = Path(path_str)
    _require(path)
    return path.read_text()


@st.cache_data(show_spinner=False)
def load_flow_summary() -> dict | None:
    """Returns None if the pipeline Flow hasn't been run yet. This is an
    optional, informational artifact — not a hard app dependency — so a
    missing file is not an error here."""
    if not FLOW_SUMMARY_JSON_PATH.exists():
        return None
    with FLOW_SUMMARY_JSON_PATH.open() as f:
        return json.load(f)


def list_chart_paths() -> list[Path]:
    if not CHARTS_DIR.exists():
        return []
    return sorted(CHARTS_DIR.glob("*.png"))


def get_feature_lists(metrics: dict) -> tuple[list[str], list[str]]:
    """Returns (numeric_features, categorical_features) exactly as recorded
    by the training pipeline in model_metrics.json — the single source of
    truth for which columns the saved model actually expects."""
    return metrics.get("numeric_features", []), metrics.get("categorical_features", [])


def get_column_specs(contract: dict) -> dict[str, dict]:
    """Maps column name -> its dataset_contract.json spec (data_type, role,
    allowed_values, min_value, max_value, description)."""
    return {col["name"]: col for col in contract.get("columns", [])}
