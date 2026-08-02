"""Project-root-safe paths and constants for the pipeline Flow.

Single source of truth for which files each stage produces/consumes, so
validators.py and pipeline_flow.py never hardcode paths independently.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

RAW_DATASET_PATH = DATA_RAW_DIR / "customer_churn.csv"
CLEAN_DATA_PATH = DATA_PROCESSED_DIR / "clean_data.csv"
CONTRACT_PATH = ARTIFACTS_DIR / "dataset_contract.json"
EDA_REPORT_PATH = ARTIFACTS_DIR / "eda_report.html"
INSIGHTS_PATH = ARTIFACTS_DIR / "insights.md"

FEATURES_PATH = DATA_PROCESSED_DIR / "features.csv"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
EVAL_REPORT_PATH = ARTIFACTS_DIR / "evaluation_report.md"
MODEL_CARD_PATH = ARTIFACTS_DIR / "model_card.md"
METRICS_PATH = ARTIFACTS_DIR / "model_metrics.json"

REQUIRED_ANALYST_ARTIFACTS = {
    "clean_data_csv": CLEAN_DATA_PATH,
    "dataset_contract_json": CONTRACT_PATH,
    "eda_report_html": EDA_REPORT_PATH,
    "insights_md": INSIGHTS_PATH,
}

REQUIRED_SCIENTIST_ARTIFACTS = {
    "features_csv": FEATURES_PATH,
    "model_joblib": MODEL_PATH,
    "evaluation_report_md": EVAL_REPORT_PATH,
    "model_card_md": MODEL_CARD_PATH,
    "model_metrics_json": METRICS_PATH,
}

FLOW_SUMMARY_JSON_PATH = ARTIFACTS_DIR / "flow_run_summary.json"
FLOW_SUMMARY_MD_PATH = ARTIFACTS_DIR / "flow_run_summary.md"

REQUIRED_ENV_VARS = ["OPENAI_API_KEY"]


def rel(path: Path) -> str:
    """Project-root-relative string form of an absolute path, for
    JSON-serializable state/summaries."""
    return str(path.relative_to(PROJECT_ROOT))
