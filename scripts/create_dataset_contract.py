"""Generate a formal dataset contract for the cleaned Telco Customer Churn dataset.

Reads data/processed/clean_data.csv (read-only), inspects it, and writes
artifacts/dataset_contract.json describing schema, roles, allowed values,
ranges, assumptions, and validation constraints. Does not encode features,
train a model, or modify the dataset.
"""

import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "customer_churn.csv"
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "clean_data.csv"
CONTRACT_PATH = PROJECT_ROOT / "artifacts" / "dataset_contract.json"

DATASET_NAME = "telco_customer_churn"
CONTRACT_VERSION = "1.0.0"
TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"
TRACEABILITY_COLUMN = "row_id"
LOW_CARDINALITY_MAX_UNIQUE = 10

BUSINESS_DESCRIPTIONS = {
    "row_id": "Sequential row identifier assigned during cleaning; used only for traceability back to customerID, never as a model feature.",
    "gender": "Customer's gender as recorded by the provider.",
    "SeniorCitizen": "Whether the customer is a senior citizen (1) or not (0).",
    "Partner": "Whether the customer has a partner.",
    "Dependents": "Whether the customer has dependents.",
    "tenure": "Number of months the customer has stayed with the company.",
    "PhoneService": "Whether the customer subscribes to phone service.",
    "MultipleLines": "Whether the customer has multiple phone lines.",
    "InternetService": "Type of internet service subscribed to (DSL, Fiber optic, or none).",
    "OnlineSecurity": "Whether the customer subscribes to online security add-on.",
    "OnlineBackup": "Whether the customer subscribes to online backup add-on.",
    "DeviceProtection": "Whether the customer subscribes to device protection add-on.",
    "TechSupport": "Whether the customer subscribes to tech support add-on.",
    "StreamingTV": "Whether the customer subscribes to streaming TV.",
    "StreamingMovies": "Whether the customer subscribes to streaming movies.",
    "Contract": "The customer's contract term.",
    "PaperlessBilling": "Whether the customer uses paperless billing.",
    "PaymentMethod": "The customer's payment method.",
    "MonthlyCharges": "The amount charged to the customer monthly, in dollars.",
    "TotalCharges": "The total amount charged to the customer over their tenure, in dollars.",
    "Churn": "Whether the customer churned (left the company) during the observation period. Prediction target.",
}


def infer_data_type(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_integer_dtype(series):
        return "integer"
    if pd.api.types.is_float_dtype(series):
        return "float"
    return "string"


def infer_role(column: str) -> str:
    if column == ID_COLUMN:
        return "identifier"
    if column == TARGET_COLUMN:
        return "target"
    if column == TRACEABILITY_COLUMN:
        return "identifier"
    return "feature"


def build_column_spec(df: pd.DataFrame, column: str) -> dict:
    series = df[column]
    data_type = infer_data_type(series)
    role = infer_role(column)
    nullable = bool(series.isnull().any())

    spec = {
        "name": column,
        "data_type": data_type,
        "role": role,
        "nullable": nullable,
        "allowed_values": None,
        "min_value": None,
        "max_value": None,
        "description": BUSINESS_DESCRIPTIONS.get(column, ""),
    }

    if data_type in ("integer", "float"):
        spec["min_value"] = float(series.min())
        spec["max_value"] = float(series.max())
    else:
        n_unique = series.nunique(dropna=True)
        if n_unique <= LOW_CARDINALITY_MAX_UNIQUE:
            spec["allowed_values"] = sorted(series.dropna().unique().tolist(), key=str)

    return spec


def build_contract(df: pd.DataFrame) -> dict:
    columns = [build_column_spec(df, col) for col in df.columns]

    required_columns = [c for c in df.columns if c != TRACEABILITY_COLUMN]

    contract = {
        "dataset": {
            "name": DATASET_NAME,
            "version": CONTRACT_VERSION,
            "source_file": "data/raw/customer_churn.csv",
            "cleaned_file": "data/processed/clean_data.csv",
            "row_count": int(df.shape[0]),
            "column_count": int(df.shape[1]),
            "target_column": TARGET_COLUMN,
            "unique_row_identifier": TRACEABILITY_COLUMN,
        },
        "columns": columns,
        "assumptions": [
            "customerID was removed from the modeling dataset and preserved separately in data/processed/customer_ids.csv, joinable via row_id.",
            "row_id is used only for traceability and must not be used as a model feature.",
            "TotalCharges missing values occurred only when tenure == 0 (new customers with no billing history yet) and were filled with 0.",
            "The Churn target must contain only 'Yes' and 'No'.",
            "Rows that appear duplicated after removing customerID represent different customers with coincidentally identical profiles and must not be removed automatically.",
            "Structural categories such as 'No internet service' and 'No phone service' are valid categorical values, not missing values.",
        ],
        "validation_constraints": {
            "expected_row_count": 7043,
            "required_columns": required_columns,
            "forbidden_model_features": [TRACEABILITY_COLUMN],
            "no_missing_values": True,
            "total_charges_must_be_numeric": True,
            "tenure_minimum": 0,
            "monthly_charges_minimum": 0,
            "total_charges_minimum": 0,
            "churn_allowed_values": ["Yes", "No"],
        },
    }
    return contract


def main() -> None:
    if not CLEAN_DATA_PATH.exists():
        print(f"Error: Cleaned dataset not found at: {CLEAN_DATA_PATH}")
        return

    df = pd.read_csv(CLEAN_DATA_PATH)

    contract = build_contract(df)

    CONTRACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONTRACT_PATH.write_text(json.dumps(contract, indent=2, default=str))

    # Read back and validate the JSON is well-formed and loadable.
    with CONTRACT_PATH.open() as f:
        reloaded = json.load(f)

    print("=== Dataset Contract Generated ===")
    print(f"Path: {CONTRACT_PATH}")
    print(f"Rows: {reloaded['dataset']['row_count']}")
    print(f"Columns documented: {len(reloaded['columns'])}")
    print(f"Target column: {reloaded['dataset']['target_column']}")
    print(f"Unique row identifier: {reloaded['dataset']['unique_row_identifier']}")
    print(f"Forbidden model features: {reloaded['validation_constraints']['forbidden_model_features']}")
    print("JSON validity check: PASS (file parsed successfully on reload)")


if __name__ == "__main__":
    main()
