"""Feature engineering and model training for the Telco Customer Churn dataset.

Reads data/processed/clean_data.csv (read-only) and validates it against
artifacts/dataset_contract.json, builds a preprocessing pipeline (scaling +
one-hot encoding), trains and compares Logistic Regression and Random
Forest classifiers, and saves the best full pipeline, transformed features,
and evaluation artifacts.

row_id is excluded from every model feature. The preprocessing pipeline is
fit ONLY on the training split (never on test data or the full dataset) to
prevent data leakage. No rows are dropped and the cleaned dataset is never
modified.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "clean_data.csv"
CONTRACT_PATH = PROJECT_ROOT / "artifacts" / "dataset_contract.json"
FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "features.csv"
MODEL_PATH = PROJECT_ROOT / "artifacts" / "model.joblib"
EVAL_REPORT_PATH = PROJECT_ROOT / "artifacts" / "evaluation_report.md"
MODEL_CARD_PATH = PROJECT_ROOT / "artifacts" / "model_card.md"
METRICS_PATH = PROJECT_ROOT / "artifacts" / "model_metrics.json"

TRACEABILITY_COLUMN = "row_id"
TARGET_COLUMN = "Churn"
POSITIVE_LABEL = "Yes"
RANDOM_STATE = 42
TEST_SIZE = 0.2


# ---------------------------------------------------------------- loading --

def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found at: {path}")
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Cleaned dataset at {path} is empty.") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Cleaned dataset at {path} is not a valid CSV file.") from exc


def load_contract(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Dataset contract not found at: {path}")
    try:
        with path.open() as f:
            return json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Dataset contract at {path} is not valid JSON: {exc}") from exc


# ------------------------------------------------------------- validation --

def validate_against_contract(df: pd.DataFrame, contract: dict) -> list[str]:
    issues = []
    constraints = contract["validation_constraints"]

    expected_rows = constraints["expected_row_count"]
    if len(df) != expected_rows:
        issues.append(f"Row count mismatch: expected {expected_rows}, found {len(df)}")

    required_columns = constraints["required_columns"]
    missing_cols = [c for c in required_columns if c not in df.columns]
    if missing_cols:
        issues.append(f"Missing required columns: {missing_cols}")

    if constraints.get("no_missing_values") and int(df.isnull().sum().sum()) > 0:
        issues.append(f"Dataset contains {int(df.isnull().sum().sum())} missing values; contract requires none")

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
        found = set(df[TARGET_COLUMN].dropna().unique())
        unexpected = found - allowed_churn
        if unexpected:
            issues.append(f"Churn contains unexpected values: {sorted(unexpected)}")

    return issues


def get_feature_lists(contract: dict) -> tuple[list[str], list[str]]:
    """Derive numeric/categorical feature columns from the contract's column
    roles, so row_id (identifier) and Churn (target) are excluded by construction."""
    feature_specs = [c for c in contract["columns"] if c["role"] == "feature"]
    numeric_features = [c["name"] for c in feature_specs if c["data_type"] in ("integer", "float")]
    categorical_features = [c["name"] for c in feature_specs if c["data_type"] == "string"]
    return numeric_features, categorical_features


# --------------------------------------------------------------- pipeline --

def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    """Builds a fresh ColumnTransformer. Called once per model so pipelines
    never share a mutable, statefully-fitted preprocessor instance."""
    numeric_transformer = Pipeline(steps=[("scaler", StandardScaler())])
    categorical_transformer = Pipeline(
        steps=[("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )


def build_candidate_models(numeric_features: list[str], categorical_features: list[str]) -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
                ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
                (
                    "classifier",
                    RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
                ),
            ]
        ),
    }


# -------------------------------------------------------------- evaluation --

def evaluate_pipeline(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "confusion_matrix": {
            "true_negative": int(cm[0, 0]),
            "false_positive": int(cm[0, 1]),
            "false_negative": int(cm[1, 0]),
            "true_positive": int(cm[1, 1]),
        },
    }


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


# ----------------------------------------------------------------- reports --

def confusion_matrix_md(cm: dict) -> str:
    return (
        "|                  | Predicted: No | Predicted: Yes |\n"
        "|------------------|---------------|-----------------|\n"
        f"| **Actual: No**   | {cm['true_negative']} (TN) | {cm['false_positive']} (FP) |\n"
        f"| **Actual: Yes**  | {cm['false_negative']} (FN) | {cm['true_positive']} (TP) |\n"
    )


def metrics_comparison_md(results: dict[str, dict]) -> str:
    header = "| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |\n"
    header += "|-------|----------|-----------|--------|----------|---------|\n"
    rows = ""
    for name, metrics in results.items():
        rows += (
            f"| {name} | {pct(metrics['accuracy'])} | {pct(metrics['precision'])} | "
            f"{pct(metrics['recall'])} | {metrics['f1_score']:.3f} | {metrics['roc_auc']:.3f} |\n"
        )
    return header + rows


def write_evaluation_report(
    *,
    total_rows: int,
    n_train: int,
    n_test: int,
    y: pd.Series,
    y_train: pd.Series,
    y_test: pd.Series,
    results: dict[str, dict],
    chosen_model_name: str,
    numeric_features: list[str],
    categorical_features: list[str],
    n_duplicate_like_rows: int,
) -> None:
    lines = []
    lines.append("# Model Evaluation Report — Telco Customer Churn")
    lines.append("")
    lines.append("Source: `data/processed/clean_data.csv` (never modified)")
    lines.append("")

    lines.append("## Train/Test Split")
    lines.append("")
    lines.append(f"- Total rows: **{total_rows}**")
    lines.append(f"- Training set: **{n_train}** rows ({pct(n_train / total_rows)})")
    lines.append(f"- Test set: **{n_test}** rows ({pct(n_test / total_rows)})")
    lines.append(f"- Split method: 80/20, stratified by `Churn`, `random_state={RANDOM_STATE}`")
    lines.append("")

    lines.append("## Class Distribution")
    lines.append("")
    lines.append("| Split | No (0) | Yes (1) | Churn Rate |")
    lines.append("|-------|--------|---------|------------|")
    for label, series in [("Full dataset", y), ("Training set", y_train), ("Test set", y_test)]:
        n0 = int((series == 0).sum())
        n1 = int((series == 1).sum())
        lines.append(f"| {label} | {n0} | {n1} | {pct(n1 / len(series))} |")
    lines.append("")

    lines.append("## Feature Summary")
    lines.append("")
    lines.append(f"- Numeric features ({len(numeric_features)}): {', '.join(numeric_features)}")
    lines.append(f"- Categorical features ({len(categorical_features)}, one-hot encoded): {', '.join(categorical_features)}")
    lines.append("- `row_id` excluded from all model features (traceability only).")
    lines.append("")

    lines.append("## Metric Comparison (Test Set)")
    lines.append("")
    lines.append(metrics_comparison_md(results))

    lines.append("## Confusion Matrices (Test Set)")
    lines.append("")
    for name, metrics in results.items():
        lines.append(f"### {name}")
        lines.append("")
        lines.append(confusion_matrix_md(metrics["confusion_matrix"]))
        lines.append("")

    lines.append("## Chosen Model and Rationale")
    lines.append("")
    chosen = results[chosen_model_name]
    other_name = [n for n in results if n != chosen_model_name][0]
    other = results[other_name]
    lines.append(
        f"**Chosen model: {chosen_model_name}**, selected primarily on **ROC-AUC** "
        f"({chosen['roc_auc']:.3f} vs. {other['roc_auc']:.3f} for {other_name}), since ROC-AUC "
        "measures ranking quality across all classification thresholds and is not sensitive to "
        "the class imbalance in this dataset (~26.5% churn)."
    )
    lines.append("")
    lines.append(
        f"**Recall for churned customers** (the ability to correctly identify customers who will "
        f"actually churn) is **{pct(chosen['recall'])}** for {chosen_model_name}, compared to "
        f"**{pct(other['recall'])}** for {other_name}. "
    )
    if other["recall"] > chosen["recall"]:
        lines.append(
            f"Note that {other_name} has *higher* recall despite its lower ROC-AUC — in a business "
            "context where missing a churner (false negative) is costlier than a false alarm, "
            f"{other_name} could be preferred even though {chosen_model_name} was selected here "
            "based on the primary ROC-AUC criterion."
        )
    else:
        lines.append(f"{chosen_model_name} also has the better recall of the two models on this test set.")
    lines.append("")

    lines.append("## Limitations")
    lines.append("")
    lines.append(
        "- This is a single train/test split, not cross-validated; metrics may vary somewhat "
        "with a different split or random seed."
    )
    lines.append(
        f"- The dataset is moderately imbalanced (~26.5% churn), which can bias models toward "
        "predicting the majority class ('No') and suppress recall for churners; no class "
        "rebalancing (e.g. SMOTE, class weighting) was applied in this pass."
    )
    lines.append(
        f"- After removing `customerID`, {n_duplicate_like_rows} rows are exact duplicates across "
        "all remaining columns; they were kept as distinct customers per the dataset contract, "
        "which may slightly affect the train/test split composition."
    )
    lines.append(
        "- This is a cross-sectional snapshot; the model has not been validated against more "
        "recent data or a different customer population."
    )
    lines.append("")

    EVAL_REPORT_PATH.write_text("\n".join(lines) + "\n")


def write_model_card(
    *,
    chosen_model_name: str,
    chosen_metrics: dict,
    numeric_features: list[str],
    categorical_features: list[str],
    n_train: int,
    n_test: int,
    total_rows: int,
    churn_rate: float,
) -> None:
    cm = chosen_metrics["confusion_matrix"]
    lines = []
    lines.append("# Model Card — Telco Customer Churn Predictor")
    lines.append("")

    lines.append("## Model Purpose")
    lines.append("")
    lines.append(
        f"Binary classifier ({chosen_model_name}) that predicts whether a telecom customer will "
        "churn (cancel service), to support proactive retention efforts."
    )
    lines.append("")

    lines.append("## Training Data Summary")
    lines.append("")
    lines.append(
        f"- Source: cleaned Telco Customer Churn dataset (`data/processed/clean_data.csv`), "
        f"{total_rows} customers, overall churn rate {pct(churn_rate)}."
    )
    lines.append(f"- Training set: {n_train} rows; test set: {n_test} rows (80/20 stratified split, `random_state={RANDOM_STATE}`).")
    lines.append("- Preprocessing (scaling, one-hot encoding) was fit only on the training split.")
    lines.append("")

    lines.append("## Input Features")
    lines.append("")
    lines.append(f"- Numeric ({len(numeric_features)}): {', '.join(numeric_features)}")
    lines.append(f"- Categorical, one-hot encoded ({len(categorical_features)}): {', '.join(categorical_features)}")
    lines.append("- `customerID` and `row_id` are **not** used as model features.")
    lines.append("")

    lines.append("## Target Definition")
    lines.append("")
    lines.append("- `Churn` column: `No` → 0 (retained), `Yes` → 1 (churned).")
    lines.append("- Positive class (1) = customer churned.")
    lines.append("")

    lines.append("## Metrics (Test Set)")
    lines.append("")
    lines.append(f"- Accuracy: **{pct(chosen_metrics['accuracy'])}**")
    lines.append(f"- Precision: **{pct(chosen_metrics['precision'])}**")
    lines.append(f"- Recall: **{pct(chosen_metrics['recall'])}**")
    lines.append(f"- F1 Score: **{chosen_metrics['f1_score']:.3f}**")
    lines.append(f"- ROC-AUC: **{chosen_metrics['roc_auc']:.3f}**")
    lines.append(
        f"- Confusion matrix: TN={cm['true_negative']}, FP={cm['false_positive']}, "
        f"FN={cm['false_negative']}, TP={cm['true_positive']}"
    )
    lines.append("")

    lines.append("## Intended Use")
    lines.append("")
    lines.append(
        "- Intended to **rank customers by churn risk** to help prioritize retention outreach "
        "(e.g., targeted offers, proactive support) as a decision-support tool for a human team."
    )
    lines.append(
        "- Not intended for fully automated actions against customers (e.g., automatic contract "
        "changes, automatic billing decisions) without human review."
    )
    lines.append("")

    lines.append("## Limitations")
    lines.append("")
    lines.append(
        "- Trained on a single historical snapshot from one telecom provider; may not generalize "
        "to other companies, regions, or time periods."
    )
    lines.append("- Not cross-validated; performance may vary with a different data split.")
    lines.append(
        "- Correlational, not causal — high-risk features (e.g., no tech support) are associated "
        "with churn, not proven causes of it."
    )
    lines.append("")

    lines.append("## Ethical Considerations")
    lines.append("")
    lines.append(
        "- The model uses `gender` and `SeniorCitizen` as features. Predictions should be "
        "monitored for disparate impact across these groups, and retention actions should be "
        "reviewed to ensure they do not disadvantage protected groups (e.g., offering worse deals "
        "to segments predicted less likely to churn)."
    )
    lines.append(
        "- Churn predictions should inform retention offers, not be used to justify reduced "
        "service quality for customers predicted as 'likely to leave anyway'."
    )
    lines.append("")

    lines.append("## Risks of False Positives and False Negatives")
    lines.append("")
    lines.append(
        f"- **False positive** (predicted to churn, actually stays) — {cm['false_positive']} cases "
        "in the test set. Risk: wasted retention spend (e.g., unnecessary discount offers) on "
        "customers who would have stayed anyway."
    )
    lines.append(
        f"- **False negative** (predicted to stay, actually churns) — {cm['false_negative']} cases "
        "in the test set. Risk: a real churner is missed and receives no retention outreach, "
        "resulting in lost revenue. In most retention business cases, false negatives are more "
        "costly than false positives, so recall on the churned class deserves particular attention "
        "alongside overall ROC-AUC."
    )
    lines.append("")

    MODEL_CARD_PATH.write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------- main --

def main() -> None:
    try:
        df = load_dataset(CLEAN_DATA_PATH)
        contract = load_contract(CONTRACT_PATH)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}")
        return

    print("=== Contract Validation ===")
    issues = validate_against_contract(df, contract)
    if issues:
        print("Validation FAILED:")
        for issue in issues:
            print(f"  - {issue}")
        print("\nAborting: cleaned dataset does not satisfy the dataset contract.")
        return
    print("Validation PASSED: dataset matches artifacts/dataset_contract.json")

    numeric_features, categorical_features = get_feature_lists(contract)
    feature_columns = numeric_features + categorical_features
    print(f"\nNumeric features ({len(numeric_features)}): {numeric_features}")
    print(f"Categorical features ({len(categorical_features)}): {categorical_features}")
    print(f"'{TRACEABILITY_COLUMN}' excluded from features (traceability only).")

    # --- target encoding: No -> 0, Yes -> 1 ---
    y = df[TARGET_COLUMN].map({"No": 0, "Yes": 1})
    if y.isnull().any():
        print("Error: Churn contains values other than 'Yes'/'No' after encoding.")
        return
    X = df[feature_columns].copy()

    total_rows = len(df)
    churn_rate = float(y.mean())

    # --- train/test split: 80/20, stratified, fixed seed ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"\n=== Train/Test Split ===")
    print(f"Total rows: {total_rows}")
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows")
    print(f"Train churn rate: {pct(y_train.mean())} | Test churn rate: {pct(y_test.mean())}")

    # --- train & evaluate candidate models ---
    models = build_candidate_models(numeric_features, categorical_features)
    results = {}
    fitted_pipelines = {}

    print("\n=== Training Models ===")
    for name, pipeline in models.items():
        print(f"Training {name}...")
        # Preprocessing is fit exclusively on X_train/y_train here — never on
        # X_test or the full dataset — which prevents data leakage.
        pipeline.fit(X_train, y_train)
        fitted_pipelines[name] = pipeline
        metrics = evaluate_pipeline(pipeline, X_test, y_test)
        results[name] = metrics
        print(
            f"  Accuracy={pct(metrics['accuracy'])} Precision={pct(metrics['precision'])} "
            f"Recall={pct(metrics['recall'])} F1={metrics['f1_score']:.3f} ROC-AUC={metrics['roc_auc']:.3f}"
        )

    # --- select best model primarily by ROC-AUC ---
    chosen_model_name = max(results, key=lambda name: results[name]["roc_auc"])
    chosen_pipeline = fitted_pipelines[chosen_model_name]
    chosen_metrics = results[chosen_model_name]
    print(f"\n=== Chosen Model: {chosen_model_name} (ROC-AUC={chosen_metrics['roc_auc']:.3f}) ===")
    print(f"Test-set recall for churned customers: {pct(chosen_metrics['recall'])}")

    # --- save transformed feature matrix (full dataset, using the chosen ---
    # --- pipeline's preprocessor, which was fit only on the training set) ---
    preprocessor = chosen_pipeline.named_steps["preprocessor"]
    transformed = preprocessor.transform(X)
    feature_names = [
        name.split("__", 1)[1] if "__" in name else name
        for name in preprocessor.get_feature_names_out()
    ]
    features_df = pd.DataFrame(transformed, columns=feature_names)
    features_df.insert(0, TRACEABILITY_COLUMN, df[TRACEABILITY_COLUMN].values)
    features_df[TARGET_COLUMN] = y.values
    FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_csv(FEATURES_PATH, index=False)
    print(f"\nTransformed feature matrix written: {FEATURES_PATH.relative_to(PROJECT_ROOT)} "
          f"({features_df.shape[0]} rows x {features_df.shape[1]} columns)")

    # --- save best pipeline ---
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(chosen_pipeline, MODEL_PATH)
    print(f"Model pipeline written: {MODEL_PATH.relative_to(PROJECT_ROOT)}")

    # --- self-check: reload the saved pipeline and confirm it predicts ---
    reloaded = joblib.load(MODEL_PATH)
    sanity_preds = reloaded.predict(X_test.head(5))
    print(f"Model reload sanity check PASSED (sample predictions: {sanity_preds.tolist()})")

    # --- reports ---
    n_duplicate_like_rows = int(X.duplicated().sum())
    write_evaluation_report(
        total_rows=total_rows,
        n_train=len(X_train),
        n_test=len(X_test),
        y=y,
        y_train=y_train,
        y_test=y_test,
        results=results,
        chosen_model_name=chosen_model_name,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        n_duplicate_like_rows=n_duplicate_like_rows,
    )
    print(f"Evaluation report written: {EVAL_REPORT_PATH.relative_to(PROJECT_ROOT)}")

    write_model_card(
        chosen_model_name=chosen_model_name,
        chosen_metrics=chosen_metrics,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        n_train=len(X_train),
        n_test=len(X_test),
        total_rows=total_rows,
        churn_rate=churn_rate,
    )
    print(f"Model card written: {MODEL_CARD_PATH.relative_to(PROJECT_ROOT)}")

    # --- machine-readable metrics ---
    metrics_payload = {
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "total_rows": total_rows,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "overall_churn_rate": churn_rate,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "models": results,
        "chosen_model": chosen_model_name,
        "chosen_model_selection_criterion": "roc_auc",
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2))
    with METRICS_PATH.open() as f:
        json.load(f)  # validate the file is well-formed JSON
    print(f"Metrics JSON written and validated: {METRICS_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
