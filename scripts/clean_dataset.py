"""First-pass cleaning pipeline for the Telco Customer Churn dataset.

Reads data/raw/customer_churn.csv, performs whitespace/missing-value
normalization and a safe TotalCharges conversion, and writes the result to
data/processed/. The raw CSV is never modified. No categorical encoding and
no model training happen here.
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "customer_churn.csv"
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "clean_data.csv"
CUSTOMER_IDS_PATH = PROJECT_ROOT / "data" / "processed" / "customer_ids.csv"
REPORT_PATH = PROJECT_ROOT / "artifacts" / "cleaning_report.md"


def load_raw(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {path}")
    return pd.read_csv(path)


def strip_and_blank_to_na(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace on all string columns; turn empty/whitespace-only into NaN."""
    df = df.copy()
    string_cols = [
        col for col in df.columns
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col])
    ]
    for col in string_cols:
        df[col] = df[col].str.strip()
        df[col] = df[col].replace("", pd.NA)
    return df


def main() -> None:
    try:
        raw_df = load_raw(RAW_PATH)
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return

    original_shape = raw_df.shape
    original_duplicates = int(raw_df.duplicated().sum())

    print("=== BEFORE ===")
    print(f"Shape: {original_shape[0]} rows x {original_shape[1]} columns")
    print(f"Duplicate rows: {original_duplicates}")
    print(f"Missing values (raw, pre-normalization): {int(raw_df.isnull().sum().sum())}")

    df = strip_and_blank_to_na(raw_df)

    # --- TotalCharges: safe numeric conversion ---
    total_charges_before = df["TotalCharges"].copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    invalid_total_charges_mask = df["TotalCharges"].isnull()
    n_invalid_total_charges = int(invalid_total_charges_mask.sum())

    print("\n=== TotalCharges Conversion ===")
    print(f"Invalid/missing TotalCharges values found: {n_invalid_total_charges}")

    # --- Investigate rows with missing TotalCharges ---
    missing_total_charges_rows = df.loc[invalid_total_charges_mask]
    if n_invalid_total_charges > 0:
        tenure_value_counts = missing_total_charges_rows["tenure"].value_counts().to_dict()
        all_zero_tenure = bool((missing_total_charges_rows["tenure"] == 0).all())
        print(f"Tenure values among affected rows: {tenure_value_counts}")
        print(f"All affected rows have tenure == 0: {all_zero_tenure}")
    else:
        tenure_value_counts = {}
        all_zero_tenure = True
        print("No affected rows to investigate.")

    # --- Fill TotalCharges with 0 only where tenure == 0 ---
    zero_tenure_missing_mask = invalid_total_charges_mask & (df["tenure"] == 0)
    n_filled = int(zero_tenure_missing_mask.sum())
    df.loc[zero_tenure_missing_mask, "TotalCharges"] = 0

    remaining_missing_total_charges = int(df["TotalCharges"].isnull().sum())
    print(f"Rows filled with TotalCharges = 0 (tenure == 0): {n_filled}")
    if remaining_missing_total_charges > 0:
        print(
            f"WARNING: {remaining_missing_total_charges} TotalCharges values are still "
            "missing and do not correspond to tenure == 0. Manual review needed."
        )

    # --- Separate customerID for traceability, remove from modeling dataset ---
    customer_ids = df[["customerID"]].reset_index(drop=True)
    customer_ids.insert(0, "row_id", range(len(customer_ids)))

    modeling_df = df.drop(columns=["customerID"]).reset_index(drop=True)
    modeling_df.insert(0, "row_id", range(len(modeling_df)))

    # --- Validation ---
    final_shape = modeling_df.shape
    row_count_ok = final_shape[0] == 7043
    total_charges_numeric_ok = pd.api.types.is_numeric_dtype(modeling_df["TotalCharges"])
    no_missing_ok = int(modeling_df.isnull().sum().sum()) == 0
    churn_exists_ok = "Churn" in modeling_df.columns

    n_duplicates_final = int(modeling_df.drop(columns=["row_id"]).duplicated().sum())

    # Duplicate rows (after removing customerID) are a documented, expected
    # data characteristic — not a validation failure. Different customers can
    # legitimately share identical profiles across the remaining columns.
    # See the "Duplicate Row Finding" note below; rows are never auto-removed.
    validation_results = {
        "Row count == 7043": row_count_ok,
        "TotalCharges is numeric": total_charges_numeric_ok,
        "No missing values remain": no_missing_ok,
        "Churn column exists": churn_exists_ok,
    }

    print("\n=== AFTER ===")
    print(f"Shape: {final_shape[0]} rows x {final_shape[1]} columns")
    print(f"Duplicate rows (post customerID removal): {n_duplicates_final}")
    print(f"Missing values (final): {int(modeling_df.isnull().sum().sum())}")

    print("\n=== Validation Results ===")
    for check, passed in validation_results.items():
        print(f"[{'PASS' if passed else 'FAIL'}] {check}")

    if n_duplicates_final > 0:
        print(
            f"\n[WARNING] {n_duplicates_final} rows are duplicated once `customerID` is "
            "removed. These are treated as distinct customers with coincidentally identical "
            "profiles and are NOT removed automatically. See artifacts/cleaning_report.md."
        )

    # --- Save outputs ---
    CLEAN_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    modeling_df.to_csv(CLEAN_DATA_PATH, index=False)
    customer_ids.to_csv(CUSTOMER_IDS_PATH, index=False)

    print("\n=== Files Written ===")
    print(f"{CLEAN_DATA_PATH}")
    print(f"{CUSTOMER_IDS_PATH}")

    # --- Write cleaning report ---
    write_report(
        original_shape=original_shape,
        original_duplicates=original_duplicates,
        n_invalid_total_charges=n_invalid_total_charges,
        tenure_value_counts=tenure_value_counts,
        all_zero_tenure=all_zero_tenure,
        n_filled=n_filled,
        remaining_missing_total_charges=remaining_missing_total_charges,
        final_shape=final_shape,
        validation_results=validation_results,
        n_duplicates_final=n_duplicates_final,
    )
    print(f"{REPORT_PATH}")


def write_report(
    *,
    original_shape,
    original_duplicates,
    n_invalid_total_charges,
    tenure_value_counts,
    all_zero_tenure,
    n_filled,
    remaining_missing_total_charges,
    final_shape,
    validation_results,
    n_duplicates_final,
) -> None:
    lines = []
    lines.append("# Data Cleaning Report — Telco Customer Churn")
    lines.append("")
    lines.append("Source: `data/raw/customer_churn.csv` (never modified)")
    lines.append("Output: `data/processed/clean_data.csv`, `data/processed/customer_ids.csv`")
    lines.append("")

    lines.append("## Original Dataset Shape")
    lines.append(f"- Rows: {original_shape[0]}")
    lines.append(f"- Columns: {original_shape[1]}")
    lines.append(f"- Duplicate rows (raw): {original_duplicates}")
    lines.append("")

    lines.append("## Cleaning Operations Performed")
    lines.append("")
    lines.append("1. **Whitespace stripping** — leading/trailing whitespace stripped from all string (object) columns.")
    lines.append("2. **Blank-to-missing normalization** — empty strings and whitespace-only strings converted to missing values (`NaN`), across all string columns.")
    lines.append(
        f"3. **`TotalCharges` numeric conversion** — converted from string to numeric via `pd.to_numeric(..., errors='coerce')`. "
        f"Affected rows: **{n_invalid_total_charges}**."
    )
    lines.append(
        f"4. **Investigation of missing `TotalCharges`** — tenure values among affected rows: `{tenure_value_counts}`. "
        f"All affected rows had `tenure == 0`: **{all_zero_tenure}**."
    )
    lines.append(
        f"5. **`TotalCharges` fill** — rows with missing `TotalCharges` and `tenure == 0` filled with `0` "
        f"(new customers with no billing history yet). Rows filled: **{n_filled}**."
    )
    if remaining_missing_total_charges > 0:
        lines.append(
            f"   - ⚠️ **{remaining_missing_total_charges} rows still have missing `TotalCharges` and do NOT have `tenure == 0`.** "
            "These were left unresolved by this pipeline and require manual review before modeling."
        )
    lines.append(
        "6. **`customerID` removed from the modeling dataset** — preserved separately in `customer_ids.csv`, "
        "joinable back via the shared `row_id` column (0-based row index at time of cleaning)."
    )
    lines.append("7. **`Churn` target left as-is** — still `Yes` / `No` strings, not encoded.")
    lines.append("8. **No categorical encoding performed.**")
    lines.append("9. **No model training performed.**")
    lines.append("")

    lines.append("## Assumptions")
    lines.append("")
    lines.append(
        "- Missing `TotalCharges` values that correspond to `tenure == 0` represent brand-new customers "
        "who have not yet been billed, so `0` is a valid, non-imputed true value rather than a guess."
    )
    lines.append(
        "- Row order is preserved end-to-end (no rows dropped or reordered), so `row_id` in `clean_data.csv` "
        "and `customer_ids.csv` refer to the same customer."
    )
    lines.append(
        "- Whitespace-only or empty strings anywhere in the raw data represent missing values, not intentional empty categories."
    )
    lines.append("")

    lines.append("## Final Dataset Shape")
    lines.append(f"- Rows: {final_shape[0]}")
    lines.append(f"- Columns: {final_shape[1]} (includes `row_id`; excludes `customerID`)")
    lines.append("")

    lines.append("## Validation Results")
    lines.append("")
    for check, passed in validation_results.items():
        lines.append(f"- [{'x' if passed else ' '}] {check}: **{'PASS' if passed else 'FAIL'}**")
    lines.append("")
    lines.append(
        f"- [i] Duplicate rows after removing `customerID`: **{n_duplicates_final}** "
        "— documented warning, not a validation failure (see below)."
    )
    lines.append("")

    if n_duplicates_final > 0:
        lines.append("### ⚠️ Duplicate Row Finding (Warning, Not a Failure)")
        lines.append("")
        lines.append(
            f"After removing `customerID`, **{n_duplicates_final} rows** are exact duplicates of other "
            "rows across every remaining column (same demographics, services, contract, charges, and "
            "`Churn` label — just a different `customerID`). The raw dataset has **zero** duplicates "
            "when `customerID` is included, since it is a unique identifier; the duplication is only "
            "exposed once the identifier is dropped for modeling."
        )
        lines.append("")
        lines.append(
            "This pipeline treats these as **different customers with coincidentally identical "
            "profiles** and does **not** drop them automatically — deduplication is a deliberate, "
            "reviewed decision, not something this cleaning pass performs on its own. This is "
            "reported as an informational warning rather than a failed validation check."
        )
        lines.append("")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
