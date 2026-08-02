# Data Cleaning Report — Telco Customer Churn

Source: `data/raw/customer_churn.csv` (never modified)
Output: `data/processed/clean_data.csv`, `data/processed/customer_ids.csv`

## Original Dataset Shape
- Rows: 7043
- Columns: 21
- Duplicate rows (raw): 0

## Cleaning Operations Performed

1. **Whitespace stripping** — leading/trailing whitespace stripped from all string (object) columns.
2. **Blank-to-missing normalization** — empty strings and whitespace-only strings converted to missing values (`NaN`), across all string columns.
3. **`TotalCharges` numeric conversion** — converted from string to numeric via `pd.to_numeric(..., errors='coerce')`. Affected rows: **11**.
4. **Investigation of missing `TotalCharges`** — tenure values among affected rows: `{0: 11}`. All affected rows had `tenure == 0`: **True**.
5. **`TotalCharges` fill** — rows with missing `TotalCharges` and `tenure == 0` filled with `0` (new customers with no billing history yet). Rows filled: **11**.
6. **`customerID` removed from the modeling dataset** — preserved separately in `customer_ids.csv`, joinable back via the shared `row_id` column (0-based row index at time of cleaning).
7. **`Churn` target left as-is** — still `Yes` / `No` strings, not encoded.
8. **No categorical encoding performed.**
9. **No model training performed.**

## Assumptions

- Missing `TotalCharges` values that correspond to `tenure == 0` represent brand-new customers who have not yet been billed, so `0` is a valid, non-imputed true value rather than a guess.
- Row order is preserved end-to-end (no rows dropped or reordered), so `row_id` in `clean_data.csv` and `customer_ids.csv` refer to the same customer.
- Whitespace-only or empty strings anywhere in the raw data represent missing values, not intentional empty categories.

## Final Dataset Shape
- Rows: 7043
- Columns: 21 (includes `row_id`; excludes `customerID`)

## Validation Results

- [x] Row count == 7043: **PASS**
- [x] TotalCharges is numeric: **PASS**
- [x] No missing values remain: **PASS**
- [x] Churn column exists: **PASS**

- [i] Duplicate rows after removing `customerID`: **22** — documented warning, not a validation failure (see below).

### ⚠️ Duplicate Row Finding (Warning, Not a Failure)

After removing `customerID`, **22 rows** are exact duplicates of other rows across every remaining column (same demographics, services, contract, charges, and `Churn` label — just a different `customerID`). The raw dataset has **zero** duplicates when `customerID` is included, since it is a unique identifier; the duplication is only exposed once the identifier is dropped for modeling.

This pipeline treats these as **different customers with coincidentally identical profiles** and does **not** drop them automatically — deduplication is a deliberate, reviewed decision, not something this cleaning pass performs on its own. This is reported as an informational warning rather than a failed validation check.

