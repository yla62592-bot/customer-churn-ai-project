"""Read-only inspection of data/raw/customer_churn.csv. Does not modify the dataset."""

from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "customer_churn.csv"

# Column names commonly used for the churn label across public churn datasets.
LIKELY_TARGET_NAMES = {
    "churn",
    "churned",
    "is_churn",
    "customer_churn",
    "exited",
    "attrition",
    "attrition_flag",
    "target",
}


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Dataset at {path} is empty.") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Dataset at {path} is not a valid CSV file.") from exc


def find_likely_target_column(df: pd.DataFrame) -> str | None:
    for column in df.columns:
        if column.strip().lower() in LIKELY_TARGET_NAMES:
            return column
    return None


def inspect(df: pd.DataFrame) -> None:
    print("\n=== Shape ===")
    print(f"{df.shape[0]} rows x {df.shape[1]} columns")

    print("\n=== Column Names ===")
    print(list(df.columns))

    print("\n=== First 5 Rows ===")
    print(df.head())

    print("\n=== Data Types ===")
    print(df.dtypes)

    print("\n=== Missing Values Per Column ===")
    print(df.isnull().sum())

    print("\n=== Duplicate Rows ===")
    print(df.duplicated().sum())

    print("\n=== Columns With <= 10 Unique Values ===")
    low_cardinality_cols = [col for col in df.columns if df[col].nunique(dropna=True) <= 10]
    if not low_cardinality_cols:
        print("None")
    else:
        for col in low_cardinality_cols:
            print(f"{col}: {sorted(df[col].dropna().unique().tolist(), key=str)}")

    print("\n=== Likely Target Column ===")
    target = find_likely_target_column(df)
    if target:
        print(f"Found likely churn target column: '{target}'")
    else:
        print("No obvious churn target column found (checked names like 'churn', 'exited', 'attrition', ...).")


def main() -> None:
    try:
        df = load_dataset(DATA_PATH)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}")
        return

    inspect(df)


if __name__ == "__main__":
    main()
