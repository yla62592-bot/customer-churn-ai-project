"""Exploratory Data Analysis for the cleaned Telco Customer Churn dataset.

Reads data/processed/clean_data.csv (read-only) and validates it against
artifacts/dataset_contract.json, computes churn statistics and churn
relationships with key variables, renders charts to artifacts/charts/, and
writes a self-contained HTML report (artifacts/eda_report.html) plus a
business insights document (artifacts/insights.md).

No categorical encoding and no model training happen here. row_id is
excluded from every statistical calculation.
"""

import base64
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "clean_data.csv"
CONTRACT_PATH = PROJECT_ROOT / "artifacts" / "dataset_contract.json"
CHARTS_DIR = PROJECT_ROOT / "artifacts" / "charts"
HTML_REPORT_PATH = PROJECT_ROOT / "artifacts" / "eda_report.html"
INSIGHTS_PATH = PROJECT_ROOT / "artifacts" / "insights.md"

TRACEABILITY_COLUMN = "row_id"
TARGET_COLUMN = "Churn"
CHURNED_VALUE = "Yes"

CATEGORICAL_RELATIONSHIP_COLUMNS = [
    "Contract",
    "InternetService",
    "PaymentMethod",
    "TechSupport",
    "OnlineSecurity",
    "SeniorCitizen",
    "Partner",
    "Dependents",
]
NUMERIC_RELATIONSHIP_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]

sns.set_theme(style="whitegrid")
PALETTE = {"Yes": "#d62728", "No": "#1f77b4"}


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


# ------------------------------------------------------------------ stats --

def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def churn_rate_by(df: pd.DataFrame, column: str) -> pd.Series:
    rates = df.groupby(column, observed=True)[TARGET_COLUMN].apply(
        lambda s: (s == CHURNED_VALUE).mean()
    )
    return rates.sort_values(ascending=False)


def numeric_stats_by_churn(df: pd.DataFrame, column: str) -> pd.DataFrame:
    return df.groupby(TARGET_COLUMN, observed=True)[column].agg(["mean", "median", "std", "min", "max"])


# ------------------------------------------------------------------ charts --

def save_chart(fig: plt.Figure, filename: str) -> Path:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    path = CHARTS_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def chart_churn_distribution(df: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(6, 5))
    counts = df[TARGET_COLUMN].value_counts()
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette=PALETTE, legend=False, ax=ax)
    for i, v in enumerate(counts.values):
        ax.text(i, v + 30, f"{v}\n({v / len(df):.1%})", ha="center")
    ax.set_title("Churn Distribution")
    ax.set_xlabel("Churn")
    ax.set_ylabel("Number of Customers")
    return save_chart(fig, "01_churn_distribution.png")


def chart_churn_rate_by_category(df: pd.DataFrame, column: str, filename: str, title: str) -> Path:
    rates = churn_rate_by(df, column)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(x=rates.index.astype(str), y=rates.values, hue=rates.index.astype(str), palette="Reds_r", legend=False, ax=ax)
    for i, v in enumerate(rates.values):
        ax.text(i, v + 0.01, pct(v), ha="center")
    ax.set_title(title)
    ax.set_xlabel(column)
    ax.set_ylabel("Churn Rate")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.tick_params(axis="x", rotation=25)
    return save_chart(fig, filename)


def chart_numeric_by_churn(df: pd.DataFrame, column: str, filename: str, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.boxplot(x=TARGET_COLUMN, y=column, data=df, hue=TARGET_COLUMN, palette=PALETTE, legend=False, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Churn")
    ax.set_ylabel(column)
    return save_chart(fig, filename)


def chart_correlation_heatmap(df: pd.DataFrame, numeric_cols: list[str]) -> Path:
    fig, ax = plt.subplots(figsize=(6, 5))
    corr = df[numeric_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation Heatmap (Numeric Columns)")
    return save_chart(fig, "09_correlation_heatmap.png")


def image_to_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


# -------------------------------------------------------------- html report --

def series_to_pct_table(series: pd.Series, value_name: str) -> str:
    frame = series.rename(value_name).reset_index()
    frame[value_name] = frame[value_name].map(pct)
    return frame.to_html(index=False, classes="table", border=0)


def build_html_report(
    df: pd.DataFrame,
    total_customers: int,
    churn_count: int,
    churn_rate: float,
    numeric_summary: pd.DataFrame,
    categorical_distributions: dict[str, pd.Series],
    categorical_relationship_rates: dict[str, pd.Series],
    numeric_relationship_stats: dict[str, pd.DataFrame],
    chart_paths: dict[str, Path],
) -> str:
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    charts_html = ""
    for title, path in chart_paths.items():
        b64 = image_to_base64(path)
        charts_html += f"""
        <div class="chart-card">
          <h3>{title}</h3>
          <img src="data:image/png;base64,{b64}" alt="{title}">
        </div>
        """

    cat_dist_html = ""
    for col, series in categorical_distributions.items():
        cat_dist_html += f"<h4>{col}</h4>" + series_to_pct_table(series, "share")

    cat_rel_html = ""
    for col, series in categorical_relationship_rates.items():
        cat_rel_html += f"<h4>Churn rate by {col}</h4>" + series_to_pct_table(series, "churn_rate")

    num_rel_html = ""
    for col, table in numeric_relationship_stats.items():
        num_rel_html += f"<h4>{col} by Churn</h4>" + table.round(2).to_html(classes="table", border=0)

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Telco Customer Churn — EDA Report</title>
<style>
  body {{ font-family: -apple-system, Segoe UI, Roboto, Arial, sans-serif; margin: 0; padding: 0 0 60px 0;
         background: #f7f7f9; color: #1a1a1a; }}
  header {{ background: #1f2937; color: white; padding: 32px 40px; }}
  header h1 {{ margin: 0 0 8px 0; font-size: 26px; }}
  header p {{ margin: 0; color: #cbd5e1; font-size: 14px; }}
  main {{ max-width: 1100px; margin: 0 auto; padding: 0 40px; }}
  section {{ background: white; border-radius: 10px; padding: 24px 28px; margin-top: 24px;
             box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
  section h2 {{ margin-top: 0; border-bottom: 2px solid #e5e7eb; padding-bottom: 8px; }}
  .stat-row {{ display: flex; gap: 24px; flex-wrap: wrap; }}
  .stat-card {{ background: #f1f5f9; border-radius: 8px; padding: 16px 20px; min-width: 180px; }}
  .stat-card .value {{ font-size: 28px; font-weight: 700; color: #1f2937; }}
  .stat-card .label {{ font-size: 13px; color: #64748b; }}
  table.table {{ border-collapse: collapse; width: 100%; margin-bottom: 20px; font-size: 13px; }}
  table.table th, table.table td {{ border: 1px solid #e5e7eb; padding: 6px 10px; text-align: left; }}
  table.table th {{ background: #f1f5f9; }}
  .chart-grid {{ display: flex; flex-wrap: wrap; gap: 20px; }}
  .chart-card {{ flex: 1 1 460px; }}
  .chart-card img {{ max-width: 100%; border-radius: 6px; border: 1px solid #e5e7eb; }}
  .chart-card h3 {{ font-size: 14px; color: #374151; margin: 0 0 6px 0; }}
</style>
</head>
<body>
<header>
  <h1>Telco Customer Churn — Exploratory Data Analysis</h1>
  <p>Generated {generated_at} · Source: data/processed/clean_data.csv · {total_customers} customers</p>
</header>
<main>

<section>
  <h2>Target Overview</h2>
  <div class="stat-row">
    <div class="stat-card"><div class="value">{total_customers}</div><div class="label">Total Customers</div></div>
    <div class="stat-card"><div class="value">{churn_count}</div><div class="label">Churned Customers</div></div>
    <div class="stat-card"><div class="value">{pct(churn_rate)}</div><div class="label">Overall Churn Rate</div></div>
  </div>
</section>

<section>
  <h2>Numeric Summary Statistics</h2>
  {numeric_summary.round(2).to_html(classes="table", border=0)}
</section>

<section>
  <h2>Categorical Value Distributions</h2>
  {cat_dist_html}
</section>

<section>
  <h2>Churn Rate by Categorical Variable</h2>
  {cat_rel_html}
</section>

<section>
  <h2>Numeric Variables by Churn Status</h2>
  {num_rel_html}
</section>

<section>
  <h2>Charts</h2>
  <div class="chart-grid">
    {charts_html}
  </div>
</section>

</main>
</body>
</html>
"""


# ----------------------------------------------------------------- insights --

def build_insights_md(
    total_customers: int,
    churn_count: int,
    churn_rate: float,
    churn_by_contract: pd.Series,
    churn_by_internet: pd.Series,
    churn_by_payment: pd.Series,
    churn_by_techsupport: pd.Series,
    churn_by_onlinesecurity: pd.Series,
    churn_by_senior: pd.Series,
    churn_by_partner: pd.Series,
    churn_by_dependents: pd.Series,
    tenure_by_churn: pd.DataFrame,
    monthly_by_churn: pd.DataFrame,
    total_charges_by_churn: pd.DataFrame,
    n_duplicate_like_rows: int,
) -> str:
    lines = []
    lines.append("# Business Insights — Telco Customer Churn")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append("")
    lines.append(
        f"Out of **{total_customers}** customers in the cleaned dataset, **{churn_count}** have "
        f"churned, for an overall churn rate of **{pct(churn_rate)}**. Churn concentrates strongly "
        "among customers with month-to-month contracts, short tenure, and no add-on protection "
        "services (tech support, online security), while customers on longer contracts with more "
        "add-ons churn far less. These patterns are consistent, evidence-based, and calculated "
        "directly from the cleaned dataset below."
    )
    lines.append("")

    lines.append("## Overall Churn Rate")
    lines.append("")
    lines.append(f"- Total customers: **{total_customers}**")
    lines.append(f"- Churned customers: **{churn_count}**")
    lines.append(f"- Overall churn rate: **{pct(churn_rate)}**")
    lines.append("")

    lines.append("## Business Insights")
    lines.append("")

    contract_max_label, contract_max_val = churn_by_contract.idxmax(), churn_by_contract.max()
    contract_min_label, contract_min_val = churn_by_contract.idxmin(), churn_by_contract.min()
    lines.append(
        f"1. **Contract type is the strongest churn driver observed.** Customers on "
        f"'{contract_max_label}' contracts churn at **{pct(contract_max_val)}**, compared to just "
        f"**{pct(contract_min_val)}** for '{contract_min_label}' contracts — a "
        f"{pct(contract_max_val - contract_min_val)} gap."
    )

    tenure_yes = tenure_by_churn.loc["Yes", "mean"]
    tenure_no = tenure_by_churn.loc["No", "mean"]
    lines.append(
        f"2. **Churn concentrates early in the customer lifecycle.** Churned customers have an "
        f"average tenure of **{tenure_yes:.1f} months**, versus **{tenure_no:.1f} months** for "
        f"retained customers — churned customers leave roughly "
        f"{(1 - tenure_yes / tenure_no):.0%} earlier on average."
    )

    ts_yes, ts_no = churn_by_techsupport.get("No", None), churn_by_techsupport.get("Yes", None)
    ts_gap = abs((ts_yes or 0) - (ts_no or 0))
    lines.append(
        f"3. **Lack of tech support correlates with higher churn.** Customers without tech support "
        f"churn at **{pct(churn_by_techsupport.get('No', 0))}**, compared to "
        f"**{pct(churn_by_techsupport.get('Yes', 0))}** for those with it — a "
        f"{pct(ts_gap)} gap."
    )

    os_gap = abs(churn_by_onlinesecurity.get("No", 0) - churn_by_onlinesecurity.get("Yes", 0))
    lines.append(
        f"4. **Lack of online security correlates with higher churn.** Customers without online "
        f"security churn at **{pct(churn_by_onlinesecurity.get('No', 0))}**, compared to "
        f"**{pct(churn_by_onlinesecurity.get('Yes', 0))}** for those with it — a "
        f"{pct(os_gap)} gap."
    )

    internet_max_label, internet_max_val = churn_by_internet.idxmax(), churn_by_internet.max()
    internet_min_label, internet_min_val = churn_by_internet.idxmin(), churn_by_internet.min()
    lines.append(
        f"5. **Internet service type is associated with different churn levels.** "
        f"'{internet_max_label}' customers churn at **{pct(internet_max_val)}**, the highest of any "
        f"internet service group, compared to **{pct(internet_min_val)}** for '{internet_min_label}'."
    )

    monthly_yes = monthly_by_churn.loc["Yes", "mean"]
    monthly_no = monthly_by_churn.loc["No", "mean"]
    lines.append(
        f"6. **Churned customers pay more per month on average.** Average monthly charges are "
        f"**${monthly_yes:.2f}** for churned customers versus **${monthly_no:.2f}** for retained "
        f"customers, a difference of **${monthly_yes - monthly_no:.2f}/month**."
    )

    payment_max_label, payment_max_val = churn_by_payment.idxmax(), churn_by_payment.max()
    payment_min_label, payment_min_val = churn_by_payment.idxmin(), churn_by_payment.min()
    lines.append(
        f"7. **Payment method correlates with churn.** '{payment_max_label}' has the highest churn "
        f"rate at **{pct(payment_max_val)}**, compared to **{pct(payment_min_val)}** for "
        f"'{payment_min_label}'."
    )

    senior_gap = abs(churn_by_senior.get(1, 0) - churn_by_senior.get(0, 0))
    lines.append(
        f"8. **Senior citizens churn at a higher rate.** Senior citizens churn at "
        f"**{pct(churn_by_senior.get(1, 0))}**, compared to **{pct(churn_by_senior.get(0, 0))}** for "
        f"non-senior customers — a {pct(senior_gap)} gap."
    )

    partner_gap = abs(churn_by_partner.get("No", 0) - churn_by_partner.get("Yes", 0))
    dependents_gap = abs(churn_by_dependents.get("No", 0) - churn_by_dependents.get("Yes", 0))
    lines.append(
        f"9. **Customers without a partner or dependents churn more.** Customers without a partner "
        f"churn at **{pct(churn_by_partner.get('No', 0))}** vs **{pct(churn_by_partner.get('Yes', 0))}** "
        f"with a partner ({pct(partner_gap)} gap); customers without dependents churn at "
        f"**{pct(churn_by_dependents.get('No', 0))}** vs **{pct(churn_by_dependents.get('Yes', 0))}** "
        f"with dependents ({pct(dependents_gap)} gap)."
    )
    lines.append("")

    lines.append("## Recommended Business Actions")
    lines.append("")
    lines.append(
        f"1. **Target month-to-month customers with retention offers or contract upgrade incentives** "
        f"(e.g., discounted pricing for switching to a one- or two-year contract), given the "
        f"{pct(contract_max_val - contract_min_val)} churn-rate gap between contract types."
    )
    lines.append(
        f"2. **Promote or bundle tech support and online security add-ons**, particularly for "
        f"customers currently without them, given churn gaps of {pct(ts_gap)} and {pct(os_gap)} "
        f"respectively."
    )
    lines.append(
        f"3. **Strengthen early-lifecycle engagement (first {tenure_yes:.0f} months)**, such as "
        f"proactive onboarding check-ins or first-year loyalty incentives, since churned customers "
        f"leave after an average of only {tenure_yes:.1f} months."
    )
    lines.append(
        f"4. **Review pricing and value perception for '{internet_max_label}' internet customers and "
        f"'{payment_max_label}' payers**, the segments with the highest observed churn rates "
        f"({pct(internet_max_val)} and {pct(payment_max_val)} respectively)."
    )
    lines.append("")

    lines.append("## Data Limitations")
    lines.append("")
    lines.append(
        "- This is a **cross-sectional snapshot**, not a time series — it cannot show whether churn "
        "rates are rising, falling, or stable over time."
    )
    lines.append(
        f"- After removing the `customerID` identifier, **{n_duplicate_like_rows} rows** are exact "
        "duplicates of other rows across all remaining columns. They were kept as distinct customers "
        "per the dataset contract, but if any are true data-entry duplicates, churn-rate estimates "
        "could be marginally skewed."
    )
    lines.append(
        "- No information is available on **when** each customer signed up, external market "
        "conditions, competitor activity, or customer service interactions — all of which likely "
        "influence churn but aren't captured here."
    )
    lines.append(
        "- The dataset represents one snapshot from one telecom provider; findings may not "
        "generalize to other companies, regions, or time periods."
    )
    lines.append("")

    lines.append("## Correlation vs. Causation")
    lines.append("")
    lines.append(
        "All relationships above are **correlations observed in historical data**, not proven causes "
        "of churn. For example, customers without tech support churn more, but this does not prove "
        "that adding tech support *causes* customers to stay — it may instead reflect that "
        "price-sensitive or less-engaged customers are both less likely to buy add-ons **and** more "
        "likely to churn for unrelated reasons (a confounding variable). Recommended actions above "
        "should be treated as hypotheses to validate (e.g., via A/B tests or controlled retention "
        "campaigns), not guaranteed fixes."
    )
    lines.append("")

    return "\n".join(lines)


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
        print("\nAborting EDA: cleaned dataset does not satisfy the dataset contract.")
        return
    print("Validation PASSED: dataset matches artifacts/dataset_contract.json")

    # row_id is excluded from every statistical calculation from this point on.
    analysis_df = df.drop(columns=[TRACEABILITY_COLUMN])

    total_customers = len(analysis_df)
    churn_count = int((analysis_df[TARGET_COLUMN] == CHURNED_VALUE).sum())
    churn_rate = churn_count / total_customers

    print("\n=== Target Overview ===")
    print(f"Total customers: {total_customers}")
    print(f"Churned customers: {churn_count}")
    print(f"Churn rate: {pct(churn_rate)}")

    numeric_cols = analysis_df.select_dtypes(include="number").columns.tolist()
    categorical_cols = [
        c for c in analysis_df.columns
        if c != TARGET_COLUMN
        and (pd.api.types.is_object_dtype(analysis_df[c]) or pd.api.types.is_string_dtype(analysis_df[c]))
    ]

    numeric_summary = analysis_df[numeric_cols].describe()

    categorical_distributions = {
        col: analysis_df[col].value_counts(normalize=True).sort_values(ascending=False)
        for col in categorical_cols
    }

    print("\n=== Numeric Summary ===")
    print(numeric_summary)

    # --- churn relationships ---
    categorical_relationship_rates = {
        col: churn_rate_by(analysis_df, col) for col in CATEGORICAL_RELATIONSHIP_COLUMNS
    }
    numeric_relationship_stats = {
        col: numeric_stats_by_churn(analysis_df, col) for col in NUMERIC_RELATIONSHIP_COLUMNS
    }

    print("\n=== Churn Rate by Contract ===")
    print(categorical_relationship_rates["Contract"])

    # --- charts ---
    print("\n=== Generating Charts ===")
    chart_paths = {}
    chart_paths["Churn Distribution"] = chart_churn_distribution(analysis_df)
    chart_paths["Churn Rate by Contract Type"] = chart_churn_rate_by_category(
        analysis_df, "Contract", "02_churn_rate_by_contract.png", "Churn Rate by Contract Type"
    )
    chart_paths["Churn Rate by Internet Service"] = chart_churn_rate_by_category(
        analysis_df, "InternetService", "03_churn_rate_by_internet_service.png", "Churn Rate by Internet Service"
    )
    chart_paths["Churn Rate by Payment Method"] = chart_churn_rate_by_category(
        analysis_df, "PaymentMethod", "04_churn_rate_by_payment_method.png", "Churn Rate by Payment Method"
    )
    chart_paths["Monthly Charges by Churn Status"] = chart_numeric_by_churn(
        analysis_df, "MonthlyCharges", "05_monthly_charges_by_churn.png", "Monthly Charges by Churn Status"
    )
    chart_paths["Tenure by Churn Status"] = chart_numeric_by_churn(
        analysis_df, "tenure", "06_tenure_by_churn.png", "Tenure by Churn Status"
    )
    chart_paths["Churn Rate by Tech Support"] = chart_churn_rate_by_category(
        analysis_df, "TechSupport", "07_churn_rate_by_tech_support.png", "Churn Rate by Tech Support"
    )
    chart_paths["Churn Rate by Online Security"] = chart_churn_rate_by_category(
        analysis_df, "OnlineSecurity", "08_churn_rate_by_online_security.png", "Churn Rate by Online Security"
    )
    chart_paths["Correlation Heatmap (Numeric Columns)"] = chart_correlation_heatmap(analysis_df, numeric_cols)

    for name, path in chart_paths.items():
        print(f"  Saved: {path.relative_to(PROJECT_ROOT)}")

    # --- HTML report ---
    html = build_html_report(
        df=analysis_df,
        total_customers=total_customers,
        churn_count=churn_count,
        churn_rate=churn_rate,
        numeric_summary=numeric_summary,
        categorical_distributions=categorical_distributions,
        categorical_relationship_rates=categorical_relationship_rates,
        numeric_relationship_stats=numeric_relationship_stats,
        chart_paths=chart_paths,
    )
    HTML_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    HTML_REPORT_PATH.write_text(html)
    print(f"\nHTML report written: {HTML_REPORT_PATH.relative_to(PROJECT_ROOT)}")

    # --- duplicate-like rows (for insights/limitations, mirrors clean_dataset.py check) ---
    n_duplicate_like_rows = int(analysis_df.duplicated().sum())

    # --- insights.md ---
    insights_md = build_insights_md(
        total_customers=total_customers,
        churn_count=churn_count,
        churn_rate=churn_rate,
        churn_by_contract=categorical_relationship_rates["Contract"],
        churn_by_internet=categorical_relationship_rates["InternetService"],
        churn_by_payment=categorical_relationship_rates["PaymentMethod"],
        churn_by_techsupport=categorical_relationship_rates["TechSupport"],
        churn_by_onlinesecurity=categorical_relationship_rates["OnlineSecurity"],
        churn_by_senior=categorical_relationship_rates["SeniorCitizen"],
        churn_by_partner=categorical_relationship_rates["Partner"],
        churn_by_dependents=categorical_relationship_rates["Dependents"],
        tenure_by_churn=numeric_relationship_stats["tenure"],
        monthly_by_churn=numeric_relationship_stats["MonthlyCharges"],
        total_charges_by_churn=numeric_relationship_stats["TotalCharges"],
        n_duplicate_like_rows=n_duplicate_like_rows,
    )
    INSIGHTS_PATH.write_text(insights_md)
    print(f"Insights written: {INSIGHTS_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
