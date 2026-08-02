# Telco Customer Churn AI

A final course project that predicts telecom customer churn using an automated,
multi-agent **CrewAI** pipeline (data cleaning → EDA → feature engineering →
model training → validation), all reused live by a **Streamlit** dashboard.

## Business Problem

Telecom providers lose recurring revenue every time a customer cancels
service ("churns"). Acquiring a new customer is typically far more expensive
than retaining an existing one, so a retention team's ability to identify
*which* customers are at risk — and *why* — directly affects the bottom
line. This project builds a decision-support system that:

1. Cleans and validates raw customer records against a formal data contract.
2. Surfaces evidence-based business insights about *why* customers churn.
3. Trains and compares churn-prediction models, selecting the best one by
   ROC-AUC.
4. Exposes live predictions and all of the above through a single dashboard,
   so a retention team can look up a customer's risk and get a
   recommended action — without needing to read code or notebooks.

## Executive Summary

Working from the public Telco Customer Churn dataset (7,043 customers, 21
raw columns), the pipeline found an overall churn rate of **26.5%**
(1,869 churned / 5,174 retained). The strongest observed driver is
**contract type**: month-to-month customers churn at 42.7% versus just 2.8%
for two-year contracts. Short tenure, missing tech-support/online-security
add-ons, fiber-optic internet, and electronic-check payments are also
strongly associated with higher churn.

A **Logistic Regression** classifier, chosen over a Random Forest by
ROC-AUC (**0.842** vs. 0.819), correctly ranks churn risk with **80.6%**
accuracy and **55.9%** recall on churners. Every step — cleaning, EDA,
feature engineering, training, and the handoff between stages — is executed
and validated by dedicated CrewAI agents, orchestrated by a CrewAI Flow, and
the results are reused (never recomputed or invented) by the Streamlit app.

## Architecture Overview

```mermaid
flowchart LR
    subgraph Analyst["Data Analyst Crew"]
        A1[Inspect raw data] --> A2[Clean data]
        A2 --> A3[Create + validate<br/>dataset contract]
        A3 --> A4[Run EDA]
    end

    subgraph Scientist["Data Scientist Crew"]
        S1[Validate modeling inputs] --> S2[Train + compare models]
        S2 --> S3[Validate features<br/>+ prevent leakage]
        S3 --> S4[Validate metrics<br/>+ load model]
    end

    Raw[("data/raw/<br/>customer_churn.csv")] --> Analyst
    Analyst -- "Handoff validation" --> Scientist
    Analyst --> Artifacts[("artifacts/ &<br/>data/processed/")]
    Scientist --> Artifacts
    Artifacts --> App["Streamlit Dashboard<br/>(app/streamlit_app.py)"]
    Flow["CrewAI Flow<br/>(flow/pipeline_flow.py)"] -.orchestrates.-> Analyst
    Flow -.orchestrates.-> Scientist
```

Four layers, each reusing the layer below it rather than duplicating logic:

1. **Pipeline scripts** (`scripts/`) — the actual, standalone, validated
   logic: inspect, clean, build the dataset contract, run EDA, train models.
2. **CrewAI Crews** (`crews/analyst_crew/`, `crews/scientist_crew/`) — agents
   whose *tools* call the scripts above via subprocess and verify the
   artifacts they produce. No cleaning/EDA/training logic is duplicated in
   agent prompts or tools.
3. **CrewAI Flow** (`flow/`) — coordinates both crews end-to-end, validating
   the Analyst → Scientist handoff and the final outputs.
4. **Streamlit app** (`app/`) — reads the already-computed artifacts to
   power the dashboard and live predictions. It never retrains the model or
   modifies any dataset.

## Data Analyst Crew

Location: `crews/analyst_crew/` · Runner: `scripts/run_analyst_crew.py`

| Agent | Role | Tools |
|---|---|---|
| **Data Quality Agent** | Inspects and cleans the raw dataset; never modifies the raw CSV directly | `Inspect Raw Dataset`, `Clean Dataset` |
| **Data Contract Agent** | Generates the dataset contract and confirms the cleaned dataset satisfies it | `Create Dataset Contract`, `Validate Cleaned Dataset Against Contract` |
| **Business Insights Agent** | Runs EDA and reports only values calculated from the dataset | `Run EDA`, `Validate Analyst Outputs` |

**Tasks (sequential):** `inspect_and_clean_task` → `create_and_validate_contract_task`
→ `run_eda_task` → `final_validation_task`.

**Outputs:** `data/processed/clean_data.csv`, `artifacts/dataset_contract.json`,
`artifacts/cleaning_report.md`, `artifacts/eda_report.html`,
`artifacts/insights.md`, `artifacts/charts/*.png` (9 charts).

## Data Scientist Crew

Location: `crews/scientist_crew/` · Runner: `scripts/run_scientist_crew.py`

| Agent | Role | Tools |
|---|---|---|
| **Feature Engineering Agent** | Validates the contract/feature requirements and proves no data leakage | `Validate Modeling Inputs`, `Validate Features CSV` |
| **Model Training Agent** | Runs the existing training pipeline with deterministic seeds | `Run Training Pipeline` |
| **Model Evaluation Agent** | Compares metrics, confirms the chosen model, validates the saved model | `Validate Model Metrics`, `Validate And Load Model`, `Validate Scientist Outputs` |

**Tasks (sequential):** `validate_modeling_inputs_task` → `run_training_pipeline_task`
→ `validate_features_and_prevent_leakage_task` → `validate_metrics_and_model_task`
→ `final_scientist_validation_task`.

**Outputs:** `data/processed/features.csv`, `artifacts/model.joblib`,
`artifacts/evaluation_report.md`, `artifacts/model_card.md`,
`artifacts/model_metrics.json`.

Both crews' tools are thin, testable wrappers: they run the already-validated
scripts via `subprocess`, capture stdout/stderr, and verify every expected
output file — no cleaning, training, or validation logic is duplicated
inside an agent's prompt or tool.

## CrewAI Flow and Handoff Validation

Location: `flow/` · Runner: `scripts/run_pipeline_flow.py`

The `PipelineFlow` class (`flow/pipeline_flow.py`) coordinates both crews
through seven stages, in a fixed order, using CrewAI's `@start`/`@listen`/`@router`
decorators over a typed `PipelineState`:

```mermaid
flowchart TD
    I[initialize_pipeline] --> EA[execute_analyst_crew]
    EA --> VH{validate_handoff}
    VH -- PROCEED --> ES[execute_scientist_crew]
    VH -- STOP --> HS[handle_handoff_stop]
    ES --> VF[validate_final_outputs_step]
    VF --> PS[produce_summary]
    HS --> PS
```

**Handoff validation** (`flow/validators.py::validate_analyst_to_scientist_handoff`)
confirms, before the Data Scientist Crew is ever allowed to start:
- `clean_data.csv` exists and is readable
- `dataset_contract.json` exists and is valid JSON
- the cleaned dataset matches every contract constraint (row count, required
  columns, no missing values, numeric `TotalCharges`, allowed `Churn` values)
- `row_id` is documented as a forbidden modeling feature

If handoff validation fails, the Flow stops **before** the Scientist Crew
runs, records the failed stage and a clear error message, and still produces
an honest (non-misleading) failure summary.

**Final validation** (`validate_final_outputs`) confirms all analyst and
scientist artifacts exist, both models are present in `model_metrics.json`,
the chosen model matches the highest ROC-AUC, and `model.joblib` loads and
predicts successfully.

Every run writes a machine-readable summary to `artifacts/flow_run_summary.json`
and a human-readable one to `artifacts/flow_run_summary.md` — both are read
live by the Streamlit dashboard's "AI Pipeline Status" tab.

## Dataset Description and Cleaning Decisions

- **Source:** `data/raw/customer_churn.csv` — the public Telco Customer
  Churn dataset, 7,043 rows × 21 columns, never modified by any script.
- **Cleaned output:** `data/processed/clean_data.csv` (see
  `artifacts/cleaning_report.md` for the full, generated report).

Key cleaning decisions actually made (`scripts/clean_dataset.py`):
1. Whitespace stripped from all string columns; blank/whitespace-only
   strings converted to missing values.
2. `TotalCharges` converted from string to numeric
   (`pd.to_numeric(..., errors="coerce")`); **11 rows** became missing.
3. All 11 affected rows had `tenure == 0` (brand-new customers with no
   billing history yet) — filled with `TotalCharges = 0`, not imputed.
4. `customerID` removed from the modeling dataset and preserved separately
   in `data/processed/customer_ids.csv`, joinable via a new `row_id` column.
5. `Churn` left as `Yes`/`No` strings (not encoded) at the cleaning stage.
6. **22 rows** are exact duplicates of other rows once `customerID` is
   removed (same demographics/services/charges/`Churn`, different ID).
   These are treated as distinct customers and are **not** dropped
   automatically — flagged as a documented warning, not a validation
   failure (see "Limitations" below).

The dataset contract (`artifacts/dataset_contract.json`, generated by
`scripts/create_dataset_contract.py`) formalizes the expected row count
(7,043), every column's type/role/allowed values/range, and validation
constraints — including that `row_id` must never be used as a model
feature.

## Key Business Insights

All figures below are calculated directly by `scripts/run_eda.py` and
reproduced verbatim from `artifacts/insights.md` — nothing here is invented:

1. **Contract type is the strongest churn driver.** Month-to-month churns at
   **42.7%** vs. **2.8%** for two-year contracts — a 39.9-point gap.
2. **Churn concentrates early.** Churned customers average **18.0 months**
   of tenure vs. **37.6 months** for retained customers.
3. **No tech support → higher churn:** **41.6%** vs. **15.2%** with it.
4. **No online security → higher churn:** **41.8%** vs. **14.6%** with it.
5. **Fiber optic internet churns most:** **41.9%**, vs. **7.4%** for no
   internet service.
6. **Churned customers pay more per month:** average **\$74.44** vs.
   **\$61.27** for retained customers (**\$13.18/month** difference).
7. **Electronic check payers churn most:** **45.3%** vs. **15.2%** for
   automatic credit card payment.
8. **Senior citizens churn more:** **41.7%** vs. **23.6%** for non-seniors.
9. **No partner/dependents → higher churn:** 33.0% vs. 19.7% (partner);
   31.3% vs. 15.5% (dependents).

**Recommended actions** (from `artifacts/insights.md`): target
month-to-month customers with retention/upgrade offers; promote tech
support and online security add-ons; strengthen onboarding in the first 18
months; review pricing for fiber-optic and electronic-check segments.

⚠️ **Correlation, not causation** — all of the above are patterns observed
in historical data, not proven causes of churn (see `insights.md`'s
"Correlation vs. Causation" section for the full caveat).

## Model Comparison and Final Selected Model

Trained by `scripts/train_models.py`: an 80/20 stratified train/test split
(`random_state=42`, 5,634 train / 1,409 test rows), with preprocessing
(scaling + one-hot encoding) fit **only** on the training split.

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** ✅ | 80.6% | 65.7% | 55.9% | 0.604 | **0.842** |
| Random Forest | 77.7% | 60.2% | 47.3% | 0.530 | 0.819 |

**Logistic Regression was selected** as the final model, based on the
higher ROC-AUC (0.842 vs. 0.819) — it also happens to have the better
recall of the two, so there is no trade-off to weigh here.

## Final Verified Metrics

From `artifacts/model_metrics.json` and `artifacts/model_card.md` (chosen
model: Logistic Regression):

- **Accuracy:** 80.6%
- **Precision:** 65.7%
- **Recall:** 55.9% *(≈ 44% of actual churners are currently missed —
  false negatives, the costliest error type for retention use cases)*
- **F1 Score:** 0.604
- **ROC-AUC:** 0.842
- **Confusion matrix (test set, n=1,409):** TN=926, FP=109, FN=165, TP=209

## Streamlit Dashboard Features

Location: `app/streamlit_app.py` (+ `app/components.py`, `app/data_loader.py`)

A single, wide-layout, tab-based app that **only reads** existing artifacts
— it never retrains the model or modifies any dataset, and needs no LLM API
key for any of its features:

- **📊 Overview** — total/churned/retained customers, churn rate, chosen
  model, ROC-AUC, accuracy, and a short pipeline-workflow explanation.
- **💡 Business Insights** — the insights and recommendations above, a
  correlation-vs-causation warning, and the 9 EDA charts.
- **🔮 Customer Churn Prediction** — a full input form (select boxes for
  categorical fields, a slider for tenure, number inputs for charges),
  automatic correction of logically inconsistent fields (e.g. `PhoneService
  = No` forces `MultipleLines = "No phone service"`), a live `predict()` /
  `predict_proba()` call against `artifacts/model.joblib`, a risk category
  (Low `<30%`, Medium `30–60%`, High `≥60%`), a matching recommendation, and
  an explicit "decision support, not certainty" disclaimer.
- **🧪 Model Performance** — the metric comparison table, chosen-model
  rationale, confusion matrix, false-positive/false-negative explanation,
  and model-card limitations — all loaded from the artifacts above.
- **⚙️ AI Pipeline Status** — the latest Flow run's stage statuses, stage
  timeline, and artifact checklist, plus an optional **"Run pipeline
  dry-run"** button that safely shells out to
  `scripts/run_pipeline_flow.py --dry-run` (fixed argv list, no shell
  string, no API key involved) and reloads the summary on success.

## Repository Structure

```
customer-churn-ai-project/
├── app/                        # Streamlit dashboard
│   ├── streamlit_app.py
│   ├── components.py
│   └── data_loader.py
├── crews/
│   ├── analyst_crew/            # Data Analyst Crew (agents, tasks, tools, crew)
│   │   └── config/{agents,tasks}.yaml
│   └── scientist_crew/          # Data Scientist Crew (agents, tasks, tools, crew)
│       └── config/{agents,tasks}.yaml
├── flow/                       # CrewAI Flow (state, config, validators, pipeline_flow)
├── scripts/                    # Standalone, validated pipeline scripts + runners
├── data/
│   ├── raw/customer_churn.csv          # not committed (regenerable/user-provided)
│   └── processed/                      # clean_data.csv, customer_ids.csv, features.csv (not committed)
├── artifacts/                  # Every generated report, model, and chart (see table below)
│   └── charts/                 # 9 PNG charts from the EDA stage
├── docs/screenshots/            # Dashboard screenshots (see below)
├── tests/                      # 87 tests across 4 files
├── requirements.txt
├── pytest.ini
├── .env.example
└── main.py
```

## Installation and Setup

```bash
# 1. Clone and enter the project
git clone <this-repository-url>
cd customer-churn-ai-project

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
.venv/bin/python -m pip install -r requirements.txt

# 4. Place the raw dataset (not committed to the repo)
#    -> data/raw/customer_churn.csv
```

Tested with **Python 3.13.9**, `streamlit==1.60.0`, `crewai==1.15.10`,
`scikit-learn==1.9.0`, `pandas==3.0.5` (exact versions may float slightly
via `requirements.txt`, which pins package names, not versions).

## Exact Commands to Run

Run these from the project root, in order (each stage's outputs feed the next):

```bash
# Data inspection (read-only)
.venv/bin/python scripts/inspect_dataset.py

# Cleaning
.venv/bin/python scripts/clean_dataset.py

# EDA (business insights, charts, HTML report)
.venv/bin/python scripts/run_eda.py

# Model training (feature engineering + Logistic Regression + Random Forest)
.venv/bin/python scripts/train_models.py

# Data Analyst Crew — dry-run (no LLM calls)
.venv/bin/python scripts/run_analyst_crew.py --dry-run

# Data Scientist Crew — dry-run (no LLM calls)
.venv/bin/python scripts/run_scientist_crew.py --dry-run

# Full pipeline Flow — dry-run (no LLM calls)
.venv/bin/python scripts/run_pipeline_flow.py --dry-run

# Streamlit dashboard
.venv/bin/streamlit run app/streamlit_app.py

# Full test suite
.venv/bin/python -m pytest tests/
```

(`scripts/create_dataset_contract.py` generates `artifacts/dataset_contract.json`
and normally runs between cleaning and EDA — it's also invoked automatically
by the Analyst Crew's dry-run above.)

## Running Without an OpenAI API Key

**Every command above works with no `OPENAI_API_KEY` set.** The `--dry-run`
flag on each crew/flow runner calls the *exact same* underlying,
already-validated tool functions the real agents use — in the same
sequential order — but does so directly in Python, with **zero LLM calls**.
This means the entire pipeline, every artifact, and the full Streamlit
dashboard (including live predictions) can be exercised, tested, and graded
with no API key or billing at all. Running any script in real (non-dry-run)
mode without the key fails fast with a clear error message before any LLM
call is attempted.

## Optional: Real CrewAI Execution With an API Key

To let the CrewAI agents actually reason via an LLM (this **will** make
real, billed API calls):

```bash
cp .env.example .env
# edit .env and set OPENAI_API_KEY=sk-...
export OPENAI_API_KEY=sk-...        # or export it directly in your shell

.venv/bin/python scripts/run_analyst_crew.py       # real Data Analyst Crew run
.venv/bin/python scripts/run_scientist_crew.py      # real Data Scientist Crew run
.venv/bin/python scripts/run_pipeline_flow.py       # real, full end-to-end run
```

`.env.example` contains a single placeholder variable: `OPENAI_API_KEY=`.

## Artifact and Deliverable Table

| Artifact | Path | Produced By |
|---|---|---|
| Cleaned dataset | `data/processed/clean_data.csv` | `scripts/clean_dataset.py` |
| Preserved customer IDs | `data/processed/customer_ids.csv` | `scripts/clean_dataset.py` |
| Cleaning report | `artifacts/cleaning_report.md` | `scripts/clean_dataset.py` |
| Dataset contract | `artifacts/dataset_contract.json` | `scripts/create_dataset_contract.py` |
| EDA report (HTML) | `artifacts/eda_report.html` | `scripts/run_eda.py` |
| Business insights | `artifacts/insights.md` | `scripts/run_eda.py` |
| EDA charts (9 PNGs) | `artifacts/charts/*.png` | `scripts/run_eda.py` |
| Transformed feature matrix | `data/processed/features.csv` | `scripts/train_models.py` |
| Trained model pipeline | `artifacts/model.joblib` | `scripts/train_models.py` |
| Model metrics (machine-readable) | `artifacts/model_metrics.json` | `scripts/train_models.py` |
| Model card | `artifacts/model_card.md` | `scripts/train_models.py` |
| Evaluation report | `artifacts/evaluation_report.md` | `scripts/train_models.py` |
| Flow run summary (JSON) | `artifacts/flow_run_summary.json` | `flow/pipeline_flow.py` |
| Flow run summary (Markdown) | `artifacts/flow_run_summary.md` | `flow/pipeline_flow.py` |
| Dashboard screenshots | `docs/screenshots/*.png` | manual capture |

## Testing and Reproducibility

**87 tests, all passing**, across 4 files:

| File | Tests | Covers |
|---|---|---|
| `tests/test_analyst_crew_tools.py` | 18 | Analyst Crew tools (unit + real-pipeline integration) |
| `tests/test_scientist_crew_tools.py` | 23 | Scientist Crew tools, leakage/split checks |
| `tests/test_pipeline_flow.py` | 17 | Flow orchestration, handoff/final validation, graceful failure |
| `tests/test_streamlit_app.py` | 29 | Loaders, prediction schema, risk logic, dry-run safety |

Run the whole suite with:

```bash
.venv/bin/python -m pytest tests/
```

**Reproducibility guarantees, all independently verified during
development:**
- Deterministic `random_state=42` and a fixed 80/20 stratified split.
- Preprocessing is fit **only** on the training split — verified by
  comparing the saved model's fitted scaler statistics against a
  recomputed training-set mean (they match; they differ from the
  full-dataset mean).
- Re-running `scripts/run_eda.py` twice produces a **byte-identical**
  `eda_report.html` (SHA-256 checksum verified).
- The raw dataset (`data/raw/customer_churn.csv`) and cleaned dataset
  (`data/processed/clean_data.csv`) checksums were verified unchanged
  before/after every pipeline run, every test suite run, and every
  Streamlit session throughout development.
- `tests/test_pipeline_flow.py` and `tests/test_streamlit_app.py` include
  dedicated tests proving the pipeline fails gracefully (non-zero exit
  code, clear error message, no misleading success) when the handoff
  validation fails or the API key is missing.

## Limitations and Future Improvements

**Known limitations** (from `model_card.md`, `evaluation_report.md`, and
`insights.md`):
- Correlational, not causal — high-risk features (e.g. no tech support) are
  *associated* with churn, not proven causes of it.
- Trained on a single historical snapshot from one telecom provider; may
  not generalize to other companies, regions, or time periods.
- Not cross-validated — metrics come from a single 80/20 split and may
  vary somewhat with a different split or seed.
- The dataset is moderately imbalanced (~26.5% churn); no class
  rebalancing (e.g. SMOTE, class weighting) was applied.
- Recall is currently **55.9%** — roughly 44% of actual churners
  (165 of 374 in the test set) are missed as false negatives, which is
  typically the costlier error type for a retention program.
- After removing `customerID`, 22 rows are exact duplicates across every
  remaining column (40 when the `Churn` label is also excluded from the
  comparison, as in the training feature set); these are kept as distinct
  customers per the dataset contract rather than deduplicated.

**Possible future improvements:**
- Cross-validate model selection instead of relying on a single split.
- Try class-rebalancing techniques (class weighting, SMOTE) to improve
  recall on churners.
- Expand the model comparison beyond Logistic Regression and Random Forest
  (e.g. gradient boosting) via the existing `scripts/train_models.py`
  pattern.
- Add a scheduled/CI-triggered real Flow run (with a secured API key) to
  keep the dashboard's artifacts continuously refreshed.
- Investigate the 22 (or 40) duplicate-like rows to confirm whether any
  are true data-entry duplicates rather than coincidentally identical
  customers.

## Screenshots

All captured from the running Streamlit dashboard; files live under
`docs/screenshots/`.

**Overview**
![Overview tab](docs/screenshots/01_overview.png)

**Business Insights**
![Business Insights tab](docs/screenshots/02_business_insights.png)

**Customer Churn Prediction — form**
![Prediction form](docs/screenshots/03_prediction_form.png)

**Customer Churn Prediction — low-risk result**
![Low-risk prediction result](docs/screenshots/04_prediction_low_risk.png)

**Customer Churn Prediction — high-risk result**
![High-risk prediction result](docs/screenshots/05_prediction_high_risk.png)

**Model Performance**
![Model Performance tab](docs/screenshots/06_model_performance.png)

**AI Pipeline Status**
![AI Pipeline Status tab](docs/screenshots/07_pipeline_status.png)

## Author

**Yaniv Lachman**
Final course project — Customer Churn AI (CrewAI · Python · Scikit-learn · Streamlit)
