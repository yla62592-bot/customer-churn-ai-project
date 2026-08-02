# Model Card — Telco Customer Churn Predictor

## Model Purpose

Binary classifier (Logistic Regression) that predicts whether a telecom customer will churn (cancel service), to support proactive retention efforts.

## Training Data Summary

- Source: cleaned Telco Customer Churn dataset (`data/processed/clean_data.csv`), 7043 customers, overall churn rate 26.5%.
- Training set: 5634 rows; test set: 1409 rows (80/20 stratified split, `random_state=42`).
- Preprocessing (scaling, one-hot encoding) was fit only on the training split.

## Input Features

- Numeric (4): SeniorCitizen, tenure, MonthlyCharges, TotalCharges
- Categorical, one-hot encoded (15): gender, Partner, Dependents, PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod
- `customerID` and `row_id` are **not** used as model features.

## Target Definition

- `Churn` column: `No` → 0 (retained), `Yes` → 1 (churned).
- Positive class (1) = customer churned.

## Metrics (Test Set)

- Accuracy: **80.6%**
- Precision: **65.7%**
- Recall: **55.9%**
- F1 Score: **0.604**
- ROC-AUC: **0.842**
- Confusion matrix: TN=926, FP=109, FN=165, TP=209

## Intended Use

- Intended to **rank customers by churn risk** to help prioritize retention outreach (e.g., targeted offers, proactive support) as a decision-support tool for a human team.
- Not intended for fully automated actions against customers (e.g., automatic contract changes, automatic billing decisions) without human review.

## Limitations

- Trained on a single historical snapshot from one telecom provider; may not generalize to other companies, regions, or time periods.
- Not cross-validated; performance may vary with a different data split.
- Correlational, not causal — high-risk features (e.g., no tech support) are associated with churn, not proven causes of it.

## Ethical Considerations

- The model uses `gender` and `SeniorCitizen` as features. Predictions should be monitored for disparate impact across these groups, and retention actions should be reviewed to ensure they do not disadvantage protected groups (e.g., offering worse deals to segments predicted less likely to churn).
- Churn predictions should inform retention offers, not be used to justify reduced service quality for customers predicted as 'likely to leave anyway'.

## Risks of False Positives and False Negatives

- **False positive** (predicted to churn, actually stays) — 109 cases in the test set. Risk: wasted retention spend (e.g., unnecessary discount offers) on customers who would have stayed anyway.
- **False negative** (predicted to stay, actually churns) — 165 cases in the test set. Risk: a real churner is missed and receives no retention outreach, resulting in lost revenue. In most retention business cases, false negatives are more costly than false positives, so recall on the churned class deserves particular attention alongside overall ROC-AUC.

