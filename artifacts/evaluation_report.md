# Model Evaluation Report — Telco Customer Churn

Source: `data/processed/clean_data.csv` (never modified)

## Train/Test Split

- Total rows: **7043**
- Training set: **5634** rows (80.0%)
- Test set: **1409** rows (20.0%)
- Split method: 80/20, stratified by `Churn`, `random_state=42`

## Class Distribution

| Split | No (0) | Yes (1) | Churn Rate |
|-------|--------|---------|------------|
| Full dataset | 5174 | 1869 | 26.5% |
| Training set | 4139 | 1495 | 26.5% |
| Test set | 1035 | 374 | 26.5% |

## Feature Summary

- Numeric features (4): SeniorCitizen, tenure, MonthlyCharges, TotalCharges
- Categorical features (15, one-hot encoded): gender, Partner, Dependents, PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod
- `row_id` excluded from all model features (traceability only).

## Metric Comparison (Test Set)

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 80.6% | 65.7% | 55.9% | 0.604 | 0.842 |
| Random Forest | 77.7% | 60.2% | 47.3% | 0.530 | 0.819 |

## Confusion Matrices (Test Set)

### Logistic Regression

|                  | Predicted: No | Predicted: Yes |
|------------------|---------------|-----------------|
| **Actual: No**   | 926 (TN) | 109 (FP) |
| **Actual: Yes**  | 165 (FN) | 209 (TP) |


### Random Forest

|                  | Predicted: No | Predicted: Yes |
|------------------|---------------|-----------------|
| **Actual: No**   | 918 (TN) | 117 (FP) |
| **Actual: Yes**  | 197 (FN) | 177 (TP) |


## Chosen Model and Rationale

**Chosen model: Logistic Regression**, selected primarily on **ROC-AUC** (0.842 vs. 0.819 for Random Forest), since ROC-AUC measures ranking quality across all classification thresholds and is not sensitive to the class imbalance in this dataset (~26.5% churn).

**Recall for churned customers** (the ability to correctly identify customers who will actually churn) is **55.9%** for Logistic Regression, compared to **47.3%** for Random Forest. 
Logistic Regression also has the better recall of the two models on this test set.

## Limitations

- This is a single train/test split, not cross-validated; metrics may vary somewhat with a different split or random seed.
- The dataset is moderately imbalanced (~26.5% churn), which can bias models toward predicting the majority class ('No') and suppress recall for churners; no class rebalancing (e.g. SMOTE, class weighting) was applied in this pass.
- After removing `customerID`, 40 rows are exact duplicates across all remaining columns; they were kept as distinct customers per the dataset contract, which may slightly affect the train/test split composition.
- This is a cross-sectional snapshot; the model has not been validated against more recent data or a different customer population.

