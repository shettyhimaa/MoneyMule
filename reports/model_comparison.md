# MoneyMule: ML Model Comparison

## 1. Objective

The objective is to evaluate machine-learning models for
identifying accounts labelled as fraudulent in the transaction
dataset.

The system is intended to support risk screening and investigation,
not to establish criminal activity.

## 2. Dataset

- Total accounts: 20,000
- Normal-labelled accounts: 18,196
- Fraud-labelled accounts: 1,804
- Input features: 6
- Training accounts: 12,000
- Validation accounts: 4,000
- Testing accounts: 4,000

The dataset is imbalanced, with approximately 9.02% of accounts
belonging to class 1.

## 3. Models Evaluated

### Random Forest

- Number of trees: 100
- Class weighting: Balanced
- Selected threshold: 0.60
- Threshold selection: Validation F1-score

### Logistic Regression

- Class weighting: Balanced
- Maximum iterations: 1000
- Selected threshold: 0.70
- Threshold selection: Validation F1-score

## 4. Final Test Results

| Metric | Random Forest | Logistic Regression |
|---|---:|---:|
| Accuracy | 95.57% | 96.60% |
| Class 1 Precision | 85.17% | 90.61% |
| Class 1 Recall | 62.33% | 69.53% |
| Class 1 F1-score | 0.72 | 0.79 |

## 5. Confusion Matrices

### Random Forest

[[3598, 41],
 [136, 225]]

### Logistic Regression

[[3613, 26],
 [110, 251]]

Rows represent actual labels and columns represent predicted labels.

## 6. Preliminary Findings

Logistic Regression outperformed Random Forest on this test split
at the independently selected thresholds.

It achieved higher precision, recall, F1-score and accuracy for
the evaluated dataset.

It also produced fewer false positives and false negatives.

These findings are preliminary and require further validation.

## 7. Limitations

- The dataset is imbalanced.
- The labels describe the dataset's fraud classification and do
  not independently establish real-world money mule activity.
- Performance has been evaluated on one held-out test split.
- The engineered features may not capture all relevant transaction
  network patterns.
- Further investigation is required to assess data leakage,
  generalisation and feature usefulness.

## 8. Next Steps

1. Investigate potential data leakage.
2. Evaluate additional behavioural features.
3. Investigate graph-based transaction features.
4. Examine explainability and risk-score design.
5. Perform additional validation before selecting the final model.