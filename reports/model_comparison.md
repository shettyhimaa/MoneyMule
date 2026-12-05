# MoneyMule: ML Model Comparison Report

## 1. Dataset & Leakage-Free Split

- **Total Accounts:** 20,000 (18,196 Normal, 1,804 Fraud-labelled; 9.02% positive)
- **Engineered Features:** 30 (Transaction + Behavioural + NetworkX Graph features; `fraudStep` excluded to prevent leakage)
- **Stratified Split:** Train 12,000 (60%) / Validation 4,000 (20%) / Held-Out Test 4,000 (20%) (`random_state=42`)
- **Threshold Selection:** Tuned independently per model on validation F1-score before evaluating on the untouched test split.

## 2. Test Set Comparison

| Model | Threshold | Accuracy | Precision (Class 1) | Recall (Class 1) | F1-score (Class 1) | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.60 | 0.9635 | 0.9574 | 0.6233 | 0.7550 | 0.9075 | 0.7765 |
| Decision Tree | 0.90 | 0.9595 | 0.8699 | 0.6482 | 0.7429 | 0.8457 | 0.7371 |
| XGBoost | 0.70 | 0.9705 | 0.9880 | 0.6814 | 0.8066 | 0.9050 | 0.7891 |

**Selected Best Model (by validation F1):** `XGBoost`

## 3. Confusion Matrices (Held-Out Test Set)

### Random Forest (Threshold = 0.60)

```
[[3629, 10],
 [136, 225]]
```

### Decision Tree (Threshold = 0.90)

```
[[3604, 35],
 [127, 234]]
```

### XGBoost (Threshold = 0.70)

```
[[3636, 3],
 [115, 246]]
```

## 4. Generated Evaluation Figures

- `reports/figures/model_comparison_metrics.png`
- `reports/figures/roc_curves.png`
- `reports/figures/confusion_matrices.png`
- `reports/figures/feature_importance.png`

## 5. Academic & Compliance Note

Model predictions and probabilities are risk indicators to prioritize investigator review, not proof of criminal activity.
