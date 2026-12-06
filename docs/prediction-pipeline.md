# MoneyMule Prediction Pipeline Documentation

## Overview

The MoneyMule Data + ML pipeline transforms raw account and transaction records into calibrated, explainable account-level risk assessments (`0–100`) for investigator review.

## End-to-End Architecture

```text
Raw CSVs (nodes.csv, transactions.csv)
   │
   ▼  src/preprocessing.py
Cleaned Nodes & Transactions (deduplicated, validated, fraudStep excluded)
   │
   ├─────────────────────────────────────────┐
   ▼  src/graph_analysis.py                  ▼  src/feature_engineering.py
NetworkX Graph Indicators               30 Account Features (Transaction + Behavioural + Graph)
   │                                         │
   │                                         ▼  src/train_model.py
   │                                    RF, Decision Tree, XGBoost (60/20/20 split, Val F1 threshold)
   │                                         │
   └──────────────────┬──────────────────────┘
                      ▼  ml/pipeline.py (ml/predict.py + ml/risk_scoring.py + ml/explain.py)
        Combined Risk Score (0-100), Risk Category, SHAP Attributions & Narrative Explanations
```

## Key Modules

- `src/preprocessing.py`: Validates schemas, drops invalid/null rows, deduplicates exact transaction records, preserves original `isFraud` labels, and excludes `fraudStep` to prevent data leakage.
- `src/graph_analysis.py`: Builds NetworkX `MultiDiGraph` / `DiGraph`, computes centrality and degrees, and detects context-filtered Fan-In, Fan-Out, Temporal Cycle, and Rapid Movement indicators.
- `src/feature_engineering.py`: Produces 30 leak-free account-level features saved to `data/processed/account_features.csv` and `data/processed/feature_schema.json`.
- `src/train_model.py`: Trains Random Forest, Decision Tree, and XGBoost on a stratified 60/20/20 split, tunes thresholds on validation F1-score, evaluates untouched test performance, and exports `.pkl` models, reports, and charts.
- `ml/risk_features.py`: Single-account online feature extraction compatible with both backend API transaction payloads (`sender`, `receiver`, `amount`, `timestamp`) and raw dataset columns (`sourceNodeId`, `targetNodeId`, `value`, `time`).
- `ml/risk_scoring.py`: Combines ML probability (`50%`), behavioural velocity indicators (`25%`), and graph topology (`25%`) into a normalized `0–100` risk score (`Low Risk`, `Medium Risk`, `High Risk`, `Critical Risk`).
- `ml/explain.py`: Computes per-account `shap.TreeExplainer` feature attributions (with fallback importance attribution) and grounded human-readable reasons.
- `ml/pipeline.py`: Provides `MoneyMulePipeline` and `assess_account(account_id, transactions=None)` for single-account and batch assessment.

## Usage

```python
from ml.pipeline import assess_account

# Assess an account from the processed dataset
result = assess_account("1024")

# Assess an unseen/live account from transaction records
live_result = assess_account(
    "ACC001",
    transactions=[
        {"transaction_id": "T1", "sender": "ACC001", "receiver": "ACC002", "amount": 25000, "timestamp": "2026-10-10 10:00:00"},
    ],
)
```

## Compliance Disclaimer

All predicted probabilities, risk scores, and network flags are investigative prioritization signals, not proof of criminal activity.
