# MoneyMule Project Status

## Completed & Verified Modules

| Module | Location | Status | Notes |
|---|---|---|---|
| Data Preprocessing | `src/preprocessing.py` | Complete & Tested | Cleans 20,000 nodes & 120,558 raw txns (118,874 deduplicated); excludes `fraudStep` leakage. |
| Feature Engineering | `src/feature_engineering.py`, `ml/risk_features.py` | Complete & Tested | 30 unified transaction, behavioural, and graph features; schema aligned across offline & online paths. |
| ML Training & Comparison | `src/train_model.py` | Complete & Tested | Trained & evaluated XGBoost (F1 0.8066, ROC-AUC 0.9050), Random Forest (F1 0.7550, ROC-AUC 0.9075), Decision Tree (F1 0.7429, ROC-AUC 0.8457). |
| NetworkX Graph Analysis | `src/graph_analysis.py`, `backend/graph/` | Complete & Tested | Fan-in, fan-out, temporal 2/3-cycles, rapid movement, and Sankey/timeline visualization helpers. |
| Combined Risk Scoring | `ml/risk_scoring.py` | Complete & Tested | Calibrated 0–100 score (50% ML + 25% behavioural + 25% graph); validation ROC-AUC 0.8893. |
| Explainable AI | `ml/explain.py` | Complete & Tested | `shap.TreeExplainer` per-account attributions + grounded human-readable explanations. |
| Reusable Pipeline & Adapter | `ml/pipeline.py`, `ml/integration.py` | Complete & Tested | End-to-end single-account and batch assessment APIs. |
| FastAPI Backend | `backend/main.py`, `backend/data_loader.py` | Complete & Tested | Real dataset-backed endpoints, ML/SHAP integration, persistent `PATCH /accounts/{id}/status`, CORS enabled, empty-dataset & 400/404/422 handling. |
| Next.js Frontend | `frontend/lib/api.ts`, `frontend/app/page.tsx` | Complete & Build-Tested | Upgraded to Next.js `16.5.0` (`0` npm audit vulnerabilities), persistent status updates, incoming/outgoing filter, ego network links, loading/error/empty states. |
| Documentation | `README.md`, `docs/*.md`, `reports/*.md` | Complete | Full API docs, integration guide, testing report, model comparison, and graph report. |

## Pending / Future Enhancements

1. **Interactive Graph Canvas:** Render `GET /accounts/{account_id}/network` Sankey links visually with an interactive SVG/D3 Sankey diagram in the Investigation and Transaction Network tabs.
2. **Authentication / RBAC:** Not yet implemented (flagged for future production deployment).
