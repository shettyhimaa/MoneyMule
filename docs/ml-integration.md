# MoneyMule ML Integration Documentation

## FastAPI Integration Interface (`ml/integration.py`)

`ml/integration.py` provides a clean adapter layer compatible with the team's existing FastAPI backend (`backend/main.py`) without altering frontend or unrelated backend code.

### Available Functions

1. **`get_pipeline_health()`**
   - Checks availability of `random_forest`, `decision_tree`, `xgboost`, and `best` model artifacts in `models/`, plus processed dataset readiness.
2. **`get_account_features_payload(account_id, transactions=None)`**
   - Matches `GET /accounts/{account_id}/features` contract (`account_id`, `features`, `rapid_transaction_indicator`, `indicator_note`).
3. **`get_account_risk_payload(account_id, transactions=None, model_name="best")`**
   - Matches and enriches `GET /accounts/{account_id}/risk` with:
     - `risk_score` (`0–100` combined score)
     - `risk_category` (`Low Risk`, `Medium Risk`, `High Risk`, `Critical Risk`)
     - `investigation_status` (`Pending Review` — separated from manual investigator status)
     - `ml_prediction` (`model_used`, `fraud_probability`, `threshold`, `binary_prediction`, `ml_risk_status`)
     - `risk_components` (`ml_probability_score`, `behavioural_velocity_score`, `graph_topology_score`)
     - `graph_indicators`
     - `reasons` (grounded human-readable explanations)
     - `important_contributing_features` (SHAP attributions)
4. **`get_batch_risk_summary(account_ids, model_name="best")`**
   - Returns compact risk summaries for dashboard tables.

### Example FastAPI Route Usage

```python
from fastapi import HTTPException
from ml.integration import get_account_risk_payload

def route_account_risk(account_id: str, transactions=None):
    try:
        return get_account_risk_payload(account_id, transactions=transactions)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
```
