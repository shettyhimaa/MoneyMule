# MoneyMule Backend API Documentation

Base URL: `http://127.0.0.1:8000` (configurable on frontend via `NEXT_PUBLIC_API_URL`).

CORS allows `http://localhost:3000` and `http://127.0.0.1:3000` by default (`ALLOWED_ORIGINS` env var).

---

## Endpoints

### 1. Health & Service Status
- **Method & Path:** `GET /`
- **Response (`200 OK`):**
```json
{
  "message": "Money Mule Detection API is running",
  "accounts_loaded": 20000,
  "transactions_loaded": 118874,
  "pipeline_health": {
    "models_available": {
      "random_forest": true,
      "decision_tree": true,
      "xgboost": true,
      "best": true
    },
    "processed_features_ready": true,
    "graph_indicators_ready": true
  }
}
```

---

### 2. Dashboard Aggregate Statistics
- **Method & Path:** `GET /stats`
- **Response (`200 OK`):**
```json
{
  "total_accounts": 20000,
  "total_transactions": 118874,
  "high_risk_accounts": 1333,
  "critical_risk_accounts": 242,
  "medium_risk_accounts": 2914,
  "low_risk_accounts": 15753,
  "risk_distribution": {
    "Critical Risk": 242,
    "High Risk": 1091,
    "Medium Risk": 2914,
    "Low Risk": 15753
  },
  "activity_buckets": [
    {
      "label": "Steps 1-22",
      "transaction_count": 4553,
      "total_amount": 1282149.34
    }
  ]
}
```

  - `high_risk_accounts`, `critical_risk_accounts`, `medium_risk_accounts`, `low_risk_accounts`
  - `reviewed_accounts`, `pending_review_accounts`, `status_distribution`
  - `activity_buckets`

---

### 3. List Accounts
- **Method & Path:** `GET /accounts`
- **Query Parameters:**
  - `limit` (`int`, default `50`, `1..500`)
  - `offset` (`int`, default `0`, `>= 0`)
  - `search` (`string`, optional — case-insensitive match on `account_id` or `name`)
  - `risk_category` (`string`, optional — `Critical Risk`, `High Risk`, `Medium Risk`, `Low Risk`, or `All`)
  - `reviewed_only` (`bool`, default `false` — returns only `Confirmed Suspicious` or `Cleared` accounts)
- **Response (`200 OK`):** Array of Account objects:
```json
[
  {
    "account_id": "9996",
    "name": "Account 9996",
    "account_type": "Transaction Account",
    "risk_score": 96.21,
    "risk_category": "Critical Risk",
    "investigation_status": "Pending Review",
    "ml_probability": 0.9992,
    "total_volume": 69605.4,
    "transaction_count": 226,
    "incoming_amount": 34747.52,
    "outgoing_amount": 34857.88,
    "connected_accounts": 225,
    "suspicious_pattern_count": 4
  }
]
```
- **Error Codes:** `422 Unprocessable Entity` on out-of-range `limit`/`offset`.

---

### 4. Get Single Account
- **Method & Path:** `GET /accounts/{account_id}`
- **Response (`200 OK`):** Single Account object (same schema as above).
- **Error Codes:**
  - `400 Bad Request` — empty/whitespace `account_id`
  - `404 Not Found` — `{"detail": "Account not found"}`

---

### 5. List Transactions
- **Method & Path:** `GET /transactions`
- **Query Parameters:** `limit` (`1..1000`, default `100`), `offset` (`>= 0`, default `0`)
- **Response (`200 OK`):**
```json
[
  {
    "transaction_id": "TXN-000001",
    "date": "Step 1",
    "timestamp": 1,
    "sender": "70",
    "receiver": "4953",
    "amount": 118.94,
    "transaction_type": "Transfer"
  }
]
```

---

### 6. Get Account Transactions
- **Method & Path:** `GET /accounts/{account_id}/transactions`
- **Query Parameters:**
  - `limit` (`1..1000`, default `200`)
  - `transaction_type` (`Incoming`, `Outgoing`, or `All`)
- **Response (`200 OK`):** Array of Transaction objects with `transaction_type` set to `"Incoming"` or `"Outgoing"` relative to `account_id`.
- **Error Codes:** `400 Bad Request` (invalid `transaction_type` or empty ID), `404 Not Found`.

---

### 7. Get Account Behavioural Features
- **Method & Path:** `GET /accounts/{account_id}/features`
- **Response (`200 OK`):**
```json
{
  "account_id": "9996",
  "features": {
    "outgoing_count": 102.0,
    "incoming_count": 124.0,
    "total_transaction_count": 226.0,
    "pass_through_ratio": 1.0032
  },
  "rapid_transaction_indicator": true,
  "indicator_note": "Short transaction gaps and rapid forwarding are behavioural indicators for review, not proof of fraud."
}
```
- **Error Codes:** `400 Bad Request`, `404 Not Found`. *(Internal target columns `isFraud` and `fraudStep` are strictly excluded.)*

---

### 8. Get Account Risk Assessment & XAI Explanation
- **Method & Path:** `GET /accounts/{account_id}/risk`
- **Response (`200 OK`):**
```json
{
  "account_id": "9996",
  "risk_score": 96.21,
  "risk_category": "Critical Risk",
  "investigation_status": "Pending Review",
  "behavioural_features": {},
  "ml_prediction": {
    "model_used": "best",
    "fraud_probability": 0.9992,
    "threshold": 0.7,
    "binary_prediction": 1,
    "ml_risk_status": "Suspicious"
  },
  "risk_components": {
    "ml_probability_score": 99.92,
    "behavioural_velocity_score": 85.0,
    "graph_topology_score": 100.0
  },
  "graph_indicators": {
    "in_degree": 124,
    "out_degree": 102,
    "is_suspicious_fan_in": true,
    "is_suspicious_fan_out": true,
    "is_suspicious_cycle": true,
    "is_rapid_mover": true
  },
  "reasons": [
    "Unusually high outgoing transaction activity (102 outgoing transfers to 102 unique recipients)."
  ],
  "important_contributing_features": [
    {
      "feature": "transaction_amount_range",
      "label": "transaction amount spread",
      "value": 577.82,
      "attribution": 5.885191,
      "direction": "increases_risk"
    }
  ],
  "explanation_method": "SHAP TreeExplainer",
  "disclaimer": "Risk score is an investigative prioritization indicator derived from ML, behavioural, and network signals, not proof of criminal activity."
}
```
- **Error Codes:** `400 Bad Request`, `404 Not Found`, `503 Service Unavailable` (if trained model file is missing).

---

### 9. Account Ego Network & Global Graph Summary
- **Method & Path:** `GET /accounts/{account_id}/network?limit=50`
  - Returns 1-hop ego network (`node_count`, `edge_count`, `sankey` nodes/links via `backend.graph.visualization.to_sankey_data`, and sampled `transactions`).
- **Method & Path:** `GET /graph/summary`
  - Returns global NetworkX graph summary (`total_nodes`, `total_multigraph_edges`, `suspicious_fan_in_accounts`, `suspicious_fan_out_accounts`, `accounts_in_suspicious_cycles`, `rapid_movement_accounts`) and `top_flagged_accounts`.

---

### 10. Persist Investigation Status Update
- **Method & Path:** `PATCH /accounts/{account_id}/status`
- **Request Body:**
```json
{
  "status": "Confirmed Suspicious",
  "note": "Optional investigator note"
}
```
  - Allowed `status` values: `"Pending Review"`, `"Under Review"`, `"Confirmed Suspicious"`, `"Cleared"`.
- **Response (`200 OK`):**
```json
{
  "account_id": "9996",
  "investigation_status": "Confirmed Suspicious",
  "updated_at": "2026-12-05T08:53:00+00:00",
  "note": "Optional investigator note",
  "persisted": true,
  "account": {}
}
```
- **Persistence:** Stored atomically in `data/processed/investigation_statuses.json` and reloaded automatically by `BackendDataStore.load()` on startup/refresh.
- **Error Codes:** `400 Bad Request` (blank account ID), `404 Not Found`, `422 Unprocessable Entity` (invalid status).
