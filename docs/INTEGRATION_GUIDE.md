# MoneyMule Integration Guide

## 1. Environment Configuration

- **Python Virtual Environment:** `.venv\Scripts\python.exe` (Python 3.13.14)
- **Backend Environment Variables (optional):**
  - `ALLOWED_ORIGINS`: comma-separated allowed CORS origins (default: `http://localhost:3000,http://127.0.0.1:3000`).
  - `MONEYMULE_DATA_DIR`: override path to processed CSV directory (default: `data/processed`).
  - `MONEYMULE_REPORTS_DIR`: override path to reports directory (default: `reports`).
- **Frontend Environment (`frontend/.env.local`):**
  ```env
  NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
  ```

---

## 2. Backend ↔ ML Connection

- `backend/data_loader.py` loads `data/processed/account_risk_assessments.csv`, `account_features.csv`, `graph_indicators.csv`, `clean_transactions.csv`, and `reports/graph_analysis_summary.json` into `BackendDataStore` (indexing transactions by `account_id` and stripping internal labels `isFraud`/`fraudStep`).
- `backend/main.py` calls `ml/integration.py`:
  - `get_pipeline_health()` on `GET /`
  - `get_account_features_payload(account_id)` on `GET /accounts/{account_id}/features`
  - `get_account_risk_payload(account_id, model_name="best")` on `GET /accounts/{account_id}/risk`
- `backend/main.py` uses `backend/graph/visualization.py` (`to_sankey_data`) on `GET /accounts/{account_id}/network`.

---

## 3. Frontend ↔ Backend Connection

- All API calls live in `frontend/lib/api.ts`, configured via `NEXT_PUBLIC_API_URL` (`http://127.0.0.1:8000`).
- `frontend/app/page.tsx` loads:
  1. `GET /accounts?limit=100` & `GET /accounts?limit=200&reviewed_only=true` → account table, search/risk filters, and persisted Investigation History
  2. `GET /stats` → Dashboard KPIs, 7-window activity bar chart, and Risk Distribution breakdown
  3. `GET /graph/summary` → Transaction Network overview & top flagged network accounts
  4. On selecting any account (`Investigation` view), fetches in parallel:
     - `GET /accounts/{id}/risk` → Combined score, ML probability, component breakdown, SHAP drivers, and narrative reasons
     - `GET /accounts/{id}/transactions?transaction_type=...` → Verified incoming/outgoing transfers (`transaction_type`, `sender`, `receiver`, `amount`, `date`)
     - `GET /accounts/{id}/network` → 1-hop ego network summary and top flow links
  5. On updating investigation status, calls `PATCH /accounts/{id}/status` which persists updates to `data/processed/investigation_statuses.json` across refreshes and restarts.

---

## 4. Schema Mapping Reference

| Concept | FastAPI Field | Frontend Type (`AccountRecord` / `TransactionRecord`) |
|---|---|---|
| Account identifier | `account_id` | `account_id` |
| Account risk score | `risk_score` | `risk_score` |
| Account volume & counts | `total_volume`, `transaction_count` | `total_volume`, `transaction_count` |
| Transaction parties | `sender`, `receiver` | `sender`, `receiver` |
| Transaction direction | `transaction_type` (`Incoming` / `Outgoing`) | `transaction_type` |
| Transaction timing | `date` (`"Step N"`), `timestamp` | `date`, `timestamp` |

---

## 5. Step-by-Step Local Startup

1. Start FastAPI from `C:\Users\HIMA\MoneyMule`:
   ```powershell
   .venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```
2. Start Next.js from `C:\Users\HIMA\MoneyMule\frontend`:
   ```powershell
   npm run dev
   ```
3. Verify `http://127.0.0.1:8000/docs` and `http://localhost:3000`.
