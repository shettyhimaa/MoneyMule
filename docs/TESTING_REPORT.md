# MoneyMule Testing & QA Report

## 1. Test Suites Executed

| Suite | Scope | Command | Result |
|---|---|---|---|
| Backend API Suite (`tests/test_backend_api.py`) | FastAPI `TestClient`: all 10 routes (including persistent `PATCH /accounts/{id}/status` across store reload), schemas, filtering, 400/404/422 errors, empty dataset handling, CORS `GET`/`PATCH` preflight, Swagger `/docs` | `.venv\Scripts\python.exe -m pytest tests/test_backend_api.py -v` | **9 passed, 0 failed** |
| ML & Data Pipeline Suite (`tests/test_ml_pipeline.py`) | Dataset loading, preprocessing validation & deduplication, 30-feature schema alignment, XGBoost/RF/DT model prediction, missing model/feature error handling, risk scoring bounds, SHAP XAI, end-to-end `MoneyMulePipeline` & `ml/integration.py` | `.venv\Scripts\python.exe -m pytest tests/test_ml_pipeline.py -v` | **11 passed, 0 failed** |
| Graph Analytics Suite (`backend/tests/test_graph.py`) | Multigraph construction, graph features, fan-in/fan-out/cycle/chain detection, behavioral MAD baselines, `IsolationForest` anomaly scoring, merchant/victim false-positive protection, Sankey & timeline serialization | `.venv\Scripts\python.exe -m pytest backend/tests/test_graph.py -v` | **32 passed, 0 failed** |
| Frontend Audit, Lint, TypeScript & Build | `npm audit`, `tsc --noEmit`, ESLint, `next build` (`Next.js 16.5.0`) | `npm audit && npx tsc --noEmit && npm run lint && npm run build` | **Passed (`0` vulnerabilities, `0` errors)** |
| Live E2E Server Integration | Live `uvicorn` restart persistence + `next start -p 3005`, SHAP attributions, ego network, Incoming/Outgoing filter, CORS | Live HTTP probe script | **Passed** |

**Combined Pytest Total:** **52 passed, 0 failed** (`29.94s`).

---

## 2. Bugs Identified & Fixed During Audit

1. **Missing CORS middleware in `backend/main.py`:** `OPTIONS` preflight from `http://localhost:3000` previously returned `405 Method Not Allowed`. Fixed by configuring `CORSMiddleware` for `http://localhost:3000` and `http://127.0.0.1:3000` (configurable via `ALLOWED_ORIGINS`).
2. **Hardcoded demo data in `backend/main.py` & `frontend/app/page.tsx`:** Backend previously served 3 hardcoded accounts/transactions and a rule-based placeholder score; frontend had hardcoded `initialAccounts`, `demoTransactions`, and static KPI counts (`1,284`, `24`). Replaced with `BackendDataStore` loading all 20,000 real accounts and 118,874 cleaned transactions, `ml/integration.py` ML + SHAP + Graph risk scoring, `frontend/lib/api.ts`, and `NEXT_PUBLIC_API_URL`.
3. **Feature schema mismatch (`account_features.csv` vs. `ml/risk_features.py` vs. `src/train_model.py`):** Processed CSV had 6 legacy features while `train_model.py` expected 15 and `ml/risk_features.py` emitted 13 differently named keys. Standardized on 30 leak-free transaction, behavioural, and NetworkX graph features across offline and online extraction.
4. **Target/leakage exposure in API responses:** `account_features.csv` contains `isFraud` and `fraudStep`. Added `_sanitize_feature_dict` in `ml/integration.py` and stripped `label_alignment_diagnostic` in `backend/data_loader.py` so ground-truth labels are never exposed over HTTP.
5. **Float-cast node ID lookup in `ml/pipeline.py`:** `iterrows()` on mixed numeric columns converted integer `nodeid` values to `"9996.0"`. Fixed with `_normalize_account_key` and record-oriented iteration.
6. **Frontend ESLint & offline build errors:** Fixed `@typescript-eslint/no-explicit-any` and `react-hooks/set-state-in-effect` in `frontend/app/page.tsx`, and replaced network-dependent `next/font/google` calls in `frontend/app/layout.tsx` with system font stacks in `frontend/app/globals.css` so `npm run build` passes reliably behind proxies/offline.
7. **Missing `httpx2` dependency for Starlette 1.10 `TestClient`:** Installed `httpx2` and added it to `requirements.txt`.
8. **Next.js & transitive npm vulnerabilities:** Resolved `cross-spawn` (critical), `minimatch`/`typescript-eslint` (moderate), and `next` 16.4.1 advisories via `npm audit fix` and compatible upgrade to `next@16.5.0` & `eslint-config-next@16.5.0` (`0` vulnerabilities in `npm audit`).

---

## 3. Remaining Non-Blocking Items

- **Interactive graph canvas rendering:** `GET /accounts/{account_id}/network` supplies Sankey nodes/links (`backend.graph.visualization.to_sankey_data`) and top links are listed in the Investigation view, with full interactive SVG/D3 graph rendering deferred as a future UI enhancement.
- **Live headless browser DOM interaction:** Automated Chrome DevTools connection was unavailable (`DevToolsActivePort` inactive), though `next build`, `next start -p 3005`, ESLint, TypeScript, and live `uvicorn` HTTP E2E probes (including `PATCH` persistence across server restart) all passed.
