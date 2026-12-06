# MoneyMule

## AI-Driven Detection and Risk Analysis of Potential Money Mule Accounts

### Project Overview

MoneyMule analyzes financial transaction records and network relationships to identify accounts exhibiting patterns associated with money mule activity. It combines supervised machine learning, behavioural transaction features, NetworkX graph pattern analysis, SHAP explainability, a FastAPI backend, and a Next.js investigation dashboard.

> **Important Note:** The system is intended strictly to support risk screening and human investigation. A high risk score or flagged indicator is not proof of criminal activity.

---

### Architecture

```text
Raw Datasets (data/raw/nodes.csv, transactions.csv)
   │
   ▼  src/preprocessing.py
Cleaned Nodes & Transactions (data/processed/clean_*.csv)
   │
   ├───────────────────────────────────────────┐
   ▼  src/graph_analysis.py                    ▼  src/feature_engineering.py
NetworkX Graph Indicators                  30 Account Features (account_features.csv)
   │                                           │
   │                                           ▼  src/train_model.py
   │                                      XGBoost, Random Forest, Decision Tree
   │                                           │
   └────────────────────┬──────────────────────┘
                        ▼  ml/pipeline.py & ml/integration.py
         Combined Risk Score (0-100) + SHAP Explanations + Graph Indicators
                        │
                        ▼  backend/main.py (FastAPI)
                  REST JSON API (http://127.0.0.1:8000)
                        │
                        ▼  frontend/lib/api.ts & frontend/app/page.tsx
                 Next.js Investigation Dashboard (http://localhost:3000)
```

---

### Technology Stack

- **Data & ML:** Python 3.13, Pandas, NumPy, Scikit-learn, XGBoost, SHAP, Matplotlib, Joblib
- **Graph Analytics:** NetworkX (`MultiDiGraph` / `DiGraph`)
- **Backend API:** FastAPI, Uvicorn, Pydantic
- **Frontend:** Next.js 16.4.1, React 19, TypeScript, Tailwind CSS v4
- **Testing:** Pytest, FastAPI `TestClient` (`httpx2`), TypeScript (`tsc`), ESLint

---

### Installation

#### 1. Python Environment

```powershell
# Reuse existing .venv in repository root
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

#### 2. Frontend Dependencies

```powershell
Set-Location frontend
npm install
```

Configure `frontend/.env.local`:

```env
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
```

---

### Running the Application

#### 1. Run the Data + ML Pipeline

```powershell
.venv\Scripts\python.exe -m src.preprocessing
.venv\Scripts\python.exe -m src.graph_analysis
.venv\Scripts\python.exe -m src.feature_engineering
.venv\Scripts\python.exe -m src.train_model
.venv\Scripts\python.exe -m ml.pipeline
```

#### 2. Start the FastAPI Backend

Run from the repository root (`C:\Users\HIMA\MoneyMule`):

```powershell
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Swagger UI is available at `http://127.0.0.1:8000/docs`.

#### 3. Start the Next.js Frontend

```powershell
Set-Location frontend
npm run dev
```

Open `http://localhost:3000` in your browser.

---

### Running Tests

```powershell
# Backend API, ML Pipeline, and Graph Test Suites
.venv\Scripts\python.exe -m pytest tests/test_backend_api.py tests/test_ml_pipeline.py backend/tests/test_graph.py -v

# Frontend TypeScript, Lint, and Production Build
Set-Location frontend
npx tsc --noEmit
npm run lint
npm run build
```
