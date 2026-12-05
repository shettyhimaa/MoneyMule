"""FastAPI backend application for MoneyMule risk screening and investigation."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Literal, Optional

import networkx as nx
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.data_loader import get_data_store
from backend.graph.visualization import to_sankey_data
from ml.integration import (
    get_account_features_payload,
    get_account_risk_payload,
    get_pipeline_health,
)

app = FastAPI(
    title="Money Mule Detection API",
    description="Backend API for account risk assessment, behavioural feature extraction, and transaction network analysis.",
    version="1.0.0",
)

_raw_origins = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:3000,http://127.0.0.1:3000",
)
ALLOWED_ORIGINS = [origin.strip() for origin in _raw_origins.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


class InvestigationStatusUpdate(BaseModel):
    status: Literal[
        "Pending Review",
        "Under Review",
        "Confirmed Suspicious",
        "Cleared",
    ]
    note: Optional[str] = Field(default=None, max_length=500)


def _validate_account_id(account_id: str) -> str:
    cleaned = account_id.strip() if account_id else ""
    if not cleaned:
        raise HTTPException(status_code=400, detail="Account ID must not be empty.")
    return cleaned


@app.get("/")
def home() -> Dict[str, Any]:
    store = get_data_store()
    return {
        "message": "Money Mule Detection API is running",
        "accounts_loaded": len(store.ordered_accounts),
        "transactions_loaded": len(store.transactions),
        "pipeline_health": get_pipeline_health(),
    }


@app.get("/stats")
def get_dashboard_stats() -> Dict[str, Any]:
    """Return real aggregate account, risk-distribution, and activity metrics."""
    store = get_data_store()
    accounts = store.ordered_accounts
    total_accounts = len(accounts)

    distribution = {
        "Critical Risk": 0,
        "High Risk": 0,
        "Medium Risk": 0,
        "Low Risk": 0,
    }
    status_distribution = {
        "Pending Review": 0,
        "Under Review": 0,
        "Confirmed Suspicious": 0,
        "Cleared": 0,
    }
    for acc in accounts:
        cat = acc.get("risk_category", "Low Risk")
        if cat in distribution:
            distribution[cat] += 1
        else:
            distribution["Low Risk"] += 1

        st = acc.get("investigation_status", "Pending Review")
        if st in status_distribution:
            status_distribution[st] += 1
        else:
            status_distribution["Pending Review"] += 1

    elevated_risk_count = distribution["Critical Risk"] + distribution["High Risk"]
    reviewed_accounts = status_distribution["Confirmed Suspicious"] + status_distribution["Cleared"]

    return {
        "total_accounts": total_accounts,
        "total_transactions": len(store.transactions),
        "high_risk_accounts": elevated_risk_count,
        "critical_risk_accounts": distribution["Critical Risk"],
        "medium_risk_accounts": distribution["Medium Risk"],
        "low_risk_accounts": distribution["Low Risk"],
        "reviewed_accounts": reviewed_accounts,
        "pending_review_accounts": status_distribution["Pending Review"] + status_distribution["Under Review"],
        "risk_distribution": distribution,
        "status_distribution": status_distribution,
        "activity_buckets": store.activity_buckets,
    }


@app.get("/accounts")
def get_accounts(
    limit: int = Query(50, ge=1, le=500, description="Maximum number of accounts to return."),
    offset: int = Query(0, ge=0, description="Pagination offset."),
    search: Optional[str] = Query(None, description="Case-insensitive filter by account ID or name."),
    risk_category: Optional[str] = Query(None, description="Filter by risk category (e.g. Critical Risk, High Risk)."),
    reviewed_only: bool = Query(False, description="Return only accounts with Confirmed Suspicious or Cleared status."),
) -> List[Dict[str, Any]]:
    store = get_data_store()
    results = store.ordered_accounts

    if reviewed_only:
        results = [
            acc
            for acc in results
            if acc.get("investigation_status") in {"Confirmed Suspicious", "Cleared"}
        ]

    if search is not None and search.strip():
        q = search.strip().lower()
        results = [
            acc
            for acc in results
            if q in acc["account_id"].lower() or q in acc["name"].lower()
        ]

    if risk_category is not None and risk_category.strip() and risk_category.strip().lower() != "all":
        cat_q = risk_category.strip().lower()
        if cat_q == "high":
            results = [acc for acc in results if acc["risk_score"] >= 50]
        elif cat_q == "medium":
            results = [acc for acc in results if 25 <= acc["risk_score"] < 50]
        elif cat_q == "low":
            results = [acc for acc in results if acc["risk_score"] < 25]
        else:
            results = [acc for acc in results if acc.get("risk_category", "").lower() == cat_q]

    return results[offset : offset + limit]


@app.get("/accounts/{account_id}")
def get_account(account_id: str) -> Dict[str, Any]:
    cleaned_id = _validate_account_id(account_id)
    store = get_data_store()
    account = store.accounts_by_id.get(cleaned_id)
    if account is None:
        raise HTTPException(status_code=404, detail="Account not found")
    return account


@app.get("/transactions")
def get_transactions(
    limit: int = Query(100, ge=1, le=1000, description="Maximum number of transactions to return."),
    offset: int = Query(0, ge=0, description="Pagination offset."),
) -> List[Dict[str, Any]]:
    store = get_data_store()
    return store.transactions[offset : offset + limit]


@app.get("/accounts/{account_id}/transactions")
def get_account_transactions(
    account_id: str,
    limit: int = Query(200, ge=1, le=1000, description="Maximum number of account transactions to return."),
    transaction_type: Optional[str] = Query(None, description="Filter by Incoming or Outgoing."),
) -> List[Dict[str, Any]]:
    cleaned_id = _validate_account_id(account_id)
    store = get_data_store()
    if cleaned_id not in store.accounts_by_id:
        raise HTTPException(status_code=404, detail="Account not found")

    txns = store.txns_by_account.get(cleaned_id, [])
    if transaction_type is not None and transaction_type.strip() and transaction_type.strip().lower() != "all":
        tt_q = transaction_type.strip().lower()
        if tt_q not in {"incoming", "outgoing"}:
            raise HTTPException(
                status_code=400,
                detail="transaction_type must be 'Incoming', 'Outgoing', or 'All'.",
            )
        txns = [t for t in txns if t["transaction_type"].lower() == tt_q]

    return txns[:limit]


@app.get("/accounts/{account_id}/features")
def get_account_features(account_id: str) -> Dict[str, Any]:
    cleaned_id = _validate_account_id(account_id)
    store = get_data_store()
    if cleaned_id not in store.accounts_by_id:
        raise HTTPException(status_code=404, detail="Account not found")

    txns = store.txns_by_account.get(cleaned_id, [])
    try:
        return get_account_features_payload(
            cleaned_id,
            transactions=None if not store.accounts_df.empty else txns,
        )
    except KeyError:
        return get_account_features_payload(cleaned_id, transactions=txns)


@app.get("/accounts/{account_id}/risk")
def get_account_risk(account_id: str) -> Dict[str, Any]:
    cleaned_id = _validate_account_id(account_id)
    store = get_data_store()
    if cleaned_id not in store.accounts_by_id:
        raise HTTPException(status_code=404, detail="Account not found")

    txns = store.txns_by_account.get(cleaned_id, [])
    try:
        # Use stored dataset features + graph indicators when available, or live transactions
        payload = get_account_risk_payload(
            cleaned_id,
            transactions=None if not store.accounts_df.empty else txns,
            model_name="best",
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"ML model unavailable: {exc}")
    except KeyError:
        payload = get_account_risk_payload(cleaned_id, transactions=txns, model_name="best")

    account_meta = store.accounts_by_id[cleaned_id]
    payload["investigation_status"] = account_meta["investigation_status"]
    if account_meta.get("status_updated_at"):
        payload["status_updated_at"] = account_meta["status_updated_at"]
    if account_meta.get("investigation_note"):
        payload["investigation_note"] = account_meta["investigation_note"]
    return payload


@app.patch("/accounts/{account_id}/status")
def patch_account_status(
    account_id: str,
    payload: InvestigationStatusUpdate,
) -> Dict[str, Any]:
    """Persistently update an account's manual investigation status."""
    cleaned_id = _validate_account_id(account_id)
    store = get_data_store()
    if cleaned_id not in store.accounts_by_id:
        raise HTTPException(status_code=404, detail="Account not found")

    try:
        return store.update_account_status(
            account_id=cleaned_id,
            status=payload.status,
            note=payload.note,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/accounts/{account_id}/network")
def get_account_network(
    account_id: str,
    limit: int = Query(50, ge=1, le=200, description="Maximum number of edges to include."),
) -> Dict[str, Any]:
    """Return 1-hop ego transaction network formatted for frontend visualization."""
    cleaned_id = _validate_account_id(account_id)
    store = get_data_store()
    if cleaned_id not in store.accounts_by_id:
        raise HTTPException(status_code=404, detail="Account not found")

    txns = store.txns_by_account.get(cleaned_id, [])[:limit]
    graph = nx.MultiDiGraph()
    graph.add_node(cleaned_id)
    for tx in txns:
        graph.add_edge(
            tx["sender"],
            tx["receiver"],
            transaction_id=tx["transaction_id"],
            amount=tx["amount"],
            timestamp=tx["date"],
        )

    sankey = to_sankey_data(graph)
    return {
        "account_id": cleaned_id,
        "node_count": graph.number_of_nodes(),
        "edge_count": graph.number_of_edges(),
        "sankey": sankey,
        "transactions": txns,
    }


@app.get("/graph/summary")
def get_graph_summary() -> Dict[str, Any]:
    """Return global NetworkX graph pattern summary and top flagged accounts."""
    store = get_data_store()
    top_network_accounts = [
        acc for acc in store.ordered_accounts if acc.get("suspicious_pattern_count", 0) > 0
    ][:12]
    return {
        "summary": store.graph_summary,
        "top_flagged_accounts": top_network_accounts,
    }
