"""FastAPI backend application for MoneyMule risk screening and investigation."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

import networkx as nx

from fastapi import (
    FastAPI,
    HTTPException,
    Query,
    Depends,
)

from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from sqlalchemy import or_

from backend.database import get_db
from backend.models import (
    Account,
    Transaction,
    RiskAssessment,
    InvestigationLog,
)

from backend.data_loader import get_data_store
from backend.graph.visualization import to_sankey_data

from ml.integration import (
    get_account_features_payload,
    get_account_risk_payload,
    get_pipeline_health,
)


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Money Mule Detection API",
    description=(
        "Backend API for account risk assessment, "
        "behavioural feature extraction, and transaction network analysis."
    ),
    version="2.0.0",
)


# --------------------------------------------------
# CORS CONFIGURATION
# --------------------------------------------------

_raw_origins = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:3000,http://127.0.0.1:3000",
)

ALLOWED_ORIGINS = [
    origin.strip()
    for origin in _raw_origins.split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


# --------------------------------------------------
# REQUEST MODELS
# --------------------------------------------------

class InvestigationStatusUpdate(BaseModel):

    status: Literal[
        "Pending Review",
        "Under Review",
        "Confirmed Suspicious",
        "Cleared",
    ]

    note: Optional[str] = Field(
        default=None,
        max_length=500,
    )


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def _validate_account_id(account_id: str) -> str:

    cleaned = account_id.strip() if account_id else ""

    if not cleaned:
        raise HTTPException(
            status_code=400,
            detail="Account ID must not be empty.",
        )

    return cleaned


def _account_to_dict(account: Account) -> Dict[str, Any]:

    return {
        "account_id": account.account_id,
        "name": account.name,
        "account_type": account.account_type,
        "risk_score": account.risk_score,
        "risk_category": account.risk_category,
        "investigation_status": account.investigation_status,
        "ml_probability": account.ml_probability,
        "total_volume": account.total_volume,
        "transaction_count": account.transaction_count,
        "incoming_amount": account.incoming_amount,
        "outgoing_amount": account.outgoing_amount,
        "connected_accounts": account.connected_accounts,
        "suspicious_pattern_count": account.suspicious_pattern_count,
    }


def _transaction_to_dict(
    transaction: Transaction,
    transaction_type: str = "Transfer",
) -> Dict[str, Any]:

    return {
        "transaction_id": transaction.transaction_id,
        "sender": transaction.sender,
        "receiver": transaction.receiver,
        "amount": transaction.amount,
        "timestamp": transaction.timestamp,
        "date": transaction.transaction_date,
        "transaction_type": transaction_type,
    }


# --------------------------------------------------
# HOME
# --------------------------------------------------

@app.get("/")
def home() -> Dict[str, Any]:

    store = get_data_store()

    return {
        "message": "Money Mule Detection API is running",
        "database": "MySQL",
        "accounts_loaded": len(store.ordered_accounts),
        "transactions_loaded": len(store.transactions),
        "pipeline_health": get_pipeline_health(),
    }


# --------------------------------------------------
# DASHBOARD STATISTICS
# --------------------------------------------------

@app.get("/stats")
def get_dashboard_stats(
    db: Session = Depends(get_db),
) -> Dict[str, Any]:

    total_accounts = db.query(Account).count()
    total_transactions = db.query(Transaction).count()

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

    account_records = db.query(
        Account.risk_category,
        Account.investigation_status,
    ).all()

    for risk_category, investigation_status in account_records:

        if risk_category in distribution:
            distribution[risk_category] += 1
        else:
            distribution["Low Risk"] += 1

        if investigation_status in status_distribution:
            status_distribution[investigation_status] += 1
        else:
            status_distribution["Pending Review"] += 1

    elevated_risk_count = (
        distribution["Critical Risk"]
        + distribution["High Risk"]
    )

    reviewed_accounts = (
        status_distribution["Confirmed Suspicious"]
        + status_distribution["Cleared"]
    )

    store = get_data_store()

    return {
        "total_accounts": total_accounts,
        "total_transactions": total_transactions,
        "high_risk_accounts": elevated_risk_count,
        "critical_risk_accounts": distribution["Critical Risk"],
        "medium_risk_accounts": distribution["Medium Risk"],
        "low_risk_accounts": distribution["Low Risk"],
        "reviewed_accounts": reviewed_accounts,
        "pending_review_accounts": (
            status_distribution["Pending Review"]
            + status_distribution["Under Review"]
        ),
        "risk_distribution": distribution,
        "status_distribution": status_distribution,
        "activity_buckets": store.activity_buckets,
    }


# --------------------------------------------------
# GET ALL ACCOUNTS
# --------------------------------------------------

@app.get("/accounts")
def get_accounts(
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    search: Optional[str] = Query(None),
    risk_category: Optional[str] = Query(None),
    reviewed_only: bool = Query(False),
    db: Session = Depends(get_db),
) -> List[Dict[str, Any]]:

    query = db.query(Account)

    # Search by account ID or name
    if search and search.strip():

        search_term = f"%{search.strip()}%"

        query = query.filter(
            or_(
                Account.account_id.ilike(search_term),
                Account.name.ilike(search_term),
            )
        )

    # Reviewed accounts only
    if reviewed_only:

        query = query.filter(
            Account.investigation_status.in_(
                ["Confirmed Suspicious", "Cleared"]
            )
        )

    # Risk category filtering
    if risk_category and risk_category.strip().lower() != "all":

        category = risk_category.strip().lower()

        if category == "high":

            query = query.filter(
                Account.risk_score >= 50
            )

        elif category == "medium":

            query = query.filter(
                Account.risk_score >= 25,
                Account.risk_score < 50,
            )

        elif category == "low":

            query = query.filter(
                Account.risk_score < 25
            )

        else:

            query = query.filter(
                Account.risk_category.ilike(
                    risk_category.strip()
                )
            )

    accounts = (
        query
        .order_by(Account.risk_score.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )

    return [
        _account_to_dict(account)
        for account in accounts
    ]


# --------------------------------------------------
# GET SINGLE ACCOUNT
# --------------------------------------------------

@app.get("/accounts/{account_id}")
def get_account(
    account_id: str,
    db: Session = Depends(get_db),
) -> Dict[str, Any]:

    cleaned_id = _validate_account_id(account_id)

    account = (
        db.query(Account)
        .filter(Account.account_id == cleaned_id)
        .first()
    )

    if account is None:

        raise HTTPException(
            status_code=404,
            detail="Account not found",
        )

    return _account_to_dict(account)


# --------------------------------------------------
# GET ALL TRANSACTIONS
# --------------------------------------------------

@app.get("/transactions")
def get_transactions(
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
) -> List[Dict[str, Any]]:

    transactions = (
        db.query(Transaction)
        .order_by(Transaction.timestamp.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )

    return [
        _transaction_to_dict(transaction)
        for transaction in transactions
    ]


# --------------------------------------------------
# GET ACCOUNT TRANSACTIONS
# --------------------------------------------------

@app.get("/accounts/{account_id}/transactions")
def get_account_transactions(
    account_id: str,
    limit: int = Query(200, ge=1, le=1000),
    transaction_type: Optional[str] = Query(None),
    db: Session = Depends(get_db),
) -> List[Dict[str, Any]]:

    cleaned_id = _validate_account_id(account_id)

    account = (
        db.query(Account)
        .filter(Account.account_id == cleaned_id)
        .first()
    )

    if account is None:

        raise HTTPException(
            status_code=404,
            detail="Account not found",
        )

    query = db.query(Transaction).filter(
        or_(
            Transaction.sender == cleaned_id,
            Transaction.receiver == cleaned_id,
        )
    )

    if transaction_type and transaction_type.strip().lower() != "all":

        tt = transaction_type.strip().lower()

        if tt not in {"incoming", "outgoing"}:

            raise HTTPException(
                status_code=400,
                detail=(
                    "transaction_type must be "
                    "'Incoming', 'Outgoing', or 'All'."
                ),
            )

        if tt == "incoming":

            query = query.filter(
                Transaction.receiver == cleaned_id
            )

        else:

            query = query.filter(
                Transaction.sender == cleaned_id
            )

    transactions = (
        query
        .order_by(Transaction.timestamp.desc())
        .limit(limit)
        .all()
    )

    results = []

    for transaction in transactions:

        if transaction.receiver == cleaned_id:
            tx_type = "Incoming"
        else:
            tx_type = "Outgoing"

        results.append(
            _transaction_to_dict(
                transaction,
                tx_type,
            )
        )

    return results


# --------------------------------------------------
# ACCOUNT FEATURES
# --------------------------------------------------

@app.get("/accounts/{account_id}/features")
def get_account_features(
    account_id: str,
) -> Dict[str, Any]:

    cleaned_id = _validate_account_id(account_id)

    store = get_data_store()

    if cleaned_id not in store.accounts_by_id:

        raise HTTPException(
            status_code=404,
            detail="Account not found",
        )

    txns = store.txns_by_account.get(cleaned_id, [])

    try:

        return get_account_features_payload(
            cleaned_id,
            transactions=None if not store.accounts_df.empty else txns,
        )

    except KeyError:

        return get_account_features_payload(
            cleaned_id,
            transactions=txns,
        )


# --------------------------------------------------
# ACCOUNT RISK ASSESSMENT
# --------------------------------------------------

@app.get("/accounts/{account_id}/risk")
def get_account_risk(
    account_id: str,
    db: Session = Depends(get_db),
) -> Dict[str, Any]:

    cleaned_id = _validate_account_id(account_id)

    store = get_data_store()

    if cleaned_id not in store.accounts_by_id:

        raise HTTPException(
            status_code=404,
            detail="Account not found",
        )

    txns = store.txns_by_account.get(cleaned_id, [])

    try:

        payload = get_account_risk_payload(
            cleaned_id,
            transactions=None if not store.accounts_df.empty else txns,
            model_name="best",
        )

    except FileNotFoundError as exc:

        raise HTTPException(
            status_code=503,
            detail=f"ML model unavailable: {exc}",
        )

    except KeyError:

        payload = get_account_risk_payload(
            cleaned_id,
            transactions=txns,
            model_name="best",
        )

    # Get current investigation status from MySQL
    account = (
        db.query(Account)
        .filter(Account.account_id == cleaned_id)
        .first()
    )

    if account is not None:

        payload["investigation_status"] = account.investigation_status

    return payload


# --------------------------------------------------
# UPDATE INVESTIGATION STATUS
# --------------------------------------------------

@app.patch("/accounts/{account_id}/status")
def patch_account_status(
    account_id: str,
    payload: InvestigationStatusUpdate,
    db: Session = Depends(get_db),
) -> Dict[str, Any]:

    cleaned_id = _validate_account_id(account_id)

    account = (
        db.query(Account)
        .filter(Account.account_id == cleaned_id)
        .first()
    )

    if account is None:

        raise HTTPException(
            status_code=404,
            detail="Account not found",
        )

    try:

        # Update MySQL account status
        account.investigation_status = payload.status

        # Create investigation history record
        log = InvestigationLog(
            account_id=cleaned_id,
            status=payload.status,
            note=payload.note,
        )

        db.add(log)

        db.commit()

        db.refresh(account)

        # Keep existing in-memory data store synchronized
        store = get_data_store()

        try:

            store.update_account_status(
                account_id=cleaned_id,
                status=payload.status,
                note=payload.note,
            )

        except ValueError:
            pass

        return {
            "message": "Investigation status updated successfully",
            "account_id": cleaned_id,
            "investigation_status": account.investigation_status,
            "note": payload.note,
        }

    except Exception as exc:

        db.rollback()

        raise HTTPException(
            status_code=500,
            detail=f"Failed to update investigation status: {str(exc)}",
        )


# --------------------------------------------------
# ACCOUNT NETWORK
# --------------------------------------------------

@app.get("/accounts/{account_id}/network")
def get_account_network(
    account_id: str,
    limit: int = Query(50, ge=1, le=200),
) -> Dict[str, Any]:

    cleaned_id = _validate_account_id(account_id)

    store = get_data_store()

    if cleaned_id not in store.accounts_by_id:

        raise HTTPException(
            status_code=404,
            detail="Account not found",
        )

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


# --------------------------------------------------
# GLOBAL GRAPH SUMMARY
# --------------------------------------------------

@app.get("/graph/summary")
def get_graph_summary() -> Dict[str, Any]:

    store = get_data_store()

    top_network_accounts = [
        acc
        for acc in store.ordered_accounts
        if acc.get("suspicious_pattern_count", 0) > 0
    ][:12]

    return {
        "summary": store.graph_summary,
        "top_flagged_accounts": top_network_accounts,
    }


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health_check(
    db: Session = Depends(get_db),
) -> Dict[str, Any]:

    try:

        db.query(Account).limit(1).all()

        return {
            "status": "healthy",
            "database": "connected",
            "database_type": "MySQL",
            "ml_pipeline": get_pipeline_health(),
        }

    except Exception as exc:

        raise HTTPException(
            status_code=503,
            detail=f"Database connection failed: {str(exc)}",
        )