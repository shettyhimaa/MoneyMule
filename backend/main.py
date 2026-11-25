
from fastapi import FastAPI, HTTPException
from ml.risk_features import extract_account_features

app = FastAPI(title="Money Mule Detection API")


# Demo account data
accounts = [
    {
        "account_id": "ACC001",
        "name": "Rahul",
        "account_type": "Savings",
        "risk_score": 82,
    },
    {
        "account_id": "ACC002",
        "name": "Priya",
        "account_type": "Current",
        "risk_score": 55,
    },
    {
        "account_id": "ACC003",
        "name": "Amit",
        "account_type": "Savings",
        "risk_score": 25,
    },
]


# Demo transaction data
transactions = [
    {
        "transaction_id": "TXN001",
        "sender": "ACC001",
        "receiver": "ACC002",
        "amount": 25000,
        "timestamp": "2026-10-10 10:00:00",
    },
    {
        "transaction_id": "TXN002",
        "sender": "ACC002",
        "receiver": "ACC003",
        "amount": 22000,
        "timestamp": "2026-10-10 10:05:00",
    },
    {
        "transaction_id": "TXN003",
        "sender": "ACC003",
        "receiver": "ACC001",
        "amount": 5000,
        "timestamp": "2026-10-10 10:30:00",
    },
]


@app.get("/")
def home():
    return {
        "message": "Money Mule Detection API is running"
    }


@app.get("/accounts")
def get_accounts():
    return accounts


@app.get("/accounts/{account_id}")
def get_account(account_id: str):
    for account in accounts:
        if account["account_id"] == account_id:
            return account

    raise HTTPException(
        status_code=404,
        detail="Account not found",
    )


@app.get("/transactions")
def get_transactions():
    return transactions


@app.get("/accounts/{account_id}/transactions")
def get_account_transactions(account_id: str):
    account_exists = any(
        account["account_id"] == account_id
        for account in accounts
    )

    if not account_exists:
        raise HTTPException(
            status_code=404,
            detail="Account not found",
        )

    return [
        transaction
        for transaction in transactions
        if (
            transaction["sender"] == account_id
            or transaction["receiver"] == account_id
        )
    ]


@app.get("/accounts/{account_id}/features")
def get_account_features(account_id: str):
    account_exists = any(
        account["account_id"] == account_id
        for account in accounts
    )

    if not account_exists:
        raise HTTPException(
            status_code=404,
            detail="Account not found",
        )

    features = extract_account_features(
        get_transactions(),
        account_id,
    )

    minimum_gap = features.get("minimum_time_gap_minutes")

    return {
        "account_id": account_id,
        "features": features,
        "rapid_transaction_indicator": (
            minimum_gap is not None and minimum_gap <= 5
        ),
        "indicator_note": (
            "A short transaction gap is a behavioural indicator "
            "for review, not proof of fraud."
        ),
    }


@app.get("/accounts/{account_id}/risk")
def get_account_risk(account_id: str):
    account_exists = any(
        account["account_id"] == account_id
        for account in accounts
    )

    if not account_exists:
        raise HTTPException(
            status_code=404,
            detail="Account not found",
        )

    features = extract_account_features(
        get_transactions(),
        account_id,
    )

    # Illustrative rule-based demo score, not trained ML
    score = 0
    reasons = []

    if features.get("total_transaction_count", 0) >= 5:
        score += 15
        reasons.append("High transaction frequency")

    if features.get("transaction_amount_range", 0) >= 20000:
        score += 15
        reasons.append("Large variation in transaction amounts")

    if features.get("net_flow", 0) < 0:
        score += 10
        reasons.append("Outgoing money exceeds incoming money")

    minimum_gap = features.get("minimum_time_gap_minutes")

    if minimum_gap is not None and minimum_gap <= 5:
        score += 20
        reasons.append("Very short gap between transactions")

    score = min(score, 100)

    if score >= 40:
        category = "High Review Priority"
    elif score >= 20:
        category = "Medium Review Priority"
    else:
        category = "Low Review Priority"

    return {
        "account_id": account_id,
        "risk_score": score,
        "risk_category": category,
        "behavioural_features": features,
        "reasons": reasons,
        "disclaimer": (
            "This is a demo rule-based score for review prioritisation, "
            "not a trained ML prediction or proof of fraud."
        ),
    }
