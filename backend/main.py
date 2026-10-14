from fastapi import FastAPI, HTTPException

app = FastAPI(title="Money Mule Detection API")


@app.get("/")
def home():
    return {
        "message": "Money Mule Detection API is running"
    }


@app.get("/accounts")
def get_accounts():
    return [
        {
            "account_id": "ACC001",
            "name": "Rahul",
            "account_type": "Savings",
            "risk_score": 82
        },
        {
            "account_id": "ACC002",
            "name": "Priya",
            "account_type": "Savings",
            "risk_score": 25
        },
        {
            "account_id": "ACC003",
            "name": "Arjun",
            "account_type": "Current",
            "risk_score": 67
        }
    ]
@app.get("/accounts/{account_id}")
def get_account(account_id: str):
    accounts = get_accounts()

    for account in accounts:
        if account["account_id"] == account_id:
            return account

    raise HTTPException(
        status_code=404,
        detail="Account not found"
    )

@app.get("/transactions")
def get_transactions():
    transactions = [
        {
            "transaction_id": "TXN001",
            "sender": "ACC001",
            "receiver": "ACC002",
            "amount": 25000,
            "timestamp": "2026-10-10 10:30:00"
        },
        {
            "transaction_id": "TXN002",
            "sender": "ACC002",
            "receiver": "ACC003",
            "amount": 22000,
            "timestamp": "2026-10-10 10:35:00"
        },
        {
            "transaction_id": "TXN003",
            "sender": "ACC003",
            "receiver": "ACC001",
            "amount": 5000,
            "timestamp": "2026-10-10 11:00:00"
        }
    ]

    return transactions

@app.get("/accounts/{account_id}/transactions")
def get_account_transactions(account_id: str):
    transactions = get_transactions()

    account_transactions = [
        transaction
        for transaction in transactions
        if transaction["sender"] == account_id
        or transaction["receiver"] == account_id
    ]

    if not account_transactions:
        raise HTTPException(
            status_code=404,
            detail="No transactions found for this account"
        )

    return account_transactions

@app.get("/accounts/{account_id}/risk")
def get_account_risk(account_id: str):
    accounts = get_accounts()

    for account in accounts:
        if account["account_id"] == account_id:
            score = account["risk_score"]

            if score >= 70:
                category = "High Risk"
            elif score >= 40:
                category = "Medium Risk"
            else:
                category = "Low Risk"

            return {
                "account_id": account_id,
                "risk_score": score,
                "risk_category": category,
                "message": "This score indicates a demo risk level, not proof of fraud."
            }

    raise HTTPException(
        status_code=404,
        detail="Account not found"
    )
