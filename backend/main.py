from fastapi import FastAPI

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