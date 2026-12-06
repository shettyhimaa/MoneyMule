from sqlalchemy.dialects.mysql import insert
from sqlalchemy import select

from backend.database import SessionLocal, Base, engine
from backend.models import (
    Account,
    Transaction,
    RiskAssessment,
    InvestigationLog,
)
from backend.data_loader import get_data_store


BATCH_SIZE = 1000


def migrate_data():

    print("\nCreating MySQL tables...")
    Base.metadata.create_all(bind=engine)
    print("MySQL tables created successfully!")

    store = get_data_store()

    db = SessionLocal()

    try:
        print("\nStarting MoneyMule MySQL Migration...")

        # --------------------------------
        # 1. MIGRATE ACCOUNTS
        # --------------------------------

        accounts = store.ordered_accounts

        account_data = [
            {
                "account_id": a["account_id"],
                "name": a["name"],
                "account_type": a["account_type"],
                "risk_score": a["risk_score"],
                "risk_category": a["risk_category"],
                "investigation_status": a["investigation_status"],
                "ml_probability": a["ml_probability"],
                "total_volume": a["total_volume"],
                "transaction_count": a["transaction_count"],
                "incoming_amount": a["incoming_amount"],
                "outgoing_amount": a["outgoing_amount"],
                "connected_accounts": a["connected_accounts"],
                "suspicious_pattern_count": a["suspicious_pattern_count"],
            }
            for a in accounts
        ]

        for i in range(0, len(account_data), BATCH_SIZE):
            batch = account_data[i:i + BATCH_SIZE]

            stmt = insert(Account).values(batch)

            stmt = stmt.on_duplicate_key_update(
                **{
                    key: stmt.inserted[key]
                    for key in batch[0]
                    if key != "account_id"
                }
            )

            db.execute(stmt)

        print(f"Accounts migrated: {len(account_data)}")

        # --------------------------------
        # 2. MIGRATE TRANSACTIONS
        # --------------------------------

        transactions = store.transactions

        transaction_data = [
            {
                "transaction_id": t["transaction_id"],
                "sender": t["sender"],
                "receiver": t["receiver"],
                "amount": t["amount"],
                "timestamp": t["timestamp"],
                "transaction_date": t["date"],
                "transaction_type": t["transaction_type"],
            }
            for t in transactions
        ]

        for i in range(0, len(transaction_data), BATCH_SIZE):
            batch = transaction_data[i:i + BATCH_SIZE]

            stmt = insert(Transaction).values(batch)

            stmt = stmt.on_duplicate_key_update(
                amount=stmt.inserted.amount,
                timestamp=stmt.inserted.timestamp,
                transaction_date=stmt.inserted.transaction_date,
            )

            db.execute(stmt)

        print(f"Transactions migrated: {len(transaction_data)}")

        # --------------------------------
        # 3. MIGRATE RISK ASSESSMENTS
        # --------------------------------

        existing_ids = set(
            db.scalars(
                select(RiskAssessment.account_id).distinct()
            ).all()
        )

        risk_data = [
            {
                "account_id": a["account_id"],
                "risk_score": a["risk_score"],
                "ml_probability": a["ml_probability"],
                "risk_category": a["risk_category"],
            }
            for a in accounts
            if a["account_id"] not in existing_ids
        ]

        for i in range(0, len(risk_data), BATCH_SIZE):
            db.execute(
                insert(RiskAssessment).values(
                    risk_data[i:i + BATCH_SIZE]
                )
            )

        print(f"Risk assessments inserted: {len(risk_data)}")

        # --------------------------------
        # 4. MIGRATE INVESTIGATION LOGS
        # --------------------------------

        existing_logs = {
            (account_id, status, note)
            for account_id, status, note in db.execute(
                select(
                    InvestigationLog.account_id,
                    InvestigationLog.status,
                    InvestigationLog.note,
                )
            ).all()
        }

        log_data = []

        for account_id, entry in store.status_overrides.items():
            status = entry.get("investigation_status")
            note = entry.get("note")

            if status and (account_id, status, note) not in existing_logs:
                log_data.append({
                    "account_id": account_id,
                    "status": status,
                    "note": note,
                })

        for i in range(0, len(log_data), BATCH_SIZE):
            db.execute(
                insert(InvestigationLog).values(
                    log_data[i:i + BATCH_SIZE]
                )
            )

        print(f"Investigation logs inserted: {len(log_data)}")

        db.commit()

        print("\n================================")
        print("MYSQL MIGRATION COMPLETED!")
        print("================================")

    except Exception as e:
        db.rollback()
        print("Migration failed:", str(e))
        raise

    finally:
        db.close()


if __name__ == "__main__":
    migrate_data()