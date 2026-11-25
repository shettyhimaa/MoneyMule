
from datetime import datetime


def extract_account_features(transactions, account_id):
    """Extract behavioural features for one account."""

    incoming = [
        t for t in transactions
        if t.get("receiver") == account_id
    ]

    outgoing = [
        t for t in transactions
        if t.get("sender") == account_id
    ]

    incoming_total = sum(
        float(t.get("amount", 0) or 0)
        for t in incoming
    )

    outgoing_total = sum(
        float(t.get("amount", 0) or 0)
        for t in outgoing
    )

    all_account_transactions = incoming + outgoing

    amounts = [
        float(t.get("amount", 0) or 0)
        for t in all_account_transactions
    ]

    transaction_times = []

    for transaction in all_account_transactions:
        timestamp = transaction.get("timestamp")

        if timestamp:
            try:
                transaction_times.append(
                    datetime.fromisoformat(timestamp)
                )
            except (ValueError, TypeError):
                continue

    transaction_times.sort()

    if len(transaction_times) >= 2:
        time_gaps_minutes = [
            (
                transaction_times[i]
                - transaction_times[i - 1]
            ).total_seconds() / 60
            for i in range(1, len(transaction_times))
        ]

        minimum_time_gap_minutes = min(time_gaps_minutes)
    else:
        minimum_time_gap_minutes = None

    features = {
        "incoming_transaction_count": len(incoming),
        "outgoing_transaction_count": len(outgoing),
        "total_transaction_count": len(all_account_transactions),
        "total_inflow": incoming_total,
        "total_outflow": outgoing_total,
        "unique_senders": len({
            t.get("sender")
            for t in incoming
            if t.get("sender") is not None
        }),
        "unique_receivers": len({
            t.get("receiver")
            for t in outgoing
            if t.get("receiver") is not None
        }),
        "average_incoming_amount": (
            incoming_total / len(incoming)
            if incoming else 0
        ),
        "average_outgoing_amount": (
            outgoing_total / len(outgoing)
            if outgoing else 0
        ),
        "net_flow": incoming_total - outgoing_total,
        "average_transaction_amount": (
            sum(amounts) / len(amounts)
            if amounts else 0
        ),
        "transaction_amount_range": (
            max(amounts) - min(amounts)
            if amounts else 0
        ),
        "minimum_time_gap_minutes": minimum_time_gap_minutes,
    }

    return features
