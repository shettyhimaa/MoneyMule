
import pandas as pd
import networkx as nx
import math


def build_transaction_graph(transactions):
    """
    Build a directed transaction graph.

    Nodes = Bank accounts
    Edges = Money transfers
    """

    required_columns = {
        "transaction_id",
        "sender_id",
        "receiver_id",
        "amount",
        "timestamp"
    }

    # Check whether all required columns exist
    missing = required_columns - set(transactions.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    graph = nx.MultiDiGraph()

    seen_transactions = set()

    # Process every transaction
    for row in transactions.to_dict(orient="records"):

        # Validate transaction ID
        transaction_id = row["transaction_id"]

        if pd.isna(transaction_id) or not str(transaction_id).strip():
            raise ValueError("Transaction ID cannot be empty.")

        transaction_id = str(transaction_id).strip()

        if transaction_id in seen_transactions:
            raise ValueError(f"Duplicate transaction ID: {transaction_id}")

        seen_transactions.add(transaction_id)

        # Validate account IDs
        sender = row["sender_id"]
        receiver = row["receiver_id"]

        if pd.isna(sender) or pd.isna(receiver):
            raise ValueError("Account IDs cannot be empty.")

        sender = str(sender).strip()
        receiver = str(receiver).strip()

        if not sender or not receiver:
            raise ValueError("Account IDs cannot be empty.")

        # Validate transaction amount
        try:
            amount = float(row["amount"])
        except (TypeError, ValueError):
            raise ValueError("Invalid transaction amount.")

        if not math.isfinite(amount) or amount < 0:
            raise ValueError("Amount must be a valid non-negative number.")

        # Validate timestamp
        timestamp = pd.to_datetime(
            row["timestamp"],
            errors="raise",
            utc=True
        )

        if pd.isna(timestamp):
            raise ValueError("Transaction timestamp cannot be empty.")

        # Add sender and receiver as nodes
        graph.add_node(sender)
        graph.add_node(receiver)

        # Add directed transaction edge
        graph.add_edge(
            sender,
            receiver,
            transaction_id=transaction_id,
            amount=amount,
            timestamp=timestamp.isoformat()
        )

    return graph
