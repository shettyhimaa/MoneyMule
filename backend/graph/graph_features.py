"""
Graph Feature Extraction Module for Money Mule Detection.

This module computes account-level graph features from a directed transaction graph
(NetworkX MultiDiGraph). These features capture transaction volume, directional flow,
counterparty diversity, and net balance changes, which serve as foundational signals
for both rule-based pattern detection and machine learning anomaly detection.
"""

from typing import Any, Dict, Optional, Union
import networkx as nx
import pandas as pd


def extract_account_features(
    graph: nx.MultiDiGraph,
    as_dataframe: bool = True
) -> Union[pd.DataFrame, Dict[str, Dict[str, Any]]]:
    """
    Extract account-level features from a financial transaction graph.

    Parameters:
    -----------
    graph : nx.MultiDiGraph
        Directed multigraph where nodes are account IDs and edges represent
        transfers containing 'amount' and 'timestamp' attributes.
    as_dataframe : bool, default True
        If True, returns a pandas DataFrame indexed by account ID.
        If False, returns a dictionary mapping account_id -> feature dict.

    Returns:
    --------
    pd.DataFrame or Dict[str, Dict[str, Any]]:
        Account features including:
        - incoming_tx_count: Total incoming transactions
        - outgoing_tx_count: Total outgoing transactions
        - total_incoming_amount: Sum of money received
        - total_outgoing_amount: Sum of money sent
        - unique_senders: Distinct sender accounts
        - unique_receivers: Distinct receiver accounts
        - in_degree: Total incoming edges
        - out_degree: Total outgoing edges
        - total_tx_count: in_degree + out_degree
        - net_flow: total_incoming_amount - total_outgoing_amount
        - pass_through_ratio: total_outgoing_amount / total_incoming_amount (clamped)
        - turnover_ratio: min(in, out) / max(in, out)
    """
    if not isinstance(graph, (nx.MultiDiGraph, nx.DiGraph)):
        raise TypeError("Input graph must be a NetworkX MultiDiGraph or DiGraph.")

    features: Dict[str, Dict[str, Any]] = {}

    for account_id in graph.nodes():
        # Inbound transactions: predecessors sending to this account
        in_edges = graph.in_edges(account_id, data=True)
        # Outbound transactions: this account sending to successors
        out_edges = graph.out_edges(account_id, data=True)

        # Transaction counts (in a MultiDiGraph, in_edges counts each transfer)
        incoming_tx_count = len(in_edges)
        outgoing_tx_count = len(out_edges)
        total_tx_count = incoming_tx_count + outgoing_tx_count

        # Financial volume calculations
        total_incoming_amount = sum(
            float(data.get("amount", 0.0)) for _, _, data in in_edges
        )
        total_outgoing_amount = sum(
            float(data.get("amount", 0.0)) for _, _, data in out_edges
        )

        # Unique counterparties (unique senders and unique receivers)
        unique_senders = len(set(sender for sender, _, _ in in_edges))
        unique_receivers = len(set(receiver for _, receiver, _ in out_edges))

        # Degree metrics
        in_degree = incoming_tx_count
        out_degree = outgoing_tx_count

        # Net flow: positive means account accumulated money; negative means net drained
        net_flow = total_incoming_amount - total_outgoing_amount

        # Pass-through ratio: measures how much of incoming money is forwarded out
        # Typical for mule accounts to have pass-through close to 1.0 (80%-100%)
        # For accounts with zero incoming amount, pass-through is 0.0 (no incoming money to forward)
        if total_incoming_amount > 0:
            pass_through_ratio = round(total_outgoing_amount / total_incoming_amount, 4)
        else:
            pass_through_ratio = 0.0

        # Turnover ratio: min(in, out) / max(in, out)
        # 1.0 means perfectly balanced throughput (money in == money out)
        max_flow = max(total_incoming_amount, total_outgoing_amount)
        if max_flow > 0:
            turnover_ratio = round(min(total_incoming_amount, total_outgoing_amount) / max_flow, 4)
        else:
            turnover_ratio = 0.0

        # Average transaction amounts
        avg_incoming_amount = (
            round(total_incoming_amount / incoming_tx_count, 2)
            if incoming_tx_count > 0
            else 0.0
        )
        avg_outgoing_amount = (
            round(total_outgoing_amount / outgoing_tx_count, 2)
            if outgoing_tx_count > 0
            else 0.0
        )

        features[str(account_id)] = {
            "account_id": str(account_id),
            "incoming_tx_count": incoming_tx_count,
            "outgoing_tx_count": outgoing_tx_count,
            "total_incoming_amount": round(total_incoming_amount, 2),
            "total_outgoing_amount": round(total_outgoing_amount, 2),
            "unique_senders": unique_senders,
            "unique_receivers": unique_receivers,
            "in_degree": in_degree,
            "out_degree": out_degree,
            "total_tx_count": total_tx_count,
            "net_flow": round(net_flow, 2),
            "pass_through_ratio": pass_through_ratio,
            "turnover_ratio": turnover_ratio,
            "avg_incoming_amount": avg_incoming_amount,
            "avg_outgoing_amount": avg_outgoing_amount,
        }

    # If empty graph, return empty dataframe with standard columns
    columns = [
        "account_id",
        "incoming_tx_count",
        "outgoing_tx_count",
        "total_incoming_amount",
        "total_outgoing_amount",
        "unique_senders",
        "unique_receivers",
        "in_degree",
        "out_degree",
        "total_tx_count",
        "net_flow",
        "pass_through_ratio",
        "turnover_ratio",
        "avg_incoming_amount",
        "avg_outgoing_amount",
    ]

    if not features:
        if as_dataframe:
            return pd.DataFrame(columns=columns).set_index("account_id")
        return {}

    if as_dataframe:
        df = pd.DataFrame.from_dict(features, orient="index")
        df.index.name = "account_id"
        return df

    return features


def get_account_feature_summary(graph: nx.MultiDiGraph) -> Dict[str, Any]:
    """
    Generate a JSON-serializable overall summary of graph features across all accounts.
    Useful for dashboard overviews and backend API summary endpoints.
    """
    df = extract_account_features(graph, as_dataframe=True)

    if df.empty:
        return {
            "total_accounts": 0,
            "total_transactions": 0,
            "total_volume": 0.0,
            "avg_tx_per_account": 0.0,
            "max_in_degree": 0,
            "max_out_degree": 0,
        }

    return {
        "total_accounts": int(len(df)),
        "total_transactions": int(df["incoming_tx_count"].sum()),
        "total_volume": float(round(df["total_incoming_amount"].sum(), 2)),
        "avg_tx_per_account": float(round(df["total_tx_count"].mean(), 2)),
        "max_in_degree": int(df["in_degree"].max()),
        "max_out_degree": int(df["out_degree"].max()),
    }
