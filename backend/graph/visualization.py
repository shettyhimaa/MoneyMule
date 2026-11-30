"""
Visualization & Integration Helper Module for Money Mule Detection.

This module formats graph analysis results into structured, JSON-serializable
data structures designed for frontend UI components (React / D3 / Plotly)
and backend FastAPI endpoints:
1. Sankey Diagram data: Nodes and weighted directional links for cash flow visualization.
2. Timeline data: Chronologically sorted transaction stream for temporal replay.
3. Full Graph Analysis Payload: Unified dictionary combining graph features,
   topological patterns, and machine learning anomaly scores.
"""

from typing import Any, Dict, List, Optional, Set, Union
import networkx as nx
import pandas as pd

from .graph_features import extract_account_features, get_account_feature_summary
from .pattern_detection import detect_all_patterns
from .anomaly_detector import detect_anomalies
from .behavioral_features import compute_historical_profiles


def to_sankey_data(
    graph: nx.MultiDiGraph,
    aggregate_by_account_pair: bool = True
) -> Dict[str, Any]:
    """
    Transform a transaction graph into Sankey diagram compatible format.
    Compatible with Plotly (`go.Sankey`), Recharts, D3-sankey, and React Google Charts.

    Parameters:
    -----------
    graph : nx.MultiDiGraph
        Directed transaction multigraph.
    aggregate_by_account_pair : bool, default True
        If True, combines multiple transfers between the same sender and receiver
        into a single aggregated link with total amount.

    Returns:
    --------
    Dict[str, Any]:
        {
            "nodes": [{"id": "A1", "name": "A1", "index": 0}, ...],
            "node_labels": ["A1", "A2", ...],
            "links": [
                {
                    "source": 0,
                    "target": 1,
                    "source_id": "A1",
                    "target_id": "A2",
                    "value": 15000.0,
                    "transaction_count": 2,
                    "transaction_ids": ["T1", "T2"]
                },
                ...
            ]
        }
    """
    if not isinstance(graph, (nx.MultiDiGraph, nx.DiGraph)):
        raise TypeError("Input graph must be a NetworkX MultiDiGraph or DiGraph.")

    nodes_list = sorted(list(graph.nodes()))
    node_to_index = {node_id: idx for idx, node_id in enumerate(nodes_list)}

    nodes = [
        {"id": str(node_id), "name": str(node_id), "index": idx}
        for idx, node_id in enumerate(nodes_list)
    ]
    node_labels = [str(node_id) for node_id in nodes_list]

    links: List[Dict[str, Any]] = []

    if aggregate_by_account_pair:
        pair_aggregates: Dict[tuple, Dict[str, Any]] = {}

        for u, v, data in graph.edges(data=True):
            amt = float(data.get("amount", 0.0))
            tx_id = str(data.get("transaction_id", ""))
            key = (u, v)

            if key not in pair_aggregates:
                pair_aggregates[key] = {
                    "source_idx": node_to_index[u],
                    "target_idx": node_to_index[v],
                    "source_id": str(u),
                    "target_id": str(v),
                    "total_amount": 0.0,
                    "transaction_ids": [],
                }
            pair_aggregates[key]["total_amount"] += amt
            if tx_id:
                pair_aggregates[key]["transaction_ids"].append(tx_id)

        for pair_data in pair_aggregates.values():
            links.append({
                "source": pair_data["source_idx"],
                "target": pair_data["target_idx"],
                "source_id": pair_data["source_id"],
                "target_id": pair_data["target_id"],
                "value": round(pair_data["total_amount"], 2),
                "transaction_count": len(pair_data["transaction_ids"]),
                "transaction_ids": pair_data["transaction_ids"],
            })
    else:
        for u, v, data in graph.edges(data=True):
            amt = float(data.get("amount", 0.0))
            links.append({
                "source": node_to_index[u],
                "target": node_to_index[v],
                "source_id": str(u),
                "target_id": str(v),
                "value": round(amt, 2),
                "transaction_id": str(data.get("transaction_id", "")),
                "timestamp": str(data.get("timestamp", "")),
            })

    return {
        "nodes": nodes,
        "node_labels": node_labels,
        "links": links
    }


def to_timeline_data(
    graph: nx.MultiDiGraph,
    flagged_accounts: Optional[Set[str]] = None
) -> List[Dict[str, Any]]:
    """
    Format transactions into a chronologically sorted timeline.
    Useful for visualizing transaction velocity, sequence of hops, and temporal bursts.

    Parameters:
    -----------
    graph : nx.MultiDiGraph
        Directed transaction multigraph.
    flagged_accounts : Optional[Set[str]], default None
        Set of account IDs flagged by pattern or anomaly detection.
        If provided, flags transactions involving any of these accounts.

    Returns:
    --------
    List[Dict[str, Any]]:
        Sorted list of transaction events with cumulative flow tracking.
    """
    if not isinstance(graph, (nx.MultiDiGraph, nx.DiGraph)):
        raise TypeError("Input graph must be a NetworkX MultiDiGraph or DiGraph.")

    flagged_set = set(flagged_accounts or [])
    events: List[Dict[str, Any]] = []

    for u, v, data in graph.edges(data=True):
        amt = float(data.get("amount", 0.0))
        ts_str = str(data.get("timestamp", ""))
        sender = str(u)
        receiver = str(v)

        events.append({
            "transaction_id": str(data.get("transaction_id", "")),
            "sender_id": sender,
            "receiver_id": receiver,
            "amount": round(amt, 2),
            "timestamp": ts_str,
            "involves_flagged_account": (sender in flagged_set or receiver in flagged_set),
        })

    # Sort events chronologically
    events.sort(key=lambda x: pd.to_datetime(x["timestamp"], errors="coerce"))

    # Add cumulative transaction volume running sum
    running_total = 0.0
    for idx, ev in enumerate(events, start=1):
        running_total += ev["amount"]
        ev["step_order"] = idx
        ev["cumulative_amount"] = round(running_total, 2)

    return events


def export_full_graph_analysis(
    graph: nx.MultiDiGraph,
    anomaly_contamination: Union[float, str] = 0.1,
    cycle_params: Optional[Dict[str, Any]] = None,
    fan_in_params: Optional[Dict[str, Any]] = None,
    fan_out_params: Optional[Dict[str, Any]] = None,
    chain_params: Optional[Dict[str, Any]] = None,
    historical_profiles: Optional[Dict[str, Dict[str, Any]]] = None,
    historical_transactions: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    Execute full graph analytics pipeline:
    1. Account feature extraction
    2. Topological pattern detection (cycles, fan-in, fan-out, chains)
    3. Context-aware anomaly scoring and explainability
    4. Sankey cash-flow diagram data
    5. Chronological transaction timeline data

    Returns a unified JSON-serializable dictionary ready for FastAPI response.
    """
    # 1. Feature extraction
    features_df = extract_account_features(graph, as_dataframe=True)
    summary_metrics = get_account_feature_summary(graph)

    # 2. Pattern detection
    patterns = detect_all_patterns(
        graph,
        cycle_params=cycle_params,
        fan_in_params=fan_in_params,
        fan_out_params=fan_out_params,
        chain_params=chain_params,
    )

    # Resolve historical profiles if raw historical transactions were provided
    hist_profiles = historical_profiles
    if hist_profiles is None and historical_transactions is not None and not historical_transactions.empty:
        hist_profiles = compute_historical_profiles(historical_transactions)

    # 3. Anomaly detection (integrating behavioral profiles and graph patterns)
    anomalies = detect_anomalies(
        graph,
        contamination=anomaly_contamination,
        historical_profiles=hist_profiles,
        graph_patterns=patterns
    )

    # Collect all flagged accounts from both rules and ML
    pattern_flagged = set(patterns.get("summary", {}).get("flagged_accounts", []))
    ml_flagged = set(anomalies.get("summary", {}).get("flagged_accounts", []))
    all_flagged = sorted(list(pattern_flagged.union(ml_flagged)))

    # 4. Sankey data
    sankey = to_sankey_data(graph, aggregate_by_account_pair=True)

    # 5. Timeline data
    timeline = to_timeline_data(graph, flagged_accounts=set(all_flagged))

    # Convert features DataFrame to dict records
    features_records = features_df.to_dict(orient="records")

    return {
        "status": "success",
        "summary": {
            **summary_metrics,
            "pattern_flagged_count": len(pattern_flagged),
            "ml_flagged_count": len(ml_flagged),
            "total_flagged_accounts": len(all_flagged),
            "flagged_accounts": all_flagged,
        },
        "account_features": features_records,
        "patterns": patterns,
        "anomalies": anomalies,
        "visualization": {
            "sankey": sankey,
            "timeline": timeline,
        }
    }
