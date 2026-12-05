"""Account-level transaction, behavioural, and graph feature engineering for MoneyMule."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.graph_analysis import analyze_transaction_graph
from src.preprocessing import DEFAULT_PROCESSED_DIR, preprocess_datasets

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FEATURE_COLUMNS: List[str] = [
    # Transaction features
    "outgoing_count",
    "incoming_count",
    "total_transaction_count",
    "total_sent",
    "total_received",
    "total_transaction_value",
    "avg_outgoing_amount",
    "avg_incoming_amount",
    "avg_transaction_amount",
    "max_outgoing_amount",
    "max_incoming_amount",
    "transaction_amount_range",
    "transaction_frequency",
    # Behavioural features
    "unique_receivers",
    "unique_senders",
    "incoming_outgoing_count_ratio",
    "pass_through_ratio",
    "net_flow",
    "turnover_ratio",
    "active_time_span",
    "min_inter_tx_gap",
    "rapid_movement_count",
    "rapid_movement_ratio",
    "amount_std",
    # Graph-related features
    "in_degree",
    "out_degree",
    "connected_accounts",
    "degree_centrality",
    "temporal_cycle_count",
    "suspicious_pattern_count",
]


def engineer_account_features(
    nodes_df: pd.DataFrame,
    transactions_df: pd.DataFrame,
    graph_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Compute leak-free transaction, behavioural, and graph features per account."""
    if nodes_df is None or nodes_df.empty:
        raise ValueError("nodes_df cannot be empty.")
    if transactions_df is None:
        raise ValueError("transactions_df cannot be None.")

    if graph_df is None:
        graph_df, _ = analyze_transaction_graph(transactions_df, nodes_df=nodes_df)

    # All node IDs from cleaned nodes + any unseen transaction participants
    all_node_ids = pd.Index(
        sorted(
            set(nodes_df["nodeid"].tolist())
            | set(transactions_df["sourceNodeId"].tolist())
            | set(transactions_df["targetNodeId"].tolist())
        ),
        name="nodeid",
    )

    feat = pd.DataFrame(index=all_node_ids)

    if transactions_df.empty:
        for col in FEATURE_COLUMNS:
            feat[col] = 0.0
        feat["min_inter_tx_gap"] = -1.0
    else:
        outgoing = transactions_df.groupby("sourceNodeId")
        incoming = transactions_df.groupby("targetNodeId")

        feat["outgoing_count"] = outgoing.size()
        feat["incoming_count"] = incoming.size()
        feat["total_sent"] = outgoing["value"].sum()
        feat["total_received"] = incoming["value"].sum()
        feat["unique_receivers"] = outgoing["targetNodeId"].nunique()
        feat["unique_senders"] = incoming["sourceNodeId"].nunique()
        feat["avg_outgoing_amount"] = outgoing["value"].mean()
        feat["avg_incoming_amount"] = incoming["value"].mean()
        feat["max_outgoing_amount"] = outgoing["value"].max()
        feat["max_incoming_amount"] = incoming["value"].max()

        # Combined incoming + outgoing view per account for overall stats
        out_view = transactions_df[["sourceNodeId", "value", "time"]].rename(
            columns={"sourceNodeId": "nodeid"}
        )
        in_view = transactions_df[["targetNodeId", "value", "time"]].rename(
            columns={"targetNodeId": "nodeid"}
        )
        all_acct_tx = pd.concat([out_view, in_view], ignore_index=True)
        grouped_all = all_acct_tx.groupby("nodeid")

        feat["avg_transaction_amount"] = grouped_all["value"].mean()
        min_amt = grouped_all["value"].min()
        max_amt = grouped_all["value"].max()
        feat["transaction_amount_range"] = max_amt - min_amt
        feat["amount_std"] = grouped_all["value"].std(ddof=0)

        min_time = grouped_all["time"].min()
        max_time = grouped_all["time"].max()
        feat["active_time_span"] = (max_time - min_time) + 1

        feat = feat.fillna(0.0)

        feat["total_transaction_count"] = feat["outgoing_count"] + feat["incoming_count"]
        feat["total_transaction_value"] = feat["total_sent"] + feat["total_received"]
        feat["net_flow"] = feat["total_received"] - feat["total_sent"]

        feat["pass_through_ratio"] = np.where(
            feat["total_received"] > 0,
            feat["total_sent"] / feat["total_received"],
            0.0,
        )
        feat["incoming_outgoing_count_ratio"] = np.where(
            feat["outgoing_count"] > 0,
            feat["incoming_count"] / feat["outgoing_count"],
            feat["incoming_count"],
        )

        max_flow = np.maximum(feat["total_received"], feat["total_sent"])
        min_flow = np.minimum(feat["total_received"], feat["total_sent"])
        feat["turnover_ratio"] = np.where(max_flow > 0, min_flow / max_flow, 0.0)

        feat["transaction_frequency"] = np.where(
            feat["active_time_span"] > 0,
            feat["total_transaction_count"] / feat["active_time_span"],
            0.0,
        )

        # Merge NetworkX graph indicators (no label leakage)
        graph_indexed = graph_df.set_index("nodeid")
        for g_col in (
            "in_degree",
            "out_degree",
            "connected_accounts",
            "degree_centrality",
            "temporal_cycle_count",
            "rapid_movement_count",
            "rapid_movement_ratio",
            "suspicious_pattern_count",
        ):
            feat[g_col] = graph_indexed[g_col]

        # min_inter_tx_gap uses -1.0 sentinel when < 2 transactions exist
        feat["min_inter_tx_gap"] = graph_indexed["min_inter_tx_gap"].fillna(-1.0)

    feat = feat.reset_index()

    # Merge labels & non-feature metadata (excluding fraudStep from feature list)
    dataset = nodes_df.merge(feat, on="nodeid", how="left")
    for col in FEATURE_COLUMNS:
        if col not in dataset.columns:
            dataset[col] = 0.0
    dataset[FEATURE_COLUMNS] = dataset[FEATURE_COLUMNS].fillna(0.0)

    return dataset


def run_feature_engineering(
    output_dir: Path | str = DEFAULT_PROCESSED_DIR,
    save: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run preprocessing, graph analysis, and feature engineering end-to-end."""
    clean_nodes, clean_txns, prep_summary = preprocess_datasets(output_dir=output_dir, save=save)
    graph_df, graph_summary = analyze_transaction_graph(clean_txns, nodes_df=clean_nodes)
    dataset = engineer_account_features(clean_nodes, clean_txns, graph_df=graph_df)

    schema_info = {
        "feature_count": len(FEATURE_COLUMNS),
        "feature_columns": FEATURE_COLUMNS,
        "target_column": "isFraud",
        "id_column": "nodeid",
        "excluded_leakage_columns": ["fraudStep", "init_balance"],
        "row_count": int(len(dataset)),
        "preprocessing_summary": prep_summary,
        "graph_summary": graph_summary,
    }

    if save:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        dataset.to_csv(out_path / "account_features.csv", index=False)
        graph_df.to_csv(out_path / "graph_indicators.csv", index=False)
        with open(out_path / "feature_schema.json", "w", encoding="utf-8") as f:
            json.dump(schema_info, f, indent=2)

    return dataset, schema_info


if __name__ == "__main__":
    df_out, schema = run_feature_engineering(save=True)
    print(f"ENGINEERED FEATURES: {len(FEATURE_COLUMNS)} features | shape={df_out.shape}")
    print(df_out[FEATURE_COLUMNS].head())
    print("\nFRAUD LABEL DISTRIBUTION:")
    print(df_out["isFraud"].value_counts().sort_index())
    print("\nSaved to: data/processed/account_features.csv")
