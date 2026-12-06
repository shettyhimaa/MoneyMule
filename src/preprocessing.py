"""Data preprocessing and validation pipeline for MoneyMule."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NODES_PATH = PROJECT_ROOT / "data" / "raw" / "nodes.csv"
DEFAULT_TRANSACTIONS_PATH = PROJECT_ROOT / "data" / "raw" / "transactions.csv"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

REQUIRED_NODE_COLUMNS = ("nodeid", "isFraud")
REQUIRED_TRANSACTION_COLUMNS = ("sourceNodeId", "targetNodeId", "value", "time")

# Columns that must never enter ML feature matrices (identifiers or label/post-event leakage).
EXCLUDED_LEAKAGE_COLUMNS = ("nodeid", "isFraud", "fraudStep")


def load_raw_datasets(
    nodes_path: Path | str = DEFAULT_NODES_PATH,
    transactions_path: Path | str = DEFAULT_TRANSACTIONS_PATH,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw node and transaction CSV datasets with existence checks."""
    nodes_file = Path(nodes_path)
    txns_file = Path(transactions_path)

    if not nodes_file.exists():
        raise FileNotFoundError(f"Nodes dataset not found: {nodes_file}")
    if not txns_file.exists():
        raise FileNotFoundError(f"Transactions dataset not found: {txns_file}")

    nodes_df = pd.read_csv(nodes_file)
    transactions_df = pd.read_csv(txns_file)
    return nodes_df, transactions_df


def validate_and_clean_nodes(nodes_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Validate and clean account node records without altering valid ground-truth labels."""
    if nodes_df is None or nodes_df.empty:
        raise ValueError("Nodes dataset is empty.")

    missing_cols = [c for c in REQUIRED_NODE_COLUMNS if c not in nodes_df.columns]
    if missing_cols:
        raise ValueError(f"Nodes dataset missing required columns: {missing_cols}")

    df = nodes_df.copy()
    initial_rows = len(df)

    # Drop rows missing account ID or label
    df = df.dropna(subset=["nodeid", "isFraud"]).copy()
    missing_dropped = initial_rows - len(df)

    # Normalize node IDs as integer when numeric, otherwise stripped string
    numeric_ids = pd.to_numeric(df["nodeid"], errors="coerce")
    if numeric_ids.notna().all():
        df["nodeid"] = numeric_ids.astype(int)
    else:
        df["nodeid"] = df["nodeid"].astype(str).str.strip()
        df = df[df["nodeid"] != ""].copy()

    # Validate binary labels without modifying valid values
    df["isFraud"] = pd.to_numeric(df["isFraud"], errors="coerce")
    invalid_label_mask = ~df["isFraud"].isin([0, 1])
    invalid_labels_dropped = int(invalid_label_mask.sum())
    df = df[~invalid_label_mask].copy()
    df["isFraud"] = df["isFraud"].astype(int)

    # Deduplicate account IDs deterministically
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["nodeid"], keep="first").reset_index(drop=True)
    duplicate_nodes_removed = before_dedup - len(df)

    # Clean numeric optional metadata columns if present
    if "init_balance" in df.columns:
        df["init_balance"] = pd.to_numeric(df["init_balance"], errors="coerce")
        median_bal = float(df["init_balance"].median()) if df["init_balance"].notna().any() else 0.0
        df["init_balance"] = df["init_balance"].fillna(median_bal)

    if "fraudStep" in df.columns:
        df["fraudStep"] = pd.to_numeric(df["fraudStep"], errors="coerce").fillna(-1).astype(int)

    stats = {
        "initial_node_rows": int(initial_rows),
        "missing_node_rows_dropped": int(missing_dropped),
        "invalid_label_rows_dropped": int(invalid_labels_dropped),
        "duplicate_node_rows_removed": int(duplicate_nodes_removed),
        "clean_node_rows": int(len(df)),
        "fraud_count": int((df["isFraud"] == 1).sum()),
        "non_fraud_count": int((df["isFraud"] == 0).sum()),
    }
    return df, stats


def validate_and_clean_transactions(
    transactions_df: pd.DataFrame,
    valid_node_ids: Optional[set] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Validate and clean raw transaction rows (types, amounts, nulls, duplicates)."""
    if transactions_df is None or transactions_df.empty:
        raise ValueError("Transactions dataset is empty.")

    missing_cols = [c for c in REQUIRED_TRANSACTION_COLUMNS if c not in transactions_df.columns]
    if missing_cols:
        raise ValueError(f"Transactions dataset missing required columns: {missing_cols}")

    df = transactions_df.copy()
    initial_rows = len(df)

    # Drop missing required fields
    df = df.dropna(subset=list(REQUIRED_TRANSACTION_COLUMNS)).copy()
    missing_dropped = initial_rows - len(df)

    # Coerce account IDs cleanly
    src_num = pd.to_numeric(df["sourceNodeId"], errors="coerce")
    dst_num = pd.to_numeric(df["targetNodeId"], errors="coerce")
    if src_num.notna().all() and dst_num.notna().all():
        df["sourceNodeId"] = src_num.astype(int)
        df["targetNodeId"] = dst_num.astype(int)
    else:
        df["sourceNodeId"] = df["sourceNodeId"].astype(str).str.strip()
        df["targetNodeId"] = df["targetNodeId"].astype(str).str.strip()
        df = df[(df["sourceNodeId"] != "") & (df["targetNodeId"] != "")].copy()

    # Validate transaction values (finite and strictly positive)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["time"] = pd.to_numeric(df["time"], errors="coerce")

    valid_num_mask = (
        df["value"].notna()
        & np.isfinite(df["value"])
        & (df["value"] > 0)
        & df["time"].notna()
        & np.isfinite(df["time"])
    )
    invalid_numeric_dropped = int((~valid_num_mask).sum())
    df = df[valid_num_mask].copy()
    df["time"] = df["time"].astype(int)

    # Optional referential check against known node IDs
    unmatched_dropped = 0
    if valid_node_ids is not None:
        ref_mask = df["sourceNodeId"].isin(valid_node_ids) & df["targetNodeId"].isin(valid_node_ids)
        unmatched_dropped = int((~ref_mask).sum())
        df = df[ref_mask].copy()

    # Count self-loops for auditability (kept unless strictly invalid; flagged in summary)
    self_loop_count = int((df["sourceNodeId"] == df["targetNodeId"]).sum())

    # Remove exact duplicate transaction rows deterministically
    before_dedup = len(df)
    df = df.drop_duplicates(
        subset=["sourceNodeId", "targetNodeId", "value", "time"],
        keep="first",
    ).sort_values(["time", "sourceNodeId", "targetNodeId"], kind="mergesort").reset_index(drop=True)
    duplicate_txns_removed = before_dedup - len(df)

    stats = {
        "initial_transaction_rows": int(initial_rows),
        "missing_transaction_rows_dropped": int(missing_dropped),
        "invalid_amount_or_time_dropped": int(invalid_numeric_dropped),
        "unmatched_account_txns_dropped": int(unmatched_dropped),
        "duplicate_transactions_removed": int(duplicate_txns_removed),
        "self_loop_transactions": int(self_loop_count),
        "clean_transaction_rows": int(len(df)),
        "unique_source_nodes": int(df["sourceNodeId"].nunique()),
        "unique_target_nodes": int(df["targetNodeId"].nunique()),
        "min_time_step": int(df["time"].min()) if not df.empty else None,
        "max_time_step": int(df["time"].max()) if not df.empty else None,
    }
    return df, stats


def preprocess_datasets(
    nodes_path: Path | str = DEFAULT_NODES_PATH,
    transactions_path: Path | str = DEFAULT_TRANSACTIONS_PATH,
    output_dir: Path | str = DEFAULT_PROCESSED_DIR,
    save: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Run complete reproducible preprocessing pipeline and optionally save cleaned outputs."""
    raw_nodes, raw_txns = load_raw_datasets(nodes_path, transactions_path)
    clean_nodes, node_stats = validate_and_clean_nodes(raw_nodes)

    valid_ids = set(clean_nodes["nodeid"].tolist())
    clean_txns, txn_stats = validate_and_clean_transactions(raw_txns, valid_node_ids=valid_ids)

    active_nodes = set(clean_txns["sourceNodeId"]).union(set(clean_txns["targetNodeId"]))
    isolated_nodes = len(valid_ids - active_nodes)

    summary = {
        "nodes": node_stats,
        "transactions": txn_stats,
        "isolated_accounts_without_transactions": int(isolated_nodes),
        "excluded_leakage_columns": list(EXCLUDED_LEAKAGE_COLUMNS),
    }

    if save:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        clean_nodes.to_csv(out_path / "clean_nodes.csv", index=False)
        clean_txns.to_csv(out_path / "clean_transactions.csv", index=False)
        with open(out_path / "preprocessing_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return clean_nodes, clean_txns, summary


if __name__ == "__main__":
    _, _, summary_report = preprocess_datasets(save=True)
    print("PREPROCESSING COMPLETED")
    print(json.dumps(summary_report, indent=2))
