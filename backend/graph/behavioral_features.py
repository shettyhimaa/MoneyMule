"""
Account Behavioral Profiling and Context-Aware Feature Extraction Module.

This module establishes historical behavioral baselines for financial accounts
and evaluates current transactions against those baselines using robust statistics
(median, Median Absolute Deviation - MAD).

Key Design Principles:
1. Strict Temporal Hygiene: Historical baselines use ONLY transactions occurring
   strictly before the evaluation time (zero future-data leakage).
2. Robust Statistics: Uses median and MAD to prevent historical outliers from distorting baselines.
3. Safe Handling of Missing History: Accounts with insufficient or zero history are handled
   safely and are NOT penalized or treated as suspicious merely due to lack of data.
4. One-Time vs Repeated Distinction: Distinguishes legitimate one-time spikes (e.g., bonus, gift)
   from repeated rapid layering characteristic of money mule activity.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import numpy as np
import pandas as pd
import networkx as nx


def _parse_timestamp(ts: Any) -> pd.Timestamp:
    """Helper to convert any timestamp format to a UTC-localized pandas Timestamp."""
    if isinstance(ts, pd.Timestamp):
        if ts.tzinfo is None:
            return ts.tz_localize("UTC")
        return ts.tz_convert("UTC")
    if isinstance(ts, datetime):
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return pd.Timestamp(ts)
    return pd.to_datetime(ts, utc=True)


def _compute_mad(values: List[float], median_val: float) -> float:
    """
    Compute Median Absolute Deviation (MAD): median(|x - median(x)|).
    A robust alternative to standard deviation that is resilient to outliers.
    """
    if not values:
        return 0.0
    abs_deviations = [abs(x - median_val) for x in values]
    return float(np.median(abs_deviations))


def split_historical_and_current(
    transactions: pd.DataFrame,
    evaluation_time: Union[str, datetime, pd.Timestamp]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split transactions into historical baseline and current evaluation window
    based on a strict cutoff timestamp.

    Guarantees no future-data leakage: historical transactions strictly precede evaluation_time.

    Parameters:
    -----------
    transactions : pd.DataFrame
        Transactions DataFrame containing at least 'timestamp', 'sender_id', 'receiver_id', 'amount'.
    evaluation_time : str, datetime, or pd.Timestamp
        The cutoff timestamp separating history from current evaluation window.

    Returns:
    --------
    Tuple[pd.DataFrame, pd.DataFrame]:
        (historical_df, current_df)
    """
    if transactions.empty:
        return transactions.copy(), transactions.copy()

    df = transactions.copy()
    df["_ts"] = pd.to_datetime(df["timestamp"], utc=True)
    cutoff = _parse_timestamp(evaluation_time)

    historical_df = df[df["_ts"] < cutoff].drop(columns=["_ts"])
    current_df = df[df["_ts"] >= cutoff].drop(columns=["_ts"])

    return historical_df, current_df


def compute_historical_profiles(
    historical_transactions: pd.DataFrame,
    min_history_tx: int = 3
) -> Dict[str, Dict[str, Any]]:
    """
    Calculate account-level historical behavioral baselines using past transactions.

    Computes:
    - Average and median incoming amounts
    - Median Absolute Deviation (MAD) of incoming amounts
    - Average and median outgoing amounts
    - Typical transaction frequency / velocity (tx per day)
    - Average monthly volume (incoming & outgoing)
    - Typical unique senders and unique receivers
    - Pass-through ratio history

    Parameters:
    -----------
    historical_transactions : pd.DataFrame
        Historical transactions with columns: transaction_id, sender_id, receiver_id, amount, timestamp.
    min_history_tx : int, default 3
        Minimum transactions required to consider an account as having sufficient history.

    Returns:
    --------
    Dict[str, Dict[str, Any]]:
        Dictionary mapping account_id -> baseline profile metrics.
    """
    if historical_transactions.empty:
        return {}

    # Ensure timestamps are parsed
    df = historical_transactions.copy()
    df["_ts"] = pd.to_datetime(df["timestamp"], utc=True)

    # Collect all unique accounts participating in historical transactions
    accounts: Set[str] = set(df["sender_id"].astype(str)).union(set(df["receiver_id"].astype(str)))

    # Pre-group transactions by sender and receiver for efficiency
    out_groups = {str(k): v for k, v in df.groupby(df["sender_id"].astype(str))}
    in_groups = {str(k): v for k, v in df.groupby(df["receiver_id"].astype(str))}

    profiles: Dict[str, Dict[str, Any]] = {}

    for account_id in accounts:
        in_tx = in_groups.get(account_id, pd.DataFrame())
        out_tx = out_groups.get(account_id, pd.DataFrame())

        in_amounts = in_tx["amount"].astype(float).tolist() if not in_tx.empty else []
        out_amounts = out_tx["amount"].astype(float).tolist() if not out_tx.empty else []

        in_count = len(in_amounts)
        out_count = len(out_amounts)
        total_tx = in_count + out_count

        total_in_amt = sum(in_amounts)
        total_out_amt = sum(out_amounts)

        # Inbound statistics
        if in_amounts:
            avg_in = float(np.mean(in_amounts))
            median_in = float(np.median(in_amounts))
            mad_in = _compute_mad(in_amounts, median_in)
            max_in = float(max(in_amounts))
            unique_senders = int(in_tx["sender_id"].astype(str).nunique())
        else:
            avg_in = 0.0
            median_in = 0.0
            mad_in = 0.0
            max_in = 0.0
            unique_senders = 0

        # Outbound statistics
        if out_amounts:
            avg_out = float(np.mean(out_amounts))
            median_out = float(np.median(out_amounts))
            mad_out = _compute_mad(out_amounts, median_out)
            max_out = float(max(out_amounts))
            unique_receivers = int(out_tx["receiver_id"].astype(str).nunique())
        else:
            avg_out = 0.0
            median_out = 0.0
            mad_out = 0.0
            max_out = 0.0
            unique_receivers = 0

        # Account activity timespan and frequency (velocity)
        all_timestamps = []
        if not in_tx.empty:
            all_timestamps.extend(in_tx["_ts"].tolist())
        if not out_tx.empty:
            all_timestamps.extend(out_tx["_ts"].tolist())

        if all_timestamps:
            first_ts = min(all_timestamps)
            last_ts = max(all_timestamps)
            span_days = max(1.0, (last_ts - first_ts).total_seconds() / 86400.0)
        else:
            span_days = 1.0

        daily_frequency = round(total_tx / span_days, 4)
        # Average monthly estimates (30-day normalized)
        monthly_in = round((total_in_amt / span_days) * 30.0, 2)
        monthly_out = round((total_out_amt / span_days) * 30.0, 2)

        # Historical pass-through ratio (no artificial sentinels: 0.0 if no incoming)
        if total_in_amt > 0:
            hist_pass_through = round(total_out_amt / total_in_amt, 4)
        else:
            hist_pass_through = 0.0

        has_sufficient = bool(total_tx >= min_history_tx)

        profiles[account_id] = {
            "account_id": account_id,
            "has_sufficient_history": has_sufficient,
            "history_total_tx_count": total_tx,
            "history_incoming_count": in_count,
            "history_outgoing_count": out_count,
            "history_total_incoming_amount": round(total_in_amt, 2),
            "history_total_outgoing_amount": round(total_out_amt, 2),
            "history_avg_incoming_amount": round(avg_in, 2),
            "history_median_incoming_amount": round(median_in, 2),
            "history_mad_incoming_amount": round(mad_in, 2),
            "history_max_incoming_amount": round(max_in, 2),
            "history_avg_outgoing_amount": round(avg_out, 2),
            "history_median_outgoing_amount": round(median_out, 2),
            "history_mad_outgoing_amount": round(mad_out, 2),
            "history_max_outgoing_amount": round(max_out, 2),
            "history_unique_senders": unique_senders,
            "history_unique_receivers": unique_receivers,
            "history_span_days": round(span_days, 2),
            "history_tx_frequency_per_day": daily_frequency,
            "history_monthly_incoming_amount": monthly_in,
            "history_monthly_outgoing_amount": monthly_out,
            "history_pass_through_ratio": hist_pass_through,
        }

    return profiles


def evaluate_behavioral_deviations(
    current_activity: Union[pd.DataFrame, nx.MultiDiGraph, nx.DiGraph],
    historical_profiles: Optional[Dict[str, Dict[str, Any]]] = None
) -> pd.DataFrame:
    """
    Compare current account activity against historical behavioral baselines.

    Calculates context-aware features:
    - Inbound and outbound amount ratios vs baseline median/average
    - Robust z-scores using Median Absolute Deviation (MAD)
    - Frequency acceleration (activity burst vs historical velocity)
    - Counterparty expansion (sender and receiver deviation)
    - Classification: One-time unusual event vs repeated mule activity

    Parameters:
    -----------
    current_activity : pd.DataFrame or nx.MultiDiGraph
        Current evaluation window transactions or graph.
    historical_profiles : Optional[Dict[str, Dict[str, Any]]], default None
        Precomputed historical profiles from compute_historical_profiles.
        If None, all accounts are treated as new without historical penalty.

    Returns:
    --------
    pd.DataFrame:
        DataFrame indexed by account_id containing current features, historical baselines,
        and context-aware deviation metrics.
    """
    profiles = historical_profiles or {}

    # Extract current activity summary per account
    # We support either a transactions DataFrame or a NetworkX MultiDiGraph
    if isinstance(current_activity, (nx.MultiDiGraph, nx.DiGraph)):
        graph = current_activity
        accounts = list(graph.nodes())
        records = []
        for acc in accounts:
            in_edges = list(graph.in_edges(acc, data=True))
            out_edges = list(graph.out_edges(acc, data=True))
            in_amts = [float(d.get("amount", 0.0)) for _, _, d in in_edges]
            out_amts = [float(d.get("amount", 0.0)) for _, _, d in out_edges]
            senders = set(u for u, _, _ in in_edges)
            receivers = set(v for _, v, _ in out_edges)

            # Extract timestamps for current velocity
            all_ts = [d.get("timestamp") for _, _, d in in_edges + out_edges if d.get("timestamp")]
            records.append({
                "account_id": str(acc),
                "current_incoming_count": len(in_amts),
                "current_outgoing_count": len(out_amts),
                "current_total_incoming_amount": sum(in_amts),
                "current_total_outgoing_amount": sum(out_amts),
                "current_max_incoming_amount": max(in_amts) if in_amts else 0.0,
                "current_max_outgoing_amount": max(out_amts) if out_amts else 0.0,
                "current_unique_senders": len(senders),
                "current_unique_receivers": len(receivers),
                "timestamps": all_ts
            })
    elif isinstance(current_activity, pd.DataFrame):
        df_curr = current_activity.copy()
        if df_curr.empty:
            return pd.DataFrame()

        # Check if input is a transaction DataFrame or pre-computed account features DataFrame
        if "sender_id" in df_curr.columns and "receiver_id" in df_curr.columns:
            df_curr["_sender"] = df_curr["sender_id"].astype(str)
            df_curr["_receiver"] = df_curr["receiver_id"].astype(str)
            accounts = list(set(df_curr["_sender"]).union(set(df_curr["_receiver"])))

            records = []
            for acc in accounts:
                in_tx = df_curr[df_curr["_receiver"] == acc]
                out_tx = df_curr[df_curr["_sender"] == acc]
                in_amts = in_tx["amount"].astype(float).tolist()
                out_amts = out_tx["amount"].astype(float).tolist()

                all_ts = []
                if "timestamp" in in_tx.columns:
                    all_ts.extend(in_tx["timestamp"].tolist())
                if "timestamp" in out_tx.columns:
                    all_ts.extend(out_tx["timestamp"].tolist())

                records.append({
                    "account_id": acc,
                    "current_incoming_count": len(in_amts),
                    "current_outgoing_count": len(out_amts),
                    "current_total_incoming_amount": sum(in_amts),
                    "current_total_outgoing_amount": sum(out_amts),
                    "current_max_incoming_amount": max(in_amts) if in_amts else 0.0,
                    "current_max_outgoing_amount": max(out_amts) if out_amts else 0.0,
                    "current_unique_senders": in_tx["_sender"].nunique() if not in_tx.empty else 0,
                    "current_unique_receivers": out_tx["_receiver"].nunique() if not out_tx.empty else 0,
                    "timestamps": all_ts
                })
        else:
            # Pre-extracted account features DataFrame
            records = []
            for acc, row in df_curr.iterrows():
                acc_str = str(row.get("account_id", acc))
                in_amt = float(row.get("total_incoming_amount", 0.0))
                out_amt = float(row.get("total_outgoing_amount", 0.0))
                records.append({
                    "account_id": acc_str,
                    "current_incoming_count": int(row.get("incoming_tx_count", 0)),
                    "current_outgoing_count": int(row.get("outgoing_tx_count", 0)),
                    "current_total_incoming_amount": in_amt,
                    "current_total_outgoing_amount": out_amt,
                    "current_max_incoming_amount": float(row.get("avg_incoming_amount", in_amt)),
                    "current_max_outgoing_amount": float(row.get("avg_outgoing_amount", out_amt)),
                    "current_unique_senders": int(row.get("unique_senders", 0)),
                    "current_unique_receivers": int(row.get("unique_receivers", 0)),
                    "timestamps": []
                })
    else:
        raise TypeError("current_activity must be a DataFrame or NetworkX graph.")

    if not records:
        return pd.DataFrame()

    results: List[Dict[str, Any]] = []

    for r in records:
        acc = r["account_id"]
        in_amt = float(r["current_total_incoming_amount"])
        out_amt = float(r["current_total_outgoing_amount"])
        in_cnt = int(r["current_incoming_count"])
        out_cnt = int(r["current_outgoing_count"])
        total_tx = in_cnt + out_cnt
        max_in = float(r["current_max_incoming_amount"])
        max_out = float(r["current_max_outgoing_amount"])
        u_senders = int(r["current_unique_senders"])
        u_receivers = int(r["current_unique_receivers"])

        # Current pass-through ratio (0.0 if no incoming, no artificial sentinels)
        curr_pass_through = round(out_amt / in_amt, 4) if in_amt > 0 else 0.0

        # Current velocity estimation (tx per day within current window)
        timestamps = r.get("timestamps", [])
        if len(timestamps) >= 2:
            try:
                parsed_ts = [pd.to_datetime(t, utc=True) for t in timestamps if pd.notna(t)]
                if len(parsed_ts) >= 2:
                    curr_span_days = max(0.04, (max(parsed_ts) - min(parsed_ts)).total_seconds() / 86400.0)
                else:
                    curr_span_days = 1.0
            except Exception:
                curr_span_days = 1.0
        else:
            curr_span_days = 1.0
        curr_frequency = round(total_tx / curr_span_days, 4)

        # Retrieve historical profile if available
        hist = profiles.get(acc)
        has_history = hist.get("has_sufficient_history", False) if hist else False

        if hist and has_history:
            h_median_in = hist["history_median_incoming_amount"]
            h_avg_in = hist["history_avg_incoming_amount"]
            h_mad_in = hist["history_mad_incoming_amount"]

            h_median_out = hist["history_median_outgoing_amount"]
            h_avg_out = hist["history_avg_outgoing_amount"]
            h_mad_out = hist["history_mad_outgoing_amount"]

            h_freq = max(0.01, hist["history_tx_frequency_per_day"])
            h_senders = hist["history_unique_senders"]
            h_receivers = hist["history_unique_receivers"]
            h_pass_through = hist["history_pass_through_ratio"]

            # Robust deviation: MAD-based robust z-score: (x - median) / (1.4826 * MAD)
            # The factor 1.4826 scales MAD to asymptotically match standard deviation for normal data.
            # If MAD is 0 (e.g. constant historical amounts), fallback to difference / median
            if h_mad_in > 0:
                in_mad_zscore = round((max_in - h_median_in) / (1.4826 * h_mad_in), 2)
            elif h_median_in > 0 and max_in > h_median_in:
                in_mad_zscore = round((max_in - h_median_in) / (0.2 * h_median_in + 1.0), 2)
            else:
                in_mad_zscore = 0.0

            if h_mad_out > 0:
                out_mad_zscore = round((max_out - h_median_out) / (1.4826 * h_mad_out), 2)
            elif h_median_out > 0 and max_out > h_median_out:
                out_mad_zscore = round((max_out - h_median_out) / (0.2 * h_median_out + 1.0), 2)
            else:
                out_mad_zscore = 0.0

            # Amount fold-change ratios
            in_ratio = round(max_in / (h_median_in + 1.0), 2) if h_median_in > 0 else (1.0 if max_in == 0 else 2.0)
            out_ratio = round(max_out / (h_median_out + 1.0), 2) if h_median_out > 0 else (1.0 if max_out == 0 else 2.0)

            # Frequency burst ratio
            frequency_ratio = round(curr_frequency / h_freq, 2)

            # Counterparty deviations
            sender_increase = max(0, u_senders - h_senders)
            receiver_increase = max(0, u_receivers - h_receivers)
            pass_through_increase = round(max(0.0, curr_pass_through - h_pass_through), 4)

            # Check for sudden activity surge: frequency jumped >= 2.5x OR count jumped with new senders
            is_activity_surge = bool(frequency_ratio >= 2.5 or (total_tx >= 4 and sender_increase >= 2))

            # Distinguish ONE-TIME unusual event vs REPEATED suspicious activity
            # Condition for One-Time Spike:
            # - Large incoming amount deviation (e.g., in_mad_zscore >= 2.5 or in_ratio >= 3.0)
            # - But isolated single transaction (current_incoming_count == 1)
            # - From a single sender (current_unique_senders == 1)
            # - Low pass-through (money is retained in account, pass_through <= 0.5)
            # - No high-velocity dispersion (current_outgoing_count <= 1)
            is_one_time_spike = bool(
                (in_mad_zscore >= 2.5 or in_ratio >= 3.0) and
                in_cnt == 1 and
                u_senders <= 1 and
                curr_pass_through <= 0.5 and
                out_cnt <= 1
            )

            # Condition for Repeated Mule Activity:
            # - Multiple incoming transfers from different senders, OR
            # - High pass-through (>= 0.70) where received money is rapidly drained, OR
            # - Smurfing aggregation (3+ senders and substantial inflow)
            is_repeated_mule_pattern = bool(
                (in_cnt >= 2 and u_senders >= 2 and curr_pass_through >= 0.70) or
                (curr_pass_through >= 0.80 and total_tx >= 2 and in_amt > 1000.0) or
                (u_senders >= 3 and in_amt >= 3000.0)
            )

        else:
            # Account with insufficient or no historical transactions
            # CRITICAL RULE: "Do not treat missing historical information as evidence of suspicious behaviour."
            in_mad_zscore = 0.0
            out_mad_zscore = 0.0
            in_ratio = 1.0
            out_ratio = 1.0
            frequency_ratio = 1.0
            sender_increase = 0
            receiver_increase = 0
            pass_through_increase = 0.0
            is_activity_surge = False
            is_one_time_spike = False

            # Even without history, if the current activity itself has high pass-through and multiple counterparties,
            # note that potential pattern (to be evaluated by graph topology, not assumed fraudulent)
            is_repeated_mule_pattern = bool(
                (in_cnt >= 2 and u_senders >= 2 and curr_pass_through >= 0.75) or
                (u_senders >= 3 and curr_pass_through >= 0.70) or
                (u_senders >= 3 and in_cnt >= 3 and in_amt >= 5000.0)
            )

        history_status = "ESTABLISHED_BASELINE" if has_history else "INSUFFICIENT_HISTORY"

        results.append({
            "account_id": acc,
            "has_sufficient_history": has_history,
            "history_status": history_status,
            "history_median_incoming_amount": round(h_median_in, 2) if (hist and has_history) else 0.0,
            "history_median_outgoing_amount": round(h_median_out, 2) if (hist and has_history) else 0.0,
            "current_incoming_count": in_cnt,
            "current_outgoing_count": out_cnt,
            "current_total_incoming_amount": round(in_amt, 2),
            "current_total_outgoing_amount": round(out_amt, 2),
            "current_max_incoming_amount": round(max_in, 2),
            "current_max_outgoing_amount": round(max_out, 2),
            "current_unique_senders": u_senders,
            "current_unique_receivers": u_receivers,
            "current_pass_through_ratio": curr_pass_through,
            "current_tx_frequency_per_day": curr_frequency,
            "incoming_mad_zscore": in_mad_zscore,
            "outgoing_mad_zscore": out_mad_zscore,
            "incoming_amount_ratio": in_ratio,
            "outgoing_amount_ratio": out_ratio,
            "frequency_ratio": frequency_ratio,
            "sender_increase": sender_increase,
            "receiver_increase": receiver_increase,
            "pass_through_increase": pass_through_increase,
            "is_activity_surge": is_activity_surge,
            "is_one_time_spike": is_one_time_spike,
            "is_repeated_mule_pattern": is_repeated_mule_pattern,
        })

    df_res = pd.DataFrame(results).set_index("account_id")
    return df_res
