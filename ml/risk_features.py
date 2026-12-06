"""Online account-level behavioural & ML feature extraction for MoneyMule."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def _get_sender(tx: Dict[str, Any]) -> Any:
    return tx.get("sender") if tx.get("sender") is not None else tx.get("sourceNodeId")


def _get_receiver(tx: Dict[str, Any]) -> Any:
    return tx.get("receiver") if tx.get("receiver") is not None else tx.get("targetNodeId")


def _get_amount(tx: Dict[str, Any]) -> float:
    val = tx.get("amount") if tx.get("amount") is not None else tx.get("value", 0)
    try:
        num = float(val or 0.0)
        return num if np.isfinite(num) else 0.0
    except (TypeError, ValueError):
        return 0.0


def _parse_time_value(tx: Dict[str, Any]) -> Optional[float]:
    """Parse either ISO timestamp (returned in minutes) or numeric step `time`."""
    if tx.get("time") is not None:
        try:
            t_num = float(tx["time"])
            if np.isfinite(t_num):
                return t_num
        except (TypeError, ValueError):
            pass

    timestamp = tx.get("timestamp")
    if timestamp is not None:
        if isinstance(timestamp, (int, float)) and np.isfinite(timestamp):
            return float(timestamp)
        try:
            dt = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
            return dt.timestamp() / 60.0
        except (ValueError, TypeError):
            return None
    return None


def extract_account_features(
    transactions: Sequence[Dict[str, Any]],
    account_id: Any,
    graph_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Extract behavioural and ML-aligned features for a single account.

    Supports both backend API transaction dicts (`sender`/`receiver`/`amount`/`timestamp`)
    and raw dataset records (`sourceNodeId`/`targetNodeId`/`value`/`time`).
    Preserves legacy backend keys while supplying all trained ML feature keys.
    """
    target_key = str(account_id)

    incoming = [t for t in transactions if str(_get_receiver(t)) == target_key]
    outgoing = [t for t in transactions if str(_get_sender(t)) == target_key]

    incoming_amounts = [_get_amount(t) for t in incoming]
    outgoing_amounts = [_get_amount(t) for t in outgoing]

    incoming_total = float(sum(incoming_amounts))
    outgoing_total = float(sum(outgoing_amounts))

    all_account_transactions = incoming + outgoing
    amounts = [_get_amount(t) for t in all_account_transactions]

    # Parse timestamps for ISO strings (legacy gap in minutes) and numeric steps
    iso_datetimes: List[datetime] = []
    time_units: List[float] = []
    in_times: List[float] = []
    out_times: List[float] = []
    is_numeric_step = False

    for t in incoming:
        if t.get("time") is not None:
            is_numeric_step = True
        parsed = _parse_time_value(t)
        if parsed is not None:
            in_times.append(parsed)
            time_units.append(parsed)
        ts = t.get("timestamp")
        if ts is not None and not isinstance(ts, (int, float)):
            try:
                iso_datetimes.append(datetime.fromisoformat(str(ts).replace("Z", "+00:00")))
            except (ValueError, TypeError):
                pass

    for t in outgoing:
        if t.get("time") is not None:
            is_numeric_step = True
        parsed = _parse_time_value(t)
        if parsed is not None:
            out_times.append(parsed)
            time_units.append(parsed)
        ts = t.get("timestamp")
        if ts is not None and not isinstance(ts, (int, float)):
            try:
                iso_datetimes.append(datetime.fromisoformat(str(ts).replace("Z", "+00:00")))
            except (ValueError, TypeError):
                pass

    iso_datetimes.sort()
    if len(iso_datetimes) >= 2:
        time_gaps_minutes = [
            (iso_datetimes[i] - iso_datetimes[i - 1]).total_seconds() / 60.0
            for i in range(1, len(iso_datetimes))
        ]
        minimum_time_gap_minutes: Optional[float] = min(time_gaps_minutes)
    else:
        minimum_time_gap_minutes = None

    time_units.sort()
    in_times.sort()
    out_times.sort()

    if len(time_units) >= 2:
        min_inter_tx_gap = float(min(time_units[i] - time_units[i - 1] for i in range(1, len(time_units))))
        active_time_span = float((time_units[-1] - time_units[0]) + (1.0 if is_numeric_step else 0.0))
        if active_time_span <= 0:
            active_time_span = 1.0
    elif len(time_units) == 1:
        min_inter_tx_gap = -1.0
        active_time_span = 1.0
    else:
        min_inter_tx_gap = -1.0
        active_time_span = 0.0

    # Rapid movement: outgoing within <= 2 steps (or <= 60 minutes for ISO timestamps)
    rapid_window = 2.0 if is_numeric_step else 60.0
    rapid_movement_count = 0
    if in_times and out_times:
        j = 0
        for t_out in out_times:
            while j + 1 < len(in_times) and in_times[j + 1] <= t_out:
                j += 1
            if in_times[j] <= t_out and (t_out - in_times[j]) <= rapid_window:
                rapid_movement_count += 1

    incoming_count = len(incoming)
    outgoing_count = len(outgoing)
    total_tx_count = len(all_account_transactions)

    avg_incoming_amount = incoming_total / incoming_count if incoming_count else 0.0
    avg_outgoing_amount = outgoing_total / outgoing_count if outgoing_count else 0.0
    avg_transaction_amount = sum(amounts) / total_tx_count if total_tx_count else 0.0
    max_incoming_amount = max(incoming_amounts) if incoming_amounts else 0.0
    max_outgoing_amount = max(outgoing_amounts) if outgoing_amounts else 0.0
    tx_amount_range = (max(amounts) - min(amounts)) if amounts else 0.0
    amount_std = float(np.std(amounts)) if len(amounts) >= 2 else 0.0

    senders_set = {str(_get_sender(t)) for t in incoming if _get_sender(t) is not None}
    receivers_set = {str(_get_receiver(t)) for t in outgoing if _get_receiver(t) is not None}
    unique_senders_count = len(senders_set)
    unique_receivers_count = len(receivers_set)
    connected_accounts_count = len(senders_set | receivers_set)

    net_flow = incoming_total - outgoing_total
    pass_through_ratio = (outgoing_total / incoming_total) if incoming_total > 0 else 0.0
    incoming_outgoing_count_ratio = (
        incoming_count / outgoing_count if outgoing_count > 0 else float(incoming_count)
    )
    max_flow = max(incoming_total, outgoing_total)
    turnover_ratio = (min(incoming_total, outgoing_total) / max_flow) if max_flow > 0 else 0.0
    transaction_frequency = (total_tx_count / active_time_span) if active_time_span > 0 else 0.0
    rapid_movement_ratio = (rapid_movement_count / outgoing_count) if outgoing_count > 0 else 0.0

    ctx = graph_context or {}

    return {
        # Legacy backend/API behavioural keys
        "incoming_transaction_count": incoming_count,
        "outgoing_transaction_count": outgoing_count,
        "total_transaction_count": total_tx_count,
        "total_inflow": incoming_total,
        "total_outflow": outgoing_total,
        "unique_senders": unique_senders_count,
        "unique_receivers": unique_receivers_count,
        "average_incoming_amount": avg_incoming_amount,
        "average_outgoing_amount": avg_outgoing_amount,
        "net_flow": net_flow,
        "average_transaction_amount": avg_transaction_amount,
        "transaction_amount_range": tx_amount_range,
        "minimum_time_gap_minutes": minimum_time_gap_minutes,
        # Trained ML feature keys (aligned with src/feature_engineering.py)
        "outgoing_count": outgoing_count,
        "incoming_count": incoming_count,
        "total_sent": outgoing_total,
        "total_received": incoming_total,
        "total_transaction_value": outgoing_total + incoming_total,
        "avg_outgoing_amount": avg_outgoing_amount,
        "avg_incoming_amount": avg_incoming_amount,
        "avg_transaction_amount": avg_transaction_amount,
        "max_outgoing_amount": max_outgoing_amount,
        "max_incoming_amount": max_incoming_amount,
        "transaction_frequency": transaction_frequency,
        "incoming_outgoing_count_ratio": incoming_outgoing_count_ratio,
        "pass_through_ratio": pass_through_ratio,
        "turnover_ratio": turnover_ratio,
        "active_time_span": active_time_span,
        "min_inter_tx_gap": float(ctx.get("min_inter_tx_gap", min_inter_tx_gap)),
        "rapid_movement_count": int(ctx.get("rapid_movement_count", rapid_movement_count)),
        "rapid_movement_ratio": float(ctx.get("rapid_movement_ratio", rapid_movement_ratio)),
        "amount_std": amount_std,
        "in_degree": int(ctx.get("in_degree", unique_senders_count)),
        "out_degree": int(ctx.get("out_degree", unique_receivers_count)),
        "connected_accounts": int(ctx.get("connected_accounts", connected_accounts_count)),
        "degree_centrality": float(ctx.get("degree_centrality", 0.0)),
        "temporal_cycle_count": int(ctx.get("temporal_cycle_count", 0)),
        "suspicious_pattern_count": int(ctx.get("suspicious_pattern_count", 0)),
    }
