"""
Pattern Detection Module for Money Mule Detection.

This module detects topological patterns in financial transaction graphs:
1. Cycle Detection: Circular flow of funds (layering / round-tripping).
2. Fan-In Detection: Aggregation of funds from multiple senders (smurfing/collection vs merchant sales).
3. Fan-Out Detection: Dispersion of funds to multiple recipients (splitting/cash-out vs payroll).
4. Transaction Chain Detection: Sequential pass-through across multiple hops.

Context-Aware Improvements:
- Distinguishes ordinary commercial collection (e.g. merchants/retailers) from suspicious mule aggregation.
- Distinguishes victim senders and customer counterparties from actual mule candidates.
- Separates raw detected graph patterns from suspicious money laundering patterns.
- All algorithms use configurable thresholds and provide human-interpretable explanations.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple
import networkx as nx
import pandas as pd


# Known commercial / merchant identity substrings for role inference
MERCHANT_KEYWORDS = {
    "merchant", "groceries", "store", "shop", "supermarket",
    "retail", "utility", "market", "pharmacy", "restaurant",
    "cafe", "billing", "telecom", "mart"
}


def _parse_iso_timestamp(ts: Any) -> datetime:
    """Helper to safely parse an ISO timestamp string or Timestamp to a UTC datetime."""
    if isinstance(ts, datetime):
        if ts.tzinfo is None:
            return ts.replace(tzinfo=timezone.utc)
        return ts
    dt = pd.to_datetime(ts, utc=True)
    return dt.to_pydatetime()


def _is_merchant_account(
    account_id: str,
    account_roles: Optional[Dict[str, str]] = None,
    graph: Optional[nx.MultiDiGraph] = None,
    avg_incoming_amount: float = 0.0,
    pass_through_ratio: float = 0.0
) -> bool:
    """
    Determine whether an account functions as a commercial merchant / retail store
    rather than an individual collection mule.

    Criteria:
    1. Explicit role metadata (e.g. account_roles[acc] == 'merchant').
    2. Account identifier contains standard commercial keywords (e.g., 'Merchant_Groceries').
    3. Graph attributes or transaction profile: many incoming transfers with low pass-through
       (funds retained or accumulated for business expenses, not immediately forwarded).
    """
    acc_str = str(account_id).lower()

    # 1. Explicit role dictionary
    if account_roles and account_id in account_roles:
        return account_roles[account_id].lower() in {"merchant", "business", "retail", "utility"}

    # 2. Keyword heuristic
    if any(keyword in acc_str for keyword in MERCHANT_KEYWORDS):
        return True

    # 3. Behavioral signature: retail payment profile (average transfer < $1,000 and pass-through < 25%)
    if 0 < avg_incoming_amount <= 1000.0 and pass_through_ratio <= 0.25:
        return True

    return False


def detect_cycles(
    graph: nx.MultiDiGraph,
    min_cycle_length: int = 2,
    max_cycle_length: int = 5,
    min_amount: float = 0.0
) -> List[Dict[str, Any]]:
    """
    Detect circular fund transfers between accounts (e.g., A -> B -> C -> A).

    Parameters:
    -----------
    graph : nx.MultiDiGraph
        Directed transaction multigraph.
    min_cycle_length : int, default 2
        Minimum number of accounts in the cycle.
    max_cycle_length : int, default 5
        Maximum number of accounts in the cycle to avoid combinatorial explosion.
    min_amount : float, default 0.0
        Minimum transfer amount to consider for cycle edges.

    Returns:
    --------
    List[Dict[str, Any]]:
        List of detected cycle patterns with involved accounts, transactions, and explanations.
    """
    if not isinstance(graph, (nx.MultiDiGraph, nx.DiGraph)):
        raise TypeError("Input graph must be a NetworkX MultiDiGraph or DiGraph.")

    if min_cycle_length < 2:
        raise ValueError("min_cycle_length must be at least 2.")
    if max_cycle_length < min_cycle_length:
        raise ValueError("max_cycle_length cannot be less than min_cycle_length.")

    simple_g = nx.DiGraph()
    for u, v, data in graph.edges(data=True):
        if float(data.get("amount", 0.0)) >= min_amount:
            simple_g.add_edge(u, v)

    detected_cycles: List[Dict[str, Any]] = []
    seen_cycle_signatures: Set[Tuple[str, ...]] = set()

    try:
        raw_cycles = list(nx.simple_cycles(simple_g))
    except Exception:
        raw_cycles = []

    for cycle in raw_cycles:
        cycle_len = len(cycle)
        if cycle_len < min_cycle_length or cycle_len > max_cycle_length:
            continue

        min_idx = cycle.index(min(cycle))
        canonical = tuple(cycle[min_idx:] + cycle[:min_idx])
        if canonical in seen_cycle_signatures:
            continue
        seen_cycle_signatures.add(canonical)

        cycle_transactions = []
        cycle_amounts = []
        cycle_accounts = list(canonical) + [canonical[0]]

        for i in range(len(canonical)):
            src = canonical[i]
            dst = canonical[(i + 1) % len(canonical)]
            edge_data_dict = graph.get_edge_data(src, dst)
            if not edge_data_dict:
                continue

            for _, attrs in edge_data_dict.items():
                amt = float(attrs.get("amount", 0.0))
                if amt >= min_amount:
                    cycle_transactions.append({
                        "transaction_id": str(attrs.get("transaction_id", "")),
                        "sender_id": str(src),
                        "receiver_id": str(dst),
                        "amount": round(amt, 2),
                        "timestamp": str(attrs.get("timestamp", ""))
                    })
                    cycle_amounts.append(amt)

        total_cycle_volume = sum(cycle_amounts)
        min_transfer = min(cycle_amounts) if cycle_amounts else 0.0

        explanation = (
            f"Circular money flow detected across {cycle_len} accounts: "
            f"{' -> '.join(cycle_accounts)}. "
            f"Involves {len(cycle_transactions)} transfer(s) totaling ${total_cycle_volume:,.2f}. "
            "Circular movement without genuine commercial rationale is a strong indicator of "
            "layering or artificial volume generation."
        )

        detected_cycles.append({
            "pattern_type": "cycle",
            "cycle_length": cycle_len,
            "is_suspicious": True,
            "accounts_involved": list(canonical),
            "mule_candidates": list(canonical),
            "cycle_path": cycle_accounts,
            "total_cycle_amount": round(total_cycle_volume, 2),
            "min_hop_amount": round(min_transfer, 2),
            "transactions_count": len(cycle_transactions),
            "transactions": cycle_transactions,
            "explanation": explanation
        })

    return detected_cycles


def detect_fan_in(
    graph: nx.MultiDiGraph,
    min_senders: int = 3,
    min_total_amount: float = 0.0,
    max_time_window_hours: Optional[float] = None,
    account_roles: Optional[Dict[str, str]] = None
) -> List[Dict[str, Any]]:
    """
    Detect fan-in patterns: multiple distinct senders transferring money to one account.
    Context-aware: Distinguishes ordinary commercial collection (merchants) from suspicious mule smurfing.

    Parameters:
    -----------
    graph : nx.MultiDiGraph
        Directed transaction multigraph.
    min_senders : int, default 3
        Minimum number of distinct sender accounts sending money to the target.
    min_total_amount : float, default 0.0
        Minimum aggregate incoming amount to trigger detection.
    max_time_window_hours : Optional[float], default None
        If provided, only flag when the incoming transactions occur within this duration.
    account_roles : Optional[Dict[str, str]], default None
        Optional dictionary mapping account IDs to known roles ('merchant', 'individual', etc.).

    Returns:
    --------
    List[Dict[str, Any]]:
        List of detected fan-in patterns with suspicion classification and counterparty roles.
    """
    if not isinstance(graph, (nx.MultiDiGraph, nx.DiGraph)):
        raise TypeError("Input graph must be a NetworkX MultiDiGraph or DiGraph.")

    if min_senders < 2:
        raise ValueError("min_senders must be at least 2.")

    fan_in_patterns: List[Dict[str, Any]] = []

    for account_id in graph.nodes():
        in_edges = list(graph.in_edges(account_id, data=True))
        if not in_edges:
            continue

        senders = set(sender for sender, _, _ in in_edges)
        if len(senders) < min_senders:
            continue

        tx_list = []
        total_incoming_amount = 0.0
        timestamps = []

        for sender, _, data in in_edges:
            amt = float(data.get("amount", 0.0))
            ts_str = str(data.get("timestamp", ""))
            tx_list.append({
                "transaction_id": str(data.get("transaction_id", "")),
                "sender_id": str(sender),
                "receiver_id": str(account_id),
                "amount": round(amt, 2),
                "timestamp": ts_str
            })
            total_incoming_amount += amt
            if ts_str:
                try:
                    timestamps.append(_parse_iso_timestamp(ts_str))
                except Exception:
                    pass

        if total_incoming_amount < min_total_amount:
            continue

        # Optional time window check
        time_span_hours = None
        if timestamps:
            timestamps.sort()
            time_span_hours = round((timestamps[-1] - timestamps[0]).total_seconds() / 3600.0, 2)
            if max_time_window_hours is not None and time_span_hours > max_time_window_hours:
                continue

        # Evaluate onward transfers (pass-through) to distinguish collection mules from merchants
        out_edges = list(graph.out_edges(account_id, data=True))
        total_outgoing_amount = sum(float(d.get("amount", 0.0)) for _, _, d in out_edges)
        pass_through_ratio = (
            round(total_outgoing_amount / total_incoming_amount, 4)
            if total_incoming_amount > 0
            else 0.0
        )
        avg_incoming_amt = total_incoming_amount / len(tx_list) if tx_list else 0.0

        is_merchant = _is_merchant_account(
            account_id=str(account_id),
            account_roles=account_roles,
            graph=graph,
            avg_incoming_amount=avg_incoming_amt,
            pass_through_ratio=pass_through_ratio
        )

        # Context-aware classification:
        # A collection mule typically:
        # 1. Has rapid onward pass-through (>= 70%) OR
        # 2. Aggregates large structured amounts (> $2000 per transfer) and is NOT a merchant.
        # A merchant receives customer payments and retains funds without rapid single pass-through.
        if is_merchant:
            is_suspicious = False
            pattern_subtype = "ordinary_merchant_collection"
            target_role = "merchant_retailer"
            explanation = (
                f"Account '{account_id}' collected funds from {len(senders)} customers via "
                f"{len(tx_list)} payments totaling ${total_incoming_amount:,.2f}"
                + (f" within {time_span_hours} hours." if time_span_hours is not None else ".")
                + " Activity profile is consistent with ordinary commercial/retail merchant collection."
            )
        else:
            is_suspicious = bool(pass_through_ratio >= 0.70 or avg_incoming_amt >= 2000.0 or len(senders) >= 4)
            pattern_subtype = "suspicious_mule_aggregation" if is_suspicious else "ordinary_collection"
            target_role = "collector_mule_candidate" if is_suspicious else "individual_recipient"
            if is_suspicious:
                explanation = (
                    f"Account '{account_id}' aggregated funds from {len(senders)} distinct sender accounts "
                    f"via {len(tx_list)} transfers totaling ${total_incoming_amount:,.2f}"
                    + (f" within {time_span_hours} hours" if time_span_hours is not None else "")
                    + f" (pass-through {pass_through_ratio:.1%}). "
                    "Multiple disparate sources funneling money into a personal account is characteristic "
                    "of smurfing or collection mule operations."
                )
            else:
                explanation = (
                    f"Account '{account_id}' received transfers from {len(senders)} senders totaling "
                    f"${total_incoming_amount:,.2f}. No rapid onward forwarding or smurfing characteristics detected."
                )

        fan_in_patterns.append({
            "pattern_type": "fan_in",
            "pattern_subtype": pattern_subtype,
            "is_suspicious": is_suspicious,
            "target_account": str(account_id),
            "target_role": target_role,
            "unique_senders_count": len(senders),
            "sender_accounts": sorted(list(senders)),
            "mule_candidates": [str(account_id)] if is_suspicious else [],
            "victim_or_customer_senders": sorted(list(senders)),
            "total_incoming_amount": round(total_incoming_amount, 2),
            "pass_through_ratio": pass_through_ratio,
            "transactions_count": len(tx_list),
            "time_span_hours": time_span_hours,
            "transactions": tx_list,
            "explanation": explanation
        })

    return fan_in_patterns


def detect_fan_out(
    graph: nx.MultiDiGraph,
    min_receivers: int = 3,
    min_total_amount: float = 0.0,
    max_time_window_hours: Optional[float] = None,
    account_roles: Optional[Dict[str, str]] = None
) -> List[Dict[str, Any]]:
    """
    Detect fan-out patterns: one account transferring money to multiple distinct accounts.
    Context-aware: Distinguishes dispersion/cash-out mules from routine business disbursements/payroll.

    Parameters:
    -----------
    graph : nx.MultiDiGraph
        Directed transaction multigraph.
    min_receivers : int, default 3
        Minimum number of distinct recipient accounts receiving money from the source.
    min_total_amount : float, default 0.0
        Minimum aggregate outgoing amount to trigger detection.
    max_time_window_hours : Optional[float], default None
        If provided, only flag when outgoing transactions occur within this duration.
    account_roles : Optional[Dict[str, str]], default None
        Optional dictionary mapping account IDs to known roles.

    Returns:
    --------
    List[Dict[str, Any]]:
        List of detected fan-out patterns with suspicion classification.
    """
    if not isinstance(graph, (nx.MultiDiGraph, nx.DiGraph)):
        raise TypeError("Input graph must be a NetworkX MultiDiGraph or DiGraph.")

    if min_receivers < 2:
        raise ValueError("min_receivers must be at least 2.")

    fan_out_patterns: List[Dict[str, Any]] = []

    for account_id in graph.nodes():
        out_edges = list(graph.out_edges(account_id, data=True))
        if not out_edges:
            continue

        receivers = set(receiver for _, receiver, _ in out_edges)
        if len(receivers) < min_receivers:
            continue

        tx_list = []
        total_outgoing_amount = 0.0
        timestamps = []

        for _, receiver, data in out_edges:
            amt = float(data.get("amount", 0.0))
            ts_str = str(data.get("timestamp", ""))
            tx_list.append({
                "transaction_id": str(data.get("transaction_id", "")),
                "sender_id": str(account_id),
                "receiver_id": str(receiver),
                "amount": round(amt, 2),
                "timestamp": ts_str
            })
            total_outgoing_amount += amt
            if ts_str:
                try:
                    timestamps.append(_parse_iso_timestamp(ts_str))
                except Exception:
                    pass

        if total_outgoing_amount < min_total_amount:
            continue

        time_span_hours = None
        if timestamps:
            timestamps.sort()
            time_span_hours = round((timestamps[-1] - timestamps[0]).total_seconds() / 3600.0, 2)
            if max_time_window_hours is not None and time_span_hours > max_time_window_hours:
                continue

        # Check incoming funds to determine if account is rapidly splitting transit money
        in_edges = list(graph.in_edges(account_id, data=True))
        total_incoming_amount = sum(float(d.get("amount", 0.0)) for _, _, d in in_edges)
        pass_through_ratio = (
            round(total_outgoing_amount / total_incoming_amount, 4)
            if total_incoming_amount > 0
            else 0.0
        )

        acc_role = account_roles.get(str(account_id), "").lower() if account_roles else ""
        is_payroll = acc_role in {"employer", "payroll", "corporate"}

        is_suspicious = not is_payroll and (pass_through_ratio >= 0.70 or len(receivers) >= 4 or total_outgoing_amount >= 5000.0)
        pattern_subtype = "suspicious_mule_dispersion" if is_suspicious else "routine_disbursement"
        source_role = "distributor_mule_candidate" if is_suspicious else "disbursing_organization"

        if is_suspicious:
            explanation = (
                f"Account '{account_id}' dispersed funds to {len(receivers)} distinct recipient accounts "
                f"via {len(tx_list)} transfers totaling ${total_outgoing_amount:,.2f}"
                + (f" within {time_span_hours} hours." if time_span_hours is not None else ".")
                + " Rapid dispersal of money to multiple downstream accounts is a common indicator "
                "of fund splitting to evade reporting thresholds or coordinate cash-outs."
            )
        else:
            explanation = (
                f"Account '{account_id}' disbursed funds to {len(receivers)} recipients totaling "
                f"${total_outgoing_amount:,.2f}. Aligns with routine business disbursements or payroll."
            )

        fan_out_patterns.append({
            "pattern_type": "fan_out",
            "pattern_subtype": pattern_subtype,
            "is_suspicious": is_suspicious,
            "source_account": str(account_id),
            "source_role": source_role,
            "unique_receivers_count": len(receivers),
            "receiver_accounts": sorted(list(receivers)),
            "mule_candidates": [str(account_id)] if is_suspicious else [],
            "destination_receivers": sorted(list(receivers)),
            "total_outgoing_amount": round(total_outgoing_amount, 2),
            "pass_through_ratio": pass_through_ratio,
            "transactions_count": len(tx_list),
            "time_span_hours": time_span_hours,
            "transactions": tx_list,
            "explanation": explanation
        })

    return fan_out_patterns


def detect_chains(
    graph: nx.MultiDiGraph,
    min_chain_length: int = 3,
    max_chain_length: int = 6,
    min_amount: float = 0.0,
    max_hop_delay_hours: Optional[float] = 72.0,
    enforce_temporal_order: bool = True
) -> List[Dict[str, Any]]:
    """
    Detect multi-hop sequential transaction chains (e.g., A -> B -> C -> D).
    Identifies intermediate pass-through transit accounts while distinguishing source victims and destinations.

    Parameters:
    -----------
    graph : nx.MultiDiGraph
        Directed transaction multigraph.
    min_chain_length : int, default 3
        Minimum number of hops (edges) in the chain (e.g. 3 hops involves 4 accounts).
    max_chain_length : int, default 6
        Maximum number of hops in the chain.
    min_amount : float, default 0.0
        Minimum transfer amount per hop.
    max_hop_delay_hours : Optional[float], default 72.0
        Maximum allowable delay (in hours) between consecutive hops in a chain.
    enforce_temporal_order : bool, default True
        If True, each hop in the chain must occur chronologically after or at the previous hop.

    Returns:
    --------
    List[Dict[str, Any]]:
        List of detected sequential chain patterns.
    """
    if not isinstance(graph, (nx.MultiDiGraph, nx.DiGraph)):
        raise TypeError("Input graph must be a NetworkX MultiDiGraph or DiGraph.")

    if min_chain_length < 2:
        raise ValueError("min_chain_length must be at least 2 hops.")
    if max_chain_length < min_chain_length:
        raise ValueError("max_chain_length cannot be less than min_chain_length.")

    valid_edges: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for u, v, data in graph.edges(data=True):
        amt = float(data.get("amount", 0.0))
        if amt < min_amount:
            continue
        ts_str = str(data.get("timestamp", ""))
        try:
            ts_dt = _parse_iso_timestamp(ts_str)
        except Exception:
            ts_dt = datetime.min.replace(tzinfo=timezone.utc)

        edge_info = {
            "transaction_id": str(data.get("transaction_id", "")),
            "sender_id": str(u),
            "receiver_id": str(v),
            "amount": amt,
            "timestamp": ts_str,
            "timestamp_dt": ts_dt
        }
        valid_edges.setdefault((str(u), str(v)), []).append(edge_info)

    for k in valid_edges:
        valid_edges[k].sort(key=lambda x: x["timestamp_dt"])

    adjacency: Dict[str, Set[str]] = {}
    for src, dst in valid_edges.keys():
        adjacency.setdefault(src, set()).add(dst)

    detected_chains: List[Dict[str, Any]] = []
    seen_chain_keys: Set[Tuple[str, ...]] = set()

    def dfs(current_node: str, current_path: List[str], current_txs: List[Dict[str, Any]]):
        hop_count = len(current_path) - 1

        if hop_count >= min_chain_length:
            chain_key = tuple(tx["transaction_id"] for tx in current_txs)
            if chain_key not in seen_chain_keys:
                seen_chain_keys.add(chain_key)

                initial_amount = current_txs[0]["amount"]
                final_amount = current_txs[-1]["amount"]
                intermediates = current_path[1:-1]

                t_start = current_txs[0]["timestamp_dt"]
                t_end = current_txs[-1]["timestamp_dt"]
                total_duration_hours = round(max(0.0, (t_end - t_start).total_seconds() / 3600.0), 2)

                explanation = (
                    f"Sequential money flow detected across {hop_count} hops: "
                    f"{' -> '.join(current_path)}. "
                    f"Initial transfer of ${initial_amount:,.2f} completed in {total_duration_hours} hours "
                    f"reaching ${final_amount:,.2f}. "
                    f"Intermediate accounts {intermediates} served as transit pass-through nodes."
                )

                serializable_txs = [
                    {
                        "transaction_id": tx["transaction_id"],
                        "sender_id": tx["sender_id"],
                        "receiver_id": tx["receiver_id"],
                        "amount": round(tx["amount"], 2),
                        "timestamp": tx["timestamp"]
                    }
                    for tx in current_txs
                ]

                detected_chains.append({
                    "pattern_type": "chain",
                    "is_suspicious": True,
                    "hop_count": hop_count,
                    "account_count": len(current_path),
                    "chain_path": list(current_path),
                    "origin_account": current_path[0],
                    "destination_account": current_path[-1],
                    "intermediate_mules": intermediates,
                    "mule_candidates": intermediates,
                    "source_victim": current_path[0],
                    "final_destination": current_path[-1],
                    "initial_amount": round(initial_amount, 2),
                    "final_amount": round(final_amount, 2),
                    "total_duration_hours": total_duration_hours,
                    "transactions": serializable_txs,
                    "explanation": explanation
                })

        if hop_count >= max_chain_length:
            return

        last_tx = current_txs[-1] if current_txs else None
        successors = adjacency.get(current_node, set())

        for next_node in sorted(successors):
            if next_node in current_path:
                continue

            for candidate_tx in valid_edges.get((current_node, next_node), []):
                if last_tx is not None and enforce_temporal_order:
                    if candidate_tx["timestamp_dt"] < last_tx["timestamp_dt"]:
                        continue

                    if max_hop_delay_hours is not None:
                        delay = (candidate_tx["timestamp_dt"] - last_tx["timestamp_dt"]).total_seconds() / 3600.0
                        if delay > max_hop_delay_hours:
                            continue

                dfs(next_node, current_path + [next_node], current_txs + [candidate_tx])

    for start_node in sorted(adjacency.keys()):
        dfs(start_node, [start_node], [])

    return detected_chains


def detect_all_patterns(
    graph: nx.MultiDiGraph,
    cycle_params: Optional[Dict[str, Any]] = None,
    fan_in_params: Optional[Dict[str, Any]] = None,
    fan_out_params: Optional[Dict[str, Any]] = None,
    chain_params: Optional[Dict[str, Any]] = None,
    account_roles: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Run all transaction pattern detection algorithms on the graph.

    Context-Aware Improvements:
    - Separates true mule candidate accounts from victims, legitimate customers, and merchants.
    - Provides counts of suspicious patterns vs ordinary commercial collections.

    Returns:
    --------
    Dict[str, Any]:
        Structured dictionary with detected patterns, role classifications, and summary metrics.
    """
    cycle_args = cycle_params or {}
    fan_in_args = (fan_in_params or {}).copy()
    fan_out_args = (fan_out_params or {}).copy()
    chain_args = chain_params or {}

    if account_roles:
        fan_in_args.setdefault("account_roles", account_roles)
        fan_out_args.setdefault("account_roles", account_roles)

    cycles = detect_cycles(graph, **cycle_args)
    fan_in = detect_fan_in(graph, **fan_in_args)
    fan_out = detect_fan_out(graph, **fan_out_args)
    chains = detect_chains(graph, **chain_args)

    # Classify account roles across all detected patterns
    mule_candidates: Set[str] = set()
    victim_senders: Set[str] = set()
    merchant_accounts: Set[str] = set()
    participating_accounts: Set[str] = set()

    for c in cycles:
        mule_candidates.update(c.get("accounts_involved", []))
        participating_accounts.update(c.get("accounts_involved", []))

    for fi in fan_in:
        target = fi.get("target_account", "")
        participating_accounts.add(target)
        participating_accounts.update(fi.get("sender_accounts", []))

        if fi.get("is_suspicious", True):
            mule_candidates.add(target)
            victim_senders.update(fi.get("sender_accounts", []))
        else:
            merchant_accounts.add(target)

    for fo in fan_out:
        src = fo.get("source_account", "")
        participating_accounts.add(src)
        participating_accounts.update(fo.get("receiver_accounts", []))

        if fo.get("is_suspicious", True):
            mule_candidates.add(src)

    for ch in chains:
        participating_accounts.update(ch.get("chain_path", []))
        mule_candidates.update(ch.get("intermediate_mules", []))
        victim_senders.add(ch.get("origin_account", ""))

    mule_candidates.discard("")
    victim_senders.discard("")
    merchant_accounts.discard("")
    participating_accounts.discard("")

    # Do not treat merchants or confirmed victims as mules
    mule_candidates.difference_update(merchant_accounts)

    suspicious_fan_in = [f for f in fan_in if f.get("is_suspicious", True)]
    ordinary_fan_in = [f for f in fan_in if not f.get("is_suspicious", True)]
    suspicious_fan_out = [f for f in fan_out if f.get("is_suspicious", True)]
    ordinary_fan_out = [f for f in fan_out if not f.get("is_suspicious", True)]

    return {
        "cycles": cycles,
        "fan_in": fan_in,
        "fan_out": fan_out,
        "chains": chains,
        "summary": {
            "total_cycles_detected": len(cycles),
            "total_fan_in_detected": len(fan_in),
            "total_fan_out_detected": len(fan_out),
            "total_chains_detected": len(chains),
            "suspicious_fan_in_count": len(suspicious_fan_in),
            "ordinary_collection_count": len(ordinary_fan_in),
            "suspicious_fan_out_count": len(suspicious_fan_out),
            "ordinary_disbursement_count": len(ordinary_fan_out),
            "unique_accounts_involved": len(participating_accounts),
            "flagged_accounts": sorted(list(mule_candidates)),  # Only true mule candidates flagged!
            "mule_candidates": sorted(list(mule_candidates)),
            "victim_senders": sorted(list(victim_senders)),
            "merchant_accounts": sorted(list(merchant_accounts)),
        }
    }
