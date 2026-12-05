"""Scalable NetworkX graph analysis for MoneyMule transaction networks."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from src.preprocessing import DEFAULT_PROCESSED_DIR, preprocess_datasets

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"


def build_transaction_network(
    transactions_df: pd.DataFrame,
    nodes_df: Optional[pd.DataFrame] = None,
) -> Tuple[nx.MultiDiGraph, nx.DiGraph]:
    """Build directed MultiDiGraph and collapsed DiGraph from cleaned transactions."""
    if transactions_df is None:
        raise ValueError("transactions_df cannot be None.")

    required = {"sourceNodeId", "targetNodeId", "value", "time"}
    missing = required - set(transactions_df.columns)
    if missing:
        raise ValueError(f"Transactions DataFrame missing required columns: {sorted(missing)}")

    multi_g = nx.MultiDiGraph()
    if nodes_df is not None and "nodeid" in nodes_df.columns:
        multi_g.add_nodes_from(nodes_df["nodeid"].tolist())

    if not transactions_df.empty:
        for row in transactions_df.itertuples(index=False):
            src = row.sourceNodeId
            dst = row.targetNodeId
            val = float(row.value)
            step = int(row.time)
            multi_g.add_edge(src, dst, value=val, time=step)

    # Simple directed graph collapses parallel edges for centrality & structural degree
    simple_g = nx.DiGraph()
    simple_g.add_nodes_from(multi_g.nodes())
    for u, v, data in multi_g.edges(data=True):
        val = float(data.get("value", 0.0))
        if simple_g.has_edge(u, v):
            simple_g[u][v]["total_value"] += val
            simple_g[u][v]["tx_count"] += 1
        else:
            simple_g.add_edge(u, v, total_value=val, tx_count=1)

    return multi_g, simple_g


def _compute_cycle_participation(
    simple_g: nx.DiGraph,
    transactions_df: pd.DataFrame,
    max_cycle_gap: int = 5,
) -> Tuple[Dict[Any, int], Dict[Any, int], int, int]:
    """
    Detect 2-cycles (reciprocal pairs) and 3-cycles (directed triangles) efficiently.

    Also distinguishes temporal cycles where transfers complete within `max_cycle_gap`
    time steps to avoid flagging unrelated long-horizon cycles automatically.
    """
    pair_cycles: Dict[Any, int] = defaultdict(int)
    triangle_cycles: Dict[Any, int] = defaultdict(int)
    temporal_cycles: Dict[Any, int] = defaultdict(int)

    # Index edge timestamps for temporal cycle verification
    edge_times: Dict[Tuple[Any, Any], List[int]] = defaultdict(list)
    if not transactions_df.empty:
        for row in transactions_df.itertuples(index=False):
            edge_times[(row.sourceNodeId, row.targetNodeId)].append(int(row.time))
        for k in edge_times:
            edge_times[k].sort()

    # 1. Reciprocal 2-cycles: u -> v and v -> u (u < v canonical)
    two_cycle_count = 0
    for u, v in simple_g.edges():
        if u == v:
            continue
        if simple_g.has_edge(v, u) and str(u) < str(v):
            two_cycle_count += 1
            pair_cycles[u] += 1
            pair_cycles[v] += 1

            t_uv = edge_times.get((u, v), [])
            t_vu = edge_times.get((v, u), [])
            if any(0 <= (t2 - t1) <= max_cycle_gap for t1 in t_uv for t2 in t_vu) or any(
                0 <= (t1 - t2) <= max_cycle_gap for t1 in t_uv for t2 in t_vu
            ):
                temporal_cycles[u] += 1
                temporal_cycles[v] += 1

    # 2. Directed 3-cycles: u -> v -> w -> u (canonical min node u)
    succ = {n: set(simple_g.successors(n)) - {n} for n in simple_g.nodes()}
    pred = {n: set(simple_g.predecessors(n)) - {n} for n in simple_g.nodes()}

    three_cycle_count = 0
    for u in simple_g.nodes():
        u_key = str(u)
        for v in succ[u]:
            if str(v) <= u_key:
                continue
            candidates = succ[v] & pred[u]
            for w in candidates:
                if str(w) <= u_key or w == v:
                    continue
                three_cycle_count += 1
                triangle_cycles[u] += 1
                triangle_cycles[v] += 1
                triangle_cycles[w] += 1

                # Temporal ordering check: t(u->v) <= t(v->w) <= t(w->u) within max_cycle_gap
                t_uv = edge_times.get((u, v), [])
                t_vw = edge_times.get((v, w), [])
                t_wu = edge_times.get((w, u), [])
                is_temporal = False
                for t1 in t_uv:
                    for t2 in t_vw:
                        if 0 <= t2 - t1 <= max_cycle_gap:
                            for t3 in t_wu:
                                if 0 <= t3 - t2 <= max_cycle_gap and (t3 - t1) <= max_cycle_gap:
                                    is_temporal = True
                                    break
                        if is_temporal:
                            break
                    if is_temporal:
                        break
                if is_temporal:
                    temporal_cycles[u] += 1
                    temporal_cycles[v] += 1
                    temporal_cycles[w] += 1

    combined_cycles = {
        n: pair_cycles.get(n, 0) + triangle_cycles.get(n, 0)
        for n in simple_g.nodes()
    }
    return combined_cycles, dict(temporal_cycles), two_cycle_count, three_cycle_count


def _compute_rapid_movement(
    transactions_df: pd.DataFrame,
    node_ids: List[Any],
    max_gap_steps: int = 2,
) -> Tuple[Dict[Any, int], Dict[Any, float], Dict[Any, Optional[float]]]:
    """Identify incoming transfers followed rapidly by outgoing transfers."""
    if transactions_df.empty:
        return (
            {n: 0 for n in node_ids},
            {n: 0.0 for n in node_ids},
            {n: None for n in node_ids},
        )

    in_times: Dict[Any, List[int]] = defaultdict(list)
    out_times: Dict[Any, List[int]] = defaultdict(list)
    all_times: Dict[Any, List[int]] = defaultdict(list)

    for row in transactions_df.itertuples(index=False):
        t = int(row.time)
        in_times[row.targetNodeId].append(t)
        out_times[row.sourceNodeId].append(t)
        all_times[row.sourceNodeId].append(t)
        all_times[row.targetNodeId].append(t)

    rapid_counts: Dict[Any, int] = {}
    rapid_ratios: Dict[Any, float] = {}
    min_gaps: Dict[Any, Optional[float]] = {}

    for n in node_ids:
        ins = sorted(in_times.get(n, []))
        outs = sorted(out_times.get(n, []))
        both = sorted(all_times.get(n, []))

        if len(both) >= 2:
            min_gaps[n] = float(min(both[i] - both[i - 1] for i in range(1, len(both))))
        else:
            min_gaps[n] = None

        if not ins or not outs:
            rapid_counts[n] = 0
            rapid_ratios[n] = 0.0
            continue

        # Two-pointer count of outgoing transfers occurring within [t_in, t_in + max_gap_steps]
        rapid = 0
        j = 0
        for t_out in outs:
            while j + 1 < len(ins) and ins[j + 1] <= t_out:
                j += 1
            if ins[j] <= t_out and (t_out - ins[j]) <= max_gap_steps:
                rapid += 1

        rapid_counts[n] = int(rapid)
        rapid_ratios[n] = round(rapid / len(outs), 4) if outs else 0.0

    return rapid_counts, rapid_ratios, min_gaps


def analyze_transaction_graph(
    transactions_df: pd.DataFrame,
    nodes_df: Optional[pd.DataFrame] = None,
    fan_in_threshold: int = 10,
    fan_out_threshold: int = 10,
    pass_through_min: float = 0.70,
    rapid_gap_steps: int = 2,
    max_cycle_gap: int = 5,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Compute NetworkX graph metrics and context-aware suspicious indicators per account.

    High degree or cycle presence alone does not automatically label an account as
    fraudulent; context (pass-through ratio, rapid forwarding, temporal alignment)
    is required to mark suspicious investigation flags.
    """
    multi_g, simple_g = build_transaction_network(transactions_df, nodes_df=nodes_df)
    node_ids = list(simple_g.nodes())

    in_deg = dict(simple_g.in_degree())
    out_deg = dict(simple_g.out_degree())
    deg_centrality = nx.degree_centrality(simple_g) if len(node_ids) > 1 else {n: 0.0 for n in node_ids}
    in_deg_centrality = nx.in_degree_centrality(simple_g) if len(node_ids) > 1 else {n: 0.0 for n in node_ids}
    out_deg_centrality = nx.out_degree_centrality(simple_g) if len(node_ids) > 1 else {n: 0.0 for n in node_ids}

    connected_counts = {
        n: len(set(simple_g.predecessors(n)) | set(simple_g.successors(n)))
        for n in node_ids
    }

    # Incoming / outgoing totals from transactions for pass-through context
    if transactions_df.empty:
        total_in = pd.Series(dtype=float)
        total_out = pd.Series(dtype=float)
        in_tx_count = pd.Series(dtype=int)
        out_tx_count = pd.Series(dtype=int)
    else:
        total_in = transactions_df.groupby("targetNodeId")["value"].sum()
        total_out = transactions_df.groupby("sourceNodeId")["value"].sum()
        in_tx_count = transactions_df.groupby("targetNodeId").size()
        out_tx_count = transactions_df.groupby("sourceNodeId").size()

    raw_cycle_counts, temporal_cycle_counts, two_cycles_total, three_cycles_total = _compute_cycle_participation(
        simple_g, transactions_df, max_cycle_gap=max_cycle_gap
    )
    rapid_counts, rapid_ratios, min_gaps = _compute_rapid_movement(
        transactions_df, node_ids, max_gap_steps=rapid_gap_steps
    )

    records: List[Dict[str, Any]] = []
    for n in node_ids:
        in_d = int(in_deg.get(n, 0))
        out_d = int(out_deg.get(n, 0))
        recv_amt = float(total_in.get(n, 0.0))
        sent_amt = float(total_out.get(n, 0.0))
        in_cnt = int(in_tx_count.get(n, 0))
        out_cnt = int(out_tx_count.get(n, 0))

        pass_through = (sent_amt / recv_amt) if recv_amt > 0 else 0.0
        rapid_cnt = int(rapid_counts.get(n, 0))
        rapid_rat = float(rapid_ratios.get(n, 0.0))
        raw_cyc = int(raw_cycle_counts.get(n, 0))
        temp_cyc = int(temporal_cycle_counts.get(n, 0))

        # Pattern flags (high degree alone is NOT automatically suspicious without forwarding/velocity context)
        is_fan_in_hub = in_d >= fan_in_threshold
        is_suspicious_fan_in = bool(is_fan_in_hub and (pass_through >= pass_through_min or rapid_cnt >= 2))

        is_fan_out_hub = out_d >= fan_out_threshold
        is_suspicious_fan_out = bool(is_fan_out_hub and (pass_through >= pass_through_min or rapid_cnt >= 2))

        is_in_cycle = raw_cyc > 0
        is_suspicious_cycle = bool(temp_cyc > 0 or (raw_cyc >= 2 and pass_through >= 0.5))

        is_rapid_mover = bool(rapid_cnt >= 2 and rapid_rat >= 0.40 and pass_through >= 0.50)

        suspicious_pattern_count = int(is_suspicious_fan_in) + int(is_suspicious_fan_out) + int(is_suspicious_cycle) + int(is_rapid_mover)

        # Normalized graph indicator score in [0, 1]
        graph_risk_score = min(
            1.0,
            0.30 * float(is_suspicious_fan_in)
            + 0.25 * float(is_suspicious_fan_out)
            + 0.30 * float(is_suspicious_cycle)
            + 0.25 * float(is_rapid_mover)
            + 0.15 * min(1.0, deg_centrality.get(n, 0.0) * 50.0),
        )

        records.append({
            "nodeid": n,
            "in_degree": in_d,
            "out_degree": out_d,
            "connected_accounts": int(connected_counts.get(n, 0)),
            "in_tx_count": in_cnt,
            "out_tx_count": out_cnt,
            "degree_centrality": round(float(deg_centrality.get(n, 0.0)), 6),
            "in_degree_centrality": round(float(in_deg_centrality.get(n, 0.0)), 6),
            "out_degree_centrality": round(float(out_deg_centrality.get(n, 0.0)), 6),
            "raw_cycle_count": raw_cyc,
            "temporal_cycle_count": temp_cyc,
            "rapid_movement_count": rapid_cnt,
            "rapid_movement_ratio": rapid_rat,
            "min_inter_tx_gap": min_gaps.get(n),
            "pass_through_ratio": round(pass_through, 4),
            "is_fan_in_hub": is_fan_in_hub,
            "is_suspicious_fan_in": is_suspicious_fan_in,
            "is_fan_out_hub": is_fan_out_hub,
            "is_suspicious_fan_out": is_suspicious_fan_out,
            "is_in_cycle": is_in_cycle,
            "is_suspicious_cycle": is_suspicious_cycle,
            "is_rapid_mover": is_rapid_mover,
            "suspicious_pattern_count": suspicious_pattern_count,
            "graph_risk_score": round(float(graph_risk_score), 4),
        })

    graph_df = pd.DataFrame(records)

    summary: Dict[str, Any] = {
        "total_nodes": int(multi_g.number_of_nodes()),
        "total_multigraph_edges": int(multi_g.number_of_edges()),
        "total_simple_directed_edges": int(simple_g.number_of_edges()),
        "two_cycles_detected": int(two_cycles_total),
        "three_cycles_detected": int(three_cycles_total),
        "accounts_in_raw_cycles": int(graph_df["is_in_cycle"].sum()),
        "accounts_in_suspicious_cycles": int(graph_df["is_suspicious_cycle"].sum()),
        "fan_in_hubs_total": int(graph_df["is_fan_in_hub"].sum()),
        "suspicious_fan_in_accounts": int(graph_df["is_suspicious_fan_in"].sum()),
        "fan_out_hubs_total": int(graph_df["is_fan_out_hub"].sum()),
        "suspicious_fan_out_accounts": int(graph_df["is_suspicious_fan_out"].sum()),
        "rapid_movement_accounts": int(graph_df["is_rapid_mover"].sum()),
        "accounts_with_any_suspicious_pattern": int((graph_df["suspicious_pattern_count"] > 0).sum()),
        "thresholds": {
            "fan_in_threshold": fan_in_threshold,
            "fan_out_threshold": fan_out_threshold,
            "pass_through_min": pass_through_min,
            "rapid_gap_steps": rapid_gap_steps,
            "max_cycle_gap": max_cycle_gap,
        },
    }

    if nodes_df is not None and "isFraud" in nodes_df.columns:
        merged = graph_df.merge(nodes_df[["nodeid", "isFraud"]], on="nodeid", how="left")
        fraud_mask = merged["isFraud"] == 1
        summary["label_alignment_diagnostic"] = {
            "fraud_rate_overall": round(float(fraud_mask.mean()), 4),
            "fraud_rate_when_suspicious_pattern": round(
                float(merged.loc[merged["suspicious_pattern_count"] > 0, "isFraud"].mean()), 4
            ) if (merged["suspicious_pattern_count"] > 0).any() else 0.0,
            "fraud_rate_when_suspicious_fan_in": round(
                float(merged.loc[merged["is_suspicious_fan_in"], "isFraud"].mean()), 4
            ) if merged["is_suspicious_fan_in"].any() else 0.0,
            "fraud_rate_when_suspicious_fan_out": round(
                float(merged.loc[merged["is_suspicious_fan_out"], "isFraud"].mean()), 4
            ) if merged["is_suspicious_fan_out"].any() else 0.0,
        }

    return graph_df, summary


def run_graph_analysis(
    transactions_df: Optional[pd.DataFrame] = None,
    nodes_df: Optional[pd.DataFrame] = None,
    output_dir: Path | str = DEFAULT_PROCESSED_DIR,
    reports_dir: Path | str = REPORTS_DIR,
    save: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Execute full NetworkX analysis and export indicators + markdown/json reports."""
    if transactions_df is None or nodes_df is None:
        nodes_df, transactions_df, _ = preprocess_datasets(save=False)

    graph_df, summary = analyze_transaction_graph(transactions_df, nodes_df=nodes_df)

    if save:
        out_path = Path(output_dir)
        rep_path = Path(reports_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        rep_path.mkdir(parents=True, exist_ok=True)

        graph_df.to_csv(out_path / "graph_indicators.csv", index=False)
        with open(rep_path / "graph_analysis_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        top_flagged = graph_df.sort_values(
            ["suspicious_pattern_count", "graph_risk_score", "connected_accounts"],
            ascending=False,
        ).head(15)

        lines = [
            "# MoneyMule: NetworkX Graph Analysis Report",
            "",
            "## 1. Network Overview",
            "",
            f"- **Total Account Nodes:** {summary['total_nodes']:,}",
            f"- **Total Directed Transfers (MultiDiGraph Edges):** {summary['total_multigraph_edges']:,}",
            f"- **Unique Directed Relationships (DiGraph Edges):** {summary['total_simple_directed_edges']:,}",
            "",
            "## 2. Pattern Detection Summary",
            "",
            "| Pattern Indicator | Total Detected | Context-Filtered Suspicious Accounts |",
            "|---|---:|---:|",
            f"| Fan-In (>= {summary['thresholds']['fan_in_threshold']} unique senders) | {summary['fan_in_hubs_total']:,} | {summary['suspicious_fan_in_accounts']:,} |",
            f"| Fan-Out (>= {summary['thresholds']['fan_out_threshold']} unique receivers) | {summary['fan_out_hubs_total']:,} | {summary['suspicious_fan_out_accounts']:,} |",
            f"| Cyclic Flow (2-cycles: {summary['two_cycles_detected']:,}, 3-cycles: {summary['three_cycles_detected']:,}) | {summary['accounts_in_raw_cycles']:,} | {summary['accounts_in_suspicious_cycles']:,} |",
            f"| Rapid Fund Movement (gap <= {summary['thresholds']['rapid_gap_steps']} steps) | - | {summary['rapid_movement_accounts']:,} |",
            f"| Any Suspicious Pattern | - | {summary['accounts_with_any_suspicious_pattern']:,} |",
            "",
            "## 3. Interpretation Principle",
            "",
            "High degree, fan-in/fan-out structure, or cycle membership alone does not establish fraud.",
            "Patterns are combined with pass-through velocity and rapid forwarding context to prioritize accounts for investigation.",
            "",
            "## 4. Top Accounts by Graph Risk Indicators",
            "",
            "| nodeid | in_degree | out_degree | temporal_cycles | rapid_movement_count | suspicious_patterns | graph_risk_score |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in top_flagged.itertuples(index=False):
            lines.append(
                f"| {row.nodeid} | {row.in_degree} | {row.out_degree} | {row.temporal_cycle_count} | "
                f"{row.rapid_movement_count} | {row.suspicious_pattern_count} | {row.graph_risk_score:.4f} |"
            )

        (rep_path / "graph_analysis_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return graph_df, summary


if __name__ == "__main__":
    _, graph_summary = run_graph_analysis(save=True)
    print("GRAPH ANALYSIS COMPLETED")
    print(json.dumps(graph_summary, indent=2))
