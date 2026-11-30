"""
Comprehensive Test Suite for Graph-Based Money Mule Detection Module.

Tests cover:
1. Normal transaction graph construction
2. Repeated transactions between identical accounts (multigraph support)
3. Invalid, corrupt, and missing values validation
4. Account-level feature extraction accuracy
5. Circular transaction pattern detection (cycles)
6. Fan-in aggregation pattern detection
7. Fan-out dispersion pattern detection
8. Multi-account sequential transaction chain detection
9. Isolation Forest anomaly scoring and explainability
10. Integration endpoints (Sankey diagram and timeline data generation)
"""

import pytest
import pandas as pd
import networkx as nx

from backend.graph.graph_builder import build_transaction_graph
from backend.graph.graph_features import extract_account_features, get_account_feature_summary
from backend.graph.pattern_detection import (
    detect_cycles,
    detect_fan_in,
    detect_fan_out,
    detect_chains,
    detect_all_patterns,
)
from backend.graph.anomaly_detector import AnomalyDetector, detect_anomalies
from backend.graph.behavioral_features import (
    compute_historical_profiles,
    evaluate_behavioral_deviations,
    split_historical_and_current,
)
from backend.graph.visualization import to_sankey_data, to_timeline_data, export_full_graph_analysis


# ============================================================================
# 1. GRAPH BUILDER TESTS
# ============================================================================

def test_build_normal_transactions():
    """Verify normal transactions produce a valid MultiDiGraph with correct attributes."""
    df = pd.DataFrame([
        {
            "transaction_id": "TX_001",
            "sender_id": "ACC_100",
            "receiver_id": "ACC_200",
            "amount": 1500.50,
            "timestamp": "2026-05-10T09:30:00Z"
        },
        {
            "transaction_id": "TX_002",
            "sender_id": "ACC_200",
            "receiver_id": "ACC_300",
            "amount": 1400.00,
            "timestamp": "2026-05-10T10:15:00Z"
        }
    ])

    graph = build_transaction_graph(df)

    assert isinstance(graph, nx.MultiDiGraph)
    assert set(graph.nodes) == {"ACC_100", "ACC_200", "ACC_300"}
    assert graph.number_of_edges() == 2

    # Check edge attributes
    edge_data = list(graph.get_edge_data("ACC_100", "ACC_200").values())[0]
    assert edge_data["transaction_id"] == "TX_001"
    assert edge_data["amount"] == 1500.50
    assert "2026-05-10" in edge_data["timestamp"]


def test_repeated_transactions_between_same_accounts():
    """Verify multiple transfers between the same sender and receiver are preserved."""
    df = pd.DataFrame([
        {"transaction_id": "T1", "sender_id": "A", "receiver_id": "B", "amount": 100.0, "timestamp": "2026-01-01T10:00:00Z"},
        {"transaction_id": "T2", "sender_id": "A", "receiver_id": "B", "amount": 200.0, "timestamp": "2026-01-01T11:00:00Z"},
        {"transaction_id": "T3", "sender_id": "A", "receiver_id": "B", "amount": 300.0, "timestamp": "2026-01-01T12:00:00Z"},
    ])

    graph = build_transaction_graph(df)

    assert graph.number_of_nodes() == 2
    assert graph.number_of_edges() == 3

    edge_entries = graph.get_edge_data("A", "B")
    assert len(edge_entries) == 3
    tx_ids = [d["transaction_id"] for d in edge_entries.values()]
    assert set(tx_ids) == {"T1", "T2", "T3"}


def test_invalid_missing_columns():
    """Ensure missing mandatory columns raise a descriptive ValueError."""
    bad_df = pd.DataFrame([
        {"sender_id": "A", "receiver_id": "B", "amount": 100}
        # missing transaction_id and timestamp
    ])
    with pytest.raises(ValueError, match="Missing columns"):
        build_transaction_graph(bad_df)


def test_invalid_duplicate_transaction_ids():
    """Ensure duplicate transaction IDs are rejected."""
    dup_df = pd.DataFrame([
        {"transaction_id": "TX_DUP", "sender_id": "A", "receiver_id": "B", "amount": 50, "timestamp": "2026-01-01T00:00:00Z"},
        {"transaction_id": "TX_DUP", "sender_id": "B", "receiver_id": "C", "amount": 50, "timestamp": "2026-01-01T01:00:00Z"},
    ])
    with pytest.raises(ValueError, match="Duplicate transaction ID"):
        build_transaction_graph(dup_df)


def test_invalid_amounts():
    """Ensure negative and invalid amounts raise ValueError."""
    # Negative amount
    neg_df = pd.DataFrame([
        {"transaction_id": "TX_NEG", "sender_id": "A", "receiver_id": "B", "amount": -100.0, "timestamp": "2026-01-01T00:00:00Z"}
    ])
    with pytest.raises(ValueError, match="Amount must be a valid non-negative number"):
        build_transaction_graph(neg_df)

    # Non-numeric amount
    str_df = pd.DataFrame([
        {"transaction_id": "TX_STR", "sender_id": "A", "receiver_id": "B", "amount": "invalid_amount", "timestamp": "2026-01-01T00:00:00Z"}
    ])
    with pytest.raises(ValueError, match="Invalid transaction amount"):
        build_transaction_graph(str_df)


def test_invalid_empty_account_ids():
    """Ensure missing or blank account IDs raise ValueError."""
    blank_df = pd.DataFrame([
        {"transaction_id": "TX_BLANK", "sender_id": "  ", "receiver_id": "B", "amount": 100.0, "timestamp": "2026-01-01T00:00:00Z"}
    ])
    with pytest.raises(ValueError, match="Account IDs cannot be empty"):
        build_transaction_graph(blank_df)


# ============================================================================
# 2. GRAPH FEATURES TESTS
# ============================================================================

def test_graph_feature_extraction_accuracy():
    """Verify accurate extraction of all required account-level metrics."""
    # Setup:
    # A sends 1000 and 500 to B
    # C sends 200 to B
    # B sends 1500 to D
    df = pd.DataFrame([
        {"transaction_id": "T1", "sender_id": "A", "receiver_id": "B", "amount": 1000.0, "timestamp": "2026-01-01T10:00:00Z"},
        {"transaction_id": "T2", "sender_id": "A", "receiver_id": "B", "amount": 500.0,  "timestamp": "2026-01-01T11:00:00Z"},
        {"transaction_id": "T3", "sender_id": "C", "receiver_id": "B", "amount": 200.0,  "timestamp": "2026-01-01T12:00:00Z"},
        {"transaction_id": "T4", "sender_id": "B", "receiver_id": "D", "amount": 1500.0, "timestamp": "2026-01-01T13:00:00Z"},
    ])
    graph = build_transaction_graph(df)
    features_df = extract_account_features(graph, as_dataframe=True)

    assert "B" in features_df.index
    b_row = features_df.loc["B"]

    # Verify B's metrics
    assert b_row["incoming_tx_count"] == 3
    assert b_row["outgoing_tx_count"] == 1
    assert b_row["total_incoming_amount"] == 1700.0
    assert b_row["total_outgoing_amount"] == 1500.0
    assert b_row["unique_senders"] == 2      # A and C
    assert b_row["unique_receivers"] == 1    # D
    assert b_row["in_degree"] == 3
    assert b_row["out_degree"] == 1
    assert b_row["total_tx_count"] == 4
    assert b_row["net_flow"] == 200.0        # 1700 - 1500
    assert round(b_row["pass_through_ratio"], 2) == round(1500 / 1700, 2)


def test_empty_graph_features():
    """Verify empty graph feature extraction returns empty DataFrame with correct columns."""
    empty_graph = nx.MultiDiGraph()
    features_df = extract_account_features(empty_graph, as_dataframe=True)
    assert features_df.empty
    assert "incoming_tx_count" in features_df.columns
    assert "net_flow" in features_df.columns

    summary = get_account_feature_summary(empty_graph)
    assert summary["total_accounts"] == 0
    assert summary["total_transactions"] == 0


# ============================================================================
# 3. PATTERN DETECTION TESTS
# ============================================================================

def test_detect_circular_transactions():
    """Verify cycle detection identifies circular flow (A -> B -> C -> A)."""
    df = pd.DataFrame([
        {"transaction_id": "C1", "sender_id": "ACC_A", "receiver_id": "ACC_B", "amount": 10000.0, "timestamp": "2026-01-01T10:00:00Z"},
        {"transaction_id": "C2", "sender_id": "ACC_B", "receiver_id": "ACC_C", "amount": 9800.0,  "timestamp": "2026-01-01T11:00:00Z"},
        {"transaction_id": "C3", "sender_id": "ACC_C", "receiver_id": "ACC_A", "amount": 9500.0,  "timestamp": "2026-01-01T12:00:00Z"},
        # Outside normal transfer that does not form a cycle
        {"transaction_id": "NORM", "sender_id": "ACC_X", "receiver_id": "ACC_Y", "amount": 500.0, "timestamp": "2026-01-01T13:00:00Z"},
    ])
    graph = build_transaction_graph(df)
    cycles = detect_cycles(graph, min_cycle_length=2, max_cycle_length=4)

    assert len(cycles) == 1
    detected = cycles[0]
    assert detected["pattern_type"] == "cycle"
    assert detected["cycle_length"] == 3
    assert set(detected["accounts_involved"]) == {"ACC_A", "ACC_B", "ACC_C"}
    assert detected["total_cycle_amount"] == 29300.0
    assert len(detected["transactions"]) == 3
    assert "Circular money flow detected" in detected["explanation"]


def test_detect_fan_in_pattern():
    """Verify fan-in detection identifies aggregation from multiple senders."""
    # 4 victims/senders funneling money into 1 aggregator
    df = pd.DataFrame([
        {"transaction_id": "FI1", "sender_id": "S1", "receiver_id": "TARGET", "amount": 2000.0, "timestamp": "2026-01-01T01:00:00Z"},
        {"transaction_id": "FI2", "sender_id": "S2", "receiver_id": "TARGET", "amount": 3000.0, "timestamp": "2026-01-01T01:10:00Z"},
        {"transaction_id": "FI3", "sender_id": "S3", "receiver_id": "TARGET", "amount": 2500.0, "timestamp": "2026-01-01T01:20:00Z"},
        {"transaction_id": "FI4", "sender_id": "S4", "receiver_id": "TARGET", "amount": 1500.0, "timestamp": "2026-01-01T01:30:00Z"},
    ])
    graph = build_transaction_graph(df)

    # Threshold: min 3 senders
    patterns = detect_fan_in(graph, min_senders=3, min_total_amount=5000.0)

    assert len(patterns) == 1
    p = patterns[0]
    assert p["target_account"] == "TARGET"
    assert p["unique_senders_count"] == 4
    assert set(p["sender_accounts"]) == {"S1", "S2", "S3", "S4"}
    assert p["total_incoming_amount"] == 9000.0
    assert "aggregated funds from 4 distinct sender accounts" in p["explanation"]


def test_detect_fan_out_pattern():
    """Verify fan-out detection identifies dispersion to multiple receivers."""
    # 1 source dispersing money to 4 accounts
    df = pd.DataFrame([
        {"transaction_id": "FO1", "sender_id": "SOURCE", "receiver_id": "R1", "amount": 1000.0, "timestamp": "2026-01-01T02:00:00Z"},
        {"transaction_id": "FO2", "sender_id": "SOURCE", "receiver_id": "R2", "amount": 1000.0, "timestamp": "2026-01-01T02:15:00Z"},
        {"transaction_id": "FO3", "sender_id": "SOURCE", "receiver_id": "R3", "amount": 1000.0, "timestamp": "2026-01-01T02:30:00Z"},
        {"transaction_id": "FO4", "sender_id": "SOURCE", "receiver_id": "R4", "amount": 1000.0, "timestamp": "2026-01-01T02:45:00Z"},
    ])
    graph = build_transaction_graph(df)

    patterns = detect_fan_out(graph, min_receivers=3, min_total_amount=3000.0)

    assert len(patterns) == 1
    p = patterns[0]
    assert p["source_account"] == "SOURCE"
    assert p["unique_receivers_count"] == 4
    assert set(p["receiver_accounts"]) == {"R1", "R2", "R3", "R4"}
    assert p["total_outgoing_amount"] == 4000.0
    assert "dispersed funds to 4 distinct recipient accounts" in p["explanation"]


def test_detect_transaction_chains():
    """Verify detection of sequential multi-hop transit chains (A -> B -> C -> D)."""
    # 3 hops (4 accounts) in chronological order
    df = pd.DataFrame([
        {"transaction_id": "CH1", "sender_id": "A_ORIGIN", "receiver_id": "B_MULE",   "amount": 50000.0, "timestamp": "2026-01-01T08:00:00Z"},
        {"transaction_id": "CH2", "sender_id": "B_MULE",   "receiver_id": "C_MULE",   "amount": 49000.0, "timestamp": "2026-01-01T09:00:00Z"},
        {"transaction_id": "CH3", "sender_id": "C_MULE",   "receiver_id": "D_TARGET", "amount": 48000.0, "timestamp": "2026-01-01T10:00:00Z"},
    ])
    graph = build_transaction_graph(df)

    chains = detect_chains(graph, min_chain_length=3, enforce_temporal_order=True)

    assert len(chains) == 1
    c = chains[0]
    assert c["hop_count"] == 3
    assert c["origin_account"] == "A_ORIGIN"
    assert c["destination_account"] == "D_TARGET"
    assert c["intermediate_mules"] == ["B_MULE", "C_MULE"]
    assert c["initial_amount"] == 50000.0
    assert c["final_amount"] == 48000.0
    assert len(c["transactions"]) == 3


def test_chains_reject_out_of_order_transfers():
    """Ensure chains where money moved backward in time are not falsely flagged."""
    # B sends to C BEFORE A sent to B
    df = pd.DataFrame([
        {"transaction_id": "CH1", "sender_id": "A", "receiver_id": "B", "amount": 5000.0, "timestamp": "2026-01-01T12:00:00Z"},
        {"transaction_id": "CH2", "sender_id": "B", "receiver_id": "C", "amount": 4900.0, "timestamp": "2026-01-01T08:00:00Z"},  # earlier!
        {"transaction_id": "CH3", "sender_id": "C", "receiver_id": "D", "amount": 4800.0, "timestamp": "2026-01-01T15:00:00Z"},
    ])
    graph = build_transaction_graph(df)

    chains = detect_chains(graph, min_chain_length=3, enforce_temporal_order=True)
    assert len(chains) == 0


def test_detect_all_patterns_summary():
    """Verify detect_all_patterns aggregates all detection submodules into a unified summary."""
    df = pd.DataFrame([
        # Cycle: X -> Y -> X
        {"transaction_id": "CY1", "sender_id": "X", "receiver_id": "Y", "amount": 100.0, "timestamp": "2026-01-01T00:00:00Z"},
        {"transaction_id": "CY2", "sender_id": "Y", "receiver_id": "X", "amount": 100.0, "timestamp": "2026-01-01T01:00:00Z"},
    ])
    graph = build_transaction_graph(df)
    results = detect_all_patterns(graph, cycle_params={"min_cycle_length": 2})

    assert "cycles" in results
    assert "fan_in" in results
    assert "fan_out" in results
    assert "chains" in results
    assert "summary" in results
    assert results["summary"]["total_cycles_detected"] == 1
    assert set(results["summary"]["flagged_accounts"]) == {"X", "Y"}


# ============================================================================
# 4. ANOMALY DETECTION TESTS
# ============================================================================

def test_anomaly_detection_identifies_mule():
    """Verify Isolation Forest flags clear outlier transit mule accounts."""
    rows = []
    # 10 Normal bilateral transfers between distinct users
    for i in range(1, 11):
        rows.append({
            "transaction_id": f"NORM_{i}",
            "sender_id": f"User_{i}",
            "receiver_id": f"Peer_{i}",
            "amount": 250.0 + (i * 15.0),
            "timestamp": f"2026-01-01T10:0{i}:00Z"
        })

    # Transit Mule: receives 5 deposits from victims, quickly forwards everything to 1 cash-out account
    for i in range(1, 6):
        rows.append({
            "transaction_id": f"VICTIM_{i}",
            "sender_id": f"Victim_{i}",
            "receiver_id": "MULE_ACCOUNT",
            "amount": 8000.0,
            "timestamp": f"2026-01-01T12:0{i}:00Z"
        })
    rows.append({
        "transaction_id": "MULE_CASHOUT",
        "sender_id": "MULE_ACCOUNT",
        "receiver_id": "CASHOUT_OFFSHORE",
        "amount": 39500.0,  # 98.75% pass-through
        "timestamp": "2026-01-01T13:00:00Z"
    })

    graph = build_transaction_graph(pd.DataFrame(rows))
    anomaly_res = detect_anomalies(graph, contamination=0.1, random_state=42)

    assert "accounts" in anomaly_res
    assert "summary" in anomaly_res
    assert anomaly_res["summary"]["total_analyzed"] > 10

    # Locate MULE_ACCOUNT in results
    mule_entry = next((a for a in anomaly_res["accounts"] if a["account_id"] == "MULE_ACCOUNT"), None)
    assert mule_entry is not None
    assert mule_entry["is_flagged"] is True
    assert mule_entry["risk_score"] > 0.8
    assert mule_entry["status"] == "Flagged for investigation"

    # Verify explainability reasons contain relevant indicators
    reasons_text = " ".join(mule_entry["reasons"])
    assert any(term in reasons_text.lower() for term in ["pass-through", "concentration", "volume", "turnover"])


def test_anomaly_detection_small_dataset_safe():
    """Ensure small datasets (< 3 accounts) do not crash Isolation Forest."""
    df = pd.DataFrame([
        {"transaction_id": "T1", "sender_id": "A", "receiver_id": "B", "amount": 100.0, "timestamp": "2026-01-01T00:00:00Z"}
    ])
    graph = build_transaction_graph(df)
    res = detect_anomalies(graph)

    assert res["summary"]["total_analyzed"] == 2
    assert res["summary"]["flagged_count"] == 0
    assert "requires >= 3 accounts" in res["summary"]["message"]


# ============================================================================
# 5. INTEGRATION & VISUALIZATION READINESS TESTS
# ============================================================================

def test_sankey_data_structure():
    """Verify Sankey diagram data formatting meets frontend visualization requirements."""
    df = pd.DataFrame([
        {"transaction_id": "T1", "sender_id": "A", "receiver_id": "B", "amount": 500.0, "timestamp": "2026-01-01T10:00:00Z"},
        {"transaction_id": "T2", "sender_id": "A", "receiver_id": "B", "amount": 300.0, "timestamp": "2026-01-01T11:00:00Z"},
        {"transaction_id": "T3", "sender_id": "B", "receiver_id": "C", "amount": 750.0, "timestamp": "2026-01-01T12:00:00Z"},
    ])
    graph = build_transaction_graph(df)
    sankey = to_sankey_data(graph, aggregate_by_account_pair=True)

    assert "nodes" in sankey
    assert "node_labels" in sankey
    assert "links" in sankey
    assert len(sankey["nodes"]) == 3
    assert set(sankey["node_labels"]) == {"A", "B", "C"}

    # Links should aggregate A -> B into a single link with value = 800.0
    ab_link = next((lk for lk in sankey["links"] if lk["source_id"] == "A" and lk["target_id"] == "B"), None)
    assert ab_link is not None
    assert ab_link["value"] == 800.0
    assert ab_link["transaction_count"] == 2
    assert set(ab_link["transaction_ids"]) == {"T1", "T2"}


def test_timeline_data_structure():
    """Verify timeline data is chronologically sorted with cumulative volume."""
    df = pd.DataFrame([
        {"transaction_id": "T2", "sender_id": "B", "receiver_id": "C", "amount": 200.0, "timestamp": "2026-01-01T12:00:00Z"},
        {"transaction_id": "T1", "sender_id": "A", "receiver_id": "B", "amount": 500.0, "timestamp": "2026-01-01T08:00:00Z"},
    ])
    graph = build_transaction_graph(df)
    timeline = to_timeline_data(graph, flagged_accounts={"B"})

    assert len(timeline) == 2
    # First should be T1 at 08:00
    assert timeline[0]["transaction_id"] == "T1"
    assert timeline[0]["cumulative_amount"] == 500.0
    assert timeline[0]["involves_flagged_account"] is True

    # Second should be T2 at 12:00
    assert timeline[1]["transaction_id"] == "T2"
    assert timeline[1]["cumulative_amount"] == 700.0


def test_export_full_graph_analysis_payload():
    """Verify the master export function delivers a full, JSON-ready payload."""
    df = pd.DataFrame([
        {"transaction_id": "T1", "sender_id": "A", "receiver_id": "B", "amount": 1000.0, "timestamp": "2026-01-01T10:00:00Z"},
        {"transaction_id": "T2", "sender_id": "B", "receiver_id": "C", "amount": 950.0,  "timestamp": "2026-01-01T11:00:00Z"},
    ])
    graph = build_transaction_graph(df)
    payload = export_full_graph_analysis(graph)

    assert payload["status"] == "success"
    assert "summary" in payload
    assert "account_features" in payload
    assert "patterns" in payload
    assert "anomalies" in payload
    assert "visualization" in payload
    assert "sankey" in payload["visualization"]
    assert "timeline" in payload["visualization"]


# ============================================================================
# 6. BEHAVIORAL PROFILING & CONTEXT-AWARE ANOMALY DETECTION TESTS
# ============================================================================

def test_normal_account_behavior():
    """Verify accounts transacting within their historical profile are not flagged."""
    # Historical baseline: 5 bilateral transactions around $200
    hist_rows = [
        {"transaction_id": f"H{i}", "sender_id": "Employer", "receiver_id": "Acc_Normal", "amount": 200.0 + (i * 10), "timestamp": f"2026-01-0{i}T10:00:00Z"}
        for i in range(1, 6)
    ]
    hist_profiles = compute_historical_profiles(pd.DataFrame(hist_rows))

    # Current window: normal salary deposit of $220 and a background transaction
    curr_rows = [
        {"transaction_id": "C1", "sender_id": "Employer", "receiver_id": "Acc_Normal", "amount": 220.0, "timestamp": "2026-02-01T10:00:00Z"},
        {"transaction_id": "C2", "sender_id": "User_Other", "receiver_id": "Merchant_Other", "amount": 50.0, "timestamp": "2026-02-01T10:15:00Z"},
    ]
    curr_graph = build_transaction_graph(pd.DataFrame(curr_rows))
    res = detect_anomalies(curr_graph, historical_profiles=hist_profiles)

    acc_entry = next((a for a in res["accounts"] if a["account_id"] == "Acc_Normal"), None)
    assert acc_entry is not None
    assert acc_entry["is_flagged"] is False
    assert acc_entry["final_risk_score"] < 0.50
    assert acc_entry["status"] == "Normal activity"


def test_genuine_account_one_time_large_amount_not_flagged():
    """
    CRITICAL REQUIREMENT: A genuine account receiving a one-time unusually large amount
    (e.g., bonus, gift, tax refund) must NOT receive a high risk score when funds are retained.
    """
    # 1. Historical baseline: normal user receiving small amounts ($100-$300)
    hist_rows = [
        {"transaction_id": f"H{i}", "sender_id": "Regular_Payer", "receiver_id": "Acc_Genuine", "amount": 200.0, "timestamp": f"2026-01-0{i}T10:00:00Z"}
        for i in range(1, 8)
    ]
    # Add other accounts so population has normal context
    for i in range(1, 10):
        hist_rows.append({"transaction_id": f"HO_{i}", "sender_id": f"User_{i}", "receiver_id": f"Merchant_{i}", "amount": 150.0, "timestamp": f"2026-01-0{i}T10:00:00Z"})

    hist_profiles = compute_historical_profiles(pd.DataFrame(hist_rows))
    assert "Acc_Genuine" in hist_profiles
    assert hist_profiles["Acc_Genuine"]["history_median_incoming_amount"] == 200.0

    # 2. Current window: Acc_Genuine receives $25,000 (125x median), but RETAINS it (no rapid outflow)
    curr_rows = [
        {"transaction_id": "C_BIG", "sender_id": "Family_Estate", "receiver_id": "Acc_Genuine", "amount": 25000.0, "timestamp": "2026-02-01T10:00:00Z"}
    ]
    # Include other background transactions to allow Isolation Forest to run
    for i in range(1, 10):
        curr_rows.append({"transaction_id": f"C_{i}", "sender_id": f"User_{i}", "receiver_id": f"Merchant_{i}", "amount": 160.0, "timestamp": f"2026-02-01T11:00:00Z"})

    curr_graph = build_transaction_graph(pd.DataFrame(curr_rows))
    res = detect_anomalies(curr_graph, historical_profiles=hist_profiles)

    genuine_entry = next((a for a in res["accounts"] if a["account_id"] == "Acc_Genuine"), None)
    assert genuine_entry is not None
    # Must NOT be flagged as high risk money mule
    assert genuine_entry["is_flagged"] is False
    assert genuine_entry["final_risk_score"] <= 0.35
    assert genuine_entry["status"] == "Normal activity (unusual one-time event)"

    # Reason must explain that it is an unusual one-time event that was retained
    reasons_text = " ".join(genuine_entry["reasons"])
    assert "unusual incoming amount" in reasons_text.lower()
    assert "retained" in reasons_text.lower() or "one-time" in reasons_text.lower()


def test_repeated_receiving_from_multiple_senders_flagged():
    """Verify an account repeatedly receiving funds from multiple distinct senders is flagged."""
    # Historical baseline: user usually gets 1 transfer of $500/month
    hist_rows = [
        {"transaction_id": f"H{i}", "sender_id": "Payer_Main", "receiver_id": "Acc_Collector", "amount": 500.0, "timestamp": f"2026-01-0{i}T10:00:00Z"}
        for i in range(1, 5)
    ]
    for i in range(1, 10):
        hist_rows.append({"transaction_id": f"HO_{i}", "sender_id": f"U_{i}", "receiver_id": f"M_{i}", "amount": 100.0, "timestamp": f"2026-01-0{i}T10:00:00Z"})

    hist_profiles = compute_historical_profiles(pd.DataFrame(hist_rows))

    # Current window: Acc_Collector receives 4 transfers from 4 different senders (smurfing pattern)
    curr_rows = [
        {"transaction_id": "C1", "sender_id": "Victim_A", "receiver_id": "Acc_Collector", "amount": 4500.0, "timestamp": "2026-02-01T10:00:00Z"},
        {"transaction_id": "C2", "sender_id": "Victim_B", "receiver_id": "Acc_Collector", "amount": 4200.0, "timestamp": "2026-02-01T10:15:00Z"},
        {"transaction_id": "C3", "sender_id": "Victim_C", "receiver_id": "Acc_Collector", "amount": 4800.0, "timestamp": "2026-02-01T10:30:00Z"},
        {"transaction_id": "C4", "sender_id": "Victim_D", "receiver_id": "Acc_Collector", "amount": 4100.0, "timestamp": "2026-02-01T10:45:00Z"},
    ]
    for i in range(1, 10):
        curr_rows.append({"transaction_id": f"C_BG_{i}", "sender_id": f"U_{i}", "receiver_id": f"M_{i}", "amount": 100.0, "timestamp": f"2026-02-01T11:00:00Z"})

    curr_graph = build_transaction_graph(pd.DataFrame(curr_rows))
    res = detect_anomalies(curr_graph, historical_profiles=hist_profiles)

    collector_entry = next((a for a in res["accounts"] if a["account_id"] == "Acc_Collector"), None)
    assert collector_entry is not None
    assert collector_entry["is_flagged"] is True
    assert collector_entry["final_risk_score"] >= 0.75
    assert collector_entry["status"] == "Flagged for investigation"

    reasons_text = " ".join(collector_entry["reasons"])
    assert "multiple" in reasons_text.lower() or "sender" in reasons_text.lower()


def test_rapidly_transferring_received_money_mule():
    """Verify an account rapidly forwarding incoming funds (high pass-through transit mule) is flagged."""
    hist_rows = [
        {"transaction_id": f"H{i}", "sender_id": "Client", "receiver_id": "Acc_Transit", "amount": 300.0, "timestamp": f"2026-01-0{i}T10:00:00Z"}
        for i in range(1, 5)
    ]
    for i in range(1, 10):
        hist_rows.append({"transaction_id": f"HO_{i}", "sender_id": f"U_{i}", "receiver_id": f"M_{i}", "amount": 200.0, "timestamp": f"2026-01-0{i}T10:00:00Z"})

    hist_profiles = compute_historical_profiles(pd.DataFrame(hist_rows))

    # Current: receives $20,000 from 2 senders, forwards $19,500 (97.5% pass-through) immediately
    curr_rows = [
        {"transaction_id": "IN_1", "sender_id": "Source_A", "receiver_id": "Acc_Transit", "amount": 10000.0, "timestamp": "2026-02-01T10:00:00Z"},
        {"transaction_id": "IN_2", "sender_id": "Source_B", "receiver_id": "Acc_Transit", "amount": 10000.0, "timestamp": "2026-02-01T10:10:00Z"},
        {"transaction_id": "OUT_1", "sender_id": "Acc_Transit", "receiver_id": "Destination_Offshore", "amount": 19500.0, "timestamp": "2026-02-01T10:30:00Z"},
    ]
    for i in range(1, 10):
        curr_rows.append({"transaction_id": f"C_{i}", "sender_id": f"U_{i}", "receiver_id": f"M_{i}", "amount": 200.0, "timestamp": f"2026-02-01T11:00:00Z"})

    curr_graph = build_transaction_graph(pd.DataFrame(curr_rows))
    res = detect_anomalies(curr_graph, historical_profiles=hist_profiles)

    transit_entry = next((a for a in res["accounts"] if a["account_id"] == "Acc_Transit"), None)
    assert transit_entry is not None
    assert transit_entry["is_flagged"] is True
    assert transit_entry["final_risk_score"] >= 0.80
    assert transit_entry["status"] == "Flagged for investigation"

    reasons_text = " ".join(transit_entry["reasons"])
    assert "pass-through" in reasons_text.lower() or "forwarded" in reasons_text.lower()


def test_insufficient_historical_data_handled_safely():
    """Ensure accounts with insufficient or missing history are evaluated safely without penalty."""
    # Profile with no history for New_User
    hist_profiles = {}

    curr_rows = [
        {"transaction_id": "T1", "sender_id": "New_User", "receiver_id": "Merchant", "amount": 50.0, "timestamp": "2026-02-01T10:00:00Z"},
        {"transaction_id": "T2", "sender_id": "Other_A", "receiver_id": "Merchant", "amount": 60.0, "timestamp": "2026-02-01T10:05:00Z"},
        {"transaction_id": "T3", "sender_id": "Other_B", "receiver_id": "Merchant", "amount": 55.0, "timestamp": "2026-02-01T10:10:00Z"},
    ]
    curr_graph = build_transaction_graph(pd.DataFrame(curr_rows))
    res = detect_anomalies(curr_graph, historical_profiles=hist_profiles)

    user_entry = next((a for a in res["accounts"] if a["account_id"] == "New_User"), None)
    assert user_entry is not None
    # Must NOT be flagged as an anomaly simply because history is missing
    assert user_entry["is_flagged"] is False
    assert user_entry["components"]["behavioral_deviation"]["has_sufficient_history"] is False
    reasons_text = " ".join(user_entry["reasons"])
    assert "limited historical baseline" in reasons_text.lower() or "normal" in reasons_text.lower()


def test_zero_incoming_transactions_handling():
    """Verify accounts with zero incoming transactions compute pass_through = 0.0 without sentinel 999."""
    df = pd.DataFrame([
        {"transaction_id": "T1", "sender_id": "Source_Only", "receiver_id": "Receiver_B", "amount": 1000.0, "timestamp": "2026-01-01T10:00:00Z"}
    ])
    graph = build_transaction_graph(df)
    features_df = extract_account_features(graph, as_dataframe=True)

    assert "Source_Only" in features_df.index
    source_row = features_df.loc["Source_Only"]
    assert source_row["incoming_tx_count"] == 0
    assert source_row["total_incoming_amount"] == 0.0
    # Confirm no artificial sentinel values like 999
    assert source_row["pass_through_ratio"] == 0.0


def test_missing_timestamps_and_invalid_data_graceful():
    """Verify behavioral deviation computation handles empty inputs gracefully."""
    empty_df = pd.DataFrame()
    deviations = evaluate_behavioral_deviations(empty_df, historical_profiles={})
    assert deviations.empty

    empty_profiles = compute_historical_profiles(empty_df)
    assert empty_profiles == {}


def test_strict_no_future_data_leakage():
    """
    CRITICAL REQUIREMENT: Strict verification that future transactions at or after
    the evaluation time are NOT included in the historical profile.
    """
    transactions = pd.DataFrame([
        # Past transactions (before 2026-06-01)
        {"transaction_id": "T_PAST_1", "sender_id": "Alice", "receiver_id": "Bob", "amount": 100.0, "timestamp": "2026-05-01T10:00:00Z"},
        {"transaction_id": "T_PAST_2", "sender_id": "Alice", "receiver_id": "Bob", "amount": 200.0, "timestamp": "2026-05-15T10:00:00Z"},
        {"transaction_id": "T_PAST_3", "sender_id": "Alice", "receiver_id": "Bob", "amount": 300.0, "timestamp": "2026-05-25T10:00:00Z"},
        # Future transactions (at or after 2026-06-01)
        {"transaction_id": "T_FUTURE_1", "sender_id": "Alice", "receiver_id": "Bob", "amount": 50000.0, "timestamp": "2026-06-01T10:00:00Z"},
        {"transaction_id": "T_FUTURE_2", "sender_id": "Alice", "receiver_id": "Bob", "amount": 90000.0, "timestamp": "2026-06-05T10:00:00Z"},
    ])

    eval_time = "2026-06-01T00:00:00Z"
    hist_df, curr_df = split_historical_and_current(transactions, evaluation_time=eval_time)

    assert len(hist_df) == 3
    assert len(curr_df) == 2
    assert "T_FUTURE_1" not in hist_df["transaction_id"].values
    assert "T_FUTURE_2" not in hist_df["transaction_id"].values

    profiles = compute_historical_profiles(hist_df)
    bob_hist = profiles["Bob"]

    # In Bob's historical baseline:
    # Incoming count should strictly be 3 (not 5)
    assert bob_hist["history_incoming_count"] == 3
    # Median incoming amount should be 200.0 (from 100, 200, 300), completely unaffected by $50,000 or $90,000!
    assert bob_hist["history_median_incoming_amount"] == 200.0
    assert bob_hist["history_max_incoming_amount"] == 300.0


def test_risk_scoring_and_explanation_separation():
    """Verify clear separation between ML anomaly, behavioral deviations, graph patterns, and final risk score."""
    df = pd.DataFrame([
        {"transaction_id": "T1", "sender_id": "A", "receiver_id": "B", "amount": 1000.0, "timestamp": "2026-01-01T10:00:00Z"},
        {"transaction_id": "T2", "sender_id": "B", "receiver_id": "C", "amount": 950.0,  "timestamp": "2026-01-01T11:00:00Z"},
        {"transaction_id": "T3", "sender_id": "D", "receiver_id": "E", "amount": 500.0,  "timestamp": "2026-01-01T12:00:00Z"},
    ])
    graph = build_transaction_graph(df)
    res = detect_anomalies(graph)

    for acc in res["accounts"]:
        # Verify structure
        assert "final_risk_score" in acc
        assert "status" in acc
        assert "components" in acc

        comps = acc["components"]
        assert "ml_anomaly" in comps
        assert "behavioral_deviation" in comps
        assert "graph_patterns" in comps

        assert "raw_score" in comps["ml_anomaly"]
        assert "normalized_score" in comps["ml_anomaly"]
        assert "risk_score" in comps["behavioral_deviation"]
        assert "risk_score" in comps["graph_patterns"]

        # Confirm score is bounded in [0.0, 1.0]
        assert 0.0 <= acc["final_risk_score"] <= 1.0
        # Confirm status is one of the valid investigative statuses
        assert acc["status"] in [
            "Flagged for investigation",
            "Under observation",
            "Normal activity",
            "Normal activity (unusual one-time event)",
        ]
        # Confirm explanations exist
        assert len(acc["reasons"]) > 0


# ============================================================================
# 7. TARGETED EDGE-CASE & ROLE DISTINCTION TESTS
# ============================================================================

def test_legitimate_merchant_fan_in_not_flagged():
    """
    A merchant (e.g. a grocery store) receiving payments from 4+ customers
    should be classified as 'ordinary_merchant_collection', NOT as a mule.
    Its risk score must be LOW and is_flagged must be False.
    """
    # 4 customers paying a grocery store
    df = pd.DataFrame([
        {"transaction_id": "M1", "sender_id": "Cust_A", "receiver_id": "Merchant_Groceries", "amount": 85.0,  "timestamp": "2026-03-01T10:00:00Z"},
        {"transaction_id": "M2", "sender_id": "Cust_B", "receiver_id": "Merchant_Groceries", "amount": 120.0, "timestamp": "2026-03-01T10:15:00Z"},
        {"transaction_id": "M3", "sender_id": "Cust_C", "receiver_id": "Merchant_Groceries", "amount": 65.0,  "timestamp": "2026-03-01T10:30:00Z"},
        {"transaction_id": "M4", "sender_id": "Cust_D", "receiver_id": "Merchant_Groceries", "amount": 95.0,  "timestamp": "2026-03-01T10:45:00Z"},
        # Background accounts so Isolation Forest has enough samples
        {"transaction_id": "BG1", "sender_id": "X1",    "receiver_id": "Y1",                 "amount": 100.0, "timestamp": "2026-03-01T11:00:00Z"},
        {"transaction_id": "BG2", "sender_id": "X2",    "receiver_id": "Y2",                 "amount": 110.0, "timestamp": "2026-03-01T11:00:00Z"},
        {"transaction_id": "BG3", "sender_id": "X3",    "receiver_id": "Y3",                 "amount": 90.0,  "timestamp": "2026-03-01T11:00:00Z"},
    ])
    graph = build_transaction_graph(df)

    # Pass graph patterns so the detector can inspect fan_in role
    patterns = detect_all_patterns(graph, fan_in_params={"min_senders": 3})

    # Verify pattern detection correctly classifies the merchant collection
    merchant_fi = [p for p in patterns["fan_in"] if p["target_account"] == "Merchant_Groceries"]
    assert len(merchant_fi) == 1, "Merchant_Groceries must appear in fan_in results"
    assert merchant_fi[0]["is_suspicious"] is False
    assert merchant_fi[0]["pattern_subtype"] == "ordinary_merchant_collection"
    assert "Merchant_Groceries" in patterns["summary"]["merchant_accounts"]
    assert "Merchant_Groceries" not in patterns["summary"]["mule_candidates"]

    # Run anomaly detection with graph pattern context
    res = detect_anomalies(graph, graph_patterns=patterns)
    merchant_entry = next(
        (a for a in res["accounts"] if a["account_id"] == "Merchant_Groceries"), None
    )
    assert merchant_entry is not None
    assert merchant_entry["is_flagged"] is False, "Merchant must NOT be flagged as a mule"
    assert merchant_entry["final_risk_score"] <= 0.35, "Merchant risk score must be LOW"
    assert merchant_entry["status"] in ["Normal activity", "Normal activity (unusual one-time event)"]
    assert merchant_entry["components"]["graph_patterns"]["account_role"] == "merchant_retailer"


def test_victim_counterparties_not_classified_as_mules():
    """
    Victims/payers who sent money TO a mule should be placed in victim_senders,
    NOT in mule_candidates or flagged_accounts.
    """
    # 3 victims send money to one mule collector who immediately forwards it
    df = pd.DataFrame([
        {"transaction_id": "V1",   "sender_id": "Victim_1",   "receiver_id": "Mule_Acc",    "amount": 3000.0,  "timestamp": "2026-04-01T09:00:00Z"},
        {"transaction_id": "V2",   "sender_id": "Victim_2",   "receiver_id": "Mule_Acc",    "amount": 3500.0,  "timestamp": "2026-04-01T09:10:00Z"},
        {"transaction_id": "V3",   "sender_id": "Victim_3",   "receiver_id": "Mule_Acc",    "amount": 4000.0,  "timestamp": "2026-04-01T09:20:00Z"},
        {"transaction_id": "FWD",  "sender_id": "Mule_Acc",   "receiver_id": "CashOut_Acc", "amount": 10200.0, "timestamp": "2026-04-01T09:45:00Z"},
        # Background
        {"transaction_id": "BG1",  "sender_id": "Normal_1",   "receiver_id": "Normal_2",    "amount": 200.0,   "timestamp": "2026-04-01T10:00:00Z"},
        {"transaction_id": "BG2",  "sender_id": "Normal_3",   "receiver_id": "Normal_4",    "amount": 180.0,   "timestamp": "2026-04-01T10:00:00Z"},
        {"transaction_id": "BG3",  "sender_id": "Normal_5",   "receiver_id": "Normal_6",    "amount": 220.0,   "timestamp": "2026-04-01T10:00:00Z"},
    ])
    graph = build_transaction_graph(df)
    patterns = detect_all_patterns(graph, fan_in_params={"min_senders": 3})

    # Pattern summary must separate victims from mules
    summary = patterns["summary"]
    assert "Mule_Acc" in summary["mule_candidates"], "Mule_Acc must be a mule candidate"
    for victim in ["Victim_1", "Victim_2", "Victim_3"]:
        assert victim in summary["victim_senders"], f"{victim} must be in victim_senders"
        assert victim not in summary["mule_candidates"], f"{victim} must NOT be in mule_candidates"
        assert victim not in summary["flagged_accounts"], f"{victim} must NOT be in flagged_accounts"

    # Anomaly detection: victims must not receive high risk scores
    res = detect_anomalies(graph, graph_patterns=patterns)
    for victim in ["Victim_1", "Victim_2", "Victim_3"]:
        victim_entry = next((a for a in res["accounts"] if a["account_id"] == victim), None)
        assert victim_entry is not None, f"{victim} not found in results"
        assert victim_entry["is_flagged"] is False, f"{victim} must NOT be flagged"
        assert victim_entry["final_risk_score"] <= 0.35, f"{victim} risk score must be LOW"


def test_zero_mad_statistical_handling():
    """
    When an account has identical historical transaction amounts (MAD = 0),
    the system should:
    - Handle normal amounts without raising errors or returning nonsensical z-scores.
    - Correctly identify a large unusual amount as a deviation even when MAD = 0.
    - NOT divide by zero or produce infinite values.
    """
    from backend.graph.behavioral_features import compute_historical_profiles, evaluate_behavioral_deviations

    # Historical baseline: 5 identical deposits of exactly $500 each -> MAD = 0
    hist_rows = [
        {"transaction_id": f"H{i}", "sender_id": "Employer", "receiver_id": "Acc_Constant",
         "amount": 500.0, "timestamp": f"2026-01-0{i}T10:00:00Z"}
        for i in range(1, 6)
    ]
    profiles = compute_historical_profiles(pd.DataFrame(hist_rows))

    assert "Acc_Constant" in profiles
    assert profiles["Acc_Constant"]["history_mad_incoming_amount"] == 0.0
    assert profiles["Acc_Constant"]["history_median_incoming_amount"] == 500.0

    # Case A: Normal amount identical to history ($500) — z-score should be 0 or near 0
    normal_rows = [
        {"transaction_id": "N1", "sender_id": "Employer", "receiver_id": "Acc_Constant",
         "amount": 500.0, "timestamp": "2026-02-01T10:00:00Z"},
        # background
        {"transaction_id": "N_BG", "sender_id": "Other", "receiver_id": "Other2",
         "amount": 400.0, "timestamp": "2026-02-01T10:05:00Z"},
    ]
    normal_df = pd.DataFrame(normal_rows)
    deviations = evaluate_behavioral_deviations(normal_df, historical_profiles=profiles)
    assert "Acc_Constant" in deviations.index
    normal_z = deviations.loc["Acc_Constant", "incoming_mad_zscore"]
    # When amount == median and MAD == 0, z-score must be 0.0 (no deviation)
    assert normal_z == 0.0, f"Expected z-score 0.0 for identical amount, got {normal_z}"
    assert not (normal_z != normal_z), "Z-score must not be NaN"
    assert normal_z != float("inf"), "Z-score must not be infinite"

    # Case B: Unusually large amount ($10,000 — 20x median) — should produce a positive z-score
    unusual_rows = [
        {"transaction_id": "U1", "sender_id": "Unknown", "receiver_id": "Acc_Constant",
         "amount": 10000.0, "timestamp": "2026-02-01T10:00:00Z"},
        {"transaction_id": "U_BG", "sender_id": "Other", "receiver_id": "Other2",
         "amount": 400.0, "timestamp": "2026-02-01T10:05:00Z"},
    ]
    unusual_df = pd.DataFrame(unusual_rows)
    deviations_unusual = evaluate_behavioral_deviations(unusual_df, historical_profiles=profiles)
    assert "Acc_Constant" in deviations_unusual.index
    unusual_z = deviations_unusual.loc["Acc_Constant", "incoming_mad_zscore"]
    # With zero MAD fallback formula: (10000 - 500) / (0.2 * 500 + 1.0) = 9500 / 101 ~ 94.06
    assert unusual_z > 0.0, f"Large unusual amount must produce positive z-score, got {unusual_z}"
    assert unusual_z != float("inf"), "Z-score must not be infinite even with zero MAD"
    assert not (unusual_z != unusual_z), "Z-score must not be NaN"


def test_status_strictly_matches_risk_thresholds():
    """
    Verify that investigative status labels strictly match configured risk tier thresholds.
    - Score in [0.00, 0.35)  -> risk_level=LOW    -> status='Normal activity' or 'Normal activity (unusual one-time event)'
    - Score in [0.35, 0.65)  -> risk_level=MEDIUM  -> status='Under observation'
    - Score in [0.65, 0.85)  -> risk_level=HIGH    -> status='Flagged for investigation'
    - Score in [0.85, 1.00]  -> risk_level=CRITICAL -> status='Flagged for investigation'
    """
    from backend.graph.anomaly_detector import AnomalyDetector, DEFAULT_RISK_THRESHOLDS

    detector = AnomalyDetector(risk_thresholds=DEFAULT_RISK_THRESHOLDS)

    # Test get_risk_level directly against configured thresholds
    assert detector.get_risk_level(0.00) == "LOW"
    assert detector.get_risk_level(0.10) == "LOW"
    assert detector.get_risk_level(0.34) == "LOW"
    assert detector.get_risk_level(0.35) == "MEDIUM"
    assert detector.get_risk_level(0.50) == "MEDIUM"
    assert detector.get_risk_level(0.64) == "MEDIUM"
    assert detector.get_risk_level(0.65) == "HIGH"
    assert detector.get_risk_level(0.75) == "HIGH"
    assert detector.get_risk_level(0.84) == "HIGH"
    assert detector.get_risk_level(0.85) == "CRITICAL"
    assert detector.get_risk_level(0.95) == "CRITICAL"
    assert detector.get_risk_level(1.00) == "CRITICAL"

    # Verify status mapping for each risk tier from full pipeline output
    df = pd.DataFrame([
        {"transaction_id": "T1", "sender_id": "Acc_A", "receiver_id": "Acc_B", "amount": 100.0, "timestamp": "2026-01-01T10:00:00Z"},
        {"transaction_id": "T2", "sender_id": "Acc_C", "receiver_id": "Acc_D", "amount": 100.0, "timestamp": "2026-01-01T11:00:00Z"},
        {"transaction_id": "T3", "sender_id": "Acc_E", "receiver_id": "Acc_F", "amount": 100.0, "timestamp": "2026-01-01T12:00:00Z"},
        {"transaction_id": "T4", "sender_id": "Acc_G", "receiver_id": "Acc_H", "amount": 100.0, "timestamp": "2026-01-01T13:00:00Z"},
    ])
    graph = build_transaction_graph(df)
    res = detect_anomalies(graph)

    # Confirm that for every account in the output the status is consistent with the score tier
    valid_low_statuses    = {"Normal activity", "Normal activity (unusual one-time event)",
                             "Insufficient population data for anomaly scoring"}
    valid_medium_statuses = {"Under observation"}
    valid_high_statuses   = {"Flagged for investigation"}

    for acc in res["accounts"]:
        score = acc["final_risk_score"]
        level = acc["risk_level"]
        status = acc["status"]

        # risk_level must match score tier
        expected_level = detector.get_risk_level(score)
        assert level == expected_level, (
            f"Account {acc['account_id']}: risk_level '{level}' does not match "
            f"computed level '{expected_level}' for score {score:.4f}"
        )

        # status must match risk_level
        if level == "LOW":
            assert status in valid_low_statuses, (
                f"Account {acc['account_id']}: LOW score ({score:.4f}) has unexpected status '{status}'"
            )
        elif level == "MEDIUM":
            assert status in valid_medium_statuses, (
                f"Account {acc['account_id']}: MEDIUM score ({score:.4f}) has unexpected status '{status}'"
            )
        elif level in {"HIGH", "CRITICAL"}:
            assert status in valid_high_statuses, (
                f"Account {acc['account_id']}: HIGH/CRITICAL score ({score:.4f}) has unexpected status '{status}'"
            )

