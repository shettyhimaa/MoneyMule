"""
Demonstration Script: Money Mule Graph Analysis, Behavioral Profiling & Context-Aware Anomaly Detection Pipeline

Run this script to see an end-to-end demonstration of the enhanced system:
1. Transaction Graph Construction
2. Account-Level Feature Extraction
3. Topological Pattern Detection (Cycles, Fan-In, Fan-Out, Chains)
4. Historical Behavioral Profiling (Robust Median, MAD, Zero-Leakage)
5. Context-Aware Anomaly Detection & Investigation Risk Scoring:
   - Genuine customer with a one-time large amount (retained, LOW risk)
   - Money mule accounts (rapid forwarding, smurfing, HIGH risk)
6. Exporting Full Payload for Frontend (Sankey Diagram & Timeline)

Usage:
    python demo_graph_analysis.py
"""

import json
import pandas as pd
from backend.graph import (
    build_transaction_graph,
    extract_account_features,
    get_account_feature_summary,
    detect_all_patterns,
    compute_historical_profiles,
    detect_anomalies,
    export_full_graph_analysis,
)


def print_header(title: str):
    print("\n" + "=" * 80)
    print(f" {title.upper()}")
    print("=" * 80)


def main():
    print_header("AI-Driven Money Mule Detection - Graph & Behavioral Analytics Demo")

    # ------------------------------------------------------------------------
    # SCENARIO 1: Historical Baseline Period (Past Activity: April 2026)
    # ------------------------------------------------------------------------
    historical_data = [
        # Genuine customer (Alice) historical salary & groceries (median ~250)
        {"transaction_id": "H_A1", "sender_id": "Employer_Corp", "receiver_id": "User_Alice", "amount": 250.0, "timestamp": "2026-04-01T09:00:00Z"},
        {"transaction_id": "H_A2", "sender_id": "Employer_Corp", "receiver_id": "User_Alice", "amount": 250.0, "timestamp": "2026-04-10T09:00:00Z"},
        {"transaction_id": "H_A3", "sender_id": "Employer_Corp", "receiver_id": "User_Alice", "amount": 260.0, "timestamp": "2026-04-20T09:00:00Z"},
        {"transaction_id": "H_A4", "sender_id": "User_Alice", "receiver_id": "Merchant_Groceries", "amount": 80.0, "timestamp": "2026-04-22T10:00:00Z"},

        # Transit account historical baseline (normally quiet account, receives $200)
        {"transaction_id": "H_T1", "sender_id": "Client_X", "receiver_id": "Transit_Mule", "amount": 200.0, "timestamp": "2026-04-05T12:00:00Z"},
        {"transaction_id": "H_T2", "sender_id": "Client_X", "receiver_id": "Transit_Mule", "amount": 220.0, "timestamp": "2026-04-15T12:00:00Z"},
        {"transaction_id": "H_T3", "sender_id": "Client_X", "receiver_id": "Transit_Mule", "amount": 190.0, "timestamp": "2026-04-25T12:00:00Z"},

        # Other background users
        {"transaction_id": "H_B1", "sender_id": "User_Bob", "receiver_id": "Merchant_Groceries", "amount": 110.0, "timestamp": "2026-04-12T14:00:00Z"},
        {"transaction_id": "H_B2", "sender_id": "User_Charlie", "receiver_id": "User_David", "amount": 300.0, "timestamp": "2026-04-18T16:00:00Z"},
        {"transaction_id": "H_B3", "sender_id": "User_David", "receiver_id": "Merchant_Groceries", "amount": 150.0, "timestamp": "2026-04-28T11:00:00Z"},
    ]
    df_hist = pd.DataFrame(historical_data)
    hist_profiles = compute_historical_profiles(df_hist)

    print_header("Step 1: Historical Behavioral Profiling (Baseline)")
    print(f"Computed historical profiles for {len(hist_profiles)} accounts using robust statistics (Median + MAD).")
    alice_hist = hist_profiles.get("User_Alice", {})
    print("\n[Baseline Profile for 'User_Alice' (Genuine Customer)]:")
    print(f"  - Total Historical Transactions: {alice_hist.get('history_total_tx_count')}")
    print(f"  - Median Incoming Amount:        ${alice_hist.get('history_median_incoming_amount'):,.2f}")
    print(f"  - Median Absolute Deviation:     ${alice_hist.get('history_mad_incoming_amount'):,.2f}")
    print(f"  - Average Monthly Incoming:      ${alice_hist.get('history_monthly_incoming_amount'):,.2f}")

    # ------------------------------------------------------------------------
    # SCENARIO 2: Current Evaluation Period (May 2026)
    # ------------------------------------------------------------------------
    current_data = [
        # TEST CASE 1: Genuine Customer receives a ONE-TIME LARGE AMOUNT ($30,000 car sale/bonus)
        # Funds are retained in account (pass-through <= 0.50, no rapid outgoing forwarding)
        {"transaction_id": "TX_ALICE_BIG", "sender_id": "Car_Buyer", "receiver_id": "User_Alice", "amount": 30000.0, "timestamp": "2026-05-02T10:00:00Z"},

        # TEST CASE 2: Mule Collector (Fan-In Smurfing: 4 victims deposit into Mule_Collector)
        {"transaction_id": "TX_FI1", "sender_id": "Victim_1", "receiver_id": "Mule_Collector", "amount": 4900.0, "timestamp": "2026-05-02T10:00:00Z"},
        {"transaction_id": "TX_FI2", "sender_id": "Victim_2", "receiver_id": "Mule_Collector", "amount": 4800.0, "timestamp": "2026-05-02T10:15:00Z"},
        {"transaction_id": "TX_FI3", "sender_id": "Victim_3", "receiver_id": "Mule_Collector", "amount": 4950.0, "timestamp": "2026-05-02T10:30:00Z"},
        {"transaction_id": "TX_FI4", "sender_id": "Victim_4", "receiver_id": "Mule_Collector", "amount": 4700.0, "timestamp": "2026-05-02T10:45:00Z"},

        # TEST CASE 3: Transit Mule (Rapid Layering: receives $20,000, forwards $19,600 = 98% pass-through)
        {"transaction_id": "TX_TM_IN1", "sender_id": "Victim_5", "receiver_id": "Transit_Mule", "amount": 10000.0, "timestamp": "2026-05-03T09:00:00Z"},
        {"transaction_id": "TX_TM_IN2", "sender_id": "Victim_6", "receiver_id": "Transit_Mule", "amount": 10000.0, "timestamp": "2026-05-03T09:15:00Z"},
        {"transaction_id": "TX_TM_OUT", "sender_id": "Transit_Mule", "receiver_id": "Offshore_Destination", "amount": 19600.0, "timestamp": "2026-05-03T09:45:00Z"},

        # TEST CASE 4: Dispersion Mule (Fan-Out: splits money to 4 cashout mules)
        {"transaction_id": "TX_FO1", "sender_id": "Mule_Distributor", "receiver_id": "Cashout_1", "amount": 3500.0, "timestamp": "2026-05-03T14:00:00Z"},
        {"transaction_id": "TX_FO2", "sender_id": "Mule_Distributor", "receiver_id": "Cashout_2", "amount": 3500.0, "timestamp": "2026-05-03T14:10:00Z"},
        {"transaction_id": "TX_FO3", "sender_id": "Mule_Distributor", "receiver_id": "Cashout_3", "amount": 3500.0, "timestamp": "2026-05-03T14:20:00Z"},
        {"transaction_id": "TX_FO4", "sender_id": "Mule_Distributor", "receiver_id": "Cashout_4", "amount": 3500.0, "timestamp": "2026-05-03T14:30:00Z"},

        # Normal background transfers
        {"transaction_id": "TX_NORM1", "sender_id": "User_Bob", "receiver_id": "Merchant_Groceries", "amount": 120.0, "timestamp": "2026-05-04T09:00:00Z"},
        {"transaction_id": "TX_NORM2", "sender_id": "User_Charlie", "receiver_id": "Merchant_Groceries", "amount": 340.0, "timestamp": "2026-05-04T09:30:00Z"},
        {"transaction_id": "TX_NORM3", "sender_id": "User_David", "receiver_id": "Merchant_Groceries", "amount": 210.0, "timestamp": "2026-05-04T10:00:00Z"},
    ]
    df_curr = pd.DataFrame(current_data)
    graph = build_transaction_graph(df_curr)

    print_header("Step 2: Current Graph Construction")
    print(f"Total Accounts (Nodes):     {graph.number_of_nodes()}")
    print(f"Total Transactions (Edges): {graph.number_of_edges()}")

    # ------------------------------------------------------------------------
    # Step 3: Graph Pattern Detection
    # ------------------------------------------------------------------------
    print_header("Step 3: Graph Pattern Detection")
    patterns = detect_all_patterns(graph)
    print(f"Fan-In Patterns Detected:  {len(patterns['fan_in'])}")
    for fi in patterns["fan_in"]:
        print(f"  * {fi['explanation']}")
    print(f"Fan-Out Patterns Detected: {len(patterns['fan_out'])}")
    for fo in patterns["fan_out"]:
        print(f"  * {fo['explanation']}")

    # ------------------------------------------------------------------------
    # Step 4: Context-Aware Anomaly Detection & Multi-Factor Scoring
    # ------------------------------------------------------------------------
    print_header("Step 4: Context-Aware Anomaly Detection & Risk Scoring")
    ml_results = detect_anomalies(
        graph,
        contamination=0.15,
        random_state=42,
        historical_profiles=hist_profiles,
        graph_patterns=patterns
    )

    print(f"Total Analyzed: {ml_results['summary']['total_analyzed']}")
    print(f"Flagged for Investigation: {ml_results['summary']['flagged_count']}")

    print("\n" + "-" * 80)
    print(" CRITICAL COMPARISON: GENUINE LARGE TRANSACTION vs MONEY MULE")
    print("-" * 80)

    # Inspect User_Alice (Genuine Customer with a one-time spike)
    alice_res = next((a for a in ml_results["accounts"] if a["account_id"] == "User_Alice"), None)
    if alice_res:
        print("\n[Account: User_Alice - Genuine Customer]")
        print(f"  - Current Incoming Amount: $30,000.00 (Historical Median was $250.00)")
        print(f"  - Final Risk Score:        {alice_res['final_risk_score']:.4f} (LOW RISK)")
        print(f"  - Investigative Status:    {alice_res['status']}")
        print(f"  - Explanations:")
        for r in alice_res["reasons"]:
            print(f"      * {r}")

    # Inspect Transit_Mule (Layering Mule with high pass-through)
    transit_res = next((a for a in ml_results["accounts"] if a["account_id"] == "Transit_Mule"), None)
    if transit_res:
        print("\n[Account: Transit_Mule - Layering Mule]")
        print(f"  - Current Incoming: $20,000.00 | Forwarded: $19,600.00 (98% Pass-Through)")
        print(f"  - Final Risk Score:        {transit_res['final_risk_score']:.4f} (HIGH RISK)")
        print(f"  - Investigative Status:    {transit_res['status']}")
        print(f"  - Explanations:")
        for r in transit_res["reasons"]:
            print(f"      * {r}")

    # Inspect Mule_Collector (Smurfing Aggregator)
    collector_res = next((a for a in ml_results["accounts"] if a["account_id"] == "Mule_Collector"), None)
    if collector_res:
        print("\n[Account: Mule_Collector - Collection Mule]")
        print(f"  - Incoming Sources:        4 distinct senders ($19,350.00 total)")
        print(f"  - Final Risk Score:        {collector_res['final_risk_score']:.4f} (HIGH RISK)")
        print(f"  - Investigative Status:    {collector_res['status']}")
        print(f"  - Explanations:")
        for r in collector_res["reasons"]:
            print(f"      * {r}")

    # ------------------------------------------------------------------------
    # Step 5: Full Integration Payload Export
    # ------------------------------------------------------------------------
    print_header("Step 5: Full API / Frontend Payload Export")
    full_payload = export_full_graph_analysis(
        graph,
        anomaly_contamination=0.15,
        historical_profiles=hist_profiles
    )

    print("Payload Status:", full_payload["status"])
    print("Summary Overview:", json.dumps(full_payload["summary"], indent=2))
    print(f"Sankey Links:    {len(full_payload['visualization']['sankey']['links'])}")
    print(f"Timeline Events: {len(full_payload['visualization']['timeline'])}")

    print_header("Demo Completed Successfully")


if __name__ == "__main__":
    main()
