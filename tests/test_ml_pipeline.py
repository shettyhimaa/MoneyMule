"""Comprehensive pytest suite for MoneyMule Data + ML + Graph + XAI pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.explain import explain_account_prediction
from ml.integration import (
    get_account_features_payload,
    get_account_risk_payload,
    get_pipeline_health,
)
from ml.pipeline import MoneyMulePipeline, assess_account
from ml.predict import load_model, predict_account_risk
from ml.risk_features import extract_account_features as extract_online_features
from ml.risk_scoring import categorize_risk_score, compute_combined_risk_score
from src.feature_engineering import FEATURE_COLUMNS, engineer_account_features
from src.graph_analysis import analyze_transaction_graph, build_transaction_network
from src.preprocessing import (
    load_raw_datasets,
    validate_and_clean_nodes,
    validate_and_clean_transactions,
)


def _sample_nodes() -> pd.DataFrame:
    return pd.DataFrame([
        {"nodeid": 1, "isFraud": 0, "init_balance": 500.0, "fraudStep": -1},
        {"nodeid": 2, "isFraud": 1, "init_balance": 100.0, "fraudStep": 5},
        {"nodeid": 3, "isFraud": 0, "init_balance": 300.0, "fraudStep": -1},
        {"nodeid": 4, "isFraud": 0, "init_balance": 200.0, "fraudStep": -1},
    ])


def _sample_transactions() -> pd.DataFrame:
    return pd.DataFrame([
        {"sourceNodeId": 1, "targetNodeId": 2, "value": 1000.0, "time": 1},
        {"sourceNodeId": 3, "targetNodeId": 2, "value": 1200.0, "time": 2},
        {"sourceNodeId": 2, "targetNodeId": 4, "value": 2100.0, "time": 3},
        {"sourceNodeId": 4, "targetNodeId": 1, "value": 500.0, "time": 4},
        # Exact duplicate to test deduplication
        {"sourceNodeId": 1, "targetNodeId": 2, "value": 1000.0, "time": 1},
    ])


# ---------------------------------------------------------------------------
# 1. Data Loading & Preprocessing Tests
# ---------------------------------------------------------------------------

def test_load_raw_datasets_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_raw_datasets(tmp_path / "missing_nodes.csv", tmp_path / "missing_txns.csv")


def test_preprocessing_cleans_duplicates_and_invalid_values():
    nodes = pd.DataFrame([
        {"nodeid": 1, "isFraud": 0, "init_balance": 100.0, "fraudStep": -1},
        {"nodeid": 1, "isFraud": 0, "init_balance": 100.0, "fraudStep": -1},  # duplicate node
        {"nodeid": 2, "isFraud": 1, "init_balance": np.nan, "fraudStep": 3},
        {"nodeid": None, "isFraud": 0, "init_balance": 50.0, "fraudStep": -1},  # missing nodeid
    ])
    clean_nodes, n_stats = validate_and_clean_nodes(nodes)
    assert len(clean_nodes) == 2
    assert n_stats["duplicate_node_rows_removed"] == 1
    assert n_stats["missing_node_rows_dropped"] == 1
    assert not clean_nodes["init_balance"].isna().any()

    txns = pd.DataFrame([
        {"sourceNodeId": 1, "targetNodeId": 2, "value": 250.0, "time": 1},
        {"sourceNodeId": 1, "targetNodeId": 2, "value": 250.0, "time": 1},  # duplicate
        {"sourceNodeId": 1, "targetNodeId": 2, "value": -50.0, "time": 2},  # negative amount
        {"sourceNodeId": 1, "targetNodeId": 999, "value": 100.0, "time": 2},  # unmatched node
        {"sourceNodeId": None, "targetNodeId": 2, "value": 100.0, "time": 2},  # missing sender
    ])
    clean_txns, t_stats = validate_and_clean_transactions(txns, valid_node_ids={1, 2})
    assert len(clean_txns) == 1
    assert t_stats["duplicate_transactions_removed"] == 1
    assert t_stats["invalid_amount_or_time_dropped"] == 1
    assert t_stats["unmatched_account_txns_dropped"] == 1
    assert t_stats["missing_transaction_rows_dropped"] == 1


def test_preprocessing_rejects_empty_datasets():
    with pytest.raises(ValueError):
        validate_and_clean_nodes(pd.DataFrame())
    with pytest.raises(ValueError):
        validate_and_clean_transactions(pd.DataFrame())


# ---------------------------------------------------------------------------
# 2. Feature Engineering & Online Feature Alignment Tests
# ---------------------------------------------------------------------------

def test_feature_engineering_produces_all_schema_columns():
    nodes = _sample_nodes()
    txns = _sample_transactions().drop_duplicates()
    features_df = engineer_account_features(nodes, txns)

    assert len(features_df) == 4
    for col in FEATURE_COLUMNS:
        assert col in features_df.columns
    assert not features_df[FEATURE_COLUMNS].isna().any().any()

    # Check node 2 pass-through and counts
    row2 = features_df.loc[features_df["nodeid"] == 2].iloc[0]
    assert row2["incoming_count"] == 2
    assert row2["outgoing_count"] == 1
    assert row2["total_received"] == pytest.approx(2200.0)
    assert row2["total_sent"] == pytest.approx(2100.0)
    assert row2["rapid_movement_count"] >= 1


def test_online_feature_extraction_handles_empty_and_aligns_keys():
    empty_feats = extract_online_features([], "UNSEEN_ACC")
    assert empty_feats["total_transaction_count"] == 0
    for col in FEATURE_COLUMNS:
        assert col in empty_feats

    txns = [
        {"transaction_id": "T1", "sender": "A1", "receiver": "MULE", "amount": 5000, "timestamp": "2026-10-10 10:00:00"},
        {"transaction_id": "T2", "sender": "MULE", "receiver": "A2", "amount": 4800, "timestamp": "2026-10-10 10:05:00"},
    ]
    feats = extract_online_features(txns, "MULE")
    assert feats["incoming_count"] == 1
    assert feats["outgoing_count"] == 1
    assert feats["rapid_movement_count"] == 1
    assert feats["minimum_time_gap_minutes"] == pytest.approx(5.0)
    for col in FEATURE_COLUMNS:
        assert col in feats


# ---------------------------------------------------------------------------
# 3. Graph Construction & Indicator Tests
# ---------------------------------------------------------------------------

def test_graph_construction_and_pattern_indicators():
    txns = []
    # Fan-in into node 100 from 10 senders + rapid pass-through to 200
    for s in range(1, 11):
        txns.append({"sourceNodeId": s, "targetNodeId": 100, "value": 500.0, "time": 1})
    txns.append({"sourceNodeId": 100, "targetNodeId": 200, "value": 4800.0, "time": 2})
    # Temporal 2-cycle between 300 and 301
    txns.append({"sourceNodeId": 300, "targetNodeId": 301, "value": 900.0, "time": 3})
    txns.append({"sourceNodeId": 301, "targetNodeId": 300, "value": 850.0, "time": 4})

    df_tx = pd.DataFrame(txns)
    multi_g, simple_g = build_transaction_network(df_tx)
    assert multi_g.number_of_edges() == 13
    assert simple_g.in_degree(100) == 10

    graph_df, summary = analyze_transaction_graph(df_tx, fan_in_threshold=10, fan_out_threshold=10)
    idx_df = graph_df.set_index("nodeid")

    assert bool(idx_df.loc[100, "is_suspicious_fan_in"]) is True
    assert bool(idx_df.loc[300, "is_suspicious_cycle"]) is True
    assert bool(idx_df.loc[301, "is_suspicious_cycle"]) is True
    assert summary["two_cycles_detected"] >= 1


def test_high_degree_retaining_account_not_blindly_flagged_as_suspicious_fan_in():
    # Merchant-like hub receives from 12 senders and retains 100% of funds (0 outgoing)
    txns = [
        {"sourceNodeId": s, "targetNodeId": 900, "value": 100.0, "time": 1}
        for s in range(1, 13)
    ]
    graph_df, _ = analyze_transaction_graph(pd.DataFrame(txns), fan_in_threshold=10)
    row = graph_df.set_index("nodeid").loc[900]
    assert bool(row["is_fan_in_hub"]) is True
    assert bool(row["is_suspicious_fan_in"]) is False


# ---------------------------------------------------------------------------
# 4. ML Model Loading, Prediction, Risk Scoring & Explainability Tests
# ---------------------------------------------------------------------------

def test_trained_models_predict_and_handle_errors():
    txns = [
        {"transaction_id": "T1", "sender": "A1", "receiver": "MULE", "amount": 5000, "timestamp": "2026-10-10 10:00:00"},
        {"transaction_id": "T2", "sender": "MULE", "receiver": "A2", "amount": 4800, "timestamp": "2026-10-10 10:05:00"},
    ]
    feats = extract_online_features(txns, "MULE")

    for model_name in ("random_forest", "decision_tree", "xgboost", "best"):
        res = predict_account_risk(feats, model_name=model_name)
        assert 0.0 <= res["fraud_probability"] <= 1.0
        assert res["prediction"] in (0, 1)
        assert res["risk_status"] in ("Low Risk", "Suspicious")

    with pytest.raises(ValueError):
        predict_account_risk({"outgoing_count": 1})

    with pytest.raises(ValueError):
        load_model("nonexistent_model")


def test_missing_model_file_raises_file_not_found(tmp_path: Path, monkeypatch):
    import ml.predict as predict_mod

    monkeypatch.setattr(predict_mod, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(predict_mod, "MODEL_PATH", tmp_path / "random_forest_model.pkl")
    monkeypatch.setattr(predict_mod, "_model_cache", {})

    with pytest.raises(FileNotFoundError):
        predict_mod.load_model("random_forest", force_reload=True)


def test_risk_scoring_bounds_and_categories():
    assert categorize_risk_score(10.0) == "Low Risk"
    assert categorize_risk_score(30.0) == "Medium Risk"
    assert categorize_risk_score(60.0) == "High Risk"
    assert categorize_risk_score(85.0) == "Critical Risk"

    low = compute_combined_risk_score(0.05, {"total_transaction_count": 1})
    high = compute_combined_risk_score(
        0.95,
        {
            "total_transaction_count": 20,
            "pass_through_ratio": 0.96,
            "turnover_ratio": 0.96,
            "rapid_movement_count": 5,
            "rapid_movement_ratio": 0.8,
            "incoming_outgoing_count_ratio": 4.0,
            "min_inter_tx_gap": 0.0,
        },
        {
            "is_suspicious_fan_in": True,
            "is_suspicious_cycle": True,
            "temporal_cycle_count": 2,
            "in_degree": 12,
            "degree_centrality": 0.01,
        },
    )
    assert 0.0 <= low["risk_score"] <= 100.0
    assert 0.0 <= high["risk_score"] <= 100.0
    assert high["risk_score"] > low["risk_score"]
    assert high["risk_category"] in ("High Risk", "Critical Risk")


def test_explainability_and_end_to_end_pipeline():
    # Dataset-backed account assessment
    pipeline = MoneyMulePipeline(model_name="best")
    sample_id = 10
    res = pipeline.assess_account(sample_id)
    assert res["account_id"] == "10"
    assert 0.0 <= res["risk_assessment"]["final_risk_score"] <= 100.0
    assert len(res["explanation"]["important_contributing_features"]) == 5
    assert len(res["explanation"]["human_readable_explanations"]) >= 1

    # Live transactions unseen account assessment
    live_txns = [
        {"transaction_id": "TX1", "sender": "S1", "receiver": "NEW_MULE", "amount": 15000, "timestamp": "2026-10-10 10:00:00"},
        {"transaction_id": "TX2", "sender": "NEW_MULE", "receiver": "R1", "amount": 14500, "timestamp": "2026-10-10 10:02:00"},
    ]
    live_res = assess_account("NEW_MULE", transactions=live_txns)
    assert live_res["data_source"] == "live_transactions"
    assert live_res["risk_assessment"]["final_risk_score"] >= 0.0

    # Invalid / unseen error handling
    with pytest.raises(ValueError):
        pipeline.assess_account("")
    with pytest.raises(KeyError):
        pipeline.assess_account("COMPLETELY_UNKNOWN_ACCOUNT_999999")

    # FastAPI integration adapter checks
    health = get_pipeline_health()
    assert health["processed_features_ready"] is True
    assert all(health["models_available"].values())

    api_feats = get_account_features_payload("NEW_MULE", transactions=live_txns)
    assert api_feats["account_id"] == "NEW_MULE"
    assert api_feats["rapid_transaction_indicator"] is True

    api_risk = get_account_risk_payload("NEW_MULE", transactions=live_txns)
    assert "risk_score" in api_risk and "ml_prediction" in api_risk and "reasons" in api_risk
