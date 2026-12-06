"""Explainable, non-redundant combined account-level risk scoring for MoneyMule."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

# Component weights (sum to 1.0)
RISK_WEIGHTS = {
    "ml_probability": 0.50,
    "behavioural_velocity": 0.25,
    "graph_topology": 0.25,
}

RISK_CATEGORY_THRESHOLDS = {
    "low_max": 25.0,
    "medium_max": 50.0,
    "high_max": 75.0,
}


def categorize_risk_score(score_0_to_100: float) -> str:
    """Map normalized 0-100 risk score to investigative risk category."""
    if score_0_to_100 < RISK_CATEGORY_THRESHOLDS["low_max"]:
        return "Low Risk"
    if score_0_to_100 < RISK_CATEGORY_THRESHOLDS["medium_max"]:
        return "Medium Risk"
    if score_0_to_100 < RISK_CATEGORY_THRESHOLDS["high_max"]:
        return "High Risk"
    return "Critical Risk"


def compute_behavioural_indicator_score(features: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compute non-redundant behavioural velocity/asymmetry score in [0, 1].

    Focuses on rapid pass-through, flow turnover, and inter-transaction burst velocity
    rather than raw transaction counts already heavily weighted by the ML classifier.
    """
    pass_through = float(features.get("pass_through_ratio", 0.0) or 0.0)
    turnover = float(features.get("turnover_ratio", 0.0) or 0.0)
    rapid_ratio = float(features.get("rapid_movement_ratio", 0.0) or 0.0)
    rapid_count = int(features.get("rapid_movement_count", 0) or 0)
    in_out_ratio = float(features.get("incoming_outgoing_count_ratio", 0.0) or 0.0)
    min_gap = features.get("min_inter_tx_gap", -1.0)
    total_tx = int(features.get("total_transaction_count", 0) or 0)

    score = 0.0
    triggered: List[str] = []

    if total_tx == 0:
        return {"score": 0.0, "triggered_indicators": []}

    # Pass-through & high turnover without retention
    if 0.75 <= pass_through <= 1.35 and turnover >= 0.70:
        score += 0.35
        triggered.append("High fund pass-through with minimal balance retention")
    elif turnover >= 0.85:
        score += 0.20
        triggered.append("Near-balanced inflow/outflow turnover")

    # Rapid forwarding burst
    if rapid_count >= 2 and rapid_ratio >= 0.40:
        score += 0.35
        triggered.append("Rapid outgoing forwarding shortly after incoming transfers")
    elif rapid_count >= 1:
        score += 0.15
        triggered.append("Short-window incoming-to-outgoing transfer observed")

    # Asymmetric multi-sender collection vs single/few payouts (or vice versa)
    if in_out_ratio >= 3.0 or (0.0 < in_out_ratio <= 0.33 and float(features.get("outgoing_count", 0) or 0) >= 3):
        score += 0.15
        triggered.append("Asymmetric incoming-to-outgoing transaction ratio")

    # Burst timing
    if min_gap is not None and float(min_gap) >= 0.0 and float(min_gap) <= 1.0:
        score += 0.15
        triggered.append("Back-to-back transaction burst within minimal time gap")

    return {
        "score": round(min(1.0, score), 4),
        "triggered_indicators": triggered,
    }


def compute_graph_indicator_score(graph_indicators: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute non-redundant structural graph indicator score in [0, 1].

    Uses topological participation (cycles, fan-in, fan-out, degree centrality)
    with context gating so high degree alone does not trigger maximum score.
    """
    if not graph_indicators:
        return {"score": 0.0, "triggered_indicators": []}

    is_susp_fan_in = bool(graph_indicators.get("is_suspicious_fan_in", False))
    is_susp_fan_out = bool(graph_indicators.get("is_suspicious_fan_out", False))
    is_susp_cycle = bool(graph_indicators.get("is_suspicious_cycle", False))
    is_rapid_mover = bool(graph_indicators.get("is_rapid_mover", False))
    temporal_cycles = int(graph_indicators.get("temporal_cycle_count", 0) or 0)
    deg_cent = float(graph_indicators.get("degree_centrality", 0.0) or 0.0)
    in_deg = int(graph_indicators.get("in_degree", 0) or 0)
    out_deg = int(graph_indicators.get("out_degree", 0) or 0)

    score = 0.0
    triggered: List[str] = []

    if is_susp_fan_in:
        score += 0.35
        triggered.append(f"Suspicious fan-in aggregation hub ({in_deg} unique senders)")
    if is_susp_fan_out:
        score += 0.30
        triggered.append(f"Suspicious fan-out dispersion hub ({out_deg} unique receivers)")
    if is_susp_cycle or temporal_cycles > 0:
        score += 0.35
        triggered.append(f"Participation in temporal circular flow ({temporal_cycles} cycle(s))")
    if is_rapid_mover and not (is_susp_fan_in or is_susp_fan_out):
        score += 0.20
        triggered.append("Network-level rapid pass-through movement")

    # Small structural centrality contribution
    if deg_cent > 0:
        score += 0.10 * min(1.0, deg_cent * 50.0)

    return {
        "score": round(min(1.0, score), 4),
        "triggered_indicators": triggered,
    }


def compute_combined_risk_score(
    ml_probability: float,
    features: Dict[str, Any],
    graph_indicators: Optional[Dict[str, Any]] = None,
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Combine ML fraud probability, behavioural velocity, and graph topology into
    a normalized 0-100 risk score and investigative priority tier.
    """
    w = weights or RISK_WEIGHTS
    prob = float(np.clip(ml_probability, 0.0, 1.0))

    behav = compute_behavioural_indicator_score(features)
    graph = compute_graph_indicator_score(graph_indicators)

    composite_unit = (
        w["ml_probability"] * prob
        + w["behavioural_velocity"] * behav["score"]
        + w["graph_topology"] * graph["score"]
    )
    risk_score = round(float(np.clip(composite_unit * 100.0, 0.0, 100.0)), 2)
    risk_category = categorize_risk_score(risk_score)

    return {
        "risk_score": risk_score,
        "risk_category": risk_category,
        "investigation_status": "Pending Review",
        "weights": dict(w),
        "components": {
            "ml_probability_score": round(prob * 100.0, 2),
            "behavioural_velocity_score": round(behav["score"] * 100.0, 2),
            "graph_topology_score": round(graph["score"] * 100.0, 2),
        },
        "suspicious_transaction_indicators": behav["triggered_indicators"],
        "graph_indicators_triggered": graph["triggered_indicators"],
        "disclaimer": (
            "Risk score is an investigative prioritization indicator derived from ML, "
            "behavioural, and network signals, not proof of criminal activity."
        ),
    }


def validate_scoring_on_dataframe(
    features_df: pd.DataFrame,
    probabilities: np.ndarray,
    y_true: pd.Series,
    graph_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Evaluate separation & ROC-AUC of the combined 0-100 risk score on a validation split."""
    graph_lookup = graph_df.set_index("nodeid").to_dict(orient="index") if graph_df is not None else {}
    scores: List[float] = []

    for idx, (_, row) in enumerate(features_df.iterrows()):
        nid = row.get("nodeid")
        g_ctx = graph_lookup.get(nid, row.to_dict())
        res = compute_combined_risk_score(float(probabilities[idx]), row.to_dict(), g_ctx)
        scores.append(res["risk_score"])

    score_arr = np.array(scores, dtype=float)
    y_arr = y_true.astype(int).to_numpy()
    fraud_scores = score_arr[y_arr == 1]
    normal_scores = score_arr[y_arr == 0]

    return {
        "samples_evaluated": int(len(score_arr)),
        "roc_auc_combined_score": round(float(roc_auc_score(y_arr, score_arr / 100.0)), 4),
        "pr_auc_combined_score": round(float(average_precision_score(y_arr, score_arr / 100.0)), 4),
        "mean_score_fraud": round(float(fraud_scores.mean()), 2) if len(fraud_scores) else 0.0,
        "mean_score_normal": round(float(normal_scores.mean()), 2) if len(normal_scores) else 0.0,
        "median_score_fraud": round(float(np.median(fraud_scores)), 2) if len(fraud_scores) else 0.0,
        "median_score_normal": round(float(np.median(normal_scores)), 2) if len(normal_scores) else 0.0,
    }
