"""Explainable AI (SHAP + grounded narrative explanations) for MoneyMule."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:  # pragma: no cover
    shap = None
    SHAP_AVAILABLE = False

_EXPLAINER_CACHE: Dict[int, Any] = {}

FEATURE_HUMAN_LABELS: Dict[str, str] = {
    "outgoing_count": "outgoing transaction count",
    "incoming_count": "incoming transaction count",
    "total_transaction_count": "total transaction activity",
    "total_sent": "total outgoing amount",
    "total_received": "total incoming amount",
    "total_transaction_value": "total transaction volume",
    "avg_outgoing_amount": "average outgoing transfer size",
    "avg_incoming_amount": "average incoming transfer size",
    "avg_transaction_amount": "average transaction size",
    "max_outgoing_amount": "largest single outgoing transfer",
    "max_incoming_amount": "largest single incoming transfer",
    "transaction_amount_range": "transaction amount spread",
    "transaction_frequency": "transaction frequency per active time step",
    "unique_receivers": "number of unique recipients",
    "unique_senders": "number of unique senders",
    "incoming_outgoing_count_ratio": "incoming-to-outgoing transaction ratio",
    "pass_through_ratio": "fund pass-through ratio",
    "net_flow": "net balance flow",
    "turnover_ratio": "inflow/outflow turnover ratio",
    "active_time_span": "active time span",
    "min_inter_tx_gap": "minimum time gap between transactions",
    "rapid_movement_count": "rapid incoming-to-outgoing transfer count",
    "rapid_movement_ratio": "proportion of rapid outgoing transfers",
    "amount_std": "transaction amount variability",
    "in_degree": "unique incoming graph connections",
    "out_degree": "unique outgoing graph connections",
    "connected_accounts": "total connected counterparty accounts",
    "degree_centrality": "network degree centrality",
    "temporal_cycle_count": "temporal circular transfer count",
    "suspicious_pattern_count": "suspicious graph pattern count",
}


def _extract_positive_shap_vector(
    estimator: Any,
    input_df: pd.DataFrame,
) -> Optional[np.ndarray]:
    """Compute per-feature SHAP contributions for the positive fraud class."""
    if not SHAP_AVAILABLE or shap is None:
        return None

    cache_key = id(estimator)
    try:
        explainer = _EXPLAINER_CACHE.get(cache_key)
        if explainer is None:
            explainer = shap.TreeExplainer(estimator)
            _EXPLAINER_CACHE[cache_key] = explainer

        shap_vals = explainer.shap_values(input_df)
        if isinstance(shap_vals, list):
            # Binary classifier list: [class_0_array, class_1_array]
            arr = np.asarray(shap_vals[1] if len(shap_vals) > 1 else shap_vals[0])
            return arr[0].astype(float)

        arr = np.asarray(shap_vals)
        if arr.ndim == 3:
            # Shape (samples, features, classes)
            return arr[0, :, 1].astype(float)
        if arr.ndim == 2:
            return arr[0].astype(float)
        return arr.ravel().astype(float)
    except Exception:
        return None


def _fallback_feature_attribution(
    estimator: Any,
    feature_columns: List[str],
    row_values: Dict[str, float],
    reference_means: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """Fallback attribution weighting global feature importances by normalized feature magnitude."""
    importances = getattr(estimator, "feature_importances_", None)
    if importances is None:
        importances = np.ones(len(feature_columns), dtype=float) / max(1, len(feature_columns))
    else:
        importances = np.asarray(importances, dtype=float)

    refs = reference_means or {}
    scores = np.zeros(len(feature_columns), dtype=float)
    for i, col in enumerate(feature_columns):
        val = float(row_values.get(col, 0.0))
        ref = float(refs.get(col, 0.0))
        scale = max(1.0, abs(ref))
        direction = 1.0 if val >= ref else -0.5
        scores[i] = importances[i] * direction * min(3.0, abs(val - ref) / scale + (0.2 if val > 0 else 0.0))
    return scores


def _build_narrative_explanations(
    features: Dict[str, Any],
    graph_indicators: Optional[Dict[str, Any]],
    risk_result: Dict[str, Any],
) -> List[str]:
    """Generate human-readable explanations strictly grounded in actual account metrics."""
    explanations: List[str] = []
    g = graph_indicators or {}

    out_cnt = int(features.get("outgoing_count", 0) or 0)
    in_cnt = int(features.get("incoming_count", 0) or 0)
    u_senders = int(features.get("unique_senders", 0) or 0)
    u_receivers = int(features.get("unique_receivers", 0) or 0)
    pass_through = float(features.get("pass_through_ratio", 0.0) or 0.0)
    rapid_cnt = int(features.get("rapid_movement_count", 0) or 0)
    temp_cycles = int(g.get("temporal_cycle_count", features.get("temporal_cycle_count", 0)) or 0)

    if out_cnt >= 10:
        explanations.append(
            f"Unusually high outgoing transaction activity ({out_cnt} outgoing transfers to {u_receivers} unique recipients)."
        )
    if u_senders >= 5 or bool(g.get("is_suspicious_fan_in", False)):
        explanations.append(
            f"Multiple incoming transfers from different accounts ({u_senders} unique senders across {in_cnt} incoming transactions)."
        )
    if u_receivers >= 5 and bool(g.get("is_suspicious_fan_out", False)):
        explanations.append(
            f"Dispersion of funds to multiple recipients ({u_receivers} unique receivers; fan-out indicator)."
        )
    if rapid_cnt >= 2 or (pass_through >= 0.75 and in_cnt > 0 and out_cnt > 0):
        explanations.append(
            f"Rapid movement of received funds ({rapid_cnt} short-gap forwards, {pass_through:.1%} pass-through ratio)."
        )
    if temp_cycles > 0 or bool(g.get("is_suspicious_cycle", False)):
        explanations.append(
            f"Participation in suspicious transaction cycles ({temp_cycles} temporal cycle(s) detected)."
        )

    for ind in risk_result.get("suspicious_transaction_indicators", []):
        if ind not in explanations:
            explanations.append(ind)
    for ind in risk_result.get("graph_indicators_triggered", []):
        if ind not in explanations:
            explanations.append(ind)

    if not explanations:
        if int(features.get("total_transaction_count", 0) or 0) == 0:
            explanations.append("Account has no recorded transactions in the analysed window.")
        else:
            explanations.append(
                f"Account activity ({in_cnt} incoming, {out_cnt} outgoing transfers) remains within typical behavioural bounds."
            )

    return explanations


def explain_account_prediction(
    estimator: Any,
    feature_columns: List[str],
    account_features: Dict[str, Any],
    risk_result: Dict[str, Any],
    graph_indicators: Optional[Dict[str, Any]] = None,
    reference_means: Optional[Dict[str, float]] = None,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Produce SHAP-backed feature attributions and human-readable explanations."""
    row = {col: float(account_features.get(col, 0.0) or 0.0) for col in feature_columns}
    input_df = pd.DataFrame([row], columns=feature_columns)

    shap_vec = _extract_positive_shap_vector(estimator, input_df)
    if shap_vec is not None and len(shap_vec) == len(feature_columns):
        method = "SHAP TreeExplainer"
        attributions = shap_vec
    else:
        method = "Model Feature-Importance Attribution (Fallback)"
        attributions = _fallback_feature_attribution(estimator, feature_columns, row, reference_means)

    ranked_indices = np.argsort(np.abs(attributions))[::-1][:top_k]
    top_features: List[Dict[str, Any]] = []
    for idx in ranked_indices:
        col = feature_columns[int(idx)]
        impact = float(attributions[int(idx)])
        top_features.append({
            "feature": col,
            "label": FEATURE_HUMAN_LABELS.get(col, col.replace("_", " ")),
            "value": round(float(row[col]), 4),
            "attribution": round(impact, 6),
            "direction": "increases_risk" if impact >= 0 else "reduces_risk",
        })

    narrative = _build_narrative_explanations(account_features, graph_indicators, risk_result)

    return {
        "explanation_method": method,
        "important_contributing_features": top_features,
        "suspicious_transaction_indicators": risk_result.get("suspicious_transaction_indicators", []),
        "graph_indicators": risk_result.get("graph_indicators_triggered", []),
        "human_readable_explanations": narrative,
    }
