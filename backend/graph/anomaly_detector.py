"""
Context-Aware Anomaly Detection and Risk Scoring Module for Money Mule Detection.

This module combines:
1. Unsupervised Machine Learning (Isolation Forest) on multidimensional graph & behavioral features.
2. Behavioral Profiling & Deviation Analysis (robust z-score / MAD, velocity, pass-through).
3. Topological Graph Pattern Signals (cycles, fan-in, fan-out, multi-hop chains).
4. Multi-Factor Contextual Risk Scoring with Configurable Thresholds.

Academic & Regulatory Compliance:
- Risk scores represent an *investigative prioritization index* (0.0 to 1.0), NOT a confirmed fraud probability.
- Clearly distinguishes LOW, MEDIUM, HIGH, and CRITICAL risk levels using configurable thresholds.
- Investigative statuses strictly align with the configured risk tiers.
- Protects legitimate merchants, victims, and customers receiving one-time unusual payments from false positives.
- Accounts are categorized as 'Flagged for investigation', 'Under observation',
  'Normal activity (unusual one-time event)', or 'Normal activity'.
"""

from typing import Any, Dict, List, Optional, Set, Union
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
import networkx as nx

from .graph_features import extract_account_features
from .behavioral_features import evaluate_behavioral_deviations


# Base numeric feature set used for anomaly detection
DEFAULT_FEATURE_COLS = [
    "incoming_tx_count",
    "outgoing_tx_count",
    "total_incoming_amount",
    "total_outgoing_amount",
    "unique_senders",
    "unique_receivers",
    "total_tx_count",
    "net_flow",
    "pass_through_ratio",
    "turnover_ratio",
]

# Extended features when behavioral profile is provided
BEHAVIORAL_FEATURE_COLS = DEFAULT_FEATURE_COLS + [
    "incoming_mad_zscore",
    "outgoing_mad_zscore",
    "frequency_ratio",
    "sender_increase",
    "pass_through_increase",
]

# Standard configurable risk thresholds
DEFAULT_RISK_THRESHOLDS = {
    "low_max": 0.35,      # [0.00, 0.35) -> LOW
    "medium_max": 0.65,   # [0.35, 0.65) -> MEDIUM
    "high_max": 0.85,     # [0.65, 0.85) -> HIGH
                          # [0.85, 1.00] -> CRITICAL
}

MERCHANT_KEYWORDS = {
    "merchant", "groceries", "store", "shop", "supermarket",
    "retail", "utility", "market", "pharmacy", "restaurant",
    "cafe", "billing", "telecom", "mart"
}


class AnomalyDetector:
    """
    Context-Aware Anomaly Detector combining Isolation Forest,
    Behavioral Profiling, and Topological Graph Pattern verification.
    """

    def __init__(
        self,
        contamination: Union[float, str] = 0.1,
        random_state: int = 42,
        n_estimators: int = 100,
        feature_cols: Optional[List[str]] = None,
        risk_thresholds: Optional[Dict[str, float]] = None,
    ):
        """
        Parameters:
        -----------
        contamination : float or 'auto', default 0.1
            The expected proportion of outliers in the data set.
        random_state : int, default 42
            Random seed for deterministic, reproducible results.
        n_estimators : int, default 100
            The number of base estimators in the ensemble.
        feature_cols : Optional[List[str]], default None
            List of feature column names to train on.
        risk_thresholds : Optional[Dict[str, float]], default None
            Thresholds defining LOW, MEDIUM, HIGH, and CRITICAL risk tiers.
        """
        self.contamination = contamination
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.feature_cols = feature_cols
        self.risk_thresholds = (risk_thresholds or DEFAULT_RISK_THRESHOLDS).copy()
        self.model: Optional[IsolationForest] = None
        self.feature_means_: Dict[str, float] = {}
        self.feature_stds_: Dict[str, float] = {}

    def get_risk_level(self, score: float) -> str:
        """
        Classify risk score into configured risk tiers: LOW, MEDIUM, HIGH, CRITICAL.
        """
        low_max = self.risk_thresholds.get("low_max", 0.35)
        medium_max = self.risk_thresholds.get("medium_max", 0.65)
        high_max = self.risk_thresholds.get("high_max", 0.85)

        if score < low_max:
            return "LOW"
        elif score < medium_max:
            return "MEDIUM"
        elif score < high_max:
            return "HIGH"
        else:
            return "CRITICAL"

    def fit_predict(
        self,
        features_or_graph: Union[pd.DataFrame, Dict[str, Dict], nx.MultiDiGraph, nx.DiGraph],
        historical_profiles: Optional[Dict[str, Dict[str, Any]]] = None,
        graph_patterns: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Fit Isolation Forest and evaluate multi-factor context-aware risk scores.

        Parameters:
        -----------
        features_or_graph : pd.DataFrame, Dict, or nx.MultiDiGraph
            Extracted account features or transaction graph.
        historical_profiles : Optional[Dict[str, Dict[str, Any]]], default None
            Historical baseline metrics for accounts from compute_historical_profiles.
        graph_patterns : Optional[Dict[str, Any]], default None
            Detected topological patterns from detect_all_patterns (cycles, chains, fan-in/out).

        Returns:
        --------
        Dict[str, Any]:
            Structured analysis output with per-account component breakdowns and summaries.
        """
        # Step 1: Extract or convert to base graph features DataFrame
        if isinstance(features_or_graph, (nx.MultiDiGraph, nx.DiGraph)):
            graph = features_or_graph
            df_base = extract_account_features(graph, as_dataframe=True)
        elif isinstance(features_or_graph, pd.DataFrame):
            graph = None
            df_base = features_or_graph.copy()
        elif isinstance(features_or_graph, dict):
            graph = None
            df_base = pd.DataFrame.from_dict(features_or_graph, orient="index")
            df_base.index.name = "account_id"
        else:
            raise TypeError("Expected a DataFrame, dict, or NetworkX graph.")

        if df_base.empty:
            return {
                "accounts": [],
                "summary": {
                    "total_analyzed": 0,
                    "flagged_count": 0,
                    "flagged_accounts": [],
                    "message": "No accounts provided for analysis."
                }
            }

        # Step 2: Compute behavioral deviations
        if graph is not None:
            df_behav = evaluate_behavioral_deviations(graph, historical_profiles)
        else:
            df_behav = evaluate_behavioral_deviations(df_base, historical_profiles)

        if not df_behav.empty:
            df_combined = df_base.join(df_behav, lsuffix="", rsuffix="_behav", how="left")
        else:
            df_combined = df_base.copy()

        # Step 3: Prepare feature matrix for Isolation Forest
        chosen_cols = self.feature_cols
        if chosen_cols is None:
            chosen_cols = BEHAVIORAL_FEATURE_COLS if historical_profiles else DEFAULT_FEATURE_COLS

        available_cols = [c for c in chosen_cols if c in df_combined.columns]
        if not available_cols:
            available_cols = [c for c in DEFAULT_FEATURE_COLS if c in df_combined.columns]

        if not available_cols:
            raise ValueError("No valid numeric feature columns found for anomaly detection.")

        X = df_combined[available_cols].fillna(0.0).copy()
        account_ids = [str(acc) for acc in df_combined.index]
        n_samples = len(df_combined)

        self.feature_means_ = X.mean().to_dict()
        self.feature_stds_ = X.std(ddof=0).to_dict()

        # Step 4: Handle very small datasets gracefully (< 3 accounts)
        if n_samples < 3:
            results = []
            for acc in account_ids:
                row_dict = df_combined.loc[acc].to_dict() if acc in df_combined.index else {}
                results.append({
                    "account_id": acc,
                    "final_risk_score": 0.0,
                    "risk_score": 0.0,
                    "risk_level": "LOW",
                    "status": "Insufficient population data for anomaly scoring",
                    "is_flagged": False,
                    "components": {
                        "ml_anomaly": {"is_anomaly": False, "raw_score": 0.0, "normalized_score": 0.0},
                        "behavioral_deviation": {"risk_score": 0.0, "is_one_time_spike": False, "has_sufficient_history": False},
                        "graph_patterns": {"risk_score": 0.0, "patterns_detected": [], "suspicious_patterns": [], "account_role": "unknown"},
                        "investigation": {"final_risk_score": 0.0, "risk_level": "LOW", "is_flagged": False, "recommended_action": "Gather more transaction data"}
                    },
                    "reasons": ["Dataset contains fewer than 3 accounts; statistical outlier modeling requires more data."],
                    "features": {k: float(v) for k, v in row_dict.items() if isinstance(v, (int, float, np.number))}
                })
            return {
                "accounts": results,
                "summary": {
                    "total_analyzed": n_samples,
                    "flagged_count": 0,
                    "flagged_accounts": [],
                    "message": "Dataset too small for anomaly detection (requires >= 3 accounts)."
                }
            }

        # Step 5: Fit Isolation Forest
        actual_contamination = self.contamination
        if isinstance(actual_contamination, float) and (actual_contamination * n_samples < 1):
            actual_contamination = "auto"

        self.model = IsolationForest(
            contamination=actual_contamination,
            random_state=self.random_state,
            n_estimators=self.n_estimators
        )
        self.model.fit(X)

        preds = self.model.predict(X)
        raw_scores = self.model.score_samples(X)

        min_s = float(raw_scores.min())
        max_s = float(raw_scores.max())
        if max_s > min_s:
            ml_normalized = [(max_s - s) / (max_s - min_s) for s in raw_scores]
        else:
            ml_normalized = [0.0] * n_samples

        # Step 6: Parse Graph Pattern signals with role awareness
        pattern_data = graph_patterns or {}
        pattern_summary = pattern_data.get("summary", {})

        cycle_accounts = set()
        chain_mules = set()
        suspicious_fan_in_targets = set()
        suspicious_fan_out_sources = set()

        for c in pattern_data.get("cycles", []):
            cycle_accounts.update(c.get("accounts_involved", []))

        for ch in pattern_data.get("chains", []):
            chain_mules.update(ch.get("intermediate_mules", []))

        for fi in pattern_data.get("fan_in", []):
            if fi.get("is_suspicious", True):
                suspicious_fan_in_targets.add(fi.get("target_account", ""))

        for fo in pattern_data.get("fan_out", []):
            if fo.get("is_suspicious", True):
                suspicious_fan_out_sources.add(fo.get("source_account", ""))

        # Distinguish merchant accounts and victim senders
        merchant_accounts = set(pattern_summary.get("merchant_accounts", []))
        victim_senders = set(pattern_summary.get("victim_senders", []))

        account_results: List[Dict[str, Any]] = []
        flagged_list: List[str] = []

        # Step 7: Multi-factor risk calculation and explainability per account
        for i, acc in enumerate(account_ids):
            row_features = df_combined.iloc[i].to_dict()
            is_ml_outlier = bool(preds[i] == -1)
            ml_score = round(float(ml_normalized[i]), 4)
            raw_score = round(float(raw_scores[i]), 4)

            # Behavioral Features
            has_history = bool(row_features.get("has_sufficient_history", False))
            history_status = str(row_features.get("history_status", "ESTABLISHED_BASELINE" if has_history else "INSUFFICIENT_HISTORY"))
            is_one_time_spike = bool(row_features.get("is_one_time_spike", False))
            is_repeated_mule = bool(row_features.get("is_repeated_mule_pattern", False))
            is_surge = bool(row_features.get("is_activity_surge", False))

            curr_pass_through = float(row_features.get("pass_through_ratio", 0.0))
            if curr_pass_through == 0.0:
                curr_pass_through = float(row_features.get("current_pass_through_ratio", 0.0))

            u_senders = int(row_features.get("unique_senders", row_features.get("current_unique_senders", 0)))
            u_receivers = int(row_features.get("unique_receivers", row_features.get("current_unique_receivers", 0)))
            turnover = float(row_features.get("turnover_ratio", 0.0))
            total_in = float(row_features.get("total_incoming_amount", 0.0))

            # Merchant check
            acc_str_lower = acc.lower()
            is_merchant = (
                acc in merchant_accounts or
                any(kw in acc_str_lower for kw in MERCHANT_KEYWORDS) or
                (has_history and u_senders >= 3 and curr_pass_through <= 0.25 and (total_in / max(1, u_senders)) <= 1000.0)
            )

            # Determine Account Role
            if is_merchant:
                account_role = "merchant_retailer"
            elif acc in chain_mules:
                account_role = "intermediate_transit_mule"
            elif acc in suspicious_fan_in_targets:
                account_role = "collection_mule"
            elif acc in suspicious_fan_out_sources:
                account_role = "dispersion_mule"
            elif acc in cycle_accounts:
                account_role = "circular_layering_account"
            elif acc in victim_senders and u_receivers <= 1 and curr_pass_through == 0.0:
                account_role = "victim_or_customer_sender"
            else:
                account_role = "individual_account"

            # --- Behavioral Risk Component (0.0 to 1.0) ---
            behav_score = 0.0
            if not is_merchant and account_role != "victim_or_customer_sender":
                if 0.75 <= curr_pass_through <= 1.25 and (u_senders >= 1 or u_receivers >= 1):
                    behav_score += 0.35  # Transit pass-through
                if u_senders >= 3:
                    behav_score += 0.25  # Multiple senders aggregation
                if u_receivers >= 3:
                    behav_score += 0.25  # Dispersion
                if is_surge:
                    behav_score += 0.20  # Velocity burst
                if is_repeated_mule:
                    behav_score += 0.25  # Smurfing or repeated pass-through pattern
                if turnover >= 0.85 and (u_senders + u_receivers) >= 2:
                    behav_score += 0.15  # Zero retention turnover

            behav_score = min(1.0, round(behav_score, 4))

            # --- Graph Pattern Risk Component (0.0 to 1.0) ---
            detected_patterns_for_acc: List[str] = []
            suspicious_patterns_for_acc: List[str] = []
            pattern_score = 0.0

            if acc in cycle_accounts:
                pattern_score += 0.40
                detected_patterns_for_acc.append("cycle")
                suspicious_patterns_for_acc.append("cycle")
            if acc in chain_mules:
                pattern_score += 0.40
                detected_patterns_for_acc.append("chain_intermediate_mule")
                suspicious_patterns_for_acc.append("chain_intermediate_mule")
            if acc in suspicious_fan_in_targets:
                pattern_score += 0.35
                detected_patterns_for_acc.append("fan_in_aggregator")
                suspicious_patterns_for_acc.append("fan_in_aggregator")
            elif is_merchant and u_senders >= 3:
                # Ordinary collection: recorded in patterns but not scored as suspicious
                detected_patterns_for_acc.append("fan_in_merchant_collection")
            if acc in suspicious_fan_out_sources:
                pattern_score += 0.30
                detected_patterns_for_acc.append("fan_out_distributor")
                suspicious_patterns_for_acc.append("fan_out_distributor")

            pattern_score = min(1.0, round(pattern_score, 4))

            # --- Composite Risk Score Calculation ---
            if graph_patterns is None:
                raw_composite = (0.50 * ml_score) + (0.50 * behav_score)
            else:
                raw_composite = (0.35 * ml_score) + (0.35 * behav_score) + (0.30 * pattern_score)

            reasons: List[str] = []

            # CASE 1: Merchant Account (Ordinary commercial sales)
            if is_merchant:
                final_risk_score = min(0.20, round(raw_composite * 0.20, 4))
                reasons.append(
                    "Account identified as a commercial merchant receiving customer payments "
                    "without rapid onward pass-through. Normal retail commercial activity."
                )

            # CASE 2: Victim or innocent sender
            elif account_role == "victim_or_customer_sender":
                final_risk_score = min(0.20, round(raw_composite * 0.20, 4))
                reasons.append(
                    "Account participated as an originating payer/customer in transaction flow; "
                    "not exhibiting money mule pass-through or aggregation behavior."
                )

            # CASE 3: Genuine customer with a one-time unusual large transaction
            elif is_one_time_spike and pattern_score == 0.0 and curr_pass_through <= 0.5:
                # Dampen final risk score: large transaction alone must NOT cause a high risk score
                final_risk_score = min(0.30, round(raw_composite * 0.30, 4))

                median_in = row_features.get("history_median_incoming_amount", 0.0)
                curr_in = row_features.get("current_max_incoming_amount", row_features.get("total_incoming_amount", 0.0))
                reasons.append(
                    f"Unusual incoming amount compared with account history (${curr_in:,.2f} vs historical median ${median_in:,.2f}), "
                    "but funds were retained without rapid forwarding, counterparty dispersion, or circular patterns. "
                    "Consistent with a legitimate one-time transaction (e.g., bonus, gift, or refund)."
                )

            # CASE 4: Clear money mule indicators
            elif (
                (curr_pass_through >= 0.75 and (u_senders >= 2 or u_receivers >= 2 or total_in >= 5000.0))
                or (pattern_score >= 0.35)
                or (is_repeated_mule and not is_merchant)
            ):
                final_risk_score = max(round(raw_composite, 4), 0.85)
                final_risk_score = min(0.99, final_risk_score)

                if curr_pass_through >= 0.75:
                    pct = int(curr_pass_through * 100) if curr_pass_through <= 1.0 else 100
                    reasons.append(
                        f"Most received funds transferred shortly after receipt ({pct}% pass-through ratio, "
                        "retaining negligible balance)."
                    )
                if u_senders >= 3:
                    reasons.append(f"Multiple unrelated incoming accounts ({u_senders} unique senders funneling funds).")
                elif u_senders >= 2:
                    reasons.append(f"Funds aggregated from multiple senders ({u_senders} unique incoming accounts).")

                if u_receivers >= 3:
                    reasons.append(f"Funds dispersed to multiple destination accounts ({u_receivers} unique receivers).")

                if is_surge:
                    freq_ratio = row_features.get("frequency_ratio", 1.0)
                    reasons.append(f"Transaction frequency significantly increased ({freq_ratio:.1f}x historical velocity).")

                if suspicious_patterns_for_acc:
                    p_str = ", ".join(suspicious_patterns_for_acc)
                    reasons.append(f"Structural topology matches money laundering patterns: {p_str}.")

            # CASE 5: Account with insufficient historical data
            elif not has_history:
                final_risk_score = round(raw_composite, 4)
                # Keep score proportionate; if no suspicious patterns, do not flag
                if pattern_score == 0.0 and behav_score < 0.40:
                    final_risk_score = min(final_risk_score, 0.40)
                reasons.append(
                    "Account has limited historical baseline. Evaluated strictly on structural "
                    "and network features without historical penalty."
                )

            # CASE 6: Standard normal activity
            else:
                final_risk_score = round(raw_composite, 4)
                if has_history and behav_score == 0.0 and pattern_score == 0.0 and not is_surge:
                    # Account transacted completely within established historical baseline
                    final_risk_score = min(final_risk_score, 0.25)
                    reasons.append("No significant deviation from historical behavior or network norms.")
                elif final_risk_score < self.risk_thresholds.get("low_max", 0.35):
                    reasons.append("No significant deviation from historical behavior or network norms.")
                else:
                    reasons.append("Multi-dimensional graph and volume metrics deviate moderately from normal cluster.")

            # Map final_risk_score to consistent risk level and status using configured thresholds
            risk_level = self.get_risk_level(final_risk_score)

            if risk_level == "LOW":
                is_flagged = False
                if is_one_time_spike and curr_pass_through <= 0.5:
                    status = "Normal activity (unusual one-time event)"
                else:
                    status = "Normal activity"
                recommended_action = "No action required"
            elif risk_level == "MEDIUM":
                is_flagged = False
                status = "Under observation"
                recommended_action = "Monitor transaction velocity and counterparties"
            else:  # HIGH or CRITICAL
                is_flagged = True
                status = "Flagged for investigation"
                recommended_action = "Initiate compliance investigation / manual review"

            if is_flagged:
                flagged_list.append(acc)

            account_results.append({
                "account_id": acc,
                "final_risk_score": final_risk_score,
                "risk_score": final_risk_score,  # Preserves backward compatibility
                "risk_level": risk_level,        # LOW, MEDIUM, HIGH, CRITICAL
                "status": status,
                "is_flagged": is_flagged,
                "components": {
                    "ml_anomaly": {
                        "is_anomaly": is_ml_outlier,
                        "raw_score": raw_score,
                        "normalized_score": ml_score
                    },
                    "behavioral_deviation": {
                        "risk_score": behav_score,
                        "is_one_time_spike": is_one_time_spike,
                        "is_repeated_mule_pattern": is_repeated_mule,
                        "is_activity_surge": is_surge,
                        "pass_through_ratio": curr_pass_through,
                        "has_sufficient_history": has_history,
                        "history_status": history_status,
                    },
                    "graph_patterns": {
                        "risk_score": pattern_score,
                        "patterns_detected": detected_patterns_for_acc,
                        "suspicious_patterns": suspicious_patterns_for_acc,
                        "account_role": account_role,
                    },
                    "investigation": {
                        "final_risk_score": final_risk_score,
                        "risk_level": risk_level,
                        "is_flagged": is_flagged,
                        "recommended_action": recommended_action,
                    }
                },
                "reasons": reasons,
                "features": {k: round(float(v), 2) for k, v in row_features.items() if isinstance(v, (int, float, np.number))}
            })

        # Sort accounts by final risk score descending
        account_results.sort(key=lambda x: x["final_risk_score"], reverse=True)

        return {
            "accounts": account_results,
            "summary": {
                "total_analyzed": n_samples,
                "flagged_count": len(flagged_list),
                "flagged_accounts": sorted(flagged_list),
                "highest_risk_account": account_results[0]["account_id"] if account_results else None,
                "risk_thresholds": self.risk_thresholds,
                "compliance_notice": (
                    "Notice: The final risk score represents an investigative triage prioritization index (0.0 to 1.0) "
                    "and does not represent a confirmed legal fraud probability."
                ),
                "message": (
                    f"Analyzed {n_samples} accounts. Flagged {len(flagged_list)} "
                    "account(s) for further investigation based on multi-factor analysis."
                )
            }
        }


def detect_anomalies(
    features_or_graph: Union[pd.DataFrame, Dict[str, Dict], nx.MultiDiGraph, nx.DiGraph],
    contamination: Union[float, str] = 0.1,
    random_state: int = 42,
    n_estimators: int = 100,
    historical_profiles: Optional[Dict[str, Dict[str, Any]]] = None,
    graph_patterns: Optional[Dict[str, Any]] = None,
    risk_thresholds: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Convenience wrapper function to run Context-Aware Anomaly Detection
    and multi-factor risk scoring on a transaction graph or feature set.
    """
    detector = AnomalyDetector(
        contamination=contamination,
        random_state=random_state,
        n_estimators=n_estimators,
        risk_thresholds=risk_thresholds,
    )
    return detector.fit_predict(
        features_or_graph=features_or_graph,
        historical_profiles=historical_profiles,
        graph_patterns=graph_patterns
    )
