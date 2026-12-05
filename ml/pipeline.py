"""Reusable end-to-end ML, graph, risk scoring, and XAI prediction pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from ml.explain import explain_account_prediction
from ml.predict import get_loaded_artifact, predict_account_risk
from ml.risk_features import extract_account_features
from ml.risk_scoring import compute_combined_risk_score, validate_scoring_on_dataframe

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "account_features.csv"
DEFAULT_GRAPH_PATH = PROJECT_ROOT / "data" / "processed" / "graph_indicators.csv"
DEFAULT_VAL_PREDS_PATH = PROJECT_ROOT / "data" / "processed" / "val_predictions.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"


def _normalize_account_key(account_id: Any) -> str:
    """Normalize numeric/float-cast IDs like 9996.0 -> '9996' cleanly."""
    if isinstance(account_id, (int, np.integer)):
        return str(int(account_id))
    if isinstance(account_id, (float, np.floating)) and np.isfinite(account_id) and float(account_id).is_integer():
        return str(int(account_id))
    text = str(account_id).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        return text[:-2]
    return text


class MoneyMulePipeline:
    """Reusable account-level money mule risk assessment & explanation pipeline."""

    def __init__(
        self,
        model_name: str = "best",
        features_path: Path | str = DEFAULT_FEATURES_PATH,
        graph_path: Path | str = DEFAULT_GRAPH_PATH,
    ):
        self.model_name = model_name
        self.features_path = Path(features_path)
        self.graph_path = Path(graph_path)
        self._features_df: Optional[pd.DataFrame] = None
        self._graph_df: Optional[pd.DataFrame] = None
        self._feature_means: Optional[Dict[str, float]] = None

    def _load_tables(self) -> None:
        if self._features_df is None and self.features_path.exists():
            df = pd.read_csv(self.features_path)
            df["_key"] = df["nodeid"].map(_normalize_account_key)
            self._features_df = df.set_index("_key")
            numeric_cols = self._features_df.select_dtypes(include=[np.number]).columns
            self._feature_means = self._features_df[numeric_cols].mean().to_dict()

        if self._graph_df is None and self.graph_path.exists():
            gdf = pd.read_csv(self.graph_path)
            gdf["_key"] = gdf["nodeid"].map(_normalize_account_key)
            self._graph_df = gdf.set_index("_key")

    def assess_account(
        self,
        account_id: Any,
        transactions: Optional[Sequence[Dict[str, Any]]] = None,
        graph_indicators: Optional[Dict[str, Any]] = None,
        top_k_features: int = 5,
    ) -> Dict[str, Any]:
        """
        Assess an account by ID using either stored dataset records or live transactions.

        Returns ML prediction, combined 0-100 risk score, risk category,
        graph indicators, SHAP feature attributions, and human-readable explanations.
        """
        if account_id is None or str(account_id).strip() == "":
            raise ValueError("account_id must be a non-empty identifier.")

        account_key = _normalize_account_key(account_id)
        estimator, threshold, req_features = get_loaded_artifact(self.model_name)

        self._load_tables()

        data_source = "live_transactions"
        resolved_graph: Dict[str, Any] = dict(graph_indicators) if graph_indicators else {}

        if transactions is not None:
            if not resolved_graph and self._graph_df is not None and account_key in self._graph_df.index:
                resolved_graph = self._graph_df.loc[account_key].to_dict()
            features = extract_account_features(
                transactions=transactions,
                account_id=account_key,
                graph_context=resolved_graph or None,
            )
            if not resolved_graph:
                resolved_graph = {
                    "in_degree": features.get("in_degree", 0),
                    "out_degree": features.get("out_degree", 0),
                    "connected_accounts": features.get("connected_accounts", 0),
                    "degree_centrality": features.get("degree_centrality", 0.0),
                    "temporal_cycle_count": features.get("temporal_cycle_count", 0),
                    "is_suspicious_fan_in": features.get("unique_senders", 0) >= 10 and features.get("pass_through_ratio", 0.0) >= 0.7,
                    "is_suspicious_fan_out": features.get("unique_receivers", 0) >= 10 and features.get("pass_through_ratio", 0.0) >= 0.7,
                    "is_suspicious_cycle": features.get("temporal_cycle_count", 0) > 0,
                    "is_rapid_mover": features.get("rapid_movement_count", 0) >= 2 and features.get("rapid_movement_ratio", 0.0) >= 0.4,
                }
        else:
            if self._features_df is None or account_key not in self._features_df.index:
                raise KeyError(
                    f"Account '{account_key}' not found in processed dataset and no transactions were supplied."
                )
            data_source = "processed_dataset"
            features = self._features_df.loc[account_key].to_dict()
            if not resolved_graph and self._graph_df is not None and account_key in self._graph_df.index:
                resolved_graph = self._graph_df.loc[account_key].to_dict()

        ml_pred = predict_account_risk(features, model_name=self.model_name)
        risk = compute_combined_risk_score(
            ml_probability=ml_pred["fraud_probability"],
            features=features,
            graph_indicators=resolved_graph,
        )
        explanation = explain_account_prediction(
            estimator=estimator,
            feature_columns=req_features,
            account_features=features,
            risk_result=risk,
            graph_indicators=resolved_graph,
            reference_means=self._feature_means,
            top_k=top_k_features,
        )

        return {
            "account_id": account_key,
            "data_source": data_source,
            "ml_prediction": {
                "model_used": ml_pred["model_used"],
                "fraud_probability": ml_pred["fraud_probability"],
                "threshold": threshold,
                "binary_prediction": ml_pred["prediction"],
                "ml_risk_status": ml_pred["risk_status"],
            },
            "risk_assessment": {
                "final_risk_score": risk["risk_score"],
                "risk_category": risk["risk_category"],
                "investigation_status": risk["investigation_status"],
                "weights": risk["weights"],
                "components": risk["components"],
                "disclaimer": risk["disclaimer"],
            },
            "graph_indicators": {
                k: (bool(v) if isinstance(v, (bool, np.bool_)) else (round(float(v), 6) if isinstance(v, (float, np.floating)) else int(v) if isinstance(v, (int, np.integer)) else v))
                for k, v in resolved_graph.items()
                if k in {
                    "in_degree",
                    "out_degree",
                    "connected_accounts",
                    "degree_centrality",
                    "temporal_cycle_count",
                    "rapid_movement_count",
                    "rapid_movement_ratio",
                    "is_suspicious_fan_in",
                    "is_suspicious_fan_out",
                    "is_suspicious_cycle",
                    "is_rapid_mover",
                    "suspicious_pattern_count",
                    "graph_risk_score",
                }
            },
            "explanation": explanation,
        }

    def assess_batch(
        self,
        account_ids: Iterable[Any],
        top_k_features: int = 5,
    ) -> List[Dict[str, Any]]:
        """Assess a collection of accounts present in the processed dataset."""
        return [self.assess_account(aid, top_k_features=top_k_features) for aid in account_ids]


def assess_account(
    account_id: Any,
    transactions: Optional[Sequence[Dict[str, Any]]] = None,
    model_name: str = "best",
) -> Dict[str, Any]:
    """Convenience function to assess a single account."""
    pipeline = MoneyMulePipeline(model_name=model_name)
    return pipeline.assess_account(account_id=account_id, transactions=transactions)


def run_batch_assessment_and_validation() -> Dict[str, Any]:
    """Validate combined risk scoring on validation split and export sample assessments."""
    pipeline = MoneyMulePipeline(model_name="best")
    pipeline._load_tables()

    if pipeline._features_df is None or pipeline._graph_df is None:
        raise FileNotFoundError("Processed feature/graph datasets missing. Run feature_engineering first.")

    features_df = pipeline._features_df.reset_index(drop=True)
    graph_df = pipeline._graph_df.reset_index(drop=True)

    # Validation calibration check using held-out validation probabilities
    val_summary: Dict[str, Any] = {}
    if DEFAULT_VAL_PREDS_PATH.exists():
        val_df = pd.read_csv(DEFAULT_VAL_PREDS_PATH)
        merged_val = val_df.merge(features_df, on="nodeid", how="left")
        val_summary = validate_scoring_on_dataframe(
            features_df=merged_val,
            probabilities=merged_val["best_model_prob"].to_numpy(),
            y_true=merged_val["actual_isFraud"],
            graph_df=graph_df,
        )
        with open(REPORTS_DIR / "risk_scoring_validation.json", "w", encoding="utf-8") as f:
            json.dump(val_summary, f, indent=2)

    # Score all accounts efficiently using vectorized model probabilities + risk scoring
    estimator, _, req_features = get_loaded_artifact("best")
    all_probs = estimator.predict_proba(features_df[req_features])[:, 1]

    graph_lookup = graph_df.set_index("nodeid").to_dict(orient="index")
    node_ids_list = features_df["nodeid"].tolist()
    feature_records = features_df.to_dict(orient="records")
    assessment_rows: List[Dict[str, Any]] = []
    for nid, row_dict, prob_raw in zip(node_ids_list, feature_records, all_probs):
        prob = float(prob_raw)
        g_ctx = graph_lookup.get(nid, {})
        risk = compute_combined_risk_score(prob, row_dict, g_ctx)
        assessment_rows.append({
            "nodeid": nid,
            "ml_probability": round(prob, 4),
            "final_risk_score": risk["risk_score"],
            "risk_category": risk["risk_category"],
            "investigation_status": risk["investigation_status"],
            "suspicious_pattern_count": int(g_ctx.get("suspicious_pattern_count", 0)),
        })

    assess_df = pd.DataFrame(assessment_rows)
    out_csv = PROJECT_ROOT / "data" / "processed" / "account_risk_assessments.csv"
    assess_df.to_csv(out_csv, index=False)

    # Export detailed explained assessments for top-5 highest risk + 3 low-risk accounts
    top_ids = assess_df.sort_values("final_risk_score", ascending=False).head(5)["nodeid"].tolist()
    low_ids = assess_df.sort_values("final_risk_score", ascending=True).head(3)["nodeid"].tolist()
    detailed = pipeline.assess_batch(top_ids + low_ids)

    with open(REPORTS_DIR / "sample_account_assessments.json", "w", encoding="utf-8") as f:
        json.dump(detailed, f, indent=2)

    category_counts = assess_df["risk_category"].value_counts().to_dict()
    return {
        "total_accounts_assessed": int(len(assess_df)),
        "risk_category_distribution": category_counts,
        "validation_calibration": val_summary,
        "outputs": [
            str(out_csv),
            str(REPORTS_DIR / "sample_account_assessments.json"),
            str(REPORTS_DIR / "risk_scoring_validation.json"),
        ],
    }


if __name__ == "__main__":
    report = run_batch_assessment_and_validation()
    print("PIPELINE ASSESSMENT COMPLETED")
    print(json.dumps(report, indent=2))
