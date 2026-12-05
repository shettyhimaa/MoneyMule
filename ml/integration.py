"""FastAPI-compatible ML integration service adapter for MoneyMule."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from ml.pipeline import MoneyMulePipeline, _normalize_account_key
from ml.predict import MODEL_FILE_MAP, MODELS_DIR
from ml.risk_features import extract_account_features
from src.feature_engineering import FEATURE_COLUMNS

_DEFAULT_PIPELINE: Optional[MoneyMulePipeline] = None
_EXCLUDED_API_KEYS = {"isFraud", "fraudStep", "init_balance", "nodeid"}


def _sanitize_feature_dict(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Strip internal target/leakage fields and return clean numeric feature values."""
    clean: Dict[str, Any] = {}
    for k, v in raw.items():
        if k in _EXCLUDED_API_KEYS:
            continue
        if k in FEATURE_COLUMNS or isinstance(v, (int, float)) or v is None:
            clean[k] = None if v is None else (int(v) if isinstance(v, bool) else float(v)) if isinstance(v, (int, float)) else v
    return clean


def _get_pipeline(model_name: str = "best") -> MoneyMulePipeline:
    global _DEFAULT_PIPELINE
    if _DEFAULT_PIPELINE is None or _DEFAULT_PIPELINE.model_name != model_name:
        _DEFAULT_PIPELINE = MoneyMulePipeline(model_name=model_name)
    return _DEFAULT_PIPELINE


def get_pipeline_health() -> Dict[str, Any]:
    """Return availability of trained ML models and processed feature datasets."""
    available_models = {
        name: (MODELS_DIR / filename).exists()
        for name, filename in MODEL_FILE_MAP.items()
    }
    pipeline = _get_pipeline()
    return {
        "models_available": available_models,
        "processed_features_ready": pipeline.features_path.exists(),
        "graph_indicators_ready": pipeline.graph_path.exists(),
    }


def get_account_features_payload(
    account_id: str,
    transactions: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Return behavioural features in the format expected by `/accounts/{id}/features`."""
    if transactions is not None:
        features = _sanitize_feature_dict(extract_account_features(transactions, account_id))
    else:
        pipeline = _get_pipeline()
        pipeline._load_tables()
        key = _normalize_account_key(account_id)
        if pipeline._features_df is None or key not in pipeline._features_df.index:
            raise KeyError(f"Account '{account_id}' not found.")
        features = _sanitize_feature_dict(pipeline._features_df.loc[key].to_dict())

    min_gap = features.get("minimum_time_gap_minutes")
    rapid_flag = (
        (min_gap is not None and float(min_gap) <= 5.0)
        or int(features.get("rapid_movement_count", 0) or 0) >= 2
    )
    return {
        "account_id": str(account_id),
        "features": features,
        "rapid_transaction_indicator": bool(rapid_flag),
        "indicator_note": (
            "Short transaction gaps and rapid forwarding are behavioural indicators "
            "for review, not proof of fraud."
        ),
    }


def get_account_risk_payload(
    account_id: str,
    transactions: Optional[Sequence[Dict[str, Any]]] = None,
    model_name: str = "best",
) -> Dict[str, Any]:
    """
    Return FastAPI-compatible account risk assessment combining ML, graph,
    combined scoring, and SHAP/narrative explanations.
    """
    pipeline = _get_pipeline(model_name=model_name)
    assessment = pipeline.assess_account(account_id=account_id, transactions=transactions)

    raw_features = (
        extract_account_features(transactions, account_id)
        if transactions is not None
        else pipeline._features_df.loc[_normalize_account_key(account_id)].to_dict()
    )
    features = _sanitize_feature_dict(raw_features)

    return {
        "account_id": str(account_id),
        "risk_score": assessment["risk_assessment"]["final_risk_score"],
        "risk_category": assessment["risk_assessment"]["risk_category"],
        "investigation_status": assessment["risk_assessment"]["investigation_status"],
        "behavioural_features": features,
        "ml_prediction": assessment["ml_prediction"],
        "risk_components": assessment["risk_assessment"]["components"],
        "graph_indicators": assessment["graph_indicators"],
        "reasons": assessment["explanation"]["human_readable_explanations"],
        "important_contributing_features": assessment["explanation"]["important_contributing_features"],
        "explanation_method": assessment["explanation"]["explanation_method"],
        "disclaimer": assessment["risk_assessment"]["disclaimer"],
    }


def get_batch_risk_summary(
    account_ids: List[str],
    model_name: str = "best",
) -> List[Dict[str, Any]]:
    """Assess multiple accounts and return compact dashboard summaries."""
    pipeline = _get_pipeline(model_name=model_name)
    results = pipeline.assess_batch(account_ids)
    return [
        {
            "account_id": item["account_id"],
            "risk_score": item["risk_assessment"]["final_risk_score"],
            "risk_category": item["risk_assessment"]["risk_category"],
            "fraud_probability": item["ml_prediction"]["fraud_probability"],
            "top_reason": item["explanation"]["human_readable_explanations"][0],
        }
        for item in results
    ]
