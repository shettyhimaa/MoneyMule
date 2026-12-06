"""Model loading and account-level ML prediction utilities for MoneyMule."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import pandas as pd

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_PATH = MODELS_DIR / "random_forest_model.pkl"

MODEL_FILE_MAP = {
    "random_forest": "random_forest_model.pkl",
    "decision_tree": "decision_tree_model.pkl",
    "xgboost": "xgboost_model.pkl",
    "best": "best_model.pkl",
}

# Module-level cache for backward compatibility with existing callers
model = None
threshold = None
feature_columns = None
_model_cache: Dict[str, Dict[str, Any]] = {}


def load_model(model_name: str = "random_forest", force_reload: bool = False) -> Dict[str, Any]:
    """Load and cache a trained model artifact by name."""
    global model, threshold, feature_columns

    if model_name not in MODEL_FILE_MAP:
        raise ValueError(
            f"Unsupported model '{model_name}'. Choose from: {sorted(MODEL_FILE_MAP.keys())}"
        )

    if not force_reload and model_name in _model_cache:
        return _model_cache[model_name]

    target_path = MODEL_PATH if model_name == "random_forest" else (MODELS_DIR / MODEL_FILE_MAP[model_name])
    if not target_path.exists():
        raise FileNotFoundError(
            f"Trained {model_name} model not found at {target_path}. Train the model first."
        )

    saved_data = joblib.load(target_path)
    _model_cache[model_name] = saved_data

    if model_name == "random_forest":
        model = saved_data["model"]
        threshold = float(saved_data["threshold"])
        feature_columns = list(saved_data["features"])

    return saved_data


def get_loaded_artifact(model_name: str = "best") -> Tuple[Any, float, List[str]]:
    """Return (estimator, threshold, feature_columns) for a named model, falling back to RF."""
    try:
        saved = load_model(model_name)
    except FileNotFoundError:
        saved = load_model("random_forest")
    return saved["model"], float(saved["threshold"]), list(saved["features"])


def predict_account_risk(
    account_features: Dict[str, Any],
    model_name: str = "random_forest",
) -> Dict[str, Any]:
    """Predict account fraud risk probability and binary classification."""
    if not isinstance(account_features, dict):
        raise ValueError("account_features must be a dictionary of feature values.")

    estimator, model_threshold, req_features = get_loaded_artifact(model_name)

    missing_features = [f for f in req_features if f not in account_features]
    if missing_features:
        raise ValueError(f"Missing features: {missing_features}")

    row = {}
    for col in req_features:
        val = account_features[col]
        row[col] = 0.0 if val is None else float(val)

    input_data = pd.DataFrame([row], columns=req_features)
    probability = float(estimator.predict_proba(input_data)[0][1])
    prediction = int(probability >= model_threshold)

    return {
        "model_used": model_name,
        "threshold": round(model_threshold, 4),
        "fraud_probability": round(probability, 4),
        "prediction": prediction,
        "risk_status": "Suspicious" if prediction == 1 else "Low Risk",
    }
