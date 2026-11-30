
import joblib
import pandas as pd
from pathlib import Path

# Path to the trained Random Forest model
MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "random_forest_model.pkl"
)

# Model variables
model = None
threshold = None
feature_columns = None


# Load the trained model only when required
def load_model():
    global model, threshold, feature_columns

    if model is None:

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                "Trained Random Forest model not found. "
                "Train the model first."
            )

        saved_data = joblib.load(MODEL_PATH)

        model = saved_data["model"]
        threshold = saved_data["threshold"]
        feature_columns = saved_data["features"]


# Predict account risk using Random Forest
def predict_account_risk(account_features):

    # Load model
    load_model()

    # Check for missing features
    missing_features = [
        feature for feature in feature_columns
        if feature not in account_features
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    # Convert input into DataFrame
    input_data = pd.DataFrame(
        [account_features],
        columns=feature_columns
    )

    # Get fraud probability
    probability = model.predict_proba(input_data)[0][1]

    # Apply saved threshold
    prediction = int(probability >= threshold)

    return {
        "fraud_probability": round(float(probability), 4),
        "prediction": prediction,
        "risk_status": (
            "Suspicious" if prediction == 1 else "Low Risk"
        )
    }
