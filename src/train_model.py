import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# ==========================================
# 1. LOAD THE PROCESSED DATASET
# ==========================================
dataset = pd.read_csv(
    "data/processed/account_features.csv"
)

feature_columns = [
    "outgoing_count",
    "incoming_count",
    "total_sent",
    "total_received",
    "unique_receivers",
    "unique_senders",
    "avg_outgoing_amount",
    "avg_incoming_amount",
    "max_outgoing_amount",
    "max_incoming_amount",
    "total_transaction_count",
    "total_transaction_value",
    "net_flow",
    "pass_through_ratio",
    "incoming_outgoing_count_ratio"
]

X = dataset[feature_columns]
y = dataset["isFraud"]

print("DATASET SHAPE:")
print(dataset.shape)

print("\nFEATURE MATRIX SHAPE:")
print(X.shape)

print("\nTARGET DISTRIBUTION:")
print(y.value_counts().sort_index())


# ==========================================
# 2. CREATE TRAINING, VALIDATION AND TEST SETS
# ==========================================

# First, reserve 20% for final testing.

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Split the remaining 80% into:
# 75% training and 25% validation.
#
# Overall proportions:
# Training   = 60%
# Validation = 20%
# Testing    = 20%

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    random_state=42,
    stratify=y_train_val
)

print("\nDATA SPLIT SIZES")

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

print("\nTRAINING LABEL DISTRIBUTION:")
print(y_train.value_counts().sort_index())

print("\nVALIDATION LABEL DISTRIBUTION:")
print(y_val.value_counts().sort_index())

print("\nTEST LABEL DISTRIBUTION:")
print(y_test.value_counts().sort_index())


# ==========================================
# 3. TRAIN RANDOM FOREST
# ==========================================

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

print("\nRANDOM FOREST TRAINING COMPLETED!")


# ==========================================
# 4. SELECT THRESHOLD USING VALIDATION DATA
# ==========================================

validation_probabilities = rf_model.predict_proba(
    X_val
)[:, 1]

thresholds = [
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70
]

results = []

print("\nVALIDATION THRESHOLD COMPARISON")

for threshold in thresholds:

    validation_predictions = (
        validation_probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_val,
        validation_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        validation_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        validation_predictions,
        zero_division=0
    )

    results.append({
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    })

    print(
        f"Threshold: {threshold:.2f} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | "
        f"F1-score: {f1:.4f}"
    )


# ==========================================
# 5. SELECT THE BEST VALIDATION THRESHOLD
# ==========================================

results_df = pd.DataFrame(results)

best_row = results_df.loc[
    results_df["f1_score"].idxmax()
]

best_threshold = float(best_row["threshold"])

print("\nSELECTED THRESHOLD:")
print(best_threshold)

print("\nBEST VALIDATION METRICS:")
print(best_row)


# ==========================================
# 6. FINAL RANDOM FOREST TEST EVALUATION
# ==========================================

# The test set is used only after threshold selection.

test_probabilities = rf_model.predict_proba(
    X_test
)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

print("\nFINAL RANDOM FOREST TEST RESULTS")

print(
    "Accuracy:",
    round(accuracy_score(y_test, test_predictions), 4)
)

print("\nCLASSIFICATION REPORT:")
print(
    classification_report(
        y_test,
        test_predictions,
        zero_division=0
    )
)

print("\nCONFUSION MATRIX:")
print(
    confusion_matrix(
        y_test,
        test_predictions
    )
)


# ==========================================
# 7. RANDOM FOREST FEATURE IMPORTANCE
# ==========================================

feature_importance = pd.DataFrame({
    "feature": feature_columns,
    "importance": rf_model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="importance",
    ascending=False
)

print("\nRANDOM FOREST FEATURE IMPORTANCE:")
print(feature_importance.to_string(index=False))


# ==========================================
# 8. TRAIN SCALED LOGISTIC REGRESSION
# ==========================================

lr_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    )
)

# Train using ONLY the training data.
# The scaler learns its scaling parameters from X_train.
lr_model.fit(X_train, y_train)

print("\nLOGISTIC REGRESSION TRAINING COMPLETED!")

# ==========================================
# 9. SELECT THRESHOLD USING VALIDATION DATA
# ==========================================

lr_validation_probabilities = lr_model.predict_proba(
    X_val
)[:, 1]

lr_results = []

print("\nLOGISTIC REGRESSION VALIDATION THRESHOLD COMPARISON")

for threshold in thresholds:

    lr_validation_predictions = (
        lr_validation_probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_val,
        lr_validation_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        lr_validation_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        lr_validation_predictions,
        zero_division=0
    )

    lr_results.append({
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    })

    print(
        f"Threshold: {threshold:.2f} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | "
        f"F1-score: {f1:.4f}"
    )

# ==========================================
# 10. SELECT BEST VALIDATION THRESHOLD
# ==========================================

lr_results_df = pd.DataFrame(lr_results)

best_lr_row = lr_results_df.loc[
    lr_results_df["f1_score"].idxmax()
]

best_lr_threshold = float(best_lr_row["threshold"])

print("\nSELECTED LOGISTIC REGRESSION THRESHOLD:")
print(best_lr_threshold)

print("\nBEST LOGISTIC REGRESSION VALIDATION METRICS:")
print(best_lr_row)

# ==========================================
# 11. FINAL LOGISTIC REGRESSION TEST EVALUATION
# ==========================================

# Evaluate on the untouched test set only after
# selecting the threshold using validation data.

lr_test_probabilities = lr_model.predict_proba(
    X_test
)[:, 1]

lr_test_predictions = (
    lr_test_probabilities >= best_lr_threshold
).astype(int)

print("\nFINAL LOGISTIC REGRESSION TEST RESULTS")

print(
    "Selected threshold:",
    best_lr_threshold
)

print(
    "Accuracy:",
    round(
        accuracy_score(y_test, lr_test_predictions),
        4
    )
)

print("\nCLASSIFICATION REPORT:")

print(
    classification_report(
        y_test,
        lr_test_predictions,
        zero_division=0
    )
)

print("\nCONFUSION MATRIX:")

print(
    confusion_matrix(
        y_test,
        lr_test_predictions
    )
)


# ==========================================
# 12. SAVE TRAINED MODELS AND THRESHOLDS
# ==========================================

# Create models folder if it does not exist
os.makedirs("models", exist_ok=True)

# Save Random Forest model and its threshold
joblib.dump(
    {
        "model": rf_model,
        "threshold": best_threshold,
        "features": feature_columns
    },
    "models/random_forest_model.pkl"
)

# Save Logistic Regression model and its threshold
joblib.dump(
    {
        "model": lr_model,
        "threshold": best_lr_threshold,
        "features": feature_columns
    },
    "models/logistic_regression_model.pkl"
)

print("\nMODELS SAVED SUCCESSFULLY!")

print("Random Forest: models/random_forest_model.pkl")
print("Logistic Regression: models/logistic_regression_model.pkl")

print("\nPIPELINE COMPLETED SUCCESSFULLY!")


import json

threshold_data = {
    "random_forest": best_threshold,
    "logistic_regression": best_lr_threshold
}

with open("models/thresholds.json", "w") as file:
    json.dump(threshold_data, file, indent=4)

print("Prediction thresholds saved successfully!")
