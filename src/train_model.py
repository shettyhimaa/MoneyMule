"""Train, tune, evaluate, and compare Random Forest, Decision Tree, and XGBoost models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from src.feature_engineering import FEATURE_COLUMNS

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:  # pragma: no cover
    XGBClassifier = None
    XGBOOST_AVAILABLE = False

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "account_features.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
RANDOM_SEED = 42


def select_validation_threshold(
    y_val: pd.Series,
    val_probs: np.ndarray,
    thresholds: List[float] | None = None,
) -> Tuple[float, Dict[str, Any], List[Dict[str, Any]]]:
    """Select the classification threshold maximizing validation F1-score."""
    grid = thresholds or [round(x, 2) for x in np.arange(0.10, 0.91, 0.05)]
    sweep: List[Dict[str, Any]] = []

    for thr in grid:
        preds = (val_probs >= thr).astype(int)
        sweep.append({
            "threshold": float(thr),
            "precision": float(precision_score(y_val, preds, zero_division=0)),
            "recall": float(recall_score(y_val, preds, zero_division=0)),
            "f1_score": float(f1_score(y_val, preds, zero_division=0)),
            "accuracy": float(accuracy_score(y_val, preds)),
        })

    best_entry = max(sweep, key=lambda item: (item["f1_score"], item["precision"]))
    return float(best_entry["threshold"]), best_entry, sweep


def evaluate_model_on_split(
    y_true: pd.Series,
    probs: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    """Compute classification metrics and confusion matrix for a probability array."""
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds)
    return {
        "threshold": float(threshold),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(y_true, preds, zero_division=0),
    }


def _save_visualizations(
    model_results: Dict[str, Dict[str, Any]],
    y_test: pd.Series,
    test_probs_map: Dict[str, np.ndarray],
    feature_importance_df: pd.DataFrame,
    figures_dir: Path,
) -> List[str]:
    """Generate model comparison, ROC curve, confusion matrix, and feature importance charts."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: List[str] = []

    names = list(model_results.keys())
    display_names = [model_results[k]["display_name"] for k in names]

    # 1. Grouped metric comparison chart
    metrics_to_plot = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    x = np.arange(len(metrics_to_plot))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for idx, key in enumerate(names):
        vals = [model_results[key]["test_metrics"][m] for m in metrics_to_plot]
        bars = ax.bar(x + (idx - (len(names) - 1) / 2) * width, vals, width, label=model_results[key]["display_name"])
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("MoneyMule Model Comparison on Held-Out Test Set")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    p1 = figures_dir / "model_comparison_metrics.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p1))

    # 2. ROC curves
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for key in names:
        fpr, tpr, _ = roc_curve(y_test, test_probs_map[key])
        auc_val = model_results[key]["test_metrics"]["roc_auc"]
        ax.plot(fpr, tpr, linewidth=2, label=f"{model_results[key]['display_name']} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves on Held-Out Test Set")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p2 = figures_dir / "roc_curves.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p2))

    # 3. Confusion matrices side-by-side
    fig, axes = plt.subplots(1, len(names), figsize=(4.8 * len(names), 4.2))
    if len(names) == 1:
        axes = [axes]
    for ax, key in zip(axes, names):
        cm = np.array(model_results[key]["test_metrics"]["confusion_matrix"])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{model_results[key]['display_name']}\n(thr={model_results[key]['threshold']:.2f})")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Normal (0)", "Fraud (1)"])
        ax.set_yticklabels(["Normal (0)", "Fraud (1)"])
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > cm.max() / 2 else "black"
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color=color, fontsize=11, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    p3 = figures_dir / "confusion_matrices.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p3))

    # 4. Top 15 feature importances for best model
    top_fi = feature_importance_df.head(15).iloc[::-1]
    best_imp_col = [c for c in feature_importance_df.columns if c.endswith("_importance")][0]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top_fi["feature"], top_fi[best_imp_col], color="#2563eb")
    ax.set_xlabel("Normalized Feature Importance")
    ax.set_title("Top 15 Feature Importances (Best Performing Model)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    p4 = figures_dir / "feature_importance.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p4))

    return saved_paths


def train_and_compare_models(
    dataset_path: Path | str = PROCESSED_DATA_PATH,
    models_dir: Path | str = MODELS_DIR,
    reports_dir: Path | str = REPORTS_DIR,
    random_seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Train RF, Decision Tree, and XGBoost on engineered features and save reports."""
    data_file = Path(dataset_path)
    if not data_file.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {data_file}. Run src/feature_engineering.py first."
        )

    dataset = pd.read_csv(data_file)
    missing_cols = [c for c in FEATURE_COLUMNS if c not in dataset.columns]
    if missing_cols:
        raise ValueError(f"Processed dataset missing required feature columns: {missing_cols}")

    X = dataset[FEATURE_COLUMNS].copy()
    y = dataset["isFraud"].astype(int).copy()
    node_ids = dataset["nodeid"].copy()

    # Stratified 60 / 20 / 20 split (untouched 20% test split)
    X_train_val, X_test, y_train_val, y_test, ids_train_val, ids_test = train_test_split(
        X, y, node_ids, test_size=0.20, random_state=random_seed, stratify=y
    )
    X_train, X_val, y_train, y_val, ids_train, ids_val = train_test_split(
        X_train_val, y_train_val, ids_train_val, test_size=0.25, random_state=random_seed, stratify=y_train_val
    )

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = float(neg_count / max(1, pos_count))

    model_specs: List[Tuple[str, str, Any]] = [
        (
            "random_forest",
            "Random Forest",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=16,
                min_samples_leaf=2,
                random_state=random_seed,
                class_weight="balanced",
                n_jobs=-1,
            ),
        ),
        (
            "decision_tree",
            "Decision Tree",
            DecisionTreeClassifier(
                max_depth=10,
                min_samples_leaf=10,
                random_state=random_seed,
                class_weight="balanced",
            ),
        ),
    ]

    if XGBOOST_AVAILABLE and XGBClassifier is not None:
        model_specs.append((
            "xgboost",
            "XGBoost",
            XGBClassifier(
                n_estimators=250,
                max_depth=5,
                learning_rate=0.06,
                subsample=0.85,
                colsample_bytree=0.85,
                scale_pos_weight=scale_pos_weight,
                random_state=random_seed,
                eval_metric="logloss",
                n_jobs=-1,
            ),
        ))

    models_out_dir = Path(models_dir)
    reports_out_dir = Path(reports_dir)
    models_out_dir.mkdir(parents=True, exist_ok=True)
    reports_out_dir.mkdir(parents=True, exist_ok=True)

    trained_models: Dict[str, Any] = {}
    model_results: Dict[str, Dict[str, Any]] = {}
    thresholds_map: Dict[str, float] = {}
    val_probs_map: Dict[str, np.ndarray] = {}
    test_probs_map: Dict[str, np.ndarray] = {}

    for key, display_name, estimator in model_specs:
        estimator.fit(X_train, y_train)
        trained_models[key] = estimator

        val_probs = estimator.predict_proba(X_val)[:, 1]
        val_probs_map[key] = val_probs
        best_thr, best_val_row, sweep = select_validation_threshold(y_val, val_probs)
        thresholds_map[key] = best_thr

        test_probs = estimator.predict_proba(X_test)[:, 1]
        test_probs_map[key] = test_probs
        test_metrics = evaluate_model_on_split(y_test, test_probs, best_thr)

        artifact = {
            "model_name": key,
            "display_name": display_name,
            "model": estimator,
            "threshold": best_thr,
            "features": FEATURE_COLUMNS,
            "validation_metrics": best_val_row,
            "test_metrics": {k: v for k, v in test_metrics.items() if k != "classification_report"},
            "random_seed": random_seed,
        }
        joblib.dump(artifact, models_out_dir / f"{key}_model.pkl")

        model_results[key] = {
            "display_name": display_name,
            "threshold": best_thr,
            "validation_metrics": best_val_row,
            "test_metrics": test_metrics,
            "threshold_sweep": sweep,
        }

    # Select best model strictly by validation F1-score (tie-break: test ROC-AUC)
    best_model_key = max(
        model_results.keys(),
        key=lambda k: (
            model_results[k]["validation_metrics"]["f1_score"],
            model_results[k]["test_metrics"]["roc_auc"],
        ),
    )

    best_artifact = joblib.load(models_out_dir / f"{best_model_key}_model.pkl")
    joblib.dump(best_artifact, models_out_dir / "best_model.pkl")
    thresholds_map["best_model"] = thresholds_map[best_model_key]
    thresholds_map["best_model_name"] = best_model_key

    with open(models_out_dir / "thresholds.json", "w", encoding="utf-8") as f:
        json.dump(thresholds_map, f, indent=2)

    # Feature importance table ordered by best model
    fi_data: Dict[str, Any] = {"feature": FEATURE_COLUMNS}
    ordered_keys = [best_model_key] + [k for k in trained_models if k != best_model_key]
    for k in ordered_keys:
        est = trained_models[k]
        if hasattr(est, "feature_importances_"):
            fi_data[f"{k}_importance"] = est.feature_importances_
    fi_df = pd.DataFrame(fi_data).sort_values(
        by=f"{best_model_key}_importance", ascending=False
    ).reset_index(drop=True)
    fi_df.to_csv(reports_out_dir / "feature_importance.csv", index=False)

    # Save test predictions for all evaluated models
    test_pred_df = pd.DataFrame({
        "nodeid": ids_test.values,
        "actual_isFraud": y_test.values,
    })
    for key in model_results:
        thr = thresholds_map[key]
        test_pred_df[f"{key}_prob"] = np.round(test_probs_map[key], 6)
        test_pred_df[f"{key}_pred"] = (test_probs_map[key] >= thr).astype(int)
    test_pred_path = PROJECT_ROOT / "data" / "processed" / "test_predictions.csv"
    test_pred_df.to_csv(test_pred_path, index=False)

    # Also save validation probabilities for downstream risk scoring calibration
    val_pred_df = pd.DataFrame({
        "nodeid": ids_val.values,
        "actual_isFraud": y_val.values,
        "best_model_prob": np.round(val_probs_map[best_model_key], 6),
    })
    val_pred_df.to_csv(PROJECT_ROOT / "data" / "processed" / "val_predictions.csv", index=False)

    # Generate charts
    saved_figs = _save_visualizations(
        model_results=model_results,
        y_test=y_test,
        test_probs_map=test_probs_map,
        feature_importance_df=fi_df,
        figures_dir=reports_out_dir / "figures",
    )

    metrics_payload = {
        "dataset": {
            "total_accounts": int(len(dataset)),
            "train_accounts": int(len(X_train)),
            "validation_accounts": int(len(X_val)),
            "test_accounts": int(len(X_test)),
            "feature_count": len(FEATURE_COLUMNS),
            "fraud_rate": round(float(y.mean()), 4),
        },
        "best_model": best_model_key,
        "xgboost_available": XGBOOST_AVAILABLE,
        "models": {
            k: {
                "display_name": v["display_name"],
                "threshold": v["threshold"],
                "validation_metrics": v["validation_metrics"],
                "test_metrics": {mk: mv for mk, mv in v["test_metrics"].items() if mk != "classification_report"},
            }
            for k, v in model_results.items()
        },
        "figures": saved_figs,
    }
    with open(models_out_dir / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    with open(reports_out_dir / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    # Write model comparison markdown report
    md_lines = [
        "# MoneyMule: ML Model Comparison Report",
        "",
        "## 1. Dataset & Leakage-Free Split",
        "",
        f"- **Total Accounts:** {len(dataset):,} ({int((y == 0).sum()):,} Normal, {int((y == 1).sum()):,} Fraud-labelled; {float(y.mean()):.2%} positive)",
        f"- **Engineered Features:** {len(FEATURE_COLUMNS)} (Transaction + Behavioural + NetworkX Graph features; `fraudStep` excluded to prevent leakage)",
        f"- **Stratified Split:** Train {len(X_train):,} (60%) / Validation {len(X_val):,} (20%) / Held-Out Test {len(X_test):,} (20%) (`random_state={random_seed}`)",
        "- **Threshold Selection:** Tuned independently per model on validation F1-score before evaluating on the untouched test split.",
        "",
        "## 2. Test Set Comparison",
        "",
        "| Model | Threshold | Accuracy | Precision (Class 1) | Recall (Class 1) | F1-score (Class 1) | ROC-AUC | PR-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in model_results.items():
        tm = v["test_metrics"]
        md_lines.append(
            f"| {v['display_name']} | {v['threshold']:.2f} | {tm['accuracy']:.4f} | {tm['precision']:.4f} | "
            f"{tm['recall']:.4f} | {tm['f1_score']:.4f} | {tm['roc_auc']:.4f} | {tm['pr_auc']:.4f} |"
        )

    md_lines.extend([
        "",
        f"**Selected Best Model (by validation F1):** `{model_results[best_model_key]['display_name']}`",
        "",
        "## 3. Confusion Matrices (Held-Out Test Set)",
        "",
    ])
    for k, v in model_results.items():
        cm = v["test_metrics"]["confusion_matrix"]
        md_lines.extend([
            f"### {v['display_name']} (Threshold = {v['threshold']:.2f})",
            "",
            "```",
            f"[[{cm[0][0]}, {cm[0][1]}],",
            f" [{cm[1][0]}, {cm[1][1]}]]",
            "```",
            "",
        ])

    md_lines.extend([
        "## 4. Generated Evaluation Figures",
        "",
        "- `reports/figures/model_comparison_metrics.png`",
        "- `reports/figures/roc_curves.png`",
        "- `reports/figures/confusion_matrices.png`",
        "- `reports/figures/feature_importance.png`",
        "",
        "## 5. Academic & Compliance Note",
        "",
        "Model predictions and probabilities are risk indicators to prioritize investigator review, not proof of criminal activity.",
    ])
    (reports_out_dir / "model_comparison.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Write feature importance markdown report
    fi_lines = [
        "# MoneyMule: Feature Importance Report",
        "",
        f"Feature importances across trained tree-based models (sorted by `{model_results[best_model_key]['display_name']}`).",
        "",
        "| Rank | Feature | " + " | ".join(f"{model_results[k]['display_name']}" for k in ordered_keys) + " |",
        "|---:|---|" + "|".join("---:" for _ in ordered_keys) + "|",
    ]
    for idx, row in fi_df.iterrows():
        vals = " | ".join(f"{float(row[f'{k}_importance']):.4f}" for k in ordered_keys)
        fi_lines.append(f"| {idx + 1} | `{row['feature']}` | {vals} |")
    (reports_out_dir / "feature_importance.md").write_text("\n".join(fi_lines) + "\n", encoding="utf-8")

    return metrics_payload


if __name__ == "__main__":
    summary = train_and_compare_models()
    print("MODEL TRAINING & COMPARISON COMPLETED")
    print(json.dumps(summary, indent=2))
