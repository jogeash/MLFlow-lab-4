"""
MLflow Lab 1 — Experiment Tracking
Use Case: Telecom Customer Churn Prediction
Author: Jogeashwini
Dataset: Synthetic telecom churn (sklearn-generated, reproducible)
Models: Random Forest Classifier vs Gradient Boosting Classifier
"""

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
)
from mlflow.models.signature import infer_signature

# ─────────────────────────────────────────────────
# 1. GENERATE SYNTHETIC TELECOM CHURN DATASET
# ─────────────────────────────────────────────────
FEATURE_NAMES = [
    "tenure_months", "monthly_charges", "total_charges",
    "num_support_calls", "num_products", "has_internet",
    "has_streaming", "contract_type", "payment_method",
    "avg_call_duration"
]

def generate_churn_data(n_samples=2000, random_state=42):
    X, y = make_classification(
        n_samples=n_samples,
        n_features=10,
        n_informative=7,
        n_redundant=2,
        n_repeated=0,
        n_classes=2,
        weights=[0.75, 0.25],   # realistic class imbalance: ~25% churn
        flip_y=0.03,
        random_state=random_state
    )
    df = pd.DataFrame(X, columns=FEATURE_NAMES)
    df["churn"] = y
    return df

df = generate_churn_data()
print(f"Dataset shape: {df.shape}")
print(f"Churn rate: {df['churn'].mean():.2%}")

X = df.drop("churn", axis=1)
y = df["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ─────────────────────────────────────────────────
# 2. MLFLOW SETUP
# ─────────────────────────────────────────────────
EXPERIMENT_NAME = "churn-prediction-lab1"

mlflow.set_tracking_uri("sqlite:///mlflow_churn.db")
mlflow.set_experiment(EXPERIMENT_NAME)

# ─────────────────────────────────────────────────
# 3. HELPER: LOG METRICS + ARTIFACTS
# ─────────────────────────────────────────────────
def log_metrics_and_artifacts(model, X_tr, X_te, y_tr, y_te, model_name):
    """Compute metrics, log to MLflow, save confusion matrix artifact."""

    y_pred      = model.predict(X_te)
    y_pred_proba = model.predict_proba(X_te)[:, 1]

    metrics = {
        "accuracy":  accuracy_score(y_te, y_pred),
        "precision": precision_score(y_te, y_pred),
        "recall":    recall_score(y_te, y_pred),
        "f1_score":  f1_score(y_te, y_pred),
        "roc_auc":   roc_auc_score(y_te, y_pred_proba),
        "train_accuracy": accuracy_score(y_tr, model.predict(X_tr)),
    }
    mlflow.log_metrics(metrics)

    # Confusion matrix artifact
    fig, ax = plt.subplots(figsize=(5, 4))
    cm = confusion_matrix(y_te, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["No Churn", "Churn"])
    disp.plot(ax=ax, colorbar=False)
    ax.set_title(f"{model_name} — Confusion Matrix")
    plt.tight_layout()
    artifact_path = f"confusion_matrix_{model_name.replace(' ', '_')}.png"
    fig.savefig(artifact_path)
    mlflow.log_artifact(artifact_path)
    plt.close(fig)
    os.remove(artifact_path)

    # Feature importance artifact (if available)
    if hasattr(model, "feature_importances_"):
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        importances = pd.Series(model.feature_importances_, index=FEATURE_NAMES)
        importances.sort_values().plot(kind="barh", ax=ax2, color="steelblue")
        ax2.set_title(f"{model_name} — Feature Importances")
        ax2.set_xlabel("Importance")
        plt.tight_layout()
        fi_path = f"feature_importance_{model_name.replace(' ', '_')}.png"
        fig2.savefig(fi_path)
        mlflow.log_artifact(fi_path)
        plt.close(fig2)
        os.remove(fi_path)

    print(f"\n[{model_name}]")
    for k, v in metrics.items():
        print(f"  {k:20s}: {v:.4f}")

    return metrics

# ─────────────────────────────────────────────────
# 4. EXPERIMENT RUNS
# ─────────────────────────────────────────────────

# ── Run 1: Random Forest (default) ───────────────
with mlflow.start_run(run_name="RandomForest_default"):
    params = {
        "model_type":        "RandomForestClassifier",
        "n_estimators":      100,
        "max_depth":         None,
        "min_samples_split": 2,
        "random_state":      42,
        "dataset":           "synthetic_telecom_churn",
        "n_samples":         2000,
        "test_size":         0.2,
        "scaling":           "StandardScaler",
    }
    mlflow.log_params(params)
    mlflow.set_tag("model_family", "ensemble")
    mlflow.set_tag("stage", "baseline")

    rf = RandomForestClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        min_samples_split=params["min_samples_split"],
        random_state=params["random_state"]
    )
    rf.fit(X_train_sc, y_train)

    log_metrics_and_artifacts(rf, X_train_sc, X_test_sc, y_train, y_test, "RandomForest default")

    signature = infer_signature(X_train_sc, rf.predict(X_train_sc))
    mlflow.sklearn.log_model(rf, "random_forest_model", signature=signature)

# ── Run 2: Random Forest (tuned) ──────────────────
with mlflow.start_run(run_name="RandomForest_tuned"):
    params = {
        "model_type":        "RandomForestClassifier",
        "n_estimators":      200,
        "max_depth":         10,
        "min_samples_split": 5,
        "min_samples_leaf":  2,
        "class_weight":      "balanced",
        "random_state":      42,
        "dataset":           "synthetic_telecom_churn",
        "n_samples":         2000,
        "test_size":         0.2,
        "scaling":           "StandardScaler",
    }
    mlflow.log_params(params)
    mlflow.set_tag("model_family", "ensemble")
    mlflow.set_tag("stage", "tuned")

    rf_tuned = RandomForestClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        min_samples_split=params["min_samples_split"],
        min_samples_leaf=params["min_samples_leaf"],
        class_weight=params["class_weight"],
        random_state=params["random_state"]
    )
    rf_tuned.fit(X_train_sc, y_train)

    log_metrics_and_artifacts(rf_tuned, X_train_sc, X_test_sc, y_train, y_test, "RandomForest tuned")

    signature = infer_signature(X_train_sc, rf_tuned.predict(X_train_sc))
    mlflow.sklearn.log_model(rf_tuned, "random_forest_tuned_model", signature=signature)

# ── Run 3: Gradient Boosting (default) ───────────
with mlflow.start_run(run_name="GradientBoosting_default"):
    params = {
        "model_type":    "GradientBoostingClassifier",
        "n_estimators":  100,
        "learning_rate": 0.1,
        "max_depth":     3,
        "subsample":     1.0,
        "random_state":  42,
        "dataset":       "synthetic_telecom_churn",
        "n_samples":     2000,
        "test_size":     0.2,
        "scaling":       "StandardScaler",
    }
    mlflow.log_params(params)
    mlflow.set_tag("model_family", "boosting")
    mlflow.set_tag("stage", "baseline")

    gb = GradientBoostingClassifier(
        n_estimators=params["n_estimators"],
        learning_rate=params["learning_rate"],
        max_depth=params["max_depth"],
        subsample=params["subsample"],
        random_state=params["random_state"]
    )
    gb.fit(X_train_sc, y_train)

    log_metrics_and_artifacts(gb, X_train_sc, X_test_sc, y_train, y_test, "GradientBoosting default")

    signature = infer_signature(X_train_sc, gb.predict(X_train_sc))
    mlflow.sklearn.log_model(gb, "gradient_boosting_model", signature=signature)

# ── Run 4: Gradient Boosting (tuned) ─────────────
with mlflow.start_run(run_name="GradientBoosting_tuned"):
    params = {
        "model_type":    "GradientBoostingClassifier",
        "n_estimators":  200,
        "learning_rate": 0.05,
        "max_depth":     4,
        "subsample":     0.8,
        "min_samples_split": 4,
        "random_state":  42,
        "dataset":       "synthetic_telecom_churn",
        "n_samples":     2000,
        "test_size":     0.2,
        "scaling":       "StandardScaler",
    }
    mlflow.log_params(params)
    mlflow.set_tag("model_family", "boosting")
    mlflow.set_tag("stage", "tuned")

    gb_tuned = GradientBoostingClassifier(
        n_estimators=params["n_estimators"],
        learning_rate=params["learning_rate"],
        max_depth=params["max_depth"],
        subsample=params["subsample"],
        min_samples_split=params["min_samples_split"],
        random_state=params["random_state"]
    )
    gb_tuned.fit(X_train_sc, y_train)

    log_metrics_and_artifacts(gb_tuned, X_train_sc, X_test_sc, y_train, y_test, "GradientBoosting tuned")

    signature = infer_signature(X_train_sc, gb_tuned.predict(X_train_sc))
    mlflow.sklearn.log_model(gb_tuned, "gradient_boosting_tuned_model", signature=signature)

# ─────────────────────────────────────────────────
# 5. MODEL REGISTRY — REGISTER BEST MODEL
# ─────────────────────────────────────────────────
from mlflow.tracking import MlflowClient

client = MlflowClient(tracking_uri="sqlite:///mlflow_churn.db")
experiment = client.get_experiment_by_name(EXPERIMENT_NAME)

# Find the run with the best ROC-AUC
runs = client.search_runs(
    experiment_ids=[experiment.experiment_id],
    order_by=["metrics.roc_auc DESC"],
    max_results=1
)
best_run = runs[0]
best_run_id = best_run.info.run_id
best_auc    = best_run.data.metrics["roc_auc"]
best_name   = best_run.data.tags.get("mlflow.runName", "unknown")

print(f"\n{'='*50}")
print(f"Best run: {best_name}")
print(f"  run_id : {best_run_id}")
print(f"  ROC-AUC: {best_auc:.4f}")
print(f"{'='*50}")

# Register to Model Registry
model_uri = f"runs:/{best_run_id}/{'gradient_boosting_tuned_model' if 'Gradient' in best_name else 'random_forest_tuned_model'}"

registered = mlflow.register_model(
    model_uri=model_uri,
    name="ChurnPredictor"
)

print(f"\nRegistered model: {registered.name}  v{registered.version}")

# ─────────────────────────────────────────────────
# 6. LOAD & VERIFY REGISTERED MODEL
# ─────────────────────────────────────────────────
loaded_model = mlflow.sklearn.load_model(model_uri)
sample = X_test_sc[:5]
preds  = loaded_model.predict(sample)
probas = loaded_model.predict_proba(sample)[:, 1]
print("\nSample predictions (churn=1):", preds)
print("Churn probabilities:          ", probas.round(3))

print("\n All runs logged.")