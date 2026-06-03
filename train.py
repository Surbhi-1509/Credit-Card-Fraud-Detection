"""
Main pipeline: generate data → preprocess → train all models → log to MLflow → visualize.
Run: python train.py
"""

import os
import sys
import json
from src.shap_explain import explain_with_shap
import numpy as np
import mlflow
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

sys.path.insert(0, os.path.dirname(__file__))
from src.generate_data import generate_fraud_data
from src.preprocessing import preprocess
from src.models import (
    train_random_forest,
    train_gradient_boosting,
    train_xgboost,
    train_neural_network,
)
from src.visualizations import (
    plot_class_distribution,
    plot_confusion_matrices,
    plot_roc_curves,
    plot_pr_curves,
    plot_metrics_comparison,
    plot_feature_importance,
    plot_nn_training_history,
)

# ─────────────────────────────────────────────
EXPERIMENT_NAME = "CreditCardFraudDetection"
DATA_PATH = "data/creditcard.csv"
PLOTS_DIR = "plots"
# ─────────────────────────────────────────────


def main():
    print("=" * 60)
    print("  Credit Card Fraud Detection — MLflow Training Pipeline")
    print("=" * 60)

    # 1. Generate / Load data
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(DATA_PATH):
        print("\n[STEP 1] Generating synthetic dataset...")
        df = generate_fraud_data(n_samples=15000)
        df.to_csv(DATA_PATH, index=False)
    else:
        import pandas as pd
        df = pd.read_csv(DATA_PATH)
        print(f"\n[STEP 1] Loaded existing dataset: {df.shape}")

    # 2. Preprocess
    print("\n[STEP 2] Preprocessing + Feature Engineering + SMOTE...")
    X_train, X_test, y_train, y_test, feature_names, scaler = preprocess(df)

    # Class distribution plot
    plot_class_distribution(df["Class"].values, save_dir=PLOTS_DIR)

    # 3. MLflow setup
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)

    print("\n[STEP 3] Training all models with MLflow tracking...")

    results = {}

    # Random Forest
    rf_model, rf_metrics, rf_pred, rf_prob = train_random_forest(
        X_train, X_test, y_train, y_test, EXPERIMENT_NAME
    )
    results["RandomForest"] = {"metrics": rf_metrics, "y_pred": rf_pred, "y_prob": rf_prob}

    # Gradient Boosting
    gb_model, gb_metrics, gb_pred, gb_prob = train_gradient_boosting(
        X_train, X_test, y_train, y_test, EXPERIMENT_NAME
    )
    results["GradientBoosting"] = {"metrics": gb_metrics, "y_pred": gb_pred, "y_prob": gb_prob}

    # XGBoost
    xgb_model, xgb_metrics, xgb_pred, xgb_prob = train_xgboost(
        X_train, X_test, y_train, y_test, EXPERIMENT_NAME
    )
    results["XGBoost"] = {"metrics": xgb_metrics, "y_pred": xgb_pred, "y_prob": xgb_prob}

    # Neural Network
    nn_model, nn_metrics, nn_pred, nn_prob, nn_history = train_neural_network(
        X_train, X_test, y_train, y_test, EXPERIMENT_NAME
    )
    results["NeuralNetwork"] = {"metrics": nn_metrics, "y_pred": nn_pred, "y_prob": nn_prob}

    # 4. Visualizations
    print("\n[STEP 4] Generating visualizations...")
    os.makedirs(PLOTS_DIR, exist_ok=True)

    plot_confusion_matrices(results, y_test, save_dir=PLOTS_DIR)
    plot_roc_curves(results, y_test, save_dir=PLOTS_DIR)
    plot_pr_curves(results, y_test, save_dir=PLOTS_DIR)
    plot_metrics_comparison(results, save_dir=PLOTS_DIR)
    plot_feature_importance(rf_model, feature_names, "RandomForest", save_dir=PLOTS_DIR)
    plot_feature_importance(xgb_model, feature_names, "XGBoost", save_dir=PLOTS_DIR)
    plot_nn_training_history(nn_history, save_dir=PLOTS_DIR)

    # 5. Summary
    print("\n" + "=" * 60)
    print("  FINAL RESULTS SUMMARY")
    print("=" * 60)
    print(f"{'Model':<20} {'Precision':>10} {'Recall':>10} {'F1':>10} {'ROC-AUC':>10}")
    print("-" * 60)
    for name, data in results.items():
        m = data["metrics"]
        print(f"{name:<20} {m['precision']:>10.3f} {m['recall']:>10.3f} {m['f1_score']:>10.3f} {m['roc_auc']:>10.3f}")
    
    # SHAP Explainability
    print("\n[STEP 5] Generating SHAP explanations...")
    from src.shap_explain import explain_with_shap
    explain_with_shap(rf_model,  X_test, feature_names, "RandomForest",     save_dir=PLOTS_DIR)
    explain_with_shap(xgb_model, X_test, feature_names, "XGBoost",          save_dir=PLOTS_DIR)

    # Save results JSON
    results_summary = {k: v["metrics"] for k, v in results.items()}
    with open("results_summary.json", "w") as f:
        json.dump(results_summary, f, indent=2)
    print("\n[DONE] Results saved to results_summary.json")
    print(f"[DONE] Plots saved to: {PLOTS_DIR}/")
    print(f"[DONE] MLflow UI: run  mlflow ui  then open http://localhost:5000")


if __name__ == "__main__":
    main()
