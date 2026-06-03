"""
SHAP Explainability for Credit Card Fraud Detection.
Generates SHAP summary, waterfall, and bar plots.
"""

import shap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os


def explain_with_shap(model, X_test, feature_names, model_name, save_dir="plots", max_samples=200):
    print(f"\n[SHAP] Generating explanations for {model_name}...")
    os.makedirs(save_dir, exist_ok=True)

    # Sample for speed
    X_sample = X_test[:max_samples]

    # Choose explainer based on model type
    if model_name in ["RandomForest", "GradientBoosting"]:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        # For binary classification, take fraud class (index 1)
        if isinstance(shap_values, list):
            sv = shap_values[1]
        else:
            sv = shap_values
    elif model_name == "XGBoost":
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_sample)
    else:
        return None  # Skip NN for now

    # 1. Summary Plot (Beeswarm)
    plt.figure(figsize=(10, 7))
    shap.summary_plot(sv, X_sample, feature_names=feature_names, show=False)
    plt.title(f"SHAP Summary — {model_name}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path1 = os.path.join(save_dir, f"shap_summary_{model_name.lower()}.png")
    plt.savefig(path1, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SHAP] Saved: {path1}")

    # 2. Bar Plot (Mean |SHAP|)
    plt.figure(figsize=(10, 6))
    shap.summary_plot(sv, X_sample, feature_names=feature_names, plot_type="bar", show=False)
    plt.title(f"SHAP Feature Importance — {model_name}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path2 = os.path.join(save_dir, f"shap_bar_{model_name.lower()}.png")
    plt.savefig(path2, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SHAP] Saved: {path2}")

    # 3. Waterfall for single prediction (first fraud case if exists)
    try:
        explainer2 = shap.TreeExplainer(model)
        explanation = explainer2(X_sample[:1])
        if hasattr(explanation, '__getitem__'):
            exp = explanation[0] if model_name != "XGBoost" else explanation
        plt.figure(figsize=(10, 5))
        shap.plots.waterfall(exp if model_name == "XGBoost" else explanation[0], show=False)
        plt.title(f"SHAP Waterfall (Single Prediction) — {model_name}", fontweight="bold")
        plt.tight_layout()
        path3 = os.path.join(save_dir, f"shap_waterfall_{model_name.lower()}.png")
        plt.savefig(path3, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[SHAP] Saved: {path3}")
    except Exception as e:
        print(f"[SHAP] Waterfall skipped: {e}")

    return sv