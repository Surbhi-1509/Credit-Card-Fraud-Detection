"""
Visualization utilities for Credit Card Fraud Detection project.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix
import os

COLORS = {
    "RandomForest":     "#4CAF50",
    "GradientBoosting": "#2196F3",
    "XGBoost":          "#FF9800",
    "NeuralNetwork":    "#9C27B0",
}

sns.set_theme(style="whitegrid", font_scale=1.1)


def plot_class_distribution(y, save_dir="plots"):
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    counts = np.bincount(y.astype(int))
    labels = ["Legitimate", "Fraud"]

    axes[0].bar(labels, counts, color=["#4CAF50", "#F44336"], edgecolor="black", width=0.5)
    axes[0].set_title("Class Distribution (Count)")
    axes[0].set_ylabel("Samples")
    for i, v in enumerate(counts):
        axes[0].text(i, v + 10, str(v), ha="center", fontweight="bold")

    axes[1].pie(counts, labels=labels, autopct="%1.2f%%",
                colors=["#4CAF50", "#F44336"], startangle=140,
                wedgeprops=dict(edgecolor="white", linewidth=2))
    axes[1].set_title("Class Distribution (%)")

    plt.tight_layout()
    path = os.path.join(save_dir, "class_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Saved: {path}")
    return path


def plot_confusion_matrices(results: dict, y_test, save_dir="plots"):
    os.makedirs(save_dir, exist_ok=True)
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, (name, data) in zip(axes, results.items()):
        cm = confusion_matrix(y_test, data["y_pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Legit", "Fraud"],
                    yticklabels=["Legit", "Fraud"],
                    linewidths=1, linecolor="white")
        ax.set_title(f"{name}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.suptitle("Confusion Matrices — All Models", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(save_dir, "confusion_matrices.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Saved: {path}")
    return path


def plot_roc_curves(results: dict, y_test, save_dir="plots"):
    os.makedirs(save_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))

    for name, data in results.items():
        fpr, tpr, _ = roc_curve(y_test, data["y_prob"])
        auc = data["metrics"]["roc_auc"]
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=COLORS.get(name, "grey"), linewidth=2)

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — All Models", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, "roc_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Saved: {path}")
    return path


def plot_pr_curves(results: dict, y_test, save_dir="plots"):
    os.makedirs(save_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))

    for name, data in results.items():
        prec, rec, _ = precision_recall_curve(y_test, data["y_prob"])
        ap = data["metrics"]["avg_precision"]
        ax.plot(rec, prec, label=f"{name} (AP={ap:.3f})", color=COLORS.get(name, "grey"), linewidth=2)

    baseline = y_test.mean()
    ax.axhline(baseline, color="k", linestyle="--", alpha=0.5, label=f"Baseline ({baseline:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves — All Models", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, "pr_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Saved: {path}")
    return path


def plot_metrics_comparison(results: dict, save_dir="plots"):
    os.makedirs(save_dir, exist_ok=True)
    metric_names = ["precision", "recall", "f1_score", "roc_auc", "avg_precision"]
    model_names = list(results.keys())

    data = {m: [results[n]["metrics"][m] for n in model_names] for m in metric_names}

    x = np.arange(len(metric_names))
    width = 0.18
    fig, ax = plt.subplots(figsize=(12, 5))

    for i, (name, color) in enumerate(zip(model_names, COLORS.values())):
        vals = [data[m][i] for m in metric_names]
        bars = ax.bar(x + i * width, vals, width, label=name, color=color, edgecolor="white", linewidth=0.5)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(["Precision", "Recall", "F1 Score", "ROC-AUC", "Avg Precision"])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, "metrics_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Saved: {path}")
    return path


def plot_feature_importance(model, feature_names, model_name, save_dir="plots", top_n=20):
    os.makedirs(save_dir, exist_ok=True)
    if not hasattr(model, "feature_importances_"):
        return None

    importances = model.feature_importances_
    indices = np.argsort(importances)[-top_n:]
    features = [feature_names[i] for i in indices]

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(indices)))
    ax.barh(features, importances[indices], color=colors, edgecolor="white")
    ax.set_title(f"Top {top_n} Feature Importances — {model_name}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance")
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, f"feature_importance_{model_name.lower()}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Saved: {path}")
    return path


def plot_nn_training_history(history, save_dir="plots"):
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history["loss"], label="Train Loss", color="#9C27B0")
    axes[0].plot(history.history["val_loss"], label="Val Loss", color="#E91E63", linestyle="--")
    axes[0].set_title("Neural Network — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.history["auc"], label="Train AUC", color="#9C27B0")
    axes[1].plot(history.history["val_auc"], label="Val AUC", color="#E91E63", linestyle="--")
    axes[1].set_title("Neural Network — AUC")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("AUC")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle("Neural Network Training History", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(save_dir, "nn_training_history.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Saved: {path}")
    return path
