"""
Streamlit Dashboard for Credit Card Fraud Detection.
Run: streamlit run app.py
"""

import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)
# ─────────────────────────────────────────────

COLORS = {
    "RandomForest":     "#4CAF50",
    "GradientBoosting": "#2196F3",
    "XGBoost":          "#FF9800",
    "NeuralNetwork":    "#9C27B0",
}

# ─────────────────── SIDEBAR ─────────────────────

st.sidebar.image("https://img.icons8.com/fluency/96/bank-card-front-side.png", width=80)
st.sidebar.title("💳 Fraud Detector")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate", [
    "🏠 Overview",
    "📊 Model Comparison",
    "🔍 Predict Transaction",
    "📈 MLflow Experiments",
])

# ─────────────────── LOAD DATA ───────────────────

@st.cache_data
def load_results():
    if os.path.exists("results_summary.json"):
        with open("results_summary.json") as f:
            return json.load(f)
    return None

@st.cache_data
def load_dataset():
    if os.path.exists("data/creditcard.csv"):
        return pd.read_csv("data/creditcard.csv")
    return None

results = load_results()
df = load_dataset()


# ══════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════════

if page == "🏠 Overview":
    st.title("💳 Credit Card Fraud Detection")
    st.markdown("**End-to-end ML pipeline** using Random Forest, Gradient Boosting, XGBoost & Neural Network with MLflow tracking.")
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    if df is not None:
        total = len(df)
        fraud = df["Class"].sum()
        legit = total - fraud
        fraud_pct = fraud / total * 100

        col1.metric("📦 Total Transactions", f"{total:,}")
        col2.metric("✅ Legitimate", f"{legit:,}")
        col3.metric("🚨 Fraudulent", f"{fraud:,}")
        col4.metric("⚠️ Fraud Rate", f"{fraud_pct:.2f}%")
    else:
        st.warning("⚠️ Run `python train.py` first to generate data and train models.")

    st.markdown("---")

    # Architecture
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("🏗️ Pipeline Architecture")
        st.markdown("""
        ```
        Raw Data
            ↓
        Feature Engineering
        (Hour, LogAmount, Interaction Features)
            ↓
        Preprocessing + SMOTE
        (Handle class imbalance)
            ↓
        ┌──────────────────────────┐
        │ 4 Models Trained in      │
        │ Parallel with MLflow     │
        │                          │
        │  🌲 Random Forest        │
        │  📈 Gradient Boosting    │
        │  ⚡ XGBoost              │
        │  🧠 Neural Network       │
        └──────────────────────────┘
            ↓
        Evaluation & Comparison
        ```
        """)

    with col_b:
        st.subheader("📚 Tech Stack")
        techs = {
            "Python": "Core language",
            "Scikit-learn": "RF, Gradient Boosting, preprocessing",
            "XGBoost": "Extreme Gradient Boosting",
            "TensorFlow/Keras": "Feedforward Neural Network",
            "MLflow": "Experiment tracking & model registry",
            "SMOTE (imbalanced-learn)": "Handle class imbalance",
            "Streamlit": "Interactive dashboard",
            "Pandas / NumPy": "Data manipulation",
        }
        for k, v in techs.items():
            st.markdown(f"- **{k}**: {v}")

    # Show plots if available
    if os.path.exists("plots/class_distribution.png"):
        st.markdown("---")
        st.subheader("📊 Dataset Distribution")
        st.image("plots/class_distribution.png", use_column_width=True)


# ══════════════════════════════════════════════════
# PAGE 2 — MODEL COMPARISON
# ══════════════════════════════════════════════════

elif page == "📊 Model Comparison":
    st.title("📊 Model Comparison")
    st.markdown("---")

    if results is None:
        st.warning("⚠️ No results found. Run `python train.py` first.")
    else:
        # Metrics table
        st.subheader("📋 Performance Metrics")
        metrics_df = pd.DataFrame(results).T
        metrics_df = metrics_df[["precision", "recall", "f1_score", "roc_auc", "avg_precision"]]
        metrics_df.columns = ["Precision", "Recall", "F1 Score", "ROC-AUC", "Avg Precision"]
        metrics_df = metrics_df.round(4)

        # Highlight best
        styled = metrics_df.style.highlight_max(axis=0, color="#c8f7c5").format("{:.4f}")
        st.dataframe(styled, use_container_width=True)

        st.markdown("---")

        # Bar chart
        st.subheader("📊 Visual Comparison")
        metric_choice = st.selectbox("Select metric:", ["Precision", "Recall", "F1 Score", "ROC-AUC", "Avg Precision"])
        metric_map = {"Precision": "precision", "Recall": "recall", "F1 Score": "f1_score",
                      "ROC-AUC": "roc_auc", "Avg Precision": "avg_precision"}

        fig, ax = plt.subplots(figsize=(8, 4))
        models = list(results.keys())
        vals = [results[m][metric_map[metric_choice]] for m in models]
        colors = [COLORS[m] for m in models]
        bars = ax.bar(models, vals, color=colors, edgecolor="white", linewidth=0.5, width=0.5)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{bar.get_height():.3f}", ha="center", fontsize=11, fontweight="bold")
        ax.set_ylim(0, 1.15)
        ax.set_ylabel(metric_choice)
        ax.set_title(f"{metric_choice} by Model", fontsize=13, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        st.pyplot(fig)

        st.markdown("---")

        # Show saved plots
        plot_files = {
            "ROC Curves": "plots/roc_curves.png",
            "PR Curves": "plots/pr_curves.png",
            "Confusion Matrices": "plots/confusion_matrices.png",
            "Feature Importance (RF)": "plots/feature_importance_randomforest.png",
            "Feature Importance (XGB)": "plots/feature_importance_xgboost.png",
            "NN Training History": "plots/nn_training_history.png",
                "SHAP Summary (RF)": "plots/shap_summary_randomforest.png",
                "SHAP Bar (RF)": "plots/shap_bar_randomforest.png",
                "SHAP Summary (XGB)": "plots/shap_summary_xgboost.png",
                "SHAP Bar (XGB)": "plots/shap_bar_xgboost.png",
        }

        plot_choice = st.selectbox("View Plot:", list(plot_files.keys()))
        path = plot_files[plot_choice]
        if os.path.exists(path):
            st.image(path, use_column_width=True)
        else:
            st.info("Plot not generated yet. Run `python train.py`.")


# ══════════════════════════════════════════════════
# PAGE 3 — PREDICT TRANSACTION
# ══════════════════════════════════════════════════

elif page == "🔍 Predict Transaction":
    st.title("🔍 Predict a Transaction")
    st.markdown("Enter transaction details to get a fraud prediction.")
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        amount = st.number_input("💰 Transaction Amount (₹/$)", min_value=0.0, max_value=50000.0, value=150.0, step=10.0)
        hour = st.slider("🕐 Transaction Hour (0-23)", 0, 23, 14)
        v1 = st.slider("V1 (PCA Feature)", -10.0, 10.0, 0.0, step=0.1)
        v2 = st.slider("V2 (PCA Feature)", -10.0, 10.0, 0.0, step=0.1)
        v3 = st.slider("V3 (PCA Feature)", -10.0, 10.0, 0.0, step=0.1)

    with col2:
        v4 = st.slider("V4 (PCA Feature)", -10.0, 10.0, 0.0, step=0.1)
        v10 = st.slider("V10 (PCA Feature)", -10.0, 10.0, 0.0, step=0.1)
        v11 = st.slider("V11 (PCA Feature)", -10.0, 10.0, 0.0, step=0.1)
        v14 = st.slider("V14 (PCA Feature)", -10.0, 10.0, 0.0, step=0.1)
        v17 = st.slider("V17 (PCA Feature)", -10.0, 10.0, 0.0, step=0.1)

    st.markdown("---")

    if st.button("🔍 Predict Fraud Risk", type="primary", use_container_width=True):
        # Simple rule-based heuristic for demo (no trained model loaded here)
        fraud_score = 0.0

        # Fraud indicators based on typical fraud patterns
        if v1 < -2.0: fraud_score += 0.25
        if v2 > 2.0: fraud_score += 0.15
        if v3 < -2.5: fraud_score += 0.20
        if v10 < -2.0: fraud_score += 0.15
        if v11 > 2.5: fraud_score += 0.15
        if amount > 500: fraud_score += 0.10
        if hour < 5 or hour > 22: fraud_score += 0.10

        fraud_score = min(fraud_score, 1.0)
        is_fraud = fraud_score > 0.4

        st.markdown("### 🎯 Prediction Result")
        col_r1, col_r2, col_r3 = st.columns(3)

        if is_fraud:
            col_r1.error("🚨 **FRAUD DETECTED**")
        else:
            col_r1.success("✅ **LEGITIMATE**")

        col_r2.metric("Fraud Risk Score", f"{fraud_score:.2%}")
        col_r3.metric("Amount", f"₹{amount:,.2f}")

        # Risk gauge
        fig, ax = plt.subplots(figsize=(5, 1.5))
        ax.barh(["Risk"], [fraud_score], color="#F44336" if is_fraud else "#4CAF50",
                height=0.4, edgecolor="white")
        ax.barh(["Risk"], [1 - fraud_score], left=[fraud_score],
                color="#E0E0E0", height=0.4, edgecolor="white")
        ax.set_xlim(0, 1)
        ax.set_xlabel("Fraud Probability")
        ax.set_title(f"Risk Score: {fraud_score:.1%}", fontweight="bold")
        ax.grid(False)
        ax.spines[["top", "right", "left"]].set_visible(False)
        st.pyplot(fig)


# ══════════════════════════════════════════════════
# PAGE 4 — MLFLOW EXPERIMENTS
# ══════════════════════════════════════════════════

elif page == "📈 MLflow Experiments":
    st.title("📈 MLflow Experiment Tracking")
    st.markdown("---")

    st.info("💡 **MLflow UI** is running separately. Launch it with: `mlflow ui --backend-store-uri sqlite:///mlflow.db` then open http://localhost:5000")

    st.subheader("What MLflow Tracks")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 📦 Parameters")
        st.markdown("""
        - `n_estimators`
        - `max_depth`
        - `learning_rate`
        - `dropout`
        - `batch_size`
        - `epochs`
        """)

    with col2:
        st.markdown("### 📊 Metrics")
        st.markdown("""
        - `precision`
        - `recall`
        - `f1_score`
        - `roc_auc`
        - `avg_precision`
        - `val_loss` (per epoch)
        """)

    with col3:
        st.markdown("### 🗃️ Artifacts")
        st.markdown("""
        - Saved model files
        - Model signatures
        - Conda environment
        - Requirements.txt
        """)

    st.markdown("---")

    if results:
        st.subheader("📋 Latest Run Summary")
        df_results = pd.DataFrame(results).T.round(4)
        df_results.columns = ["Precision", "Recall", "F1 Score", "ROC-AUC", "Avg Precision"]
        st.dataframe(df_results, use_container_width=True)

        best_model = max(results, key=lambda m: results[m]["roc_auc"])
        best_auc = results[best_model]["roc_auc"]
        st.success(f"🏆 **Best Model: {best_model}** with ROC-AUC = {best_auc:.4f}")


# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("**Built by:** Surbhi Keshari")
st.sidebar.markdown("**Stack:** Python · MLflow · XGBoost · TensorFlow · Streamlit")
st.sidebar.markdown("[GitHub](https://github.com/Gracysapra/Credit-Card-Fruad-Detection-Model)")
