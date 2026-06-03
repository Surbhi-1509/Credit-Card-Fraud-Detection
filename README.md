# 💳 Credit Card Fraud Detection with MLflow

> End-to-end ML pipeline for fraud detection using Random Forest, Gradient Boosting, XGBoost, and a Feedforward Neural Network — with MLflow experiment tracking and a Streamlit visualization dashboard.

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train all models (generates data, trains, logs to MLflow, saves plots)
python train.py

# 3. Launch Streamlit dashboard
streamlit run app.py

# 4. (Optional) Open MLflow UI
mlflow ui --backend-store-uri sqlite:///mlflow.db
# → http://localhost:5000
```

---

## 🏗️ Project Structure

```
credit_card_fraud_detection/
│
├── train.py                  # Main training pipeline
├── app.py                    # Streamlit dashboard
├── requirements.txt
│
├── src/
│   ├── generate_data.py      # Synthetic fraud dataset generator
│   ├── preprocessing.py      # Feature engineering + SMOTE
│   ├── models.py             # All 4 models with MLflow tracking
│   └── visualizations.py    # All plot functions
│
├── data/
│   └── creditcard.csv        # Generated dataset
│
├── plots/                    # Saved visualizations
│   ├── class_distribution.png
│   ├── confusion_matrices.png
│   ├── roc_curves.png
│   ├── pr_curves.png
│   ├── metrics_comparison.png
│   ├── feature_importance_randomforest.png
│   ├── feature_importance_xgboost.png
│   └── nn_training_history.png
│
├── mlruns/                   # MLflow experiment logs
└── results_summary.json      # Final metrics of all models
```

---

## 🤖 Models

| Model | Description |
|-------|-------------|
| **Random Forest** | 200 trees, balanced class weight |
| **Gradient Boosting** | 200 estimators, lr=0.05 |
| **XGBoost** | 300 estimators, scale_pos_weight for imbalance |
| **Neural Network** | 128→64→32→1, BatchNorm + Dropout, EarlyStopping |

---

## 📊 MLflow Tracking

Each model run logs:
- **Parameters**: n_estimators, max_depth, learning_rate, dropout, etc.
- **Metrics**: precision, recall, f1_score, roc_auc, avg_precision
- **Artifacts**: saved model files

---

## 🔧 Feature Engineering

- `Hour` — transaction hour extracted from Time
- `IsNight` — binary flag for late-night transactions
- `LogAmount` — log-transformed transaction amount
- `AmountBucket` — bucketed amount category
- `V1_V3`, `V4_V11`, `V14_V17` — interaction features between top PCA components

---

## 📈 Streamlit Dashboard Pages

1. **Overview** — dataset stats, pipeline architecture, tech stack
2. **Model Comparison** — metrics table, bar charts, ROC/PR/confusion matrix plots
3. **Predict Transaction** — interactive fraud risk predictor
4. **MLflow Experiments** — tracked params, metrics, and best model summary

---

## 👩‍💻 Author

**Surbhi Keshari** — AI/ML undergraduate, Sharda University  
[GitHub](https://github.com/Gracysapra/Credit-Card-Fruad-Detection-Model)
