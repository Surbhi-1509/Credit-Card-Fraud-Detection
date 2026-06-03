"""
Train Random Forest, Gradient Boosting, XGBoost, and Neural Network
with full MLflow experiment tracking.
"""

import os
import json
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import mlflow.tensorflow
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, average_precision_score,
    precision_score, recall_score, f1_score
)
from xgboost import XGBClassifier
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam


# ─────────────────────────────────────────────
# Metrics helper
# ─────────────────────────────────────────────

def compute_metrics(y_true, y_pred, y_prob):
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true, y_pred, zero_division=0),
        "f1_score":  f1_score(y_true, y_pred, zero_division=0),
        "roc_auc":   roc_auc_score(y_true, y_prob),
        "avg_precision": average_precision_score(y_true, y_prob),
    }


# ─────────────────────────────────────────────
# Random Forest
# ─────────────────────────────────────────────

def train_random_forest(X_train, X_test, y_train, y_test, experiment_name):
    params = {
        "n_estimators": 200,
        "max_depth": 12,
        "min_samples_split": 4,
        "class_weight": "balanced",
        "random_state": 42,
        "n_jobs": -1,
    }

    with mlflow.start_run(run_name="RandomForest"):
        mlflow.log_params(params)
        mlflow.set_tag("model_type", "RandomForest")

        model = RandomForestClassifier(**params)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        metrics = compute_metrics(y_test, y_pred, y_prob)

        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, "random_forest_model")

        print("\n[RandomForest] Metrics:", metrics)
        print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))

        return model, metrics, y_pred, y_prob


# ─────────────────────────────────────────────
# Gradient Boosting
# ─────────────────────────────────────────────

def train_gradient_boosting(X_train, X_test, y_train, y_test, experiment_name):
    params = {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
        "random_state": 42,
    }

    with mlflow.start_run(run_name="GradientBoosting"):
        mlflow.log_params(params)
        mlflow.set_tag("model_type", "GradientBoosting")

        model = GradientBoostingClassifier(**params)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        metrics = compute_metrics(y_test, y_pred, y_prob)

        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, "gradient_boosting_model")

        print("\n[GradientBoosting] Metrics:", metrics)
        print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))

        return model, metrics, y_pred, y_prob


# ─────────────────────────────────────────────
# XGBoost
# ─────────────────────────────────────────────

def train_xgboost(X_train, X_test, y_train, y_test, experiment_name):
    scale_pos = int((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    params = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 7,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": scale_pos,
        "eval_metric": "aucpr",
        "use_label_encoder": False,
        "random_state": 42,
    }

    with mlflow.start_run(run_name="XGBoost"):
        mlflow.log_params(params)
        mlflow.set_tag("model_type", "XGBoost")

        model = XGBClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False
        )

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        metrics = compute_metrics(y_test, y_pred, y_prob)

        mlflow.log_metrics(metrics)
        mlflow.xgboost.log_model(model, "xgboost_model")

        print("\n[XGBoost] Metrics:", metrics)
        print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))

        return model, metrics, y_pred, y_prob


# ─────────────────────────────────────────────
# Neural Network (Feedforward)
# ─────────────────────────────────────────────

def build_nn(input_dim):
    model = Sequential([
        Dense(128, activation="relu", input_shape=(input_dim,)),
        BatchNormalization(),
        Dropout(0.3),
        Dense(64, activation="relu"),
        BatchNormalization(),
        Dropout(0.3),
        Dense(32, activation="relu"),
        Dropout(0.2),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
    )
    return model


def train_neural_network(X_train, X_test, y_train, y_test, experiment_name):
    params = {
        "layers": "128-64-32-1",
        "dropout": 0.3,
        "optimizer": "adam",
        "learning_rate": 0.001,
        "batch_size": 256,
        "epochs": 50,
        "early_stopping_patience": 10,
    }

    with mlflow.start_run(run_name="NeuralNetwork"):
        mlflow.log_params(params)
        mlflow.set_tag("model_type", "NeuralNetwork")

        model = build_nn(X_train.shape[1])

        callbacks = [
            EarlyStopping(monitor="val_auc", patience=10, restore_best_weights=True, mode="max"),
            ReduceLROnPlateau(monitor="val_loss", patience=5, factor=0.5, verbose=0),
        ]

        history = model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=params["epochs"],
            batch_size=params["batch_size"],
            callbacks=callbacks,
            verbose=0
        )

        y_prob = model.predict(X_test, verbose=0).flatten()
        y_pred = (y_prob >= 0.5).astype(int)
        metrics = compute_metrics(y_test, y_pred, y_prob)

        # Log per-epoch metrics
        for epoch, (loss, auc) in enumerate(zip(history.history["val_loss"], history.history["val_auc"])):
            mlflow.log_metric("val_loss", loss, step=epoch)
            mlflow.log_metric("val_auc", auc, step=epoch)

        mlflow.log_metrics(metrics)
        mlflow.tensorflow.log_model(model, "neural_network_model")

        print("\n[NeuralNetwork] Metrics:", metrics)
        print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))

        return model, metrics, y_pred, y_prob, history
