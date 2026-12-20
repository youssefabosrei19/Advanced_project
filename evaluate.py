"""Evaluation metrics for regression, classification, and clustering tasks."""

from __future__ import annotations

import os
import tempfile
import time
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)


def compute_regression_metrics(
    y_true_log: np.ndarray,
    y_pred_log: np.ndarray,
) -> dict[str, float]:
    """Compute regression metrics on log1p scale and back-transformed million units."""
    y_true_log = np.asarray(y_true_log, dtype=float)
    y_pred_log = np.asarray(y_pred_log, dtype=float)

    mae_log = float(mean_absolute_error(y_true_log, y_pred_log))
    mse_log = float(mean_squared_error(y_true_log, y_pred_log))
    rmse_log = float(np.sqrt(mse_log))
    r2_log = float(r2_score(y_true_log, y_pred_log))

    # Back-transform from log1p(Global_Sales) to million units
    y_true_m = np.expm1(y_true_log)
    y_pred_m = np.expm1(np.clip(y_pred_log, 0.0, 5.0))

    mae_m = float(mean_absolute_error(y_true_m, y_pred_m))
    mse_m = float(mean_squared_error(y_true_m, y_pred_m))
    rmse_m = float(np.sqrt(mse_m))
    r2_m = float(r2_score(y_true_m, y_pred_m))

    return {
        "mae_log": mae_log,
        "mse_log": mse_log,
        "rmse_log": rmse_log,
        "r2_log": r2_log,
        "mae_millions": mae_m,
        "mse_millions": mse_m,
        "rmse_millions": rmse_m,
        "r2_millions": r2_m,
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute binary classification metrics including specificity and ROC-AUC."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "specificity": specificity,
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def compute_clustering_metrics(X: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Compute Silhouette, Davies-Bouldin, and Calinski-Harabasz scores."""
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2:
        return {
            "silhouette": float("nan"),
            "davies_bouldin": float("nan"),
            "calinski_harabasz": float("nan"),
        }
    return {
        "silhouette": float(silhouette_score(X, labels)),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
    }


def measure_model_size_kb(estimator: Any) -> float:
    """Measure serialized joblib size of a fitted estimator in kilobytes."""
    with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        joblib.dump(estimator, tmp_path, compress=3)
        return float(os.path.getsize(tmp_path) / 1024.0)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def timed_fit_predict(
    estimator: Any,
    X_train: Any,
    y_train: Any,
    X_eval: Any,
) -> tuple[Any, float, float]:
    """Fit estimator and measure fit & inference times in seconds."""
    t0 = time.perf_counter()
    estimator.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    if hasattr(estimator, "predict_proba"):
        preds = estimator.predict_proba(X_eval)[:, 1]
    else:
        preds = estimator.predict(X_eval)
    infer_time = time.perf_counter() - t1
    return preds, float(fit_time), float(infer_time)
