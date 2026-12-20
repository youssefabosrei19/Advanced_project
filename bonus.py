"""Optional bonus challenges implementation:
1. Automatic Model Selection (validation-metric driven).
2. Dynamic Decision Threshold Analysis.
3. Robustness Testing under controlled missingness, noise, and extreme inputs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.evaluate import compute_classification_metrics, compute_regression_metrics
from src.preprocessing import RANDOM_STATE


def select_best_models(
    reg_cv_table: pd.DataFrame,
    clf_cv_table: pd.DataFrame,
    fitted_regressors: dict[str, Any],
    fitted_classifiers: dict[str, Any],
    models_dir: Path,
) -> dict[str, Any]:
    """Automatically select and persist best regressor & classifier based on CV validation."""
    best_reg_row = reg_cv_table.sort_values("cv_rmse_log", ascending=True).iloc[0]
    best_reg_name = str(best_reg_row["model_name"])

    best_clf_row = clf_cv_table.sort_values("cv_roc_auc", ascending=False).iloc[0]
    best_clf_name = str(best_clf_row["model_name"])

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted_regressors[best_reg_name], models_dir / "best_regressor.joblib", compress=3)
    joblib.dump(fitted_classifiers[best_clf_name], models_dir / "best_classifier.joblib", compress=3)

    return {
        "regression_selection_criterion": "Lowest 5-fold CV RMSE (log1p scale)",
        "selected_regressor": best_reg_name,
        "selected_regressor_cv_rmse_log": float(best_reg_row["cv_rmse_log"]),
        "selected_regressor_cv_r2_log": float(best_reg_row["cv_r2_log"]),
        "classification_selection_criterion": "Highest 5-fold CV ROC-AUC",
        "selected_classifier": best_clf_name,
        "selected_classifier_cv_roc_auc": float(best_clf_row["cv_roc_auc"]),
        "selected_classifier_cv_f1": float(best_clf_row["cv_f1"]),
    }


def evaluate_threshold_sweep(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Evaluate classification metrics and confusion counts across decision thresholds."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2)
    rows = [compute_classification_metrics(y_true, y_prob, float(t)) for t in thresholds]
    return pd.DataFrame(rows)


def run_robustness_testing(
    best_reg_pipe: Any,
    best_clf_pipe: Any,
    X_test: pd.DataFrame,
    y_reg_test: np.ndarray,
    y_clf_test: np.ndarray,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Evaluate model robustness under controlled missingness, noise, and extreme outliers."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    def _eval_variant(scenario: str, severity: str, X_mod: pd.DataFrame) -> None:
        reg_pred = best_reg_pipe.predict(X_mod)
        clf_prob = best_clf_pipe.predict_proba(X_mod)[:, 1]
        r_m = compute_regression_metrics(y_reg_test, reg_pred)
        c_m = compute_classification_metrics(y_clf_test, clf_prob, threshold=0.5)
        rows.append(
            {
                "scenario": scenario,
                "severity": severity,
                "reg_rmse_log": r_m["rmse_log"],
                "reg_r2_log": r_m["r2_log"],
                "reg_mae_millions": r_m["mae_millions"],
                "clf_roc_auc": c_m["roc_auc"],
                "clf_f1": c_m["f1"],
                "clf_accuracy": c_m["accuracy"],
            }
        )

    # Clean baseline
    _eval_variant("Clean Baseline", "0%", X_test.copy())

    # 1. Controlled missing values across feature columns
    target_cols = ["Year_of_Release", "Critic_Score", "Critic_Count", "User_Score", "User_Count", "Rating"]
    for frac in [0.10, 0.25, 0.50]:
        X_miss = X_test.copy()
        for col in target_cols:
            mask = rng.random(len(X_miss)) < frac
            X_miss.loc[mask, col] = np.nan
        _eval_variant("Missing Values", f"{int(frac * 100)}%", X_miss)

    # 2. Controlled Gaussian noise on numeric predictors
    num_cols = ["Year_of_Release", "Critic_Score", "Critic_Count", "User_Score", "User_Count"]
    for sigma_mult in [0.1, 0.3, 0.5]:
        X_noise = X_test.copy()
        for col in num_cols:
            col_vals = X_noise[col].astype(float)
            std = float(np.nanstd(col_vals))
            if std > 0:
                valid = col_vals.notna()
                noise = rng.normal(0.0, sigma_mult * std, size=int(valid.sum()))
                noisy = col_vals.loc[valid] + noise
                if col in ["Critic_Count", "User_Count"]:
                    noisy = np.clip(noisy, 0.0, None)
                elif col == "Critic_Score":
                    noisy = np.clip(noisy, 0.0, 100.0)
                elif col == "User_Score":
                    noisy = np.clip(noisy, 0.0, 10.0)
                X_noise.loc[valid, col] = noisy
        _eval_variant("Gaussian Noise", f"{sigma_mult} std", X_noise)

    # 3. Extreme outlier injections on 10% of numeric count columns
    for mult in [3.0, 5.0]:
        X_ext = X_test.copy()
        mask = rng.random(len(X_ext)) < 0.10
        for col in ["Critic_Count", "User_Count"]:
            valid = mask & X_ext[col].notna()
            X_ext.loc[valid, col] = X_ext.loc[valid, col].astype(float) * mult
        _eval_variant("Extreme Outliers", f"{mult}x on 10% rows", X_ext)

    df_res = pd.DataFrame(rows)
    base_rmse = float(df_res.loc[0, "reg_rmse_log"])
    base_auc = float(df_res.loc[0, "clf_roc_auc"])
    df_res["delta_rmse_log"] = df_res["reg_rmse_log"] - base_rmse
    df_res["delta_roc_auc"] = df_res["clf_roc_auc"] - base_auc
    return df_res
