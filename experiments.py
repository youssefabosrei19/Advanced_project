"""Controlled experimental analysis E01-E09 using consistent CV splits."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.evaluate import compute_clustering_metrics
from src.preprocessing import RANDOM_STATE, build_feature_pipeline


def _cv_clf_score(
    pipe: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    cv: StratifiedKFold,
) -> dict[str, float]:
    t0 = time.perf_counter()
    res = cross_validate(
        pipe,
        X,
        y,
        cv=cv,
        scoring={"roc_auc": "roc_auc", "f1": "f1", "accuracy": "accuracy"},
        n_jobs=-1,
    )
    elapsed = time.perf_counter() - t0
    return {
        "cv_roc_auc": float(np.mean(res["test_roc_auc"])),
        "cv_roc_auc_std": float(np.std(res["test_roc_auc"])),
        "cv_f1": float(np.mean(res["test_f1"])),
        "cv_accuracy": float(np.mean(res["test_accuracy"])),
        "cv_time_sec": float(elapsed),
    }


def _cv_reg_score(
    pipe: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    cv: Any,
) -> dict[str, float]:
    t0 = time.perf_counter()
    res = cross_validate(
        pipe,
        X,
        y,
        cv=cv,
        scoring={
            "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error",
            "r2": "r2",
        },
        n_jobs=-1,
    )
    elapsed = time.perf_counter() - t0
    return {
        "cv_rmse_log": float(-np.mean(res["test_rmse"])),
        "cv_rmse_log_std": float(np.std(-res["test_rmse"])),
        "cv_mae_log": float(-np.mean(res["test_mae"])),
        "cv_r2_log": float(np.mean(res["test_r2"])),
        "cv_time_sec": float(elapsed),
    }


def run_e01_missing_values(
    X_dev: pd.DataFrame,
    y_clf_dev: np.ndarray,
    y_reg_dev: np.ndarray,
    cv: StratifiedKFold,
) -> pd.DataFrame:
    """E01: Compare missing value imputation strategies (+ untreated native NaN baseline)."""
    reg_cv = list(cv.split(X_dev, y_clf_dev))
    rows: list[dict[str, Any]] = []
    for imp in ["median", "mean", "knn", "iterative"]:
        clf_pipe = Pipeline(
            [
                ("prep", build_feature_pipeline(imputation=imp, scaling="standard")),
                ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        )
        reg_pipe = Pipeline(
            [
                ("prep", build_feature_pipeline(imputation=imp, scaling="standard")),
                ("model", Ridge(alpha=1.0, random_state=RANDOM_STATE)),
            ]
        )
        c_m = _cv_clf_score(clf_pipe, X_dev, y_clf_dev, cv)
        r_m = _cv_reg_score(reg_pipe, X_dev, y_reg_dev, reg_cv)
        rows.append(
            {
                "experiment": "E01_Missing_Values",
                "variant": f"Logistic/Ridge + {imp}",
                "imputation": imp,
                **c_m,
                **{f"reg_{k}": v for k, v in r_m.items()},
            }
        )

    # Untreated native NaN baseline using HistGradientBoosting (supports NaN natively)
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    from src.preprocessing import GameFeatureEngineer

    raw_prep = Pipeline(
        [
            ("engineer", GameFeatureEngineer(use_engineered=True)),
            (
                "ct",
                ColumnTransformer(
                    [
                        (
                            "num",
                            "passthrough",
                            [
                                "Year_of_Release",
                                "Critic_Score",
                                "Critic_Count",
                                "User_Score",
                                "User_Count",
                                "Critic_Missing_Flag",
                                "User_Missing_Flag",
                                "Log_Critic_Count",
                                "Log_User_Count",
                                "Publisher_Freq_Log",
                                "Developer_Freq_Log",
                                "Game_Age",
                                "Score_Gap",
                                "Critic_Weighted",
                                "User_Weighted",
                            ],
                        ),
                        (
                            "cat",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                            ["Platform_Grouped", "Platform_Family", "Genre", "Rating"],
                        ),
                    ]
                ),
            ),
        ]
    )
    hgb_clf_untreated = Pipeline(
        [
            ("prep", raw_prep),
            ("model", HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
        ]
    )
    hgb_reg_untreated = Pipeline(
        [
            ("prep", raw_prep),
            ("model", HistGradientBoostingRegressor(random_state=RANDOM_STATE)),
        ]
    )
    hgb_clf_med = Pipeline(
        [
            ("prep", build_feature_pipeline(imputation="median", scaling="none")),
            ("model", HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
        ]
    )
    hgb_reg_med = Pipeline(
        [
            ("prep", build_feature_pipeline(imputation="median", scaling="none")),
            ("model", HistGradientBoostingRegressor(random_state=RANDOM_STATE)),
        ]
    )
    for label, cp, rp in [
        ("HistGB_untreated_NaN", hgb_clf_untreated, hgb_reg_untreated),
        ("HistGB_median_imputed", hgb_clf_med, hgb_reg_med),
    ]:
        c_m = _cv_clf_score(cp, X_dev, y_clf_dev, cv)
        r_m = _cv_reg_score(rp, X_dev, y_reg_dev, reg_cv)
        rows.append(
            {
                "experiment": "E01_Missing_Values",
                "variant": label,
                "imputation": "untreated" if "untreated" in label else "median",
                **c_m,
                **{f"reg_{k}": v for k, v in r_m.items()},
            }
        )

    return pd.DataFrame(rows)


def run_e02_outliers(
    X_dev: pd.DataFrame,
    y_clf_dev: np.ndarray,
    y_reg_dev: np.ndarray,
    cv: StratifiedKFold,
) -> pd.DataFrame:
    """E02: Compare retaining valid observations vs IQR and Z-score outlier clipping."""
    reg_cv = list(cv.split(X_dev, y_clf_dev))
    rows: list[dict[str, Any]] = []
    for method in ["none", "iqr", "zscore"]:
        clf_pipe = Pipeline(
            [
                ("prep", build_feature_pipeline(outlier_method=method, scaling="standard")),
                ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        )
        reg_pipe = Pipeline(
            [
                ("prep", build_feature_pipeline(outlier_method=method, scaling="standard")),
                ("model", Ridge(alpha=1.0, random_state=RANDOM_STATE)),
            ]
        )
        c_m = _cv_clf_score(clf_pipe, X_dev, y_clf_dev, cv)
        r_m = _cv_reg_score(reg_pipe, X_dev, y_reg_dev, reg_cv)
        rows.append(
            {
                "experiment": "E02_Outliers",
                "variant": f"outlier_{method}",
                **c_m,
                **{f"reg_{k}": v for k, v in r_m.items()},
            }
        )
    return pd.DataFrame(rows)


def run_e03_scaling(
    X_dev: pd.DataFrame,
    y_clf_dev: np.ndarray,
    y_reg_dev: np.ndarray,
    cv: StratifiedKFold,
) -> pd.DataFrame:
    """E03: Compare no scaling vs StandardScaler vs MinMaxScaler across model families."""
    reg_cv = list(cv.split(X_dev, y_clf_dev))
    rows: list[dict[str, Any]] = []
    for scaling in ["none", "standard", "minmax"]:
        for model_name, clf_model, reg_model in [
            (
                "Linear/Logistic",
                LogisticRegression(max_iter=1500, random_state=RANDOM_STATE),
                Ridge(alpha=1.0, random_state=RANDOM_STATE),
            ),
            (
                "DecisionTree",
                DecisionTreeClassifier(max_depth=8, random_state=RANDOM_STATE),
                DecisionTreeRegressor(max_depth=8, random_state=RANDOM_STATE),
            ),
        ]:
            clf_pipe = Pipeline(
                [("prep", build_feature_pipeline(scaling=scaling)), ("model", clf_model)]
            )
            reg_pipe = Pipeline(
                [("prep", build_feature_pipeline(scaling=scaling)), ("model", reg_model)]
            )
            c_m = _cv_clf_score(clf_pipe, X_dev, y_clf_dev, cv)
            r_m = _cv_reg_score(reg_pipe, X_dev, y_reg_dev, reg_cv)
            rows.append(
                {
                    "experiment": "E03_Scaling",
                    "model_family": model_name,
                    "scaling": scaling,
                    **c_m,
                    **{f"reg_{k}": v for k, v in r_m.items()},
                }
            )
    return pd.DataFrame(rows)


def run_e04_features(
    X_dev: pd.DataFrame,
    y_clf_dev: np.ndarray,
    y_reg_dev: np.ndarray,
    cv: StratifiedKFold,
) -> pd.DataFrame:
    """E04: Compare original vs engineered vs SelectKBest-selected features."""
    reg_cv = list(cv.split(X_dev, y_clf_dev))
    rows: list[dict[str, Any]] = []
    configs = [
        ("original_features", False, None),
        ("engineered_all", True, None),
        ("engineered_top20_selected", True, 20),
    ]
    for label, use_eng, sel_k in configs:
        clf_pipe = Pipeline(
            [
                (
                    "prep",
                    build_feature_pipeline(
                        use_engineered=use_eng,
                        selection_k=sel_k,
                        selection_task="classification",
                    ),
                ),
                ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        )
        reg_pipe = Pipeline(
            [
                (
                    "prep",
                    build_feature_pipeline(
                        use_engineered=use_eng,
                        selection_k=sel_k,
                        selection_task="regression",
                    ),
                ),
                ("model", Ridge(alpha=1.0, random_state=RANDOM_STATE)),
            ]
        )
        c_m = _cv_clf_score(clf_pipe, X_dev, y_clf_dev, cv)
        r_m = _cv_reg_score(reg_pipe, X_dev, y_reg_dev, reg_cv)
        rows.append(
            {
                "experiment": "E04_Features",
                "variant": label,
                **c_m,
                **{f"reg_{k}": v for k, v in r_m.items()},
            }
        )
    return pd.DataFrame(rows)


def run_e05_pca(
    X_dev: pd.DataFrame,
    y_clf_dev: np.ndarray,
    y_reg_dev: np.ndarray,
    cv: StratifiedKFold,
) -> pd.DataFrame:
    """E05: Compare with vs without PCA dimensionality reduction."""
    reg_cv = list(cv.split(X_dev, y_clf_dev))
    rows: list[dict[str, Any]] = []
    for use_pca, pca_comp, label in [
        (False, 0.95, "No_PCA"),
        (True, 0.95, "PCA_95pct_var"),
        (True, 10, "PCA_10_components"),
    ]:
        clf_pipe = Pipeline(
            [
                ("prep", build_feature_pipeline(use_pca=use_pca, pca_components=pca_comp)),
                ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        )
        reg_pipe = Pipeline(
            [
                ("prep", build_feature_pipeline(use_pca=use_pca, pca_components=pca_comp)),
                ("model", LinearRegression()),
            ]
        )
        c_m = _cv_clf_score(clf_pipe, X_dev, y_clf_dev, cv)
        r_m = _cv_reg_score(reg_pipe, X_dev, y_reg_dev, reg_cv)
        rows.append(
            {
                "experiment": "E05_PCA",
                "variant": label,
                **c_m,
                **{f"reg_{k}": v for k, v in r_m.items()},
            }
        )
    return pd.DataFrame(rows)


def run_e07_ensemble_study(
    X_dev: pd.DataFrame,
    y_clf_dev: np.ndarray,
    y_reg_dev: np.ndarray,
    cv: StratifiedKFold,
) -> pd.DataFrame:
    """E07: Single Decision Tree vs AdaBoost across n_estimators and learning_rate."""
    reg_cv = list(cv.split(X_dev, y_clf_dev))
    rows: list[dict[str, Any]] = []
    prep = build_feature_pipeline(scaling="none")

    # Single Decision Trees (varying depth)
    for depth in [3, 6, None]:
        label = f"SingleTree_depth_{depth}"
        clf_pipe = Pipeline(
            [
                ("prep", prep),
                ("model", DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)),
            ]
        )
        reg_pipe = Pipeline(
            [
                ("prep", prep),
                ("model", DecisionTreeRegressor(max_depth=depth, random_state=RANDOM_STATE)),
            ]
        )
        c_m = _cv_clf_score(clf_pipe, X_dev, y_clf_dev, cv)
        r_m = _cv_reg_score(reg_pipe, X_dev, y_reg_dev, reg_cv)
        rows.append(
            {
                "experiment": "E07_Ensemble",
                "model_type": "DecisionTree",
                "config": label,
                **c_m,
                **{f"reg_{k}": v for k, v in r_m.items()},
            }
        )

    # AdaBoost (varying n_estimators and learning_rate)
    for n_est in [50, 100]:
        for lr in [0.1, 0.5]:
            label = f"AdaBoost_n{n_est}_lr{lr}"
            clf_pipe = Pipeline(
                [
                    ("prep", prep),
                    (
                        "model",
                        AdaBoostClassifier(
                            estimator=DecisionTreeClassifier(max_depth=2, random_state=RANDOM_STATE),
                            n_estimators=n_est,
                            learning_rate=lr,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            )
            reg_pipe = Pipeline(
                [
                    ("prep", prep),
                    (
                        "model",
                        AdaBoostRegressor(
                            estimator=DecisionTreeRegressor(max_depth=3, random_state=RANDOM_STATE),
                            n_estimators=n_est,
                            learning_rate=lr,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            )
            c_m = _cv_clf_score(clf_pipe, X_dev, y_clf_dev, cv)
            r_m = _cv_reg_score(reg_pipe, X_dev, y_reg_dev, reg_cv)
            rows.append(
                {
                    "experiment": "E07_Ensemble",
                    "model_type": "AdaBoost",
                    "config": label,
                    **c_m,
                    **{f"reg_{k}": v for k, v in r_m.items()},
                }
            )
    return pd.DataFrame(rows)


def run_e08_kmeans_init(
    X_cluster_scaled: np.ndarray,
    k: int = 4,
    seeds: list[int] | None = None,
) -> pd.DataFrame:
    """E08: Compare K-Means random initialization vs K-Means++ across repeated runs."""
    if seeds is None:
        seeds = [0, 7, 13, 21, 42, 77, 99, 123, 256, 999]
    rows: list[dict[str, Any]] = []
    for init_method in ["random", "k-means++"]:
        for seed in seeds:
            t0 = time.perf_counter()
            km = KMeans(n_clusters=k, init=init_method, n_init=1, random_state=seed)
            labels = km.fit_predict(X_cluster_scaled)
            elapsed = time.perf_counter() - t0
            c_metrics = compute_clustering_metrics(X_cluster_scaled, labels)
            rows.append(
                {
                    "experiment": "E08_Initialization",
                    "init_method": init_method,
                    "seed": seed,
                    "k": k,
                    "inertia": float(km.inertia_),
                    "n_iter": int(km.n_iter_),
                    "fit_time_sec": float(elapsed),
                    **c_metrics,
                }
            )
    return pd.DataFrame(rows)


def run_e09_clustering_comparison(
    X_cluster_sample: np.ndarray,
    k_range: range = range(2, 9),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """E09: K-Means++ elbow/silhouette selection + comparison vs Hierarchical linkages."""
    elbow_rows: list[dict[str, Any]] = []
    for k in k_range:
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_cluster_sample)
        metrics = compute_clustering_metrics(X_cluster_sample, labels)
        elbow_rows.append(
            {
                "k": k,
                "inertia": float(km.inertia_),
                "n_iter": int(km.n_iter_),
                **metrics,
            }
        )
    elbow_df = pd.DataFrame(elbow_rows)

    best_k = int(elbow_df.loc[elbow_df["silhouette"].idxmax(), "k"])

    comp_rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    km_best = KMeans(n_clusters=best_k, init="k-means++", n_init=10, random_state=RANDOM_STATE)
    km_labels = km_best.fit_predict(X_cluster_sample)
    km_time = time.perf_counter() - t0
    comp_rows.append(
        {
            "experiment": "E09_Clustering",
            "algorithm": "K-Means++",
            "linkage": "N/A",
            "k": best_k,
            "fit_time_sec": float(km_time),
            **compute_clustering_metrics(X_cluster_sample, km_labels),
        }
    )

    for linkage_method in ["ward", "complete", "average"]:
        t0 = time.perf_counter()
        agg = AgglomerativeClustering(n_clusters=best_k, linkage=linkage_method)
        agg_labels = agg.fit_predict(X_cluster_sample)
        agg_time = time.perf_counter() - t0
        comp_rows.append(
            {
                "experiment": "E09_Clustering",
                "algorithm": "AgglomerativeClustering",
                "linkage": linkage_method,
                "k": best_k,
                "fit_time_sec": float(agg_time),
                **compute_clustering_metrics(X_cluster_sample, agg_labels),
            }
        )

    return elbow_df, pd.DataFrame(comp_rows)
