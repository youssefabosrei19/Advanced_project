"""End-to-end training, hyperparameter tuning, E01-E09 experimentation, and bonus pipeline."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bonus import evaluate_threshold_sweep, run_robustness_testing, select_best_models
from src.evaluate import (
    compute_classification_metrics,
    compute_clustering_metrics,
    compute_regression_metrics,
    measure_model_size_kb,
)
from src.experiments import (
    run_e01_missing_values,
    run_e02_outliers,
    run_e03_scaling,
    run_e04_features,
    run_e05_pca,
    run_e07_ensemble_study,
    run_e08_kmeans_init,
    run_e09_clustering_comparison,
)
from src.preprocessing import (
    RAW_FEATURE_COLUMNS,
    RANDOM_STATE,
    build_feature_pipeline,
    load_and_clean_csv,
)


def _create_sample_inputs(df_test: pd.DataFrame, sample_dir: Path) -> None:
    """Create sample CSVs for manual testing, live demo edge cases, and error handling."""
    sample_dir.mkdir(parents=True, exist_ok=True)

    # 1. Clean valid sample (10 games)
    valid = df_test[["Name"] + RAW_FEATURE_COLUMNS].dropna(subset=["Critic_Score", "User_Score"]).head(10)
    valid.to_csv(sample_dir / "valid_games.csv", index=False)

    # 2. Messy edge-case CSV: missing values, 'tbd', unknown category, reordered columns
    messy = valid.head(6).copy()
    messy["User_Score"] = messy["User_Score"].astype(object)
    messy.iloc[0, messy.columns.get_loc("Critic_Score")] = np.nan
    messy.iloc[1, messy.columns.get_loc("User_Score")] = "tbd"
    messy.iloc[2, messy.columns.get_loc("Platform")] = "NEW_CONSOLE_X"
    messy.iloc[3, messy.columns.get_loc("Genre")] = "VR_Esports"
    messy.iloc[4, messy.columns.get_loc("Rating")] = np.nan
    messy.iloc[5, messy.columns.get_loc("Year_of_Release")] = np.nan
    # Reorder columns deliberately
    reordered_cols = ["Genre", "Platform", "Name", "User_Score", "Critic_Score", "Year_of_Release", "Rating", "Publisher", "Developer", "Critic_Count", "User_Count"]
    messy[reordered_cols].to_csv(sample_dir / "messy_edge_cases.csv", index=False)

    # 3. Invalid input CSV for error-handling verification
    invalid = pd.DataFrame(
        [
            {
                "Name": "Broken Game 1",
                "Platform": "PS4",
                "Year_of_Release": 2099,
                "Genre": "Action",
                "Publisher": "TestPub",
                "Critic_Score": 150,
                "Critic_Count": -5,
                "User_Score": "not_a_number",
                "User_Count": 10,
                "Developer": "TestDev",
                "Rating": "M",
            }
        ]
    )
    invalid.to_csv(sample_dir / "invalid_inputs.csv", index=False)


def main() -> None:
    raw_csv = PROJECT_ROOT / "data" / "raw" / "Video_Games_Sales_as_at_22_Dec_2016.csv"
    processed_dir = PROJECT_ROOT / "data" / "processed"
    models_dir = PROJECT_ROOT / "models"
    results_dir = PROJECT_ROOT / "results"
    sample_dir = PROJECT_ROOT / "sample_inputs"

    for d in [processed_dir, models_dir, results_dir, sample_dir]:
        d.mkdir(parents=True, exist_ok=True)

    print("1) Loading and cleaning raw dataset...")
    df_clean, audit = load_and_clean_csv(raw_csv)
    df_clean.to_csv(processed_dir / "cleaned_games.csv", index=False)
    with open(results_dir / "audit_report.json", "w", encoding="utf-8") as f:
        json.dump(asdict(audit), f, indent=2)
    print(f"   Raw shape: ({audit.initial_rows}, {audit.initial_cols}) -> Clean shape: ({audit.final_rows}, {audit.final_cols})")

    # Consistent stratified split (80% dev, 20% independent test)
    train_idx, test_idx = train_test_split(
        df_clean.index,
        test_size=0.20,
        stratify=df_clean["Hit"],
        random_state=RANDOM_STATE,
    )
    df_dev = df_clean.loc[train_idx].reset_index(drop=True)
    df_test = df_clean.loc[test_idx].reset_index(drop=True)
    df_dev.to_csv(processed_dir / "train_games.csv", index=False)
    df_test.to_csv(processed_dir / "test_games.csv", index=False)

    X_dev = df_dev[RAW_FEATURE_COLUMNS].copy()
    y_reg_dev = df_dev["Log_Global_Sales"].to_numpy()
    y_clf_dev = df_dev["Hit"].to_numpy()

    X_test = df_test[RAW_FEATURE_COLUMNS].copy()
    y_reg_test = df_test["Log_Global_Sales"].to_numpy()
    y_clf_test = df_test["Hit"].to_numpy()

    _create_sample_inputs(df_test, sample_dir)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    reg_cv = list(cv.split(X_dev, y_clf_dev))

    # ------------------------------------------------------------------
    # 2) Train, Tune (E06), and Evaluate Regression Models
    # ------------------------------------------------------------------
    print("2) Training and tuning regression models...")
    reg_specs: dict[str, dict[str, Any]] = {
        "LinearRegression": {
            "scaling": "standard",
            "default": LinearRegression(),
            "search_cls": None,
            "param_grid": None,
        },
        "DecisionTreeRegressor": {
            "scaling": "none",
            "default": DecisionTreeRegressor(random_state=RANDOM_STATE),
            "search_cls": GridSearchCV,
            "param_grid": {
                "model__max_depth": [5, 8, 12],
                "model__min_samples_leaf": [15, 35],
                "model__ccp_alpha": [0.0, 0.001],
            },
        },
        "AdaBoostRegressor": {
            "scaling": "none",
            "default": AdaBoostRegressor(
                estimator=DecisionTreeRegressor(max_depth=3, random_state=RANDOM_STATE),
                n_estimators=50,
                random_state=RANDOM_STATE,
            ),
            "search_cls": GridSearchCV,
            "param_grid": {
                "model__n_estimators": [50, 100],
                "model__learning_rate": [0.05, 0.2],
            },
        },
        "RandomForestRegressor": {
            "scaling": "none",
            "default": RandomForestRegressor(n_estimators=60, random_state=RANDOM_STATE, n_jobs=1),
            "search_cls": RandomizedSearchCV,
            "param_grid": {
                "model__n_estimators": [80, 120],
                "model__max_depth": [10, 14, 18],
                "model__min_samples_leaf": [3, 8, 15],
            },
        },
        "HistGradientBoostingRegressor": {
            "scaling": "none",
            "default": HistGradientBoostingRegressor(random_state=RANDOM_STATE),
            "search_cls": RandomizedSearchCV,
            "param_grid": {
                "model__learning_rate": [0.03, 0.06, 0.1],
                "model__max_iter": [150, 250, 350],
                "model__max_leaf_nodes": [20, 31, 50],
                "model__min_samples_leaf": [15, 30],
            },
        },
    }

    reg_cv_rows: list[dict[str, Any]] = []
    reg_test_rows: list[dict[str, Any]] = []
    e06_rows: list[dict[str, Any]] = []
    fitted_regressors: dict[str, Any] = {}

    for name, spec in reg_specs.items():
        base_pipe = Pipeline(
            [
                ("prep", build_feature_pipeline(imputation="median", scaling=spec["scaling"])),
                ("model", spec["default"]),
            ]
        )
        # Default CV score (for E06 comparison)
        def_cv = cross_validate(
            base_pipe,
            X_dev,
            y_reg_dev,
            cv=reg_cv,
            scoring={"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"},
            n_jobs=1,
        )
        def_rmse = float(-np.mean(def_cv["test_rmse"]))
        def_r2 = float(np.mean(def_cv["test_r2"]))

        if spec["search_cls"] is not None:
            if spec["search_cls"] is GridSearchCV:
                search = GridSearchCV(
                    base_pipe,
                    param_grid=spec["param_grid"],
                    cv=reg_cv,
                    scoring="neg_root_mean_squared_error",
                    n_jobs=-1,
                )
            else:
                search = RandomizedSearchCV(
                    base_pipe,
                    param_distributions=spec["param_grid"],
                    n_iter=6,
                    cv=reg_cv,
                    scoring="neg_root_mean_squared_error",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                )
            t0 = time.perf_counter()
            search.fit(X_dev, y_reg_dev)
            tune_time = time.perf_counter() - t0
            best_pipe = search.best_estimator_
            best_params = search.best_params_
            tuned_cv = cross_validate(
                best_pipe,
                X_dev,
                y_reg_dev,
                cv=reg_cv,
                scoring={"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"},
                n_jobs=1,
            )
            tuned_rmse = float(-np.mean(tuned_cv["test_rmse"]))
            tuned_mae = float(-np.mean(tuned_cv["test_mae"]))
            tuned_r2 = float(np.mean(tuned_cv["test_r2"]))
        else:
            t0 = time.perf_counter()
            best_pipe = base_pipe.fit(X_dev, y_reg_dev)
            tune_time = time.perf_counter() - t0
            best_params = {}
            tuned_rmse = def_rmse
            tuned_mae = float(-np.mean(def_cv["test_mae"]))
            tuned_r2 = def_r2

        # Measure refit & inference timing on full dev -> test
        t_fit0 = time.perf_counter()
        best_pipe.fit(X_dev, y_reg_dev)
        fit_time = time.perf_counter() - t_fit0

        t_inf0 = time.perf_counter()
        y_pred_test = best_pipe.predict(X_test)
        infer_time = time.perf_counter() - t_inf0

        test_m = compute_regression_metrics(y_reg_test, y_pred_test)
        size_kb = measure_model_size_kb(best_pipe)

        fitted_regressors[name] = best_pipe
        joblib.dump(best_pipe, models_dir / f"reg_{name}.joblib", compress=3)

        reg_cv_rows.append(
            {
                "model_name": name,
                "cv_rmse_log": tuned_rmse,
                "cv_mae_log": tuned_mae,
                "cv_r2_log": tuned_r2,
                "tune_time_sec": float(tune_time),
                "best_params": json.dumps(best_params),
            }
        )
        reg_test_rows.append(
            {
                "model_name": name,
                **test_m,
                "fit_time_sec": float(fit_time),
                "infer_time_sec": float(infer_time),
                "model_size_kb": float(size_kb),
            }
        )
        e06_rows.append(
            {
                "experiment": "E06_Model_Tuning",
                "task": "Regression",
                "model_name": name,
                "default_cv_score": def_rmse,
                "tuned_cv_score": tuned_rmse,
                "metric": "CV_RMSE_log (lower better)",
                "improvement": float(def_rmse - tuned_rmse),
                "default_secondary": def_r2,
                "tuned_secondary": tuned_r2,
                "secondary_metric": "CV_R2_log",
            }
        )
        print(f"   [Reg] {name}: CV RMSE(log)={tuned_rmse:.4f}, Test R2(log)={test_m['r2_log']:.4f}, Test RMSE(M)={test_m['rmse_millions']:.4f}")

    reg_cv_df = pd.DataFrame(reg_cv_rows)
    reg_test_df = pd.DataFrame(reg_test_rows)
    reg_cv_df.to_csv(results_dir / "regression_cv_results.csv", index=False)
    reg_test_df.to_csv(results_dir / "regression_test_results.csv", index=False)

    # ------------------------------------------------------------------
    # 3) Train, Tune (E06), and Evaluate Classification Models
    # ------------------------------------------------------------------
    print("3) Training and tuning classification models...")
    clf_specs: dict[str, dict[str, Any]] = {
        "LogisticRegression": {
            "scaling": "standard",
            "default": LogisticRegression(max_iter=1500, random_state=RANDOM_STATE),
            "search_cls": GridSearchCV,
            "param_grid": {
                "model__C": [0.1, 1.0, 5.0],
                "model__class_weight": [None, "balanced"],
            },
        },
        "DecisionTreeClassifier": {
            "scaling": "none",
            "default": DecisionTreeClassifier(random_state=RANDOM_STATE),
            "search_cls": GridSearchCV,
            "param_grid": {
                "model__max_depth": [5, 8, 12],
                "model__min_samples_leaf": [15, 35],
                "model__ccp_alpha": [0.0, 0.001],
            },
        },
        "AdaBoostClassifier": {
            "scaling": "none",
            "default": AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=2, random_state=RANDOM_STATE),
                n_estimators=50,
                random_state=RANDOM_STATE,
            ),
            "search_cls": GridSearchCV,
            "param_grid": {
                "model__n_estimators": [50, 100],
                "model__learning_rate": [0.2, 0.8],
            },
        },
        "RandomForestClassifier": {
            "scaling": "none",
            "default": RandomForestClassifier(n_estimators=60, random_state=RANDOM_STATE, n_jobs=1),
            "search_cls": RandomizedSearchCV,
            "param_grid": {
                "model__n_estimators": [80, 120],
                "model__max_depth": [10, 14, 18],
                "model__min_samples_leaf": [3, 8, 15],
                "model__class_weight": [None, "balanced_subsample"],
            },
        },
        "HistGradientBoostingClassifier": {
            "scaling": "none",
            "default": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
            "search_cls": RandomizedSearchCV,
            "param_grid": {
                "model__learning_rate": [0.03, 0.06, 0.1],
                "model__max_iter": [150, 250, 350],
                "model__max_leaf_nodes": [20, 31, 50],
                "model__min_samples_leaf": [15, 30],
            },
        },
    }

    clf_cv_rows: list[dict[str, Any]] = []
    clf_test_rows: list[dict[str, Any]] = []
    fitted_classifiers: dict[str, Any] = {}
    test_probs_dict: dict[str, np.ndarray] = {}

    for name, spec in clf_specs.items():
        base_pipe = Pipeline(
            [
                ("prep", build_feature_pipeline(imputation="median", scaling=spec["scaling"])),
                ("model", spec["default"]),
            ]
        )
        def_cv = cross_validate(
            base_pipe,
            X_dev,
            y_clf_dev,
            cv=cv,
            scoring={"roc_auc": "roc_auc", "f1": "f1", "accuracy": "accuracy"},
            n_jobs=1,
        )
        def_auc = float(np.mean(def_cv["test_roc_auc"]))
        def_f1 = float(np.mean(def_cv["test_f1"]))

        if spec["search_cls"] is GridSearchCV:
            search = GridSearchCV(
                base_pipe,
                param_grid=spec["param_grid"],
                cv=cv,
                scoring="roc_auc",
                n_jobs=-1,
            )
        else:
            search = RandomizedSearchCV(
                base_pipe,
                param_distributions=spec["param_grid"],
                n_iter=6,
                cv=cv,
                scoring="roc_auc",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )

        t0 = time.perf_counter()
        search.fit(X_dev, y_clf_dev)
        tune_time = time.perf_counter() - t0
        best_pipe = search.best_estimator_
        best_params = search.best_params_

        tuned_cv = cross_validate(
            best_pipe,
            X_dev,
            y_clf_dev,
            cv=cv,
            scoring={"roc_auc": "roc_auc", "f1": "f1", "accuracy": "accuracy"},
            n_jobs=1,
        )
        tuned_auc = float(np.mean(tuned_cv["test_roc_auc"]))
        tuned_f1 = float(np.mean(tuned_cv["test_f1"]))
        tuned_acc = float(np.mean(tuned_cv["test_accuracy"]))

        t_fit0 = time.perf_counter()
        best_pipe.fit(X_dev, y_clf_dev)
        fit_time = time.perf_counter() - t_fit0

        t_inf0 = time.perf_counter()
        y_prob_test = best_pipe.predict_proba(X_test)[:, 1]
        infer_time = time.perf_counter() - t_inf0

        test_m = compute_classification_metrics(y_clf_test, y_prob_test, threshold=0.5)
        size_kb = measure_model_size_kb(best_pipe)

        fitted_classifiers[name] = best_pipe
        test_probs_dict[name] = y_prob_test
        joblib.dump(best_pipe, models_dir / f"clf_{name}.joblib", compress=3)

        clf_cv_rows.append(
            {
                "model_name": name,
                "cv_roc_auc": tuned_auc,
                "cv_f1": tuned_f1,
                "cv_accuracy": tuned_acc,
                "tune_time_sec": float(tune_time),
                "best_params": json.dumps(best_params),
            }
        )
        clf_test_rows.append(
            {
                "model_name": name,
                **test_m,
                "fit_time_sec": float(fit_time),
                "infer_time_sec": float(infer_time),
                "model_size_kb": float(size_kb),
            }
        )
        e06_rows.append(
            {
                "experiment": "E06_Model_Tuning",
                "task": "Classification",
                "model_name": name,
                "default_cv_score": def_auc,
                "tuned_cv_score": tuned_auc,
                "metric": "CV_ROC_AUC (higher better)",
                "improvement": float(tuned_auc - def_auc),
                "default_secondary": def_f1,
                "tuned_secondary": tuned_f1,
                "secondary_metric": "CV_F1",
            }
        )
        print(f"   [Clf] {name}: CV ROC-AUC={tuned_auc:.4f}, Test ROC-AUC={test_m['roc_auc']:.4f}, F1={test_m['f1']:.4f}")

    clf_cv_df = pd.DataFrame(clf_cv_rows)
    clf_test_df = pd.DataFrame(clf_test_rows)
    clf_cv_df.to_csv(results_dir / "classification_cv_results.csv", index=False)
    clf_test_df.to_csv(results_dir / "classification_test_results.csv", index=False)
    pd.DataFrame(e06_rows).to_csv(results_dir / "e06_model_tuning.csv", index=False)

    # ------------------------------------------------------------------
    # 4) Unsupervised Clustering (NO target labels or sales in inputs!)
    # ------------------------------------------------------------------
    print("4) Running unsupervised clustering (K-Means++ and Hierarchical)...")
    cluster_prep = build_feature_pipeline(imputation="median", scaling="standard", use_engineered=True)
    X_cluster_all = cluster_prep.fit_transform(df_clean[RAW_FEATURE_COLUMNS])

    # Representative sample (2,500 games) for Elbow/Silhouette & Hierarchical Clustering
    rng = np.random.default_rng(RANDOM_STATE)
    sample_idx = rng.choice(len(df_clean), size=min(2500, len(df_clean)), replace=False)
    X_cluster_sample = X_cluster_all[sample_idx]

    e09_elbow, e09_comp = run_e09_clustering_comparison(X_cluster_sample, k_range=range(2, 9))
    e09_elbow.to_csv(results_dir / "e09_kmeans_elbow_silhouette.csv", index=False)
    e09_comp.to_csv(results_dir / "e09_clustering_comparison.csv", index=False)

    # Choose optimal k from silhouette (or balanced elbow >=3 if k=2 is trivial)
    best_k = int(e09_elbow.loc[e09_elbow["silhouette"].idxmax(), "k"])
    if best_k == 2 and float(e09_elbow.loc[e09_elbow["k"] == 4, "silhouette"].iloc[0]) > 0.14:
        best_k_profile = 4
    else:
        best_k_profile = best_k

    # E08: Random vs K-Means++ initialization across 10 seeds
    e08_df = run_e08_kmeans_init(X_cluster_sample, k=best_k_profile)
    e08_df.to_csv(results_dir / "e08_kmeans_initialization.csv", index=False)

    # Fit production clustering pipeline on full clean data (unsupervised features only)
    cluster_pipeline = Pipeline(
        [
            ("prep", build_feature_pipeline(imputation="median", scaling="standard", use_engineered=True)),
            ("kmeans", KMeans(n_clusters=best_k_profile, init="k-means++", n_init=10, random_state=RANDOM_STATE)),
        ]
    )
    cluster_labels = cluster_pipeline.fit_predict(df_clean[RAW_FEATURE_COLUMNS])
    joblib.dump(cluster_pipeline, models_dir / "cluster_kmeans.joblib", compress=3)

    # PCA 2D projection for visualization in app/report
    pca_2d = PCA(n_components=2, random_state=RANDOM_STATE)
    coords_2d = pca_2d.fit_transform(cluster_pipeline.named_steps["prep"].transform(df_clean[RAW_FEATURE_COLUMNS]))
    df_clustered = df_clean[["Name", "Platform", "Year_of_Release", "Genre", "Rating", "Critic_Score", "User_Score", "Global_Sales"]].copy()
    df_clustered["Cluster"] = cluster_labels
    df_clustered["PCA_1"] = coords_2d[:, 0]
    df_clustered["PCA_2"] = coords_2d[:, 1]
    df_clustered.sample(min(3000, len(df_clustered)), random_state=RANDOM_STATE).to_csv(
        results_dir / "clustered_games_sample.csv", index=False
    )

    cluster_profiles = (
        df_clustered.groupby("Cluster")
        .agg(
            game_count=("Name", "count"),
            avg_year=("Year_of_Release", "mean"),
            avg_critic_score=("Critic_Score", "mean"),
            avg_user_score=("User_Score", "mean"),
            critic_rated_pct=("Critic_Score", lambda s: float(s.notna().mean() * 100.0)),
            top_genre=("Genre", lambda s: s.mode().iloc[0] if not s.mode().empty else "N/A"),
            top_platform=("Platform", lambda s: s.mode().iloc[0] if not s.mode().empty else "N/A"),
            median_global_sales=("Global_Sales", "median"),
        )
        .reset_index()
    )
    cluster_profiles.to_csv(results_dir / "cluster_profiles.csv", index=False)
    print(f"   Clustering complete: k={best_k_profile}, Silhouette(sample)={compute_clustering_metrics(X_cluster_sample, cluster_labels[sample_idx])['silhouette']:.4f}")

    # ------------------------------------------------------------------
    # 5) Run Experiments E01-E05 & E07
    # ------------------------------------------------------------------
    print("5) Running controlled experiments E01-E05 and E07...")
    run_e01_missing_values(X_dev, y_clf_dev, y_reg_dev, cv).to_csv(results_dir / "e01_missing_values.csv", index=False)
    run_e02_outliers(X_dev, y_clf_dev, y_reg_dev, cv).to_csv(results_dir / "e02_outliers.csv", index=False)
    run_e03_scaling(X_dev, y_clf_dev, y_reg_dev, cv).to_csv(results_dir / "e03_scaling.csv", index=False)
    run_e04_features(X_dev, y_clf_dev, y_reg_dev, cv).to_csv(results_dir / "e04_features.csv", index=False)
    run_e05_pca(X_dev, y_clf_dev, y_reg_dev, cv).to_csv(results_dir / "e05_pca.csv", index=False)
    run_e07_ensemble_study(X_dev, y_clf_dev, y_reg_dev, cv).to_csv(results_dir / "e07_ensemble_study.csv", index=False)

    # ------------------------------------------------------------------
    # 6) Run 3 Bonus Challenges
    # ------------------------------------------------------------------
    print("6) Running bonus challenges (Auto Selection, Dynamic Threshold, Robustness)...")
    auto_sel = select_best_models(reg_cv_df, clf_cv_df, fitted_regressors, fitted_classifiers, models_dir)
    with open(results_dir / "bonus_auto_selection.json", "w", encoding="utf-8") as f:
        json.dump(auto_sel, f, indent=2)
    print(f"   Selected Best Regressor: {auto_sel['selected_regressor']}")
    print(f"   Selected Best Classifier: {auto_sel['selected_classifier']}")

    best_reg_pipe = fitted_regressors[auto_sel["selected_regressor"]]
    best_clf_pipe = fitted_classifiers[auto_sel["selected_classifier"]]

    best_test_prob = test_probs_dict[auto_sel["selected_classifier"]]
    best_test_reg_pred = best_reg_pipe.predict(X_test)

    eval_preds_df = pd.DataFrame(
        {
            "Name": df_test["Name"].values,
            "Global_Sales": df_test["Global_Sales"].values,
            "Log_Global_Sales": y_reg_test,
            "Pred_Log_Global_Sales": best_test_reg_pred,
            "Hit": y_clf_test,
        }
    )
    for m_name, probs in test_probs_dict.items():
        eval_preds_df[f"Prob_{m_name}"] = probs
    eval_preds_df.to_csv(results_dir / "test_eval_predictions.csv", index=False)

    thresh_df = evaluate_threshold_sweep(y_clf_test, best_test_prob)
    thresh_df.to_csv(results_dir / "bonus_threshold_sweep.csv", index=False)

    robust_df = run_robustness_testing(best_reg_pipe, best_clf_pipe, X_test, y_reg_test, y_clf_test)
    robust_df.to_csv(results_dir / "bonus_robustness.csv", index=False)

    print("ALL TRAINING, EXPERIMENTS, AND BONUS RUNS COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
