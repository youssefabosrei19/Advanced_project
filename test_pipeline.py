"""Automated tests for preprocessing, validation, leakage prevention, and model inference."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import (
    LEAKAGE_COLUMNS,
    RAW_FEATURE_COLUMNS,
    clean_raw_dataset,
    validate_and_prepare_inference_df,
)


class TestPreprocessingAndModels(unittest.TestCase):
    def test_clean_raw_dataset_handles_tbd_and_duplicates(self) -> None:
        raw = pd.DataFrame(
            [
                {
                    "Name": "Game A",
                    "Platform": "PS4",
                    "Year_of_Release": 2015.0,
                    "Genre": "Action",
                    "Publisher": "Pub1",
                    "NA_Sales": 0.4,
                    "EU_Sales": 0.3,
                    "JP_Sales": 0.1,
                    "Other_Sales": 0.1,
                    "Global_Sales": 0.9,
                    "Critic_Score": 85.0,
                    "Critic_Count": 40.0,
                    "User_Score": "tbd",
                    "User_Count": np.nan,
                    "Developer": "Dev1",
                    "Rating": "K-A",
                },
                {
                    "Name": "Game A",
                    "Platform": "PS4",
                    "Year_of_Release": 2015.0,
                    "Genre": "Action",
                    "Publisher": "Pub1",
                    "NA_Sales": 0.2,
                    "EU_Sales": 0.1,
                    "JP_Sales": 0.0,
                    "Other_Sales": 0.0,
                    "Global_Sales": 0.3,
                    "Critic_Score": 85.0,
                    "Critic_Count": 40.0,
                    "User_Score": "8.0",
                    "User_Count": 100.0,
                    "Developer": "Dev1",
                    "Rating": "E",
                },
                {
                    "Name": np.nan,
                    "Platform": "GEN",
                    "Year_of_Release": 2020.0,
                    "Genre": np.nan,
                    "Publisher": "Pub2",
                    "NA_Sales": 0.1,
                    "EU_Sales": 0.0,
                    "JP_Sales": 0.0,
                    "Other_Sales": 0.0,
                    "Global_Sales": 0.1,
                    "Critic_Score": np.nan,
                    "Critic_Count": np.nan,
                    "User_Score": np.nan,
                    "User_Count": np.nan,
                    "Developer": np.nan,
                    "Rating": np.nan,
                },
            ]
        )
        cleaned, audit = clean_raw_dataset(raw)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(audit.tbd_user_score_count, 1)
        self.assertTrue(np.isnan(cleaned.loc[0, "User_Score"]))
        self.assertEqual(cleaned.loc[0, "Rating"], "E")
        self.assertEqual(int(cleaned.loc[0, "Hit"]), 1)

    def test_validate_inference_reordered_and_unknown_categories(self) -> None:
        df_in = pd.DataFrame(
            [
                {
                    "Genre": "VR_Action_New",
                    "Platform": "PS6",
                    "User_Score": "tbd",
                    "Rating": None,
                    "Year_of_Release": 2016,
                    "Critic_Score": None,
                    "Critic_Count": None,
                    "User_Count": None,
                    "Publisher": "BrandNewPub",
                    "Developer": "BrandNewDev",
                }
            ]
        )
        prepared, errors = validate_and_prepare_inference_df(df_in)
        self.assertEqual(errors, [])
        self.assertEqual(list(prepared.columns), RAW_FEATURE_COLUMNS)
        self.assertTrue(np.isnan(prepared.loc[0, "User_Score"]))
        self.assertEqual(prepared.loc[0, "Rating"], "Unknown")

    def test_validate_inference_rejects_invalid_inputs(self) -> None:
        df_bad = pd.DataFrame(
            [
                {
                    "Platform": "PS4",
                    "Year_of_Release": 2099,
                    "Genre": "Action",
                    "Critic_Score": 150,
                    "Critic_Count": -1,
                    "User_Score": "bad_text",
                    "User_Count": 10,
                }
            ]
        )
        _, errors = validate_and_prepare_inference_df(df_bad)
        self.assertGreaterEqual(len(errors), 3)

    def test_no_leakage_columns_in_raw_features(self) -> None:
        for col in LEAKAGE_COLUMNS:
            self.assertNotIn(col, RAW_FEATURE_COLUMNS)

    def test_saved_models_infer_on_messy_sample(self) -> None:
        models_dir = PROJECT_ROOT / "models"
        sample_path = PROJECT_ROOT / "sample_inputs" / "messy_edge_cases.csv"
        if not (models_dir / "best_regressor.joblib").exists() or not sample_path.exists():
            self.skipTest("Trained artifacts not yet generated.")

        reg = joblib.load(models_dir / "best_regressor.joblib")
        clf = joblib.load(models_dir / "best_classifier.joblib")
        km = joblib.load(models_dir / "cluster_kmeans.joblib")

        df_messy = pd.read_csv(sample_path)
        prepared, errors = validate_and_prepare_inference_df(df_messy)
        self.assertEqual(errors, [])

        reg_preds = reg.predict(prepared)
        clf_probs = clf.predict_proba(prepared)[:, 1]
        clusters = km.predict(prepared)

        self.assertEqual(len(reg_preds), len(df_messy))
        self.assertTrue(np.all((clf_probs >= 0.0) & (clf_probs <= 1.0)))
        self.assertEqual(len(clusters), len(df_messy))


if __name__ == "__main__":
    unittest.main()
