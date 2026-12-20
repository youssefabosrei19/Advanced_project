"""Preprocessing, input validation, cleaning, and feature engineering pipeline.

All learned parameters (imputers, scalers, frequency encoders, outlier bounds,
feature selectors, and PCA) are encapsulated inside scikit-learn transformers
fitted exclusively on training data to prevent target leakage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

RAW_FEATURE_COLUMNS = [
    "Platform",
    "Year_of_Release",
    "Genre",
    "Publisher",
    "Critic_Score",
    "Critic_Count",
    "User_Score",
    "User_Count",
    "Developer",
    "Rating",
]

NUMERIC_BASE_COLUMNS = [
    "Year_of_Release",
    "Critic_Score",
    "Critic_Count",
    "User_Score",
    "User_Count",
]

CATEGORICAL_BASE_COLUMNS = [
    "Platform",
    "Genre",
    "Rating",
]

LEAKAGE_COLUMNS = [
    "NA_Sales",
    "EU_Sales",
    "JP_Sales",
    "Other_Sales",
    "Global_Sales",
]

HIT_THRESHOLD_MILLIONS = 0.5
RANDOM_STATE = 42

PLATFORM_FAMILY_MAP = {
    "PS": "PlayStation",
    "PS2": "PlayStation",
    "PS3": "PlayStation",
    "PS4": "PlayStation",
    "PSP": "PlayStation",
    "PSV": "PlayStation",
    "XB": "Xbox",
    "X360": "Xbox",
    "XOne": "Xbox",
    "NES": "Nintendo",
    "SNES": "Nintendo",
    "N64": "Nintendo",
    "GC": "Nintendo",
    "Wii": "Nintendo",
    "WiiU": "Nintendo",
    "GB": "Nintendo",
    "GBA": "Nintendo",
    "DS": "Nintendo",
    "3DS": "Nintendo",
    "PC": "PC",
    "GEN": "Sega",
    "DC": "Sega",
    "SAT": "Sega",
    "SCD": "Sega",
    "GG": "Sega",
}

VALID_RATINGS = {"E", "T", "M", "E10+", "EC", "RP", "AO"}


def map_platform_family(platform: Any) -> str:
    """Group console/PC platform codes into platform families."""
    if pd.isna(platform):
        return "Other"
    return PLATFORM_FAMILY_MAP.get(str(platform).strip(), "Other")


def normalize_rating(rating: Any) -> str:
    """Normalize ESRB rating codes, mapping obsolete K-A to E and unknowns to Unknown."""
    if pd.isna(rating):
        return "Unknown"
    val = str(rating).strip().upper()
    if val in ("", "NAN", "NONE"):
        return "Unknown"
    if val == "K-A":
        return "E"
    if val in VALID_RATINGS:
        return val
    return "Other"


def clean_user_score_series(series: pd.Series) -> pd.Series:
    """Convert User_Score column with 'tbd' strings into numeric float64."""
    cleaned = series.replace(["tbd", "TBD", "Tbd", ""], np.nan)
    return pd.to_numeric(cleaned, errors="coerce")


@dataclass
class AuditReport:
    """Structured record of dataset quality checks and cleaning steps."""

    initial_rows: int
    initial_cols: int
    missing_before: dict[str, int]
    tbd_user_score_count: int
    exact_duplicates: int
    key_duplicates: int
    missing_name_or_genre_dropped: int
    invalid_years_fixed: int
    final_rows: int
    final_cols: int
    notes: list[str] = field(default_factory=list)


def clean_raw_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, AuditReport]:
    """Audit and clean the raw Video Games Sales with Ratings dataset.

    Produces clean base columns and targets (`Global_Sales`, `Log_Global_Sales`,
    `Hit`) while preserving genuine missingness in predictors so downstream
    imputation strategies can be fairly compared in E01.
    """
    data = df.copy()
    initial_rows, initial_cols = data.shape
    missing_before = {col: int(cnt) for col, cnt in data.isna().sum().items()}
    tbd_count = int(
        data["User_Score"].astype(str).str.strip().str.lower().eq("tbd").sum()
    )
    exact_dups = int(data.duplicated().sum())
    key_dups = int(data.duplicated(subset=["Name", "Platform", "Year_of_Release"]).sum())

    # Convert User_Score ('tbd' -> NaN)
    data["User_Score"] = clean_user_score_series(data["User_Score"])

    # Normalize Rating ('K-A' -> 'E')
    data["Rating"] = data["Rating"].apply(normalize_rating)

    # Fix invalid years (> 2016 in Dec 2016 snapshot or < 1980) -> NaN for imputation
    invalid_year_mask = (data["Year_of_Release"] > 2016) | (data["Year_of_Release"] < 1980)
    invalid_years_fixed = int(invalid_year_mask.sum())
    data.loc[invalid_year_mask, "Year_of_Release"] = np.nan

    # Drop unusable rows lacking Name, Genre, or valid Global_Sales
    before_drop = len(data)
    data = data.dropna(subset=["Name", "Genre", "Global_Sales"]).copy()
    data = data[data["Global_Sales"] > 0].copy()
    missing_name_or_genre_dropped = before_drop - len(data)

    # Deduplicate on Name + Platform + Year_of_Release keeping first (highest sales)
    data = data.sort_values("Global_Sales", ascending=False)
    data = data.drop_duplicates(
        subset=["Name", "Platform", "Year_of_Release"], keep="first"
    ).reset_index(drop=True)

    # Standardize string columns
    for col in ["Platform", "Genre", "Publisher", "Developer", "Rating"]:
        data[col] = data[col].fillna("Unknown").astype(str).str.strip()

    # Targets
    data["Log_Global_Sales"] = np.log1p(data["Global_Sales"].astype(float))
    data["Hit"] = (data["Global_Sales"] >= HIT_THRESHOLD_MILLIONS).astype(int)

    report = AuditReport(
        initial_rows=initial_rows,
        initial_cols=initial_cols,
        missing_before=missing_before,
        tbd_user_score_count=tbd_count,
        exact_duplicates=exact_dups,
        key_duplicates=key_dups,
        missing_name_or_genre_dropped=missing_name_or_genre_dropped,
        invalid_years_fixed=invalid_years_fixed,
        final_rows=data.shape[0],
        final_cols=data.shape[1],
        notes=[
            "Converted 'tbd' User_Score entries to NaN for numeric parsing.",
            "Normalized obsolete ESRB rating 'K-A' to 'E'.",
            "Set invalid future years (>2016) to NaN for training-fold imputation.",
            "Excluded NA_Sales, EU_Sales, JP_Sales, Other_Sales from all model inputs to prevent target leakage.",
        ],
    )
    return data, report


def validate_and_prepare_inference_df(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Validate and standardize new incoming records (single or batch CSV).

    Handles reordered columns, missing optional columns, 'tbd' User_Score,
    unknown categories, and reports clear validation errors for invalid inputs.
    """
    errors: list[str] = []
    if df is None or df.empty:
        return pd.DataFrame(), ["Input dataset is empty. Please provide at least one record."]

    work = df.copy()
    # Normalize column names case-insensitively where possible
    canonical_map = {col.lower(): col for col in RAW_FEATURE_COLUMNS + ["Name"]}
    renamed = {}
    for col in work.columns:
        low = str(col).strip().lower()
        if low in canonical_map:
            renamed[col] = canonical_map[low]
    work = work.rename(columns=renamed)

    # Ensure all raw feature columns exist even if missing from uploaded CSV
    missing_cols = [c for c in RAW_FEATURE_COLUMNS if c not in work.columns]
    for col in missing_cols:
        work[col] = np.nan

    # Check if ALL core fields are completely missing
    core_present = [c for c in ["Platform", "Genre"] if c in df.columns or c.lower() in [x.lower() for x in df.columns]]
    if len(core_present) == 0 and len(missing_cols) == len(RAW_FEATURE_COLUMNS):
        return pd.DataFrame(), [
            "Uploaded CSV has none of the expected game columns "
            f"({', '.join(RAW_FEATURE_COLUMNS)})."
        ]

    # Parse numeric columns and detect non-numeric garbage (excluding 'tbd' in User_Score)
    if "User_Score" in work.columns:
        raw_us = work["User_Score"].copy()
        parsed_us = clean_user_score_series(raw_us)
        non_empty_non_tbd = raw_us.notna() & (~raw_us.astype(str).str.strip().str.lower().isin(["tbd", "", "nan", "none"]))
        bad_us = non_empty_non_tbd & parsed_us.isna()
        if bad_us.any():
            errors.append(
                f"Invalid non-numeric User_Score values found in {int(bad_us.sum())} row(s)."
            )
        work["User_Score"] = parsed_us

    for col in ["Year_of_Release", "Critic_Score", "Critic_Count", "User_Count"]:
        raw_col = work[col].copy()
        parsed_col = pd.to_numeric(raw_col, errors="coerce")
        non_empty = raw_col.notna() & (~raw_col.astype(str).str.strip().isin(["", "nan", "None"]))
        bad_mask = non_empty & parsed_col.isna()
        if bad_mask.any():
            errors.append(
                f"Column '{col}' contains non-numeric value(s) in {int(bad_mask.sum())} row(s)."
            )
        work[col] = parsed_col

    # Range validations
    if work["Year_of_Release"].notna().any():
        bad_yr = work["Year_of_Release"].dropna()
        out_yr = (bad_yr < 1975) | (bad_yr > 2026)
        if out_yr.any():
            errors.append(
                f"Year_of_Release must be between 1975 and 2026 (found out-of-range in {int(out_yr.sum())} row(s))."
            )

    if work["Critic_Score"].notna().any():
        cs = work["Critic_Score"].dropna()
        if ((cs < 0) | (cs > 100)).any():
            errors.append("Critic_Score must be between 0 and 100.")

    if work["User_Score"].notna().any():
        us = work["User_Score"].dropna()
        if ((us < 0) | (us > 10)).any():
            errors.append("User_Score must be between 0 and 10.")

    for cnt_col in ["Critic_Count", "User_Count"]:
        if work[cnt_col].notna().any():
            if (work[cnt_col].dropna() < 0).any():
                errors.append(f"{cnt_col} cannot be negative.")

    if errors:
        return work, errors

    # Standardize categorical columns
    work["Rating"] = work["Rating"].apply(normalize_rating)
    for col in ["Platform", "Genre", "Publisher", "Developer", "Rating"]:
        work[col] = work[col].fillna("Unknown").astype(str).str.strip()
        work.loc[work[col] == "", col] = "Unknown"

    return work[RAW_FEATURE_COLUMNS].copy(), []


class OutlierClipper(BaseEstimator, TransformerMixin):
    """Clip numeric features using bounds learned strictly from training data."""

    def __init__(self, method: str = "none", iqr_factor: float = 1.5, z_thresh: float = 3.5):
        self.method = method
        self.iqr_factor = iqr_factor
        self.z_thresh = z_thresh

    def fit(self, X: np.ndarray, y: Any = None) -> "OutlierClipper":
        arr = np.asarray(X, dtype=float)
        if self.method == "none":
            self.lower_ = None
            self.upper_ = None
            return self
        if self.method == "iqr":
            q1 = np.nanpercentile(arr, 25, axis=0)
            q3 = np.nanpercentile(arr, 75, axis=0)
            iqr = np.maximum(q3 - q1, 1e-6)
            self.lower_ = q1 - self.iqr_factor * iqr
            self.upper_ = q3 + self.iqr_factor * iqr
        elif self.method == "zscore":
            mean = np.nanmean(arr, axis=0)
            std = np.maximum(np.nanstd(arr, axis=0), 1e-6)
            self.lower_ = mean - self.z_thresh * std
            self.upper_ = mean + self.z_thresh * std
        else:
            raise ValueError(f"Unknown outlier clipping method: {self.method}")
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float).copy()
        if self.method == "none" or self.lower_ is None:
            return arr
        return np.clip(arr, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is None:
            return np.asarray([], dtype=object)
        return np.asarray(input_features, dtype=object)


class GameFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create domain-specific features and training-only frequency encodings."""

    def __init__(self, use_engineered: bool = True, top_k_platforms: int = 12):
        self.use_engineered = use_engineered
        self.top_k_platforms = top_k_platforms

    def fit(self, X: pd.DataFrame, y: Any = None) -> "GameFeatureEngineer":
        df = X.copy()
        pub_counts = df["Publisher"].fillna("Unknown").astype(str).value_counts()
        dev_counts = df["Developer"].fillna("Unknown").astype(str).value_counts()
        self.pub_freq_map_ = pub_counts.to_dict()
        self.dev_freq_map_ = dev_counts.to_dict()
        self.top_platforms_ = set(
            df["Platform"].fillna("Unknown").astype(str).value_counts().head(self.top_k_platforms).index
        )
        self.max_year_ = float(np.nanmax(df["Year_of_Release"].values)) if df["Year_of_Release"].notna().any() else 2016.0
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        for col in ["Platform", "Genre", "Publisher", "Developer", "Rating"]:
            df[col] = df[col].fillna("Unknown").astype(str).str.strip()
        df["Rating"] = df["Rating"].apply(normalize_rating)

        if not self.use_engineered:
            df["Platform_Grouped"] = df["Platform"].where(df["Platform"].isin(self.top_platforms_), "Other")
            return df[
                [
                    "Year_of_Release",
                    "Critic_Score",
                    "Critic_Count",
                    "User_Score",
                    "User_Count",
                    "Platform_Grouped",
                    "Genre",
                    "Rating",
                ]
            ].copy()

        df["Platform_Grouped"] = df["Platform"].where(df["Platform"].isin(self.top_platforms_), "Other")
        df["Platform_Family"] = df["Platform"].apply(map_platform_family)
        df["Critic_Missing_Flag"] = df["Critic_Score"].isna().astype(float)
        df["User_Missing_Flag"] = df["User_Score"].isna().astype(float)
        df["Log_Critic_Count"] = np.log1p(np.clip(df["Critic_Count"].astype(float), 0, None))
        df["Log_User_Count"] = np.log1p(np.clip(df["User_Count"].astype(float), 0, None))
        df["Publisher_Freq_Log"] = np.log1p(
            df["Publisher"].map(self.pub_freq_map_).fillna(1.0).astype(float)
        )
        df["Developer_Freq_Log"] = np.log1p(
            df["Developer"].map(self.dev_freq_map_).fillna(1.0).astype(float)
        )
        df["Game_Age"] = np.clip(self.max_year_ - df["Year_of_Release"].astype(float), 0, 50)
        # Ratios / differences preserve NaN where score is missing so imputer handles cleanly
        df["Score_Gap"] = df["Critic_Score"].astype(float) - (df["User_Score"].astype(float) * 10.0)
        df["Critic_Weighted"] = df["Critic_Score"].astype(float) * df["Log_Critic_Count"]
        df["User_Weighted"] = df["User_Score"].astype(float) * df["Log_User_Count"]

        return df[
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
                "Platform_Grouped",
                "Platform_Family",
                "Genre",
                "Rating",
            ]
        ].copy()


def _make_imputer(strategy: str) -> Any:
    if strategy == "median":
        return SimpleImputer(strategy="median")
    if strategy == "mean":
        return SimpleImputer(strategy="mean")
    if strategy == "knn":
        return KNNImputer(n_neighbors=5, weights="distance")
    if strategy == "iterative":
        return IterativeImputer(max_iter=10, random_state=RANDOM_STATE)
    raise ValueError(f"Unsupported imputation strategy: {strategy}")


def _make_scaler(scaling: str) -> Any:
    if scaling == "none":
        return "passthrough"
    if scaling == "standard":
        return StandardScaler()
    if scaling == "minmax":
        return MinMaxScaler()
    raise ValueError(f"Unsupported scaling strategy: {scaling}")


def build_feature_pipeline(
    imputation: str = "median",
    outlier_method: str = "none",
    scaling: str = "standard",
    use_engineered: bool = True,
    selection_k: int | None = None,
    selection_task: str = "classification",
    use_pca: bool = False,
    pca_components: float | int = 0.95,
) -> Pipeline:
    """Build a complete leak-free preprocessing Pipeline."""
    if use_engineered:
        num_cols = [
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
        ]
        cat_cols = ["Platform_Grouped", "Platform_Family", "Genre", "Rating"]
    else:
        num_cols = [
            "Year_of_Release",
            "Critic_Score",
            "Critic_Count",
            "User_Score",
            "User_Count",
        ]
        cat_cols = ["Platform_Grouped", "Genre", "Rating"]

    num_pipeline = Pipeline(
        steps=[
            ("imputer", _make_imputer(imputation)),
            ("outliers", OutlierClipper(method=outlier_method)),
            ("scaler", _make_scaler(scaling)),
        ]
    )

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, cat_cols),
        ],
        remainder="drop",
    )

    steps: list[tuple[str, Any]] = [
        ("engineer", GameFeatureEngineer(use_engineered=use_engineered)),
        ("preprocessor", preprocessor),
    ]

    if selection_k is not None:
        score_fn = f_classif if selection_task == "classification" else f_regression
        steps.append(("selector", SelectKBest(score_func=score_fn, k=selection_k)))

    if use_pca:
        if scaling == "none":
            steps.append(("pca_scaler", StandardScaler()))
        steps.append(("pca", PCA(n_components=pca_components, random_state=RANDOM_STATE)))

    return Pipeline(steps=steps)


def load_and_clean_csv(csv_path: str | Path) -> tuple[pd.DataFrame, AuditReport]:
    """Load raw CSV from disk and return cleaned DataFrame plus audit report."""
    df_raw = pd.read_csv(csv_path)
    return clean_raw_dataset(df_raw)
