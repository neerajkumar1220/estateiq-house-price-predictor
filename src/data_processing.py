"""
data_processing.py
------------------
Handles all data loading, cleaning, and feature engineering
for the King County, WA House Price Predictor.
"""

import pandas as pd
import numpy as np
import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "data.csv")

# ---------------------------------------------------------------------------
# Column configuration
# ---------------------------------------------------------------------------

# The target variable to predict
TARGET_COLUMN = "price"

# Columns to drop: identifiers or columns that would cause target leakage
DROP_COLUMNS = ["date", "street", "statezip", "country"]

# Rare-city threshold: cities with fewer records than this are grouped as 'Other'
RARE_CITY_THRESHOLD = 15

# Outlier capping: sqft_lot values above this percentile will be capped
SQFT_LOT_CAP_PERCENTILE = 99

# Extreme price cap (only 3 records above $5M; they destabilise MLR)
PRICE_CAP = 5_000_000

# Numerical feature columns (excluding target)
NUMERICAL_FEATURES = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "sqft_above",
    "sqft_basement",
    "yr_built",
    "was_renovated",
    "waterfront",
    "view",
    "condition",
]

# Categorical feature columns
CATEGORICAL_FEATURES = ["city"]

# All model input features in order
ALL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def load_raw_data() -> pd.DataFrame:
    """Load the raw CSV file from disk."""
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found at: {DATA_PATH}\n"
            "Please make sure data.csv is in the data/ folder."
        )
    df = pd.read_csv(DATA_PATH)
    return df


def _group_rare_cities(df: pd.DataFrame, threshold: int) -> pd.DataFrame:
    """
    Replace city names that appear fewer than `threshold` times
    with 'Other'. This prevents OHE from creating near-zero-variance
    binary columns for rare categories that destabilise linear regression.
    """
    counts = df["city"].value_counts()
    rare = counts[counts < threshold].index
    df["city"] = df["city"].where(~df["city"].isin(rare), other="Other")
    if len(rare) > 0:
        print(f"[data_processing] Grouped {len(rare)} rare cities into 'Other' (threshold={threshold}).")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all cleaning and feature-engineering steps.
    Returns a cleaned DataFrame ready for modelling.

    Steps:
        1. Drop identifier / irrelevant columns.
        2. Remove rows with zero or negative prices.
        3. Remove extreme price outliers (> $5M) — only 3 rows.
        4. Cast bedrooms / bathrooms / floors to float.
        5. Cap sqft_lot at the 99th percentile to remove extreme outliers.
        6. Engineer 'was_renovated' binary feature from yr_renovated.
        7. Drop the original yr_renovated column.
        8. Strip whitespace from city names; group rare cities as 'Other'.
        9. Drop any remaining rows with missing values in key columns.
    """
    df = df.copy()

    # 1. Drop identifier columns
    df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns], inplace=True)

    # 2. Remove zero / negative prices (49 rows in this dataset)
    initial_len = len(df)
    df = df[df[TARGET_COLUMN] > 0].copy()
    removed = initial_len - len(df)
    if removed > 0:
        print(f"[data_processing] Removed {removed} rows with price <= 0.")

    # 3. Remove extreme price outliers (3 records above $5M)
    before_cap = len(df)
    df = df[df[TARGET_COLUMN] <= PRICE_CAP].copy()
    cap_removed = before_cap - len(df)
    if cap_removed > 0:
        print(f"[data_processing] Removed {cap_removed} extreme price outliers (> ${PRICE_CAP:,}).")

    # 4. Ensure correct dtypes for numeric columns
    for col in ["bedrooms", "bathrooms", "floors"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 5. Cap sqft_lot at 99th percentile to remove extreme outliers
    if "sqft_lot" in df.columns:
        cap_val = df["sqft_lot"].quantile(SQFT_LOT_CAP_PERCENTILE / 100)
        n_capped = (df["sqft_lot"] > cap_val).sum()
        df["sqft_lot"] = df["sqft_lot"].clip(upper=cap_val)
        if n_capped > 0:
            print(f"[data_processing] Capped {n_capped} sqft_lot values above {cap_val:,.0f} sq ft (99th pct).")

    # 6. Engineer 'was_renovated': 1 if yr_renovated > 0, else 0
    if "yr_renovated" in df.columns:
        df["was_renovated"] = (df["yr_renovated"] > 0).astype(int)
        df.drop(columns=["yr_renovated"], inplace=True)

    # 7. Standardise city strings and group rare cities
    if "city" in df.columns:
        df["city"] = df["city"].str.strip().str.title()
        df = _group_rare_cities(df, RARE_CITY_THRESHOLD)

    # 8. Drop any remaining rows with NaN in model features
    model_cols = [c for c in ALL_FEATURES + [TARGET_COLUMN] if c in df.columns]
    before = len(df)
    df.dropna(subset=model_cols, inplace=True)
    after = len(df)
    if before != after:
        print(f"[data_processing] Dropped {before - after} rows with remaining NaNs.")

    print(f"[data_processing] Clean dataset: {len(df)} rows, {df.shape[1]} columns.")
    return df.reset_index(drop=True)


def get_dataset_stats(df: pd.DataFrame) -> dict:
    """
    Compute summary statistics from the cleaned dataset
    for display on the Dashboard and Prediction pages.
    """
    stats = {
        "total_records": len(df),
        "avg_price": float(df[TARGET_COLUMN].mean()),
        "median_price": float(df[TARGET_COLUMN].median()),
        "min_price": float(df[TARGET_COLUMN].min()),
        "max_price": float(df[TARGET_COLUMN].max()),
        "std_price": float(df[TARGET_COLUMN].std()),
        "avg_sqft": float(df["sqft_living"].mean()),
        "median_sqft": float(df["sqft_living"].median()),
        "unique_cities": int(df["city"].nunique()),
        "city_list": sorted(df["city"].unique().tolist()),
        "avg_bedrooms": float(df["bedrooms"].mean()),
        "avg_bathrooms": float(df["bathrooms"].mean()),
        "waterfront_count": int(df["waterfront"].sum()),
        "yr_built_min": int(df["yr_built"].min()),
        "yr_built_max": int(df["yr_built"].max()),
        "pct_renovated": float(df["was_renovated"].mean() * 100),
    }
    return stats
