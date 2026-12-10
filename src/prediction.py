"""
prediction.py
-------------
Handles all prediction logic for the EstateIQ application.
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_processing import ALL_FEATURES, NUMERICAL_FEATURES, CATEGORICAL_FEATURES

# ---------------------------------------------------------------------------
# Prediction helpers
# ---------------------------------------------------------------------------

def _get_pipeline_features(pipeline) -> list:
    """
    Extract the list of feature names the pipeline was trained on.
    Works with sklearn Pipelines built using ColumnTransformer.
    """
    # Try the standard attribute (set during training in newer sklearn)
    if hasattr(pipeline, "feature_names_in_"):
        return list(pipeline.feature_names_in_)
    # Fall back to the preprocessor's feature_names_in_
    preprocessor = pipeline.named_steps.get("preprocessor")
    if preprocessor is not None and hasattr(preprocessor, "feature_names_in_"):
        return list(preprocessor.feature_names_in_)
    # Last resort: use ALL_FEATURES definition
    return ALL_FEATURES


def make_prediction(pipeline, input_dict: dict) -> float:
    available_features = _get_pipeline_features(pipeline)

    missing_features = [
        feature for feature in available_features
        if feature not in input_dict
    ]

    if missing_features:
        raise ValueError(
            f"Missing input features: {missing_features}"
        )

    input_df = pd.DataFrame(
        [{f: input_dict[f] for f in available_features}],
        columns=available_features
    )

    predicted = float(pipeline.predict(input_df)[0])

    if not np.isfinite(predicted):
        raise ValueError(
            f"Model returned an invalid prediction: {predicted}"
        )

    if predicted <= 0:
        raise ValueError(
            f"Model returned a non-positive prediction: {predicted:.2f}. "
            "The model or its input features need investigation."
        )

    return predicted
   

def get_similar_properties(df: pd.DataFrame, input_dict: dict, n: int = 5) -> pd.DataFrame:
    """
    Find the n most similar properties in the dataset based on
    sqft_living, bedrooms, bathrooms, and city.

    Uses a simple normalised distance metric on the numerical cols.
    """
    df = df.copy()

    sqft = input_dict.get("sqft_living", df["sqft_living"].median())
    beds = input_dict.get("bedrooms", df["bedrooms"].median())
    baths = input_dict.get("bathrooms", df["bathrooms"].median())
    city = input_dict.get("city", None)

    # Normalise numerical cols to [0, 1]
    sqft_range = df["sqft_living"].max() - df["sqft_living"].min() + 1
    beds_range = df["bedrooms"].max() - df["bedrooms"].min() + 1
    baths_range = df["bathrooms"].max() - df["bathrooms"].min() + 1
    price_range = df["price"].max() - df["price"].min() + 1

    df["_dist"] = (
        ((df["sqft_living"] - sqft) / sqft_range) ** 2 +
        ((df["bedrooms"] - beds) / beds_range) ** 2 +
        ((df["bathrooms"] - baths) / baths_range) ** 2
    )

    # Prefer same city if provided
    if city and city in df["city"].values:
        same_city = df[df["city"] == city].nsmallest(n, "_dist")
        if len(same_city) >= n:
            result = same_city.head(n)
        else:
            other = df[df["city"] != city].nsmallest(n - len(same_city), "_dist")
            result = pd.concat([same_city, other]).head(n)
    else:
        result = df.nsmallest(n, "_dist").head(n)

    result = result.drop(columns=["_dist"], errors="ignore")
    return result.reset_index(drop=True)


def compute_price_percentile(df: pd.DataFrame, predicted_price: float) -> float:
    """
    Return the percentile rank of the predicted price in the dataset.
    E.g., 75 means the predicted price is higher than 75% of all properties.
    """
    below = (df["price"] < predicted_price).sum()
    return float(below / len(df) * 100)
