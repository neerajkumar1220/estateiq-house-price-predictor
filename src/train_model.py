
"""
train_model.py
--------------
Train, evaluate and save the EstateIQ Multiple Linear Regression model.
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_processing import (
    load_raw_data,
    clean_data,
    ALL_FEATURES,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    TARGET_COLUMN
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "mlr_pipeline.joblib")
METRICS_PATH = os.path.join(BASE_DIR, "models", "metrics.json")

RANDOM_SEED = 42
TEST_SIZE = 0.20

# Remove redundant feature to reduce multicollinearity.
REMOVED_FEATURES = ["sqft_above"]


def build_pipeline():

    numerical_features = [
        feature for feature in NUMERICAL_FEATURES
        if feature not in REMOVED_FEATURES
    ]

    categorical_features = CATEGORICAL_FEATURES.copy()

    numerical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
         handle_unknown="ignore",
        sparse_output=False,
        drop="first"
))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ])

    return pipeline


def train_and_save_model():

    print("=" * 60)
    print("ESTATEIQ - MULTIPLE LINEAR REGRESSION")
    print("=" * 60)

    raw_df = load_raw_data()
    df = clean_data(raw_df)

    available_features = [
        feature for feature in ALL_FEATURES
        if feature in df.columns and feature not in REMOVED_FEATURES
    ]

    X = df[available_features].copy()
    y = df[TARGET_COLUMN].copy()

    print(f"\nTotal samples: {len(X)}")
    print(f"Features used: {available_features}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED
    )

    pipeline = build_pipeline()

    print("\nTraining model...")
    pipeline.fit(X_train, y_train)

    train_predictions = pipeline.predict(X_train)
    test_predictions = pipeline.predict(X_test)

    train_predictions = np.maximum(train_predictions, 0)
    test_predictions = np.maximum(test_predictions, 0)

    metrics = {
        "r2_train": float(r2_score(y_train, train_predictions)),
        "r2_test": float(r2_score(y_test, test_predictions)),
        "mae_test": float(mean_absolute_error(y_test, test_predictions)),
        "rmse_test": float(np.sqrt(
            mean_squared_error(y_test, test_predictions)
        )),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_total": int(len(X)),
        "features_used": available_features
    }

    print("\nMODEL EVALUATION")
    print("-" * 40)
    print(f"R2 Train : {metrics['r2_train']:.4f}")
    print(f"R2 Test  : {metrics['r2_test']:.4f}")
    print(f"MAE      : ${metrics['mae_test']:,.2f}")
    print(f"RMSE     : ${metrics['rmse_test']:,.2f}")

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    joblib.dump(pipeline, MODEL_PATH)

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    results_df = pd.DataFrame({
        "y_actual": y_test.values,
        "y_predicted": test_predictions
    })

    results_df.to_csv(
        os.path.join(BASE_DIR, "models", "test_predictions.csv"),
        index=False
    )

    print("\nModel saved successfully.")
    print(f"Model path: {MODEL_PATH}")

    return pipeline, metrics


def load_model():

    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)

    pipeline, _ = train_and_save_model()
    return pipeline


def load_metrics():

    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as file:
            return json.load(file)

    return {}


if __name__ == "__main__":
    train_and_save_model()
