"""
Urban Air Quality Prediction

This script trains machine learning models to predict daily PM2.5 concentration
in the Los Angeles Basin using traffic, weather, seasonal, wildfire, and holiday data.

Expected input file:
    data/la_all_features.csv

Target variable:
    Arithmetic Mean
"""

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_PATH = "data/la_all_features.csv"
TARGET = "Arithmetic Mean"

FINAL_FEATURES = [
    "Daily_Traffic_Incidents",
    "Max_Severity",
    "Total_Delay",
    "Avg_Congestion_Dist",
    "AWND",
    "PRCP",
    "TMAX",
    "TMIN",
    "WDF2",
    "WDF5",
    "WSF2",
    "WSF5",
    "fire_occurring",
    "is_holiday",
    "Day",
    "Month",
]


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Load the cleaned air quality dataset."""
    return pd.read_csv(path)


def prepare_features(df: pd.DataFrame, features=FINAL_FEATURES, target: str = TARGET):
    """Drop missing values and return X/y for modeling."""
    data = df[features + [target]].dropna()
    X = data[features]
    y = data[target]
    return X, y


def evaluate_linear_regression(X, y):
    """Evaluate Linear Regression with 5-fold cross-validation."""
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression()),
        ]
    )

    scoring = {
        "r2": "r2",
        "mae": "neg_mean_absolute_error",
        "mse": "neg_mean_squared_error",
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    results = cross_validate(model, X, y, cv=cv, scoring=scoring)

    rmse = np.sqrt(-results["test_mse"]).mean()
    mae = (-results["test_mae"]).mean()
    r2 = results["test_r2"].mean()

    return {"RMSE": rmse, "MAE": mae, "R2": r2}


def evaluate_random_forest_cv(X, y):
    """Evaluate Random Forest with 5-fold cross-validation."""
    model = RandomForestRegressor(n_estimators=100, random_state=42)

    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    results = cross_validate(model, X, y, cv=cv, scoring=scoring)

    return {
        "RMSE": -results["test_rmse"].mean(),
        "MAE": -results["test_mae"].mean(),
        "R2": results["test_r2"].mean(),
    }


def train_final_random_forest(X, y):
    """Train and evaluate the final Random Forest model on an 80/20 split."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    feature_importances = (
        pd.Series(model.feature_importances_, index=X.columns)
        .sort_values(ascending=False)
    )

    return model, {"RMSE": rmse, "MAE": mae, "R2": r2}, feature_importances


def spatial_holdout_validation(df: pd.DataFrame):
    """
    Evaluate model generalization by holding out one sensor location at a time.
    Requires Latitude and Longitude columns.
    """
    features = [
        "Daily_Traffic_Incidents",
        "Max_Severity",
        "Total_Delay",
        "Avg_Congestion_Dist",
        "AWND",
        "PRCP",
        "TMAX",
        "TMIN",
        "Year",
        "Month",
        "Day",
        "fire_occurring",
        "is_holiday",
    ]

    locations = df[["Latitude", "Longitude"]].drop_duplicates().values
    results = []

    for lat, lon in locations:
        test_mask = (df["Latitude"] == lat) & (df["Longitude"] == lon)
        train_df = df[~test_mask].dropna(subset=features + [TARGET])
        test_df = df[test_mask].dropna(subset=features + [TARGET])

        X_train, y_train = train_df[features], train_df[TARGET]
        X_test, y_test = test_df[features], test_df[TARGET]

        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        results.append(
            {
                "Latitude": lat,
                "Longitude": lon,
                "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
                "MAE": mean_absolute_error(y_test, predictions),
                "R2": r2_score(y_test, predictions),
            }
        )

    return pd.DataFrame(results)


def print_metrics(title: str, metrics: dict):
    print(f"
{title}")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")


def main():
    df = load_data()
    X, y = prepare_features(df)

    linear_metrics = evaluate_linear_regression(X, y)
    rf_cv_metrics = evaluate_random_forest_cv(X, y)
    _, final_metrics, importances = train_final_random_forest(X, y)

    print_metrics("Linear Regression Cross-Validation", linear_metrics)
    print_metrics("Random Forest Cross-Validation", rf_cv_metrics)
    print_metrics("Final Random Forest Test Results", final_metrics)

    print("
Top Feature Importances")
    print(importances.head(10))

    if {"Latitude", "Longitude"}.issubset(df.columns):
        holdout_results = spatial_holdout_validation(df)
        print("
Spatial Holdout Results")
        print(holdout_results)
        print("
Average Spatial Holdout Metrics")
        print(holdout_results[["RMSE", "MAE", "R2"]].mean())


if __name__ == "__main__":
    main()
