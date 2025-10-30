"""
Resume score predictor module for training ML model to predict resume quality scores
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and preprocess the resume score training data

    Args:
        df (pd.DataFrame): Raw training data

    Returns:
        pd.DataFrame: Cleaned data
    """

    # Create a copy to avoid modifying original
    cleaned_df = df.copy()

    # Handle missing values
    # Fill missing numeric values with median
    numeric_columns = [
        "total_experience_years",
        "skills_count",
        "certification_count",
        "project_count",
        "has_research_work",
    ]
    for col in numeric_columns:
        if col in cleaned_df.columns:
            cleaned_df[col] = pd.to_numeric(cleaned_df[col], errors="coerce")
            cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].median())

    # Ensure resume_quality_score is numeric and not missing
    cleaned_df["resume_quality_score"] = pd.to_numeric(
        cleaned_df["resume_quality_score"], errors="coerce"
    )

    # Drop rows where resume_quality_score is missing (this is our target variable)
    cleaned_df = cleaned_df.dropna(subset=["resume_quality_score"])

    # Handle any remaining missing values with forward fill
    cleaned_df = cleaned_df.fillna(method="ffill").fillna(method="bfill")

    # Ensure all numeric columns are properly typed
    for col in numeric_columns:
        if col in cleaned_df.columns:
            cleaned_df[col] = cleaned_df[col].astype(float)

    # Save cleaned data
    os.makedirs("output", exist_ok=True)
    cleaned_df.to_csv("output/cleaned_resume_score_data.csv", index=False)

    return cleaned_df


def train_model() -> None:
    """
    Train the resume score prediction model and save it
    """

    # Load the training data
    df = pd.read_csv("data/resume_score_training_dataset.csv")

    # Clean the data
    cleaned_df = clean_data(df)

    # Prepare features and target
    feature_columns = [
        "total_experience_years",
        "skills_count",
        "certification_count",
        "project_count",
        "has_research_work",
    ]
    X = cleaned_df[feature_columns]
    y = cleaned_df["resume_quality_score"]

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train Random Forest model
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
    )

    model.fit(X_train, y_train)

    # Evaluate the model
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("Model Performance:")
    print(f"MSE: {mse:.2f}")
    print(f"R² Score: {r2:.2f}")

    # Save the model and feature names
    os.makedirs("model", exist_ok=True)
    joblib.dump(model, "model/resume_score_model.pkl")
    joblib.dump(feature_columns, "model/resume_score_features.pkl")

    print("Model saved successfully!")


def score_predict(input_dict: dict) -> float:
    """
    Predict resume quality score for new resume features

    Args:
        input_dict (dict): Dictionary containing resume features

    Returns:
        float: Predicted resume quality score
    """

    try:
        # Load the trained model and feature names
        model = joblib.load("model/resume_score_model.pkl")
        feature_columns = joblib.load("model/resume_score_features.pkl")

        # Prepare input data
        input_data = []
        for feature in feature_columns:
            value = input_dict.get(feature, 0.0)
            # Convert to float and handle missing values
            try:
                input_data.append(float(value) if value is not None else 0.0)
            except (ValueError, TypeError):
                input_data.append(0.0)

        # Create DataFrame for prediction
        input_df = pd.DataFrame([input_data], columns=feature_columns)

        # Make prediction
        prediction = model.predict(input_df)[0]

        # Ensure prediction is within reasonable bounds (0-100)
        prediction = max(0.0, min(100.0, prediction))

        return float(prediction)

    except FileNotFoundError:
        print("Model files not found. Please train the model first.")
        return 50.0  # Default score
    except Exception as e:
        print(f"Error in score_predict: {e}")
        return 50.0  # Default score
