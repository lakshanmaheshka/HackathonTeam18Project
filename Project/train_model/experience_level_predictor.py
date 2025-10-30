"""
Experience level predictor module for training ML model to predict candidate experience levels
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and preprocess the experience level training data

    Args:
        df (pd.DataFrame): Raw training data

    Returns:
        pd.DataFrame: Cleaned data
    """

    # Create a copy to avoid modifying original
    cleaned_df = df.copy()

    # Handle missing values in target variable first
    cleaned_df = cleaned_df.dropna(subset=["experience_level"])

    # Handle missing values in features
    # Fill missing numeric values with median
    numeric_columns = ["total_experience_years", "leadership_experience"]
    for col in numeric_columns:
        if col in cleaned_df.columns:
            cleaned_df[col] = pd.to_numeric(cleaned_df[col], errors="coerce")
            cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].median())

    # Handle skills_list - convert to skills count
    if "skills_list" in cleaned_df.columns:
        cleaned_df["skills_count"] = cleaned_df["skills_list"].apply(
            lambda x: len(str(x).split(",")) if pd.notna(x) and str(x) != "nan" else 0
        )
    else:
        cleaned_df["skills_count"] = 0

    # Handle project_count
    if "project_count" in cleaned_df.columns:
        cleaned_df["project_count"] = pd.to_numeric(
            cleaned_df["project_count"], errors="coerce"
        )
        cleaned_df["project_count"] = cleaned_df["project_count"].fillna(0)
    else:
        cleaned_df["project_count"] = 0

    # Ensure all numeric columns are properly typed
    for col in [
        "total_experience_years",
        "leadership_experience",
        "skills_count",
        "project_count",
    ]:
        if col in cleaned_df.columns:
            cleaned_df[col] = cleaned_df[col].astype(float)

    # Handle any remaining missing values
    cleaned_df = cleaned_df.fillna(method="ffill").fillna(method="bfill")

    # Save cleaned data
    os.makedirs("output", exist_ok=True)
    cleaned_df.to_csv("output/cleaned_experience_level_data.csv", index=False)

    return cleaned_df


def train_model() -> None:
    """
    Train the experience level prediction model and save it
    """

    # Load the training data
    df = pd.read_csv("data/experience_level_training_dataset.csv")

    # Clean the data
    cleaned_df = clean_data(df)

    # Prepare features and target
    feature_columns = [
        "total_experience_years",
        "skills_count",
        "project_count",
        "leadership_experience",
    ]
    X = cleaned_df[feature_columns]
    y = cleaned_df["experience_level"]

    # Encode target variable
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42
    )

    # Train Random Forest model
    model = RandomForestClassifier(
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
    accuracy = accuracy_score(y_test, y_pred)

    print("Model Performance:")
    print(f"Accuracy: {accuracy:.2f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

    # Save the model, encoder, and feature names
    os.makedirs("model", exist_ok=True)
    joblib.dump(model, "model/experience_level_model.pkl")
    joblib.dump(label_encoder, "model/experience_level_encoder.pkl")
    joblib.dump(feature_columns, "model/experience_level_features.pkl")

    print("Model saved successfully!")


def experience_level_predict(input_dict: dict) -> str:
    """
    Predict experience level for new resume features

    Args:
        input_dict (dict): Dictionary containing resume features

    Returns:
        str: Predicted experience level
    """

    try:
        # Load the trained model, encoder, and feature names
        model = joblib.load("model/experience_level_model.pkl")
        label_encoder = joblib.load("model/experience_level_encoder.pkl")
        feature_columns = joblib.load("model/experience_level_features.pkl")

        # Prepare input data
        input_data = []
        for feature in feature_columns:
            if feature == "skills_count":
                # Calculate skills count from skills list
                skills = input_dict.get("skills", [])
                if isinstance(skills, list):
                    value = len(skills)
                else:
                    value = 0
            else:
                value = input_dict.get(feature, 0.0)

            # Convert to float and handle missing values
            try:
                input_data.append(float(value) if value is not None else 0.0)
            except (ValueError, TypeError):
                input_data.append(0.0)

        # Create DataFrame for prediction
        input_df = pd.DataFrame([input_data], columns=feature_columns)

        # Make prediction
        prediction_encoded = model.predict(input_df)[0]
        prediction = label_encoder.inverse_transform([prediction_encoded])[0]

        return str(prediction)

    except FileNotFoundError:
        print("Model files not found. Please train the model first.")
        return "Mid"  # Default level
    except Exception as e:
        print(f"Error in experience_level_predict: {e}")
        return "Mid"  # Default level
