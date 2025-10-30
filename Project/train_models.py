"""
Script to train ML models for resume scoring and experience level prediction
"""

import os
import sys

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from train_model.resume_score_predictor import train_model as train_resume_model
from train_model.experience_level_predictor import train_model as train_experience_model

def main():
    """Train both ML models"""
    print("Starting ML model training...")
    
    print("\nTraining Resume Score Prediction Model...")
    try:
        train_resume_model()
        print("Resume score model trained successfully!")
    except Exception as e:
        print(f"Error training resume score model: {e}")
    
    print("\nTraining Experience Level Prediction Model...")
    try:
        train_experience_model()
        print("Experience level model trained successfully!")
    except Exception as e:
        print(f"Error training experience level model: {e}")
    
    print("\nML model training completed!")

if __name__ == "__main__":
    main()
