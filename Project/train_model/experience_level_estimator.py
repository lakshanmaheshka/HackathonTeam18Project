"""
Compatibility shim exposing experience level predictor APIs under
`train_model.experience_level_estimator` for tests.

Re-exports the public functions from `experience_level_predictor`.
"""

from typing import Dict

from .experience_level_predictor import (
    clean_data as clean_data,
    train_model as train_model,
    experience_level_predict as experience_level_predict,
)


