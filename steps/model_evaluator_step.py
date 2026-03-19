import logging
from typing import Tuple
import pandas as pd
from xgboost import XGBClassifier
from zenml import step
from src.model_evaluater import ModelEvaluator, XgboostModelEvaluationStrategy

@step
def model_evaluator_step(
    trained_model: XGBClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> Tuple[dict, float]:

    if not isinstance(X_test, pd.DataFrame):
        raise TypeError("X_test must be a pandas DataFrame.")
    if not isinstance(y_test, pd.Series):
        raise TypeError("y_test must be a pandas Series.")

    evaluator = ModelEvaluator(strategy=XgboostModelEvaluationStrategy())

    evaluation_metrics = evaluator.evaluate(trained_model, X_test, y_test)

    if not isinstance(evaluation_metrics, dict):
        raise ValueError("Evaluation metrics must be returned as a dictionary.")

    accuracy = evaluation_metrics.get("Accuracy", None)
    return evaluation_metrics, accuracy