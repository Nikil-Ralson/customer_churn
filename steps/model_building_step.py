import logging
from typing import Annotated
import mlflow
import pandas as pd
from xgboost import XGBClassifier
from zenml import ArtifactConfig, step, Model
from zenml.client import Client

experiment_tracker = Client().active_stack.experiment_tracker

model = Model(
    name="customer_churn",
    version=None,
    license="Apache 2.0",
    description="Customer churn model for telecom"
)

@step(enable_cache=False, experiment_tracker=experiment_tracker.name, model=model)
def model_building_step(
    X_resampled: pd.DataFrame,
    y_resampled: pd.Series
) -> Annotated[XGBClassifier, ArtifactConfig(name="xgb_model", is_model_artifact=True)]:

    if not isinstance(X_resampled, pd.DataFrame):
        raise TypeError("X_resampled must be a pandas DataFrame.")
    if not isinstance(y_resampled, pd.Series):
        raise TypeError("y_resampled must be a pandas Series.")

    if not mlflow.active_run():
        mlflow.start_run()

    try:
        mlflow.xgboost.autolog()

        xgb_model = XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            random_state=42,
            use_label_encoder=False,
            eval_metric="logloss"
        )

        logging.info("Training XGBoost model.")
        xgb_model.fit(X_resampled, y_resampled)
        logging.info("Model training completed.")

    except Exception as e:
        logging.error(f"Error during model training: {e}")
        raise e

    finally:
        mlflow.end_run()

    return xgb_model