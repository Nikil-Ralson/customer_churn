import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from zenml import Model, pipeline, step
from steps.data_ingestion_step import data_ingestion_step
from steps.replace_value_step import replace_value_step
from steps.feature_engineering_step import feature_engineering_step
from steps.drop_column_step import drop_column_step
from steps.data_splitter_step import data_splitter_step
from steps.over_sampling_step import over_sampling_step
from steps.model_building_step import model_building_step
from steps.model_evaluator_step import model_evaluator_step

@pipeline(
    model=Model(
        #The name uniquely identifies this model
        name="customer_churn"
    ),
)

def ml_pipeline():
    """Define an end-to-end ML pipeline"""

    #Data ingestion step
    raw_data = data_ingestion_step(file_path= "/mnt/e/MLOps/customer_churn/customer_churn/data/archive (5).zip")

    # Replaced empty " " strings to "0.0" and converted into float
    replaced_data = replace_value_step(raw_data, 'TotalCharges')

    # Dropping unwanted columns
    cleaned_data = drop_column_step(replaced_data, features=["customerID"])

    # Feature engineering step
    engineered_data = feature_engineering_step(cleaned_data, strategy="label_encoder")

    # Data Splitting Step
    X_train, X_test, y_train, y_test = data_splitter_step(engineered_data, target_column="Churn")

    # Balence the data by SMOTE
    X_resampled, y_resampled = over_sampling_step(X_train, y_train)

    # Model building step
    model = model_building_step(X_resampled=X_resampled, y_resampled=y_resampled) 

    # Model Evaluation step
    evaluation_metrics, accuracy = model_evaluator_step(trained_model=model, X_test=X_test, y_test=y_test)   

    return model

if __name__ =='__main__':
    run = ml_pipeline()