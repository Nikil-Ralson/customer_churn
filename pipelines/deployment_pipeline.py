from pipelines.training_pipeline import ml_pipeline
from zenml import pipeline, Model
from zenml.integrations.mlflow.steps import mlflow_model_deployer_step
from steps.dynamic_importer import dynamic_importer
from steps.prediction_service_loader import prediction_service_loader
from steps.predictor import predictor


@pipeline
def continuous_deployment_pipeline():
    """Run a training job and deploy an MLflow deployment"""
    # Run the training pipeline
    trained_model = ml_pipeline()

    #Re-Deploy the trained model
    mlflow_model_deployer_step(workers=3, deploy_decision=True, model=trained_model, timeout=120)

@pipeline(enable_cache=False)
def inference_pipeline():
    """Run a batch inference job with a data loaded from API"""
    #Load batch data for inference
    batch_data = dynamic_importer()

    # Load the deployed model service
    model_deployment_service = prediction_service_loader(
        pipeline_name = "continuous_deployment_pipeline",
        step_name = "mlflow_model_deployer_step",
        model_name = "customer_churn"
    )

    # Run prediction on batch data
    predictor(service=model_deployment_service, input_data=batch_data)