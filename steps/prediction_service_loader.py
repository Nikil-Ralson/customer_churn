from zenml import step
from zenml.integrations.mlflow.model_deployers import MLFlowModelDeployer
from zenml.integrations.mlflow.services import MLFlowDeploymentService

@step
def prediction_service_loader(pipeline_name:str, step_name:str, model_name:str) -> MLFlowDeploymentService:
    """Get the production srevice started by the deployment pipeline."""

    #get the MLflow model deployer stact component
    model_deployer = MLFlowModelDeployer.get_active_model_deployer()

    # fetches existing services with same pipeline name, step name and model name
    existing_services = model_deployer.find_model_server(
        pipeline_name = pipeline_name,
        pipeline_step_name = step_name,
        model_name=model_name,
    )

    if not existing_services:
        raise RuntimeError(
            f"No MLflow prediction service deployed by the "
            f"{step_name} step in the {pipeline_name} "
            f"pipeline is currently "
            f"running."
        )

    return existing_services[0]