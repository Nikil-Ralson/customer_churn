import click
from pipelines.deployment_pipeline import continuous_deployment_pipeline, inference_pipeline
from rich import print
from zenml.integrations.mlflow.mlflow_utils import get_tracking_uri
from zenml.integrations.mlflow.model_deployers.mlflow_model_deployer import MLFlowModelDeployer

@click.command()
@click.option("--stop-service", is_flag=True, default=False)
@click.option("--retrain", is_flag=True, default=False, help="Retrain and redeploy the model")
def run_main(stop_service: bool, retrain: bool):
    """Run the customer churn deployment pipeline."""
    model_name = "customer_churn"

    if stop_service:
        model_deployer = MLFlowModelDeployer.get_active_model_deployer()
        existing_services = model_deployer.find_model_server(
            pipeline_name="continuous_deployment_pipeline",
            pipeline_step_name="mlflow_model_deployer_step",
            model_name=model_name,
            running=True,
        )
        if existing_services:
            existing_services[0].stop(timeout=10)
            print("Service stopped successfully.")
        else:
            print("No running service found.")
        return

    if retrain:
        # Train and deploy the model
        continuous_deployment_pipeline()

    # Check if service is running before inference
    model_deployer = MLFlowModelDeployer.get_active_model_deployer()
    existing_services = model_deployer.find_model_server(
        pipeline_name="continuous_deployment_pipeline",
        pipeline_step_name="mlflow_model_deployer_step",
        running=True,
    )

    if not existing_services:
        print(
            "\n[red]No running service found![/red]\n"
            "Please run with --retrain flag first to train and deploy the model:\n"
            "    python3 run_deployment.py --retrain\n"
        )
        return

    # Run inference
    inference_pipeline()

    print(
        f"\nMLflow UI: mlflow ui --backend-store-uri {get_tracking_uri()}\n"
    )

    service = model_deployer.find_model_server(
        pipeline_name="continuous_deployment_pipeline",
        pipeline_step_name="mlflow_model_deployer_step",
    )

    if service and service[0]:
        print(
            f"Prediction server running at: {service[0].prediction_url}\n"
            f"To stop: python3 run_deployment.py --stop-service"
        )

if __name__ == "__main__":
    run_main()