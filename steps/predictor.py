import json 
import numpy as np 
import pandas as pd
from zenml import step
from zenml.integrations.mlflow.services import MLFlowDeploymentService
import requests

@step(enable_cache=False)
def predictor(service: MLFlowDeploymentService, input_data:str,) -> np.ndarray:
    """Run an inference request against a prediction service.

    Args:
        service (MLFlowDeploymentService): The deployed MLFlow service for prediction.
        input_data (str): The input data as a JSON string.

    Returns:
        np.ndarray: The model's prediction.
    """

    # Start the service (should be a NOP if already started)
    service.start(timeout=10)

    # Load the input data from json string
    data = json.loads(input_data)

    #Extract the actual data and expected columns
    data.pop('columns', None) #Remove 'columns' if it's present
    data.pop('index', None)  # Remove 'index' if it's present

    # Define the columns the model expects

    expected_columns = [
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "tenure",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
        "MonthlyCharges",
        "TotalCharges"
    ]

    # Convert the data into a Dataframe with the correct columns
    df = pd.DataFrame(data["data"], columns=expected_columns)

    payload = {"dataframe_records": df.to_dict(orient="records")}

    response = requests.post(
        "http://127.0.0.1:8000/invocations",
        headers={"Content-Type": "application/json"},
        data=json.dumps(payload)
    )

    print("Response status:", response.status_code)
    response_json = response.json()
    print("Raw response:", response_json)

    prediction = np.array(list(response_json.values())[0])
    print("Prediction:", prediction)
    print("Result:", "Churn" if prediction[0] == 1 else "No Churn")
    return prediction