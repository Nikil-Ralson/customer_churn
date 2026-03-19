import pandas as pd
from zenml import step
import pickle
import json

@step
def dynamic_importer() -> str:
    """Dynamically imports data for testing out the model."""
    # Here, we simulate importing or generating some data.
    # In a real-world scenario, this could be an API call, database query, or loading from a file.

    # Load encoders saved during training
    with open("encoders.pkl", "rb") as f:
        encoders = pickle.load(f)

    data = {
        "gender": ["Male"],
        "SeniorCitizen": [0],
        "Partner": ["No"],
        "Dependents": ["No"],
        "tenure": [2],
        "PhoneService": ["Yes"],
        "MultipleLines": ["No"],
        "InternetService": ["DSL"],
        "OnlineSecurity": ["Yes"],
        "OnlineBackup": ["Yes"],
        "DeviceProtection": ["No"],
        "TechSupport": ["No"],
        "StreamingTV": ["No"],
        "StreamingMovies": ["No"],
        "Contract": ["Month-to-month"],
        "PaperlessBilling": ["Yes"],
        "PaymentMethod": ["Mailed check"],
        "MonthlyCharges": [53.85],
        "TotalCharges": [108.15]
    }

    df = pd.DataFrame(data)

    # Encode categorical columns using saved encoders
    for column, encoder in encoders.items():
        if column in df.columns:
            df[column] = encoder.transform(df[column])

    print("Encoded input data:")
    print(df)

    # Convert the DataFrame to a JSON string
    json_data = df.to_json(orient="split")

    return json_data