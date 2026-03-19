import pandas as pd
from src.feature_engineering import LabelEncoding, OneHotEncoding, FeatureEngineer
from zenml import step

@step
def feature_engineering_step(df: pd.DataFrame,strategy: str = "label_encoder") -> pd.DataFrame:
    """Performs feature engineering using FeatureEngineer and selected strategy."""
    features = df.select_dtypes(include=['object']).columns.tolist()
    print("Encoding features:", features)

    if strategy == "label_encoder":
        engineer = FeatureEngineer(LabelEncoding(features))
    elif strategy == "onehot_encoding":
        engineer = FeatureEngineer(OneHotEncoding(features))
    else:
        raise ValueError(f"Unsupported strategy: {strategy}")
    
    transformed_df = engineer.apply_feature_engineering(df)

    # Save encoders to pickle file
    engineer.save_encoders("encoders.pkl")
    print("Encoders saved to encoders.pkl")

    print(transformed_df[["Churn"]].head(10))
    print(transformed_df["Churn"].dtype)
    return transformed_df