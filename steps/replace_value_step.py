import sys
from pathlib import Path

# ensure project root is on path so we can import our package
#sys.path.insert(0, str(Path(__file__).parent.parent))
import pandas as pd
from zenml import step
from src.replace_values import ReplaceMissingValues

@step
def replace_value_step(df: pd.DataFrame, features:str):
    handler = ReplaceMissingValues()
    df_cleaned = handler.handle(df, features)
    print(df_cleaned[features].value_counts())
    print(df_cleaned[features].dtype)
    return df_cleaned