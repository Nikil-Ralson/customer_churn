import pandas as pd
from src.drop_column import DropColumns
from zenml import step

@step
def drop_column_step(df:pd. DataFrame, features:list = None) -> pd.DataFrame:
    dropper = DropColumns(features = features)
    df_cleaned = dropper.drop_columns(df)
    print(f"Remaining columns: {df_cleaned.columns.tolist()}")
    return df_cleaned