import sys
from pathlib import Path

# ensure project root is on path so we can import our package
sys.path.insert(0, str(Path(__file__).parent.parent))
import pandas as pd
from src.data_splitter import SimpleTrainTestSplitStrategy, DataSplitter
from zenml import step
from typing import Tuple

@step
def data_splitter_step(
    df: pd.DataFrame, target_column:str
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Splits the data into training and testing sets"""
    splitter = DataSplitter(strategy=SimpleTrainTestSplitStrategy())
    X_train, X_test, y_train, y_test = splitter.split(df, target_column)
    return X_train, X_test, y_train, y_test