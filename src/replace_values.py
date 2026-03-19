from abc import ABC, abstractmethod
import pandas as pd

class MissingValuesHandlerTemplate(ABC):
    @abstractmethod
    def handle(self, df: pd.DataFrame, feature: str) -> pd.DataFrame:
        pass

class ReplaceMissingValues(MissingValuesHandlerTemplate):
    def __init__(self, replacement: str = "0.0"):
        """
        Parameters:
        replacement (str): Value to replace missing/blank entries with.
        """
        self.replacement = replacement

    def handle(self, df: pd.DataFrame, feature: str) -> pd.DataFrame:
        """
        Replaces blank spaces with a replacement value and converts column to float.
        
        Parameters:
        df (pd.DataFrame): The DataFrame to be processed.
        feature (str): The column name to fix.
        
        Returns:
        pd.DataFrame: DataFrame with the fixed column.
        """
        df_transformed = df.copy()
        df_transformed[feature] = df_transformed[feature].str.strip()
        df_transformed[feature] = df_transformed[feature].replace({"": "0.0"})
        df_transformed[feature] = df_transformed[feature].astype(float)
        return df_transformed