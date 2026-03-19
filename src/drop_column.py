import pandas as pd
from abc import ABC, abstractmethod
import logging
#Setup logging configuration
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

#Absract base class for dropping columns

# Subclass must implement the drop_columns method.
class DropColumnsStrategy(ABC):
    @abstractmethod
    def drop_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply drop function on the dataframe
        
        Parameters:
        df (pd.DataFrame): Th dataframe containing features
        
        Returns:
        pd.DataFrame: The transformed dataframe."""
        pass

# Concreate strategy for Drop Columns
class DropColumns(DropColumnsStrategy):
    def __init__(self, features: list):

        self.features = features

    def drop_columns(self, df: pd.DataFrame) -> pd.DataFrame:

        logging.info(f"Applying drop function to dataframe: {self.features}")
        df_transformed = df.copy()
        df_transformed = df_transformed.drop(columns=self.features, errors='ignore')
        logging.info("Columns dropped successfully.")
        return df_transformed