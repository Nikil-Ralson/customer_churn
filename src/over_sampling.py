from imblearn.over_sampling import SMOTE
import pandas as pd
from abc import ABC, abstractmethod
import logging

#setup logging configuration
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

#Abstract base class for over sampling strategy
#This class defines a common interface
class OverSamplingStrategy(ABC):
    @abstractmethod
    def over_sample(self, X_train:pd.DataFrame, y_train:pd.Series):
        """
        Abstract method to oversample the data
        
        Parameters:
        X_train(pd.dataframe): The input data.
        y_train(pd.dataframe): The input data.
        
        Returns:
        X_train_smote, y_train_smote"""
        pass

# Concreate strategy for simple oversampling
class SimpleOverSamplingStrategy(OverSamplingStrategy):
    def __init__(self, random_state: int = 42):
        """
        Initializes the SimpleOverSamplingStrategy with specific parameters.

        Parameters:
        random_state (int): The seed used by the random number generator.
        """
        self.random_state=random_state
        self.smote= SMOTE(random_state=self.random_state)

    def over_sample(self, X_train:pd.DataFrame, y_train:pd.Series):

        logging.info("Performing SMOTE sampling.")
        X_resampled, y_resampled = self.smote.fit_resample(X_train, y_train)
        logging.info(f"SMOTE completed. Original size: {len(y_train)}, Resampled size: {len(y_resampled)}")
        return X_resampled, y_resampled
    
#Context class for sampling
class Sampling:
    def __init__(self, strategy:OverSamplingStrategy):
        
        self._strategy = strategy

    def set_strategy(self, strategy:OverSamplingStrategy):
        
        self._strategy = strategy

    def sample(self,  X_train:pd.DataFrame, y_train:pd.Series):

        return self._strategy.over_sample(X_train, y_train)