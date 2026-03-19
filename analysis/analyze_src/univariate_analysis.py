from abc import ABC, abstractmethod
import pandas as pd
import matplotlib.pyplot as plt

# Abstract base class for univariate analysis
#This class defines a common interface for univariate analysis strategies.
class UnivariateAnalysisStrategy(ABC):
    @abstractmethod
    def analyze(self, df: pd.DataFrame, feature:str):
        """
        Perform univatiate analysis on a specifiv feature of the dataframe.
        
        Parameters:
        df (pd.DataFrame): The DataFrame to be analyzed.
        feature (str): The name of the feature to be analyzed.
        
        Returns:
        None: This method visualize the distribution of the feature
        """
        pass

# Concrate strategy for categorical features
#This strategy analyses categorical features by plotting their count distribution.
class CategoricalUnivariateAnalysis(UnivariateAnalysisStrategy):
    def analyze(self, df: pd.DataFrame, feature: str):
        """
        Plots the distribution of a categorical feature using a bar plot.

        Parameters:
        df (pd.DataFrame): The dataframe containing the data.
        feature (str): The name of the categorical feature/column to be analyzed.

        Returns:
        None: Displays a bar plot showing the frequency of each category.
        """
        plt.figure(figsize=(10,6))
        plt.hist(df[feature], bins = 3)
        plt.show()