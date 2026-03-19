from abc import ABC, abstractmethod
import pandas as pd

#Abstract base class for data inspection strategies

#This class defines a common interface for data inspection strategiess.
#Subclass must implement the inspect method

class DataInspectionStrategy(ABC):
    @abstractmethod
    def inspect(self, df: pd.DataFrame):
        """Perform a specific type of data inspection.
        
        Parameters:
        df (pd.DataFrame): The DataFrame to be inspected.
        Returns:
        None: This method prints the inspection results directly.
        """
        pass

# Concrete strategy for data types inspection

#This strategy inspects the datatypes of each column and counts non-null values.
class DataTypesInspectionStrategy(DataInspectionStrategy):
    def inspect(self, df:pd.DataFrame):
        """
        Inspects and prints the data types and non-null counts of the data frame columns.
        
        Parameters:
        df (pd.DataFrame): The dataframe to be inspected.
        
        Returns:
        None: Prints the data types and non-null counts to the console."""

        print("\nData types and Non-null counts:")
        print(df.info())

#Concreate class for summary statistics inspection
# This straategy provides summary statistics for both numerical and categorical features.
class SummaryStatisticsInspectionStrategy(DataInspectionStrategy):
    def inspect(self, df: pd.DataFrame):
        """
        Prints summary statistics for numerical and categorical features in the dataframe.
        
        Parameters:
        df (pd.DataFrame): The dataframe to be inspected.
        
        Returns:
        None: Prints summary statistics to the console.
        """

        print("\nSummary statistics for numerical features:")
        print(df.describe())

        print("\nSummary statistics for categorical features:")
        print(df.describe(include=['O']))

#Context class that uses a DataInspectionStrategy
#This class allows you to switch between data inspection strategies.
class DataInspector:
    def __init__(self, strategy:DataInspectionStrategy):
        """
        Initializes the DataInspector with a specific inspection strategy.
        
        Parameters:
        strategy (DataInspectionStrategy): The inspection strategy to be used.
        
        returns:
        None
        """
        self._strategy = strategy

    def set_strategy(self, strategy: DataInspectionStrategy):
        """
        Sets a new strategy for the DataInspector.
        
        Parameters:
        strategy (DataInspectionStrategy): The new inspection strategy to be used.
        
        Returns:
        None
        """
        self._strategy = strategy

    def execute_inspection(self, df: pd.DataFrame):
        """
        Executes the inspection using the current strategy.
        
        Parameters:
        df (pd.DataFrame): The dataframe to be inspected.
        
        Returns:
        None: Executes the strategy's inspection method."""
        self._strategy.inspect(df)