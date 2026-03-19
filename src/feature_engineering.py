import logging
from abc import ABC, abstractmethod
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
import pickle

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

#Abstract base class for feature engineering strategy

#This class defines a common interface for all different feature engineering strategy.
#Sub class must implement the apply_transformation method.
class FeatureEngineeringStrategy(ABC):
    @abstractmethod
    def apply_transformation(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply the feature engineering transformation to the input DataFrame.
        
        Parameters:
        df (pd.DataFrame): The dataframe containing features to transform.
        
        Returns:
        pd.DataFrame: The transformed dataframe with engineered features.
        """
        pass

#Concreate class for One-Hot Encoding
# This strategy applies one-hot encoding to categorical features, converting them into binary indicator variables.
class OneHotEncoding(FeatureEngineeringStrategy):
    def __init__(self, features):
        """
        Initializes the OneHotEncoding with the specific features to encode.

        Parameters:
        features (list): The list of categorical features to apply the one-hot encoding to.
        """
        self.features = features
        self.encoder = OneHotEncoder(sparse=False, drop='first')

    def apply_transformation(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Applies one-hot encoding to the specified categorical features in the DataFrame.

        Parameters:
        df (pd.DataFrame): The dataframe containing features to transform.

        Returns:
        pd.DataFrame: The dataframe with one-hot encoded features.
        """

        logging.info(f"Applying one-hot encoding to features: {self.features}")
        df_transformed = df.copy()
        encoded_df = pd.DataFrame(self.encoder.fit_transform(df[self.features]),
                columns=self.encoder.get_feature_names_out(self.features),)
        df_transformed = df_transformed.drop(columns=self.features).reset_index(drop=True)
        df_transformed = pd.concat([df_transformed, encoded_df], axis=1)
        logging.info("One-Hot encoding completed.")
        return df_transformed
    
# Concreate class for label encoding
# This strategy applies LabelEncoder to categorical features
class LabelEncoding(FeatureEngineeringStrategy):
    def __init__(self,features):
        """
        Initializes the LabelEncoding with the specific features to encode.

        Parameters:
        features (list): The list of categorical features to apply the one-hot encoding to.
        """
        self.features = features
        
        self.encoders = {}

    def apply_transformation(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Applies Label encoding to the specified categorical features in the DataFrame.

        Parameters:
        df (pd.DataFrame): The dataframe containing features to transform.

        Returns:
        pd.DataFrame: The dataframe with Label encoded features.
        """
        logging.info(f"Applying Label encoding to features: {self.features}")
        df_transformed = df.copy()
        for feature in self.features:
            le = LabelEncoder()
            df_transformed[feature] = le.fit_transform(df_transformed[feature])
            self.encoders[feature] = le
        logging.info("Label encoding completed.")
        return df_transformed
    
    def save_encoders(self, path: str = "encoders.pkl"):
        with open(path, "wb") as f:
            pickle.dump(self.encoders, f)
        logging.info(f"Encoders saved to {path}")

    @staticmethod
    def load_encoders(path: str = "encoders.pkl"):
        with open(path, "rb") as f:
            encoders = pickle.load(f)
        logging.info(f"Encoders loaded from {path}")
        return encoders
    

#context class for feature engineering
# This class uses a FeatureEngineeringStrategy to apply transformations to a dataset.
class FeatureEngineer:
    def __init__(self, strategy: FeatureEngineeringStrategy):
        """
        Initializes the FeatureEngineer with a specific feature engineering strategy.

        Parameters:
        strategy (FeatureEngineeringStrategy): The strategy to be used for feature engineering.
        """
        self._strategy = strategy
    
    def set_strategy(self, strategy: FeatureEngineeringStrategy):
        """
        Sets a new strategy for the FeatureEngineer.

        Parameters:
        strategy (FeatureEngineeringStrategy): The new strategy to be used for feature engineering.
        """
        logging.info("Switching feature engineering strategy.")
        self._strategy = strategy

    def apply_feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Executes the feature engineering transformation using the current strategy.

        Parameters:
        df (pd.DataFrame): The dataframe containing features to transform.

        Returns:
        pd.DataFrame: The dataframe with applied feature engineering transformations.
        """
        logging.info("Applying feature engineering strategy.")
        return self._strategy.apply_transformation(df)
    
    def save_encoders(self, path: str = "encoders.pkl"):
        if isinstance(self._strategy, LabelEncoding):
            self._strategy.save_encoders(path)
        else:
            logging.warning("Current strategy does not support saving encoders.")