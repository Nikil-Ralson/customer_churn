import os
import zipfile
from abc import ABC, abstractmethod
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Define an abstract class

class DataIngestor(ABC):
    @abstractmethod
    def ingest(self, file_path: str) -> pd.DataFrame:
        pass

#Implement a concreate class for zip ingestion
class ZipDataIngestor(DataIngestor):
    def ingest(self, file_path: str) -> pd.DataFrame:
        """Extracts a .zip file and returns the content as pandas DataFrame."""
        #Ensure the file is a .zip file
        if not file_path.endswith('.zip'):
            raise ValueError("The provided file is not a .zip file")

        #Extract the zip file
        with zipfile.ZipFile(file_path, 'r') as zip_ref:
            zip_ref.extractall('extracted_data')

        #Find the extracted file 
        extracted_files = os.listdir('extracted_data')
        csv_file = [f for f in extracted_files if f.endswith('.csv')]

        if len(csv_file) == 0:
            raise ValueError('No csv file found in extracted files.')
        if len(csv_file) > 1:
            raise ValueError('Multiple csv files found. please ensure there is only one')

        #Read the csv into a DataFrame
        csv_file_path = os.path.join('extracted_data', csv_file[0])
        df = pd.read_csv(csv_file_path)

        return df

class DataIngestorFactory:
    @staticmethod
    def get_data_ingestor(file_extension: str) -> pd.DataFrame:
        """Returns the appropriate DataIngestor based on file extension."""
        if file_extension =='.zip':
            return ZipDataIngestor()

        else:
            raise ValueError(f"No ingestor available for the file extension: {file_extension}")
