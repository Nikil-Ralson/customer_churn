import pandas as pd
from src.over_sampling import SimpleOverSamplingStrategy, Sampling
from zenml import step
from typing import Tuple

@step
def over_sampling_step(X_train, y_train) -> Tuple[pd.DataFrame, pd.Series]:

    sampler = Sampling(strategy=SimpleOverSamplingStrategy())
    X_resampled, y_resampled = sampler.sample(X_train, y_train)
    return X_resampled, y_resampled