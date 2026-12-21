import numpy as np
import pandas as pd

FEATURE_COLUMNS = ["temperature_c", "log_precipitation", "month_sin", "month_cos"]


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create features from each row's observed values and calendar month."""
    month = pd.to_datetime(df["date"]).dt.month.to_numpy()
    return pd.DataFrame({
        "temperature_c": pd.to_numeric(df["temperature_c"]).to_numpy(),
        "log_precipitation": np.log1p(np.maximum(pd.to_numeric(df["precipitation_mm"]).to_numpy(), 0)),
        "month_sin": np.sin(2 * np.pi * month / 12),
        "month_cos": np.cos(2 * np.pi * month / 12),
    }, index=df.index)[FEATURE_COLUMNS]


def chronological_split(features: pd.DataFrame, labels: pd.Series, train_fraction: float = 0.75):
    if not 0.5 <= train_fraction <= 0.9:
        raise ValueError("train_fraction must be between 0.5 and 0.9.")
    split = int(len(features) * train_fraction)
    if split < 2 or split >= len(features):
        raise ValueError("Not enough observations for chronological split.")
    return (features.iloc[:split].copy(), features.iloc[split:].copy(),
            labels.iloc[:split].copy(), labels.iloc[split:].copy())
