from pathlib import Path
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {"date", "temperature_c", "precipitation_mm", "is_injected_anomaly"}


def generate_demo_data(path: str | Path, seed: int = 42, months: int = 144) -> pd.DataFrame:
    """Create clearly labeled synthetic monthly desert-climate data."""
    if months < 48:
        raise ValueError("months must be at least 48.")
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2012-01-01", periods=months, freq="MS")
    month = dates.month.to_numpy()
    temperature = (24.0 + 10.5 * np.sin(2 * np.pi * (month - 4) / 12)
                   + 0.012 * np.arange(months) + rng.normal(0, 2.0, months))
    wet_season = np.isin(month, [7, 8, 9]).astype(float)
    precipitation = (rng.gamma(shape=0.8, scale=5.0, size=months)
                     + wet_season * rng.gamma(shape=1.5, scale=10.0, size=months))
    labels = np.zeros(months, dtype=int)
    candidates = np.arange(12, months - 6)
    anomaly_idx = rng.choice(candidates, size=max(5, months // 18), replace=False)
    for idx in anomaly_idx:
        labels[idx] = 1
        if rng.random() < 0.5:
            temperature[idx] += rng.choice([-1, 1]) * rng.uniform(9, 14)
        else:
            precipitation[idx] *= rng.uniform(5, 9)
    df = pd.DataFrame({
        "date": dates,
        "temperature_c": np.round(temperature, 2),
        "precipitation_mm": np.round(precipitation, 2),
        "is_injected_anomaly": labels,
    })
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def load_data(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df = df.sort_values("date").reset_index(drop=True)
    if df["date"].duplicated().any():
        raise ValueError("Dates must be unique.")
    if df[list(REQUIRED_COLUMNS - {"date"})].isna().any().any():
        raise ValueError("Required columns cannot contain missing values.")
    if not set(df["is_injected_anomaly"].unique()).issubset({0, 1}):
        raise ValueError("is_injected_anomaly must contain only 0 and 1.")
    return df
