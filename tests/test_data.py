import pandas as pd
import pytest
from sonora.data import generate_demo_data, load_data


def test_demo_data_is_reproducible(tmp_path):
    a = generate_demo_data(tmp_path / "a.csv", seed=17)
    b = generate_demo_data(tmp_path / "b.csv", seed=17)
    pd.testing.assert_frame_equal(a, b)


def test_load_data_rejects_duplicate_dates(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({
        "date": ["2020-01-01", "2020-01-01"],
        "temperature_c": [20, 21],
        "precipitation_mm": [1, 2],
        "is_injected_anomaly": [0, 1],
    }).to_csv(path, index=False)
    with pytest.raises(ValueError, match="unique"):
        load_data(path)
