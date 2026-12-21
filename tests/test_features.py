import pandas as pd
import pytest
from sonora.data import generate_demo_data
from sonora.features import make_features, chronological_split


def test_feature_shape_and_finiteness(tmp_path):
    df = generate_demo_data(tmp_path / "demo.csv", months=60)
    features = make_features(df)
    assert features.shape == (60, 4)
    assert features.notna().all().all()


def test_split_is_chronological(tmp_path):
    df = generate_demo_data(tmp_path / "demo.csv", months=60)
    X_train, X_test, _, _ = chronological_split(make_features(df), df["is_injected_anomaly"])
    assert X_train.index.max() < X_test.index.min()


def test_invalid_split_rejected():
    with pytest.raises(ValueError):
        chronological_split(pd.DataFrame({"x": range(10)}), pd.Series(range(10)), 0.4)
