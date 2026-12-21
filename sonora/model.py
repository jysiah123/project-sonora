from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_model(contamination: float = 0.08, random_state: int = 42) -> Pipeline:
    if not 0.001 <= contamination <= 0.5:
        raise ValueError("contamination must be between 0.001 and 0.5.")
    return Pipeline([
        ("scale", StandardScaler()),
        ("detector", IsolationForest(
            n_estimators=300, contamination=contamination, random_state=random_state
        )),
    ])


def predict_anomalies(model, features):
    """Return 1 for anomaly and 0 for inlier."""
    return (model.predict(features) == -1).astype(int)
