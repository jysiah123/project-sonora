import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix


def classification_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_true)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "true_negatives": int(tn), "false_positives": int(fp),
        "false_negatives": int(fn), "true_positives": int(tp),
    }


def rule_baseline(train_df, test_df):
    """Training-only rule baseline using temperature and precipitation quantiles."""
    temp_low, temp_high = train_df["temperature_c"].quantile([0.01, 0.99])
    rain_high = train_df["precipitation_mm"].quantile(0.99)
    return ((test_df["temperature_c"] < temp_low)
            | (test_df["temperature_c"] > temp_high)
            | (test_df["precipitation_mm"] > rain_high)).astype(int).to_numpy()
