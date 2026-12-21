import pytest
from sonora.evaluation import classification_metrics


def test_metrics_perfect_predictions():
    result = classification_metrics([0, 1, 0, 1], [0, 1, 0, 1])
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1"] == 1.0
    assert result["true_positives"] == 2


def test_mismatched_lengths_rejected():
    with pytest.raises(ValueError):
        classification_metrics([0, 1], [1])
