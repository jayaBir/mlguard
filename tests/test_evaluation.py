"""Metric math and explicit probability mapping for the positive class."""

from typing import cast

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from mlguard.models.evaluation import evaluate_model


class KnownPredictions:
    classes_ = np.array([0, 1])

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return np.array([0, 1, 0, 0, 1, 1])

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        positive_zero = np.array([0.9, 0.4, 0.6, 0.8, 0.3, 0.2])
        return np.column_stack((positive_zero, 1 - positive_zero))


@pytest.mark.parametrize(
    ("label", "precision", "recall", "name"),
    [
        (0, 2 / 3, 1.0, "malignant"),
        (1, 1.0, 3 / 4, "benign"),
    ],
)
def test_known_metrics(label: int, precision: float, recall: float, name: str) -> None:
    model = cast(Pipeline, KnownPredictions())
    target = pd.Series([0, 1, 1, 0, 1, 1])
    result = evaluate_model(
        model, pd.DataFrame(index=target.index), target, positive_label=label
    )
    assert set(result) == {
        "positive_label",
        "positive_class",
        "label_order",
        "test_rows",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "confusion_matrix",
        "classification_report",
    }
    assert result["positive_class"] == name
    assert result["positive_label"] == label
    assert result["label_order"] == [0, 1]
    assert result["test_rows"] == 6
    assert result["accuracy"] == pytest.approx(5 / 6)
    assert result["precision"] == pytest.approx(precision)
    assert result["recall"] == pytest.approx(recall)
    assert result["f1"] == pytest.approx(2 * precision * recall / (precision + recall))
    assert result["roc_auc"] == pytest.approx(1.0)
    for metric in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        assert 0 <= result[metric] <= 1
    assert result["confusion_matrix"] == [[2, 0], [1, 3]]
    assert result["classification_report"]["malignant"]["support"] == 2
