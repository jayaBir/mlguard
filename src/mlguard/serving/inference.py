"""Use the exact fitted snapshot and preserve the input and class order."""

import numpy as np
import pandas as pd

from mlguard.data.ingestion import FEATURE_NAMES, TARGET_LABELS
from mlguard.serving.errors import ServingError
from mlguard.serving.loader import ModelSnapshot
from mlguard.serving.schemas import Observation, Prediction


def predict(
    snapshot: ModelSnapshot,
    observations: list[Observation],
    request_id: str,
) -> list[Prediction]:
    frame = pd.DataFrame(
        [row.model_dump(by_alias=True) for row in observations],
        columns=list(FEATURE_NAMES),
        dtype=float,
    )
    classes = np.asarray(snapshot.model.classes_)
    labels = np.asarray(snapshot.model.predict(frame))
    probabilities = np.asarray(snapshot.model.predict_proba(frame))
    if (
        classes.shape != (len(TARGET_LABELS),)
        or set(classes) != set(TARGET_LABELS)
        or labels.shape != (len(frame),)
        or not np.isin(labels, classes).all()
        or probabilities.shape != (len(frame), len(classes))
        or not np.isfinite(probabilities).all()
        or not ((0 <= probabilities) & (probabilities <= 1)).all()
        or not np.allclose(probabilities.sum(axis=1), 1.0)
    ):
        raise ServingError("invalid_prediction_output", 500)
    return [
        Prediction(
            predicted_class=int(label),
            label=TARGET_LABELS[label],
            probabilities={
                TARGET_LABELS[klass]: float(prob)
                for klass, prob in zip(classes, row, strict=True)
            },
            model_version=snapshot.version,
            request_id=request_id,
        )
        for label, row in zip(labels, probabilities, strict=True)
    ]
