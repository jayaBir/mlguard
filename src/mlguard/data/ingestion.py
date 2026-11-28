"""Load the bundled WDBC dataset and describe its content."""

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

from mlguard.config import DATASET_NAME

TARGET_LABELS = {0: "malignant", 1: "benign"}
MEASUREMENTS = (
    "radius",
    "texture",
    "perimeter",
    "area",
    "smoothness",
    "compactness",
    "concavity",
    "concave points",
    "symmetry",
    "fractal dimension",
)
FEATURE_NAMES = tuple(
    f"{prefix}{measurement}{suffix}"
    for prefix, suffix in (("mean ", ""), ("", " error"), ("worst ", ""))
    for measurement in MEASUREMENTS
)


class IngestionError(RuntimeError):
    """The requested dataset could not be loaded."""


@dataclass(frozen=True)
class Dataset:
    features: pd.DataFrame
    target: pd.Series
    metadata: dict[str, object]


def load_dataset(name: str) -> Dataset:
    """Return ordered features, integer target labels, and provenance metadata."""
    if name != DATASET_NAME:
        raise IngestionError(f"Unsupported dataset: {name}")
    try:
        source = load_breast_cancer(as_frame=True)
        features, target = source.data, source.target
        # Encode column order and labels, then numeric buffers in fixed byte order.
        schema = {
            "feature_names": features.columns.tolist(),
            "target_labels": TARGET_LABELS,
            "rows": len(features),
        }
        digest = hashlib.sha256(json.dumps(schema, sort_keys=True).encode("utf-8"))
        digest.update(features.to_numpy(dtype="<f8").tobytes(order="C"))
        digest.update(np.asarray(target, dtype="<i8").tobytes(order="C"))
        metadata = {
            **schema,
            "name": name,
            "source": "sklearn.datasets.load_breast_cancer",
            "feature_count": features.shape[1],
            "class_distribution": {
                int(k): int(v) for k, v in target.value_counts().items()
            },
            "fingerprint_algorithm": "sha256/wdbc-v1",
            "fingerprint": digest.hexdigest(),
        }
        return Dataset(features, target, metadata)
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        raise IngestionError(f"Could not load {name}: {exc}") from exc
