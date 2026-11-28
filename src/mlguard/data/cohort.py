"""Traceable development partitions for tracked candidate evaluation."""

import hashlib
import json

import pandas as pd

from mlguard.data.preprocessing import DataSplit, split_dataset


def fingerprint(value: object) -> str:
    """Hash a canonical JSON document."""
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def development_split(
    features: pd.DataFrame,
    target: pd.Series,
    *,
    ratio: float,
    seed: int,
    dataset_fingerprint: str,
) -> tuple[DataSplit, dict]:
    """Build a deterministic split and preserve ordered row IDs for each partition."""
    if not features.index.is_unique or features.duplicated().any():
        raise ValueError("Candidate cohort requires unique row IDs and feature vectors")
    split = split_dataset(features, target, test_size=ratio, seed=seed)
    manifest = {
        "protocol": "development-v1",
        "dataset_fingerprint": dataset_fingerprint,
        "validation_ratio": ratio,
        "seed": seed,
        "positive_label": 0,
        "training_rows": split.train_features.index.tolist(),
        "validation_rows": split.test_features.index.tolist(),
        "independent_test": "pending",
    }
    return split, {**manifest, "split_fingerprint": fingerprint(manifest)}
