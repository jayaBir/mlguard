"""Bundled data, canonical schema, and deterministic provenance."""

import re

import pandas as pd
import pytest

from mlguard.config import DATASET_NAME
from mlguard.data.ingestion import FEATURE_NAMES, Dataset, IngestionError, load_dataset


def test_dataset_schema_and_metadata(dataset: Dataset) -> None:
    assert dataset.features.shape == (569, 30)
    assert isinstance(dataset.target, pd.Series)
    assert tuple(dataset.features.columns) == FEATURE_NAMES
    assert FEATURE_NAMES[0] == "mean radius"
    assert FEATURE_NAMES[-1] == "worst fractal dimension"
    assert dataset.metadata["class_distribution"] == {0: 212, 1: 357}
    assert dataset.metadata["target_labels"] == {0: "malignant", 1: "benign"}


def test_fingerprint_reproducible(dataset: Dataset) -> None:
    reloaded = load_dataset(DATASET_NAME)
    assert re.fullmatch("[a-f0-9]{64}", dataset.metadata["fingerprint"])
    assert reloaded.metadata["fingerprint"] == dataset.metadata["fingerprint"]
    pd.testing.assert_frame_equal(reloaded.features, dataset.features)


def test_unsupported_dataset() -> None:
    with pytest.raises(IngestionError, match="Unsupported dataset"):
        load_dataset("other")
