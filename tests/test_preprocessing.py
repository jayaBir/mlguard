"""Stratification, seed control, and train-only transformation."""

import numpy as np
import pandas as pd
import pytest

from mlguard.config import Config
from mlguard.data.ingestion import Dataset
from mlguard.data.preprocessing import split_dataset
from mlguard.models.training import train_model


def test_split_is_stratified_and_reproducible(dataset: Dataset, config: Config) -> None:
    settings = {"test_size": config.test_size, "seed": config.random_seed}
    split = split_dataset(dataset.features, dataset.target, **settings)
    repeated = split_dataset(dataset.features, dataset.target, **settings)
    assert len(split.train_target) == 455
    assert len(split.test_target) == 114
    assert split.train_features.index.intersection(split.test_features.index).empty
    assert split.train_features.index.equals(split.train_target.index)
    assert split.test_features.index.equals(split.test_target.index)
    expected = dataset.target.value_counts(normalize=True).sort_index()
    for target in (split.train_target, split.test_target):
        ratios = target.value_counts(normalize=True).sort_index()
        np.testing.assert_allclose(ratios, expected, atol=1 / len(target))
    pd.testing.assert_frame_equal(split.test_features, repeated.test_features)


def test_scaler_fits_training_data_only(dataset: Dataset, config: Config) -> None:
    split = split_dataset(
        dataset.features,
        dataset.target,
        test_size=config.test_size,
        seed=config.random_seed,
    )
    model = train_model(
        split.train_features,
        split.train_target,
        config=config.model,
        seed=config.random_seed,
    )
    scaler = model.named_steps["scaler"]
    np.testing.assert_allclose(scaler.mean_, split.train_features.mean().to_numpy())
    assert scaler.n_samples_seen_ == len(split.train_features)
    assert not np.allclose(scaler.mean_, dataset.features.mean().to_numpy())


def test_split_rejects_unusable_ratio(dataset: Dataset) -> None:
    with pytest.raises(ValueError, match="test_size"):
        split_dataset(dataset.features, dataset.target, test_size=0.001, seed=42)
