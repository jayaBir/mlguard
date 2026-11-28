"""Model prediction contract and repeatability."""

import numpy as np
import pytest

from mlguard.config import Config
from mlguard.data.ingestion import Dataset
from mlguard.data.preprocessing import split_dataset
from mlguard.models.training import TrainingError, train_model


def test_training_and_predictions_are_reproducible(
    dataset: Dataset, config: Config
) -> None:
    split = split_dataset(
        dataset.features,
        dataset.target,
        test_size=config.test_size,
        seed=config.random_seed,
    )
    settings = {"config": config.model, "seed": config.random_seed}
    first = train_model(split.train_features, split.train_target, **settings)
    second = train_model(split.train_features, split.train_target, **settings)
    predictions = first.predict(split.test_features)
    assert len(predictions) == len(split.test_target)
    assert set(predictions) == {0, 1}
    np.testing.assert_array_equal(predictions, second.predict(split.test_features))
    probabilities = first.predict_proba(split.test_features)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    np.testing.assert_allclose(probabilities, second.predict_proba(split.test_features))


def test_training_surfaces_estimator_errors(dataset: Dataset, config: Config) -> None:
    with pytest.raises(TrainingError, match="training failed"):
        train_model(
            dataset.features,
            dataset.target * 0,
            config=config.model,
            seed=config.random_seed,
        )
