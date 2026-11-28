"""Fit the baseline estimator and preprocessing as one pipeline."""

import warnings

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from mlguard.config import DUMMY, MODEL_TYPE, RANDOM_FOREST, ModelConfig
from mlguard.data.preprocessing import make_scaler


class TrainingError(RuntimeError):
    """The model could not be fitted successfully."""


def train_model(
    features: pd.DataFrame,
    target: pd.Series,
    *,
    config: ModelConfig,
    seed: int,
) -> Pipeline:
    """Fit a scaler and classifier using only the supplied training partition."""
    estimator = {
        MODEL_TYPE: LogisticRegression,
        RANDOM_FOREST: RandomForestClassifier,
        DUMMY: DummyClassifier,
    }.get(config.type)
    if estimator is None:
        raise TrainingError(f"Unsupported model type: {config.type}")
    try:
        classifier = estimator(random_state=seed, **config.hyperparameters)
        scaler = (
            make_scaler()
            if config.type == MODEL_TYPE
            else FunctionTransformer(validate=True, feature_names_out="one-to-one")
        )
        pipeline = Pipeline([("scaler", scaler), ("classifier", classifier)])
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            return pipeline.fit(features, target)
    except (ValueError, TypeError, ConvergenceWarning) as exc:
        raise TrainingError(f"{config.type} training failed: {exc}") from exc
