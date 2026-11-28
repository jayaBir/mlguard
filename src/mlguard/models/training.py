"""Fit the baseline estimator and preprocessing as one pipeline."""

import warnings

import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from mlguard.config import MODEL_TYPE, ModelConfig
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
    if config.type != MODEL_TYPE:
        raise TrainingError(f"Unsupported model type: {config.type}")
    try:
        classifier = LogisticRegression(random_state=seed, **config.hyperparameters)
        pipeline = Pipeline([("scaler", make_scaler()), ("classifier", classifier)])
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            return pipeline.fit(features, target)
    except (ValueError, TypeError, ConvergenceWarning) as exc:
        raise TrainingError(f"Logistic regression training failed: {exc}") from exc
