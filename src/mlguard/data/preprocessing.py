"""Split features and labels before any fitted transformation."""

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class DataSplit:
    train_features: pd.DataFrame
    test_features: pd.DataFrame
    train_target: pd.Series
    test_target: pd.Series


def split_dataset(
    features: pd.DataFrame,
    target: pd.Series,
    *,
    test_size: float,
    seed: int,
) -> DataSplit:
    """Create deterministic stratified partitions with both classes represented."""
    split = DataSplit(
        *train_test_split(
            features,
            target,
            test_size=test_size,
            random_state=seed,
            stratify=target,
        )
    )
    if set(split.train_target) != set(target) or set(split.test_target) != set(target):
        raise ValueError(
            "Both partitions must contain every class. Adjust test_size or class counts."
        )
    return split


def make_scaler() -> StandardScaler:
    """Return a fresh scaler for fitting inside the training pipeline."""
    return StandardScaler()
