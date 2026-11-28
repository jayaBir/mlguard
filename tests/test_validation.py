"""Validation rejects critical failures and applies policy settings."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from mlguard.config import Config
from mlguard.data.ingestion import FEATURE_NAMES, TARGET_LABELS, Dataset
from mlguard.data.validation import ValidationReport, validate_dataset


def _validate(
    features: pd.DataFrame, target: pd.Series, config: Config
) -> ValidationReport:
    return validate_dataset(
        features,
        target,
        expected_features=FEATURE_NAMES,
        expected_labels=tuple(TARGET_LABELS),
        rules=config.validation,
    )


def test_valid_dataset(dataset: Dataset, config: Config) -> None:
    report = _validate(dataset.features, dataset.target, config)
    assert report.valid
    assert not report.errors
    assert all(check.status == "pass" for check in report.checks)
    assert report.statistics["rows"] == 569


@pytest.mark.parametrize(
    "failure",
    [
        "non_empty",
        "expected_columns",
        "unexpected_columns",
        "unique_feature_names",
        "numeric_types",
        "missing_values",
        "infinite_values",
        "target_labels",
        "row_count_match",
        "row_alignment",
        "minimum_rows",
        "minimum_class_count",
    ],
)
def test_rejects_invalid_data(dataset: Dataset, config: Config, failure: str) -> None:
    features, target = dataset.features.copy(), dataset.target.copy()
    first, second = features.columns[:2]
    match failure:
        case "non_empty":
            features, target = features.iloc[:0], target.iloc[:0]
        case "expected_columns":
            features = features.drop(columns=first)
        case "unexpected_columns":
            features["unexpected"] = 1
        case "unique_feature_names":
            features = features.rename(columns={second: first})
        case "numeric_types":
            features[first] = [[1, 2]] * len(features)
        case "missing_values":
            features.iloc[0, 0] = np.nan
        case "infinite_values":
            features.iloc[0, 0] = -np.inf
        case "target_labels":
            target.iloc[0] = 2
        case "row_count_match":
            target = target.iloc[:-1]
        case "row_alignment":
            target = target.iloc[::-1]
        case "minimum_rows":
            features, target = features.iloc[:30], target.iloc[:30]
        case "minimum_class_count":
            target[:] = 0
    report = _validate(features, target, config)
    assert not report.valid
    assert any(
        check.name == failure and check.status == "error" for check in report.checks
    )


@pytest.mark.parametrize(
    ("policy", "status"), [("warn", "warn"), ("allow", "pass"), ("error", "error")]
)
def test_duplicate_policy(
    dataset: Dataset, config: Config, policy: str, status: str
) -> None:
    dataset.features.iloc[-1] = dataset.features.iloc[0]
    dataset.features["extra"] = 1
    dataset.features.loc[dataset.features.index[-1], "extra"] = 2
    config = replace(
        config,
        validation=replace(
            config.validation, allow_unexpected_columns=True, duplicate_policy=policy
        ),
    )
    report = _validate(dataset.features, dataset.target, config)
    assert report.valid == (policy != "error")
    assert bool(report.warnings) == (policy == "warn")
    assert (
        next(
            check.status for check in report.checks if check.name == "duplicate_records"
        )
        == status
    )
