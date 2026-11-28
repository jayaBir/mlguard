"""Validate tabular inputs independently of model fitting."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype

from mlguard.config import ValidationConfig


@dataclass(frozen=True)
class ValidationCheck:
    name: str
    status: str
    detail: str


@dataclass(frozen=True)
class ValidationReport:
    valid: bool
    checks: list[ValidationCheck]
    warnings: list[str]
    errors: list[str]
    statistics: dict[str, object]


def validate_dataset(
    features: pd.DataFrame,
    target: pd.Series,
    *,
    expected_features: tuple[str, ...],
    expected_labels: tuple[int, ...],
    rules: ValidationConfig,
) -> ValidationReport:
    """Inspect schema, numeric values, and target coverage and return all findings."""
    checks: list[ValidationCheck] = []

    def check(name: str, passed: bool, detail: str, failure: str = "error") -> None:
        checks.append(ValidationCheck(name, "pass" if passed else failure, detail))

    rows, columns = features.shape
    missing_columns = [name for name in expected_features if name not in features]
    extra_columns = [str(name) for name in features if name not in expected_features]
    numeric = [
        is_numeric_dtype(dtype)
        and not is_bool_dtype(dtype)
        and not is_complex_dtype(dtype)
        for dtype in features.dtypes
    ]
    invalid_types = [
        str(name) for name, valid in zip(features.columns, numeric) if not valid
    ]
    numeric_values = features.iloc[:, numeric].to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    infinite_values = int(np.isinf(numeric_values).sum())
    missing_values = int(features.isna().to_numpy().sum() + target.isna().sum())
    duplicate_inputs_valid = (
        not invalid_types and not missing_columns and features.columns.is_unique
    )
    duplicates = (
        int(features.duplicated(subset=list(expected_features)).sum())
        if duplicate_inputs_valid
        else None
    )
    invalid_labels = int((~target.isin(expected_labels)).sum())
    labels_are_integers = pd.api.types.is_integer_dtype(target.dtype)
    counts = {str(label): int(target.eq(label).sum()) for label in expected_labels}

    check("non_empty", rows > 0 and columns > 0, f"{rows} rows and {columns} columns")
    check(
        "expected_columns", not missing_columns, f"Missing columns: {missing_columns}"
    )
    check(
        "unexpected_columns",
        not extra_columns or rules.allow_unexpected_columns,
        f"Unexpected columns: {extra_columns}",
    )
    check(
        "unique_feature_names",
        features.columns.is_unique,
        "Feature names must be unique",
    )
    check(
        "numeric_types", not invalid_types, f"Non-real-numeric columns: {invalid_types}"
    )
    check("missing_values", missing_values == 0, f"Missing values: {missing_values}")
    check(
        "infinite_values",
        infinite_values == 0,
        f"Infinite feature values: {infinite_values}",
    )
    if duplicates is None:
        checks.append(
            ValidationCheck(
                "duplicate_records", "skipped", "Requires a valid feature schema"
            )
        )
    else:
        check(
            "duplicate_records",
            duplicates == 0 or rules.duplicate_policy == "allow",
            f"Duplicate feature rows: {duplicates}",
            rules.duplicate_policy,
        )
    check(
        "target_labels",
        invalid_labels == 0 and labels_are_integers,
        f"Expected integer labels {expected_labels}, found {invalid_labels} invalid values "
        f"and dtype {target.dtype}",
    )
    check(
        "row_count_match",
        rows == len(target),
        f"{rows} feature rows and {len(target)} labels",
    )
    check(
        "row_alignment",
        features.index.equals(target.index),
        "Feature and target indices must align",
    )
    check(
        "minimum_rows",
        rows >= rules.min_rows,
        f"Require at least {rules.min_rows} feature rows",
    )
    check(
        "minimum_class_count",
        min(counts.values(), default=0) >= rules.min_class_count,
        f"Require at least {rules.min_class_count} rows per class, observed {counts}",
    )

    errors = [
        f"{item.name}: {item.detail}" for item in checks if item.status == "error"
    ]
    warnings = [
        f"{item.name}: {item.detail}" for item in checks if item.status == "warn"
    ]
    return ValidationReport(
        not errors,
        checks,
        warnings,
        errors,
        {
            "rows": rows,
            "feature_count": columns,
            "target_rows": len(target),
            "class_distribution": counts,
            "missing_values": missing_values,
            "infinite_values": infinite_values,
            "duplicate_records": duplicates,
        },
    )
