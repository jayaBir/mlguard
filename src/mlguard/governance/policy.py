"""Load a strict, fingerprinted development governance policy."""

from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import yaml

from mlguard.config import ConfigError, _ConfigLoader, _section
from mlguard.data.cohort import fingerprint

METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc")
SCHEMA_CHECKS = {
    "feature_contract",
    "signature",
    "predictions",
    "probabilities",
    "labels",
}
CONTEXT_FIELDS = {
    "dataset_fingerprint",
    "split_fingerprint",
    "protocol",
    "positive_label",
}
REQUIRED_ARTIFACTS = {
    "metrics.json",
    "data_validation.json",
    "dataset_metadata.json",
    "model_metadata.json",
    "config_snapshot.yaml",
    "split_manifest.json",
    "model/MLmodel",
}
REQUIRED_PROVENANCE = {
    "run_id",
    "mlflow_run_id",
    "git_dirty",
    "training_timestamp_utc",
    "python_version",
    "scikit_learn_version",
    "mlflow_version",
    "numpy_version",
    "pandas_version",
    "skops_version",
}


@dataclass(frozen=True)
class Policy:
    """Effective policy and the hash bound to governance decisions."""

    settings: dict
    fingerprint: str


def _strings(value: object, field: str, mandatory: set[str]) -> None:
    if (
        not isinstance(value, list)
        or not all(isinstance(item, str) and item.strip() for item in value)
        or len(set(value)) != len(value)
        or not mandatory <= set(value)
    ):
        raise ConfigError(
            f"{field} must contain unique strings including {sorted(mandatory)}"
        )


def load_policy(path: Path) -> Policy:
    """Reject unknown settings and unsafe omissions before any registry operation."""
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=_ConfigLoader)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot read policy {path}: {exc}") from exc

    root = _section(
        data,
        "policy",
        "id version minimum maximum_regression data_quality schema integrity provenance "
        "compatibility initial_champion rollback decision_max_age_seconds",
    )
    for field in ("id", "version"):
        if not isinstance(root[field], str) or not root[field].strip():
            raise ConfigError(f"policy.{field} must be a non-empty string")
    minimum = _section(root["minimum"], "minimum", " ".join(METRICS))
    regression = root["maximum_regression"]
    if (
        not isinstance(regression, dict)
        or not regression
        or regression.keys() - set(METRICS)
    ):
        raise ConfigError("maximum_regression must name one or more supported metrics")
    for field, values in (("minimum", minimum), ("maximum_regression", regression)):
        for name, value in values.items():
            if type(value) not in (float, int) or not 0 <= value <= 1:
                raise ConfigError(f"{field}.{name} must be finite and within [0, 1]")
    for field, required, keys in (
        (
            "data_quality",
            {"duplicate_records", "target_labels"},
            "required_checks min_class_count",
        ),
        ("schema", SCHEMA_CHECKS, "required_checks"),
        ("integrity", REQUIRED_ARTIFACTS, "required_files"),
        ("provenance", REQUIRED_PROVENANCE, "required_fields allow_dirty"),
        ("compatibility", CONTEXT_FIELDS, "required_fields"),
        ("initial_champion", set(), "allow_bootstrap"),
        ("rollback", set(), "require_same_policy"),
    ):
        value = _section(root[field], field, keys)
        if required:
            key = keys.split()[0]
            _strings(value[key], f"{field}.{key}", required)
        for flag in {
            "allow_dirty",
            "allow_bootstrap",
            "require_same_policy",
        } & value.keys():
            if type(value[flag]) is not bool:
                raise ConfigError(f"{field}.{flag} must be a boolean")
    for field, value, floor in (
        ("decision_max_age_seconds", root["decision_max_age_seconds"], 1),
        ("data_quality.min_class_count", root["data_quality"]["min_class_count"], 2),
    ):
        if type(value) is not int or value < floor:
            raise ConfigError(f"{field} must be an integer >= {floor}")
    for name in root["integrity"]["required_files"]:
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
            raise ConfigError(
                "integrity.required_files must stay inside the evidence bundle"
            )
    if set(root["compatibility"]["required_fields"]) - (
        CONTEXT_FIELDS | {"independent_test"}
    ):
        raise ConfigError("compatibility.required_fields includes an unknown field")
    return Policy(root, fingerprint(root))
