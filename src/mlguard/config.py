"""Load and validate the complete training configuration."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DATASET_NAME = "wisconsin_diagnostic_breast_cancer"
MODEL_TYPE = "logistic_regression"
LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


class ConfigError(ValueError):
    """The configuration could not be loaded or is invalid."""


class _ConfigLoader(yaml.SafeLoader):
    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        self.flatten_mapping(node)
        seen: set[str] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise ConfigError(
                    f"Configuration keys must be strings at {key_node.start_mark}"
                )
            if key in seen:
                raise ConfigError(
                    f"Duplicate configuration key {key!r} at {key_node.start_mark}"
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


@dataclass(frozen=True)
class ValidationConfig:
    allow_unexpected_columns: bool
    duplicate_policy: str
    min_rows: int
    min_class_count: int


@dataclass(frozen=True)
class ModelConfig:
    type: str
    hyperparameters: dict[str, Any]


@dataclass(frozen=True)
class EvaluationConfig:
    positive_label: int


@dataclass(frozen=True)
class Config:
    random_seed: int
    dataset_name: str
    test_size: float
    validation: ValidationConfig
    model: ModelConfig
    evaluation: EvaluationConfig
    logging_level: str
    artifact_dir: str


def _section(value: Any, path: str, keys: str) -> dict[str, Any]:
    if type(value) is not dict:
        raise ConfigError(f"{path} must be a mapping")
    expected = set(keys.split())
    missing = expected - value.keys()
    unknown = value.keys() - expected
    if missing or unknown:
        raise ConfigError(
            f"{path} has missing keys {sorted(missing)} and unknown keys "
            f"{sorted(map(str, unknown))}"
        )
    return value


def _require(condition: bool, field: str, expectation: str) -> None:
    if not condition:
        raise ConfigError(f"{field} must be {expectation}")


def _integer(value: Any, minimum: int, maximum: int | None = None) -> bool:
    return (
        type(value) is int
        and value >= minimum
        and (maximum is None or value <= maximum)
    )


def _positive_number(value: Any) -> bool:
    try:
        return type(value) in (float, int) and math.isfinite(value) and value > 0
    except OverflowError:
        return False


def load_config(path: Path) -> Config:
    """Read a strict YAML schema and reject unsupported or missing settings."""
    try:
        raw = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_ConfigLoader)
    except (OSError, ValueError, yaml.YAMLError, RecursionError) as exc:
        raise ConfigError(f"Cannot read config {path}: {exc}") from exc

    root = _section(
        raw,
        "config",
        "random_seed dataset_name test_size validation model evaluation logging_level artifact_dir",
    )
    validation = _section(
        root["validation"],
        "validation",
        "allow_unexpected_columns duplicate_policy min_rows min_class_count",
    )
    model = _section(root["model"], "model", "type hyperparameters")
    params = _section(
        model["hyperparameters"],
        "model.hyperparameters",
        "C solver max_iter tol class_weight",
    )
    evaluation = _section(root["evaluation"], "evaluation", "positive_label")
    seed, ratio = root["random_seed"], root["test_size"]

    _require(_integer(seed, 0, 2**32 - 1), "random_seed", "an unsigned 32-bit integer")
    _require(root["dataset_name"] == DATASET_NAME, "dataset_name", DATASET_NAME)
    _require(
        _positive_number(ratio) and ratio < 1,
        "test_size",
        "between 0 and 1 (exclusive)",
    )
    _require(
        type(validation["allow_unexpected_columns"]) is bool,
        "validation.allow_unexpected_columns",
        "a boolean",
    )
    _require(
        validation["duplicate_policy"] in ("warn", "error", "allow"),
        "validation.duplicate_policy",
        "warn, error, or allow",
    )
    for field in ("min_rows", "min_class_count"):
        _require(
            _integer(validation[field], 2), f"validation.{field}", "an integer >= 2"
        )
    _require(model["type"] == MODEL_TYPE, "model.type", MODEL_TYPE)
    for field in ("C", "tol"):
        _require(
            _positive_number(params[field]),
            f"model.hyperparameters.{field}",
            "positive",
        )
    _require(
        _integer(params["max_iter"], 1),
        "model.hyperparameters.max_iter",
        "an integer >= 1",
    )
    _require(
        params["solver"] in ("lbfgs", "liblinear", "newton-cg"),
        "model.hyperparameters.solver",
        "lbfgs, liblinear, or newton-cg",
    )
    _require(
        params["class_weight"] in (None, "balanced"),
        "model.hyperparameters.class_weight",
        "null or balanced",
    )
    _require(
        _integer(evaluation["positive_label"], 0, 1),
        "evaluation.positive_label",
        "0 or 1",
    )
    level = root["logging_level"]
    _require(
        isinstance(level, str) and level in LOG_LEVELS,
        "logging_level",
        "a valid log level",
    )
    directory = root["artifact_dir"]
    _require(
        isinstance(directory, str)
        and bool(directory.strip())
        and "\0" not in directory,
        "artifact_dir",
        "a non-empty filesystem path",
    )
    return Config(
        seed,
        root["dataset_name"],
        ratio,
        ValidationConfig(**validation),
        ModelConfig(model["type"], params),
        EvaluationConfig(**evaluation),
        level,
        directory,
    )
