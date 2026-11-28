"""Configuration schema and diagnostics."""

from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

from mlguard.config import Config, ConfigError, load_config


def test_baseline_config(config: Config) -> None:
    assert config.random_seed == 42
    assert config.model.type == "logistic_regression"
    assert config.evaluation.positive_label == 0


def test_missing_configuration(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Cannot read config"):
        load_config(tmp_path / "missing.yaml")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("random_seed", True),
        ("test_size", 1),
        ("test_size", float("nan")),
        ("dataset_name", "other"),
        ("logging_level", []),
        ("artifact_dir", " "),
        ("evaluation.positive_label", 2),
        ("model.hyperparameters.C", 0),
        ("model.hyperparameters.solver", "unsupported"),
        ("validation.min_class_count", 1),
    ],
)
def test_invalid_value(tmp_path: Path, config: Config, key: str, value: object) -> None:
    path = tmp_path / "invalid.yaml"
    document = asdict(config)
    *parents, field = key.split(".")
    section = document
    for parent in parents:
        section = section[parent]
    section[field] = value
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    with pytest.raises(ConfigError, match=key):
        load_config(path)


def test_missing_key(tmp_path: Path, config: Config) -> None:
    document = asdict(config)
    del document["model"]["hyperparameters"]["C"]
    path = tmp_path / "incomplete.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    with pytest.raises(ConfigError, match=r"model.hyperparameters.*missing keys.*C"):
        load_config(path)


def test_malformed_yaml(tmp_path: Path) -> None:
    path = tmp_path / "broken.yaml"
    path.write_text("random_seed: [", encoding="utf-8")
    with pytest.raises(ConfigError, match="Cannot read config"):
        load_config(path)


def test_duplicate_nested_key(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.yaml"
    path.write_text(
        "model:\n  hyperparameters:\n    C: 1\n    C: 2\n", encoding="utf-8"
    )
    with pytest.raises(ConfigError, match="Duplicate configuration key 'C'"):
        load_config(path)
