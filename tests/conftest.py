"""Fresh test data and shared baseline settings."""

from pathlib import Path

import pytest

from mlguard.config import Config, load_config
from mlguard.data.ingestion import Dataset, load_dataset

BASELINE_PATH = Path(__file__).resolve().parents[1] / "configs" / "baseline.yaml"


@pytest.fixture
def config() -> Config:
    return load_config(BASELINE_PATH)


@pytest.fixture
def dataset(config: Config) -> Dataset:
    return load_dataset(config.dataset_name)
