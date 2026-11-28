"""Exercise the installed CLI and run artifact lifecycle."""

import hashlib
import json
import logging
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import joblib
import numpy as np
import pytest
import yaml

from mlguard import pipeline
from mlguard.config import Config
from mlguard.data.ingestion import Dataset
from mlguard.integrity import verify_model_integrity

ARTIFACTS = {
    "model.joblib",
    "metrics.json",
    "data_validation.json",
    "dataset_metadata.json",
    "model_metadata.json",
    "config_snapshot.yaml",
}


def _run_cli(config_path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "mlguard.cli", "train", "--config", str(config_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=90,
    )


def test_cli_writes_complete_run_and_reloadable_model(
    tmp_path: Path,
    config: Config,
    dataset: Dataset,
) -> None:
    config = replace(config, artifact_dir=str(tmp_path / "runs"))
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(asdict(config)), encoding="utf-8")
    result = _run_cli(config_path)
    assert result.returncode == 0, result.stderr
    run_dir = Path(result.stdout.strip())
    assert run_dir.parent == Path(config.artifact_dir)
    assert {path.name for path in run_dir.iterdir()} == ARTIFACTS
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    validation = json.loads(
        (run_dir / "data_validation.json").read_text(encoding="utf-8")
    )
    model_metadata = json.loads(
        (run_dir / "model_metadata.json").read_text(encoding="utf-8")
    )
    dataset_metadata = json.loads(
        (run_dir / "dataset_metadata.json").read_text(encoding="utf-8")
    )
    snapshot = yaml.safe_load(
        (run_dir / "config_snapshot.yaml").read_text(encoding="utf-8")
    )
    assert snapshot == asdict(config)
    assert validation["valid"]
    assert model_metadata["run_id"] == run_dir.name
    assert model_metadata["dataset_fingerprint"] == dataset_metadata["fingerprint"]
    assert model_metadata["metrics_file"] == "metrics.json"
    assert metrics["test_rows"] == 114
    events = [json.loads(line) for line in result.stderr.splitlines()]
    assert {
        "config",
        "pipeline",
        "ingestion",
        "validation",
        "split",
        "training",
        "evaluation",
        "artifacts",
    } == {event["stage"] for event in events}
    assert all(event["timestamp"].endswith("+00:00") for event in events)
    assert all(
        event["run_id"] == run_dir.name
        for event in events
        if event["stage"] != "config"
    )

    split = pipeline.split_dataset(
        dataset.features,
        dataset.target,
        test_size=config.test_size,
        seed=config.random_seed,
    )
    model_path = run_dir / "model.joblib"
    assert verify_model_integrity(model_path, model_metadata["model_sha256"])
    assert model_metadata.keys() >= {"git_commit_sha", "git_branch", "git_dirty"}
    model = joblib.load(model_path)
    predictions = model.predict(split.test_features)
    assert set(predictions) == {0, 1}
    assert np.mean(predictions == split.test_target.to_numpy()) == pytest.approx(
        metrics["accuracy"]
    )


def test_previous_run_artifacts_are_preserved(tmp_path: Path, config: Config) -> None:
    config = replace(config, artifact_dir=str(tmp_path))
    first = pipeline.run_training(config)
    hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in first.artifact_dir.iterdir()
    }
    second = pipeline.run_training(config)
    assert first.artifact_dir != second.artifact_dir
    assert first.metrics == second.metrics
    assert {path.name for path in second.artifact_dir.iterdir()} == ARTIFACTS
    assert {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in first.artifact_dir.iterdir()
    } == hashes


def test_invalid_data_exits_nonzero_before_training(
    tmp_path: Path,
    config: Config,
    dataset: Dataset,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from mlguard.cli import main

    output = tmp_path / "runs"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(asdict(replace(config, artifact_dir=str(output)))),
        encoding="utf-8",
    )
    dataset.target.iloc[0] = 42
    monkeypatch.setattr(pipeline, "load_dataset", lambda name: dataset)

    def unexpected_training(*args: object, **kwargs: object) -> None:
        pytest.fail("Invalid data reached training")

    monkeypatch.setattr(pipeline, "train_model", unexpected_training)
    root = logging.getLogger()
    original_handlers = list(root.handlers)
    original_level = root.level
    assert main(["train", "--config", str(config_path)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert any(
        event["stage"] == "validation" and event["level"] == "ERROR"
        for event in map(json.loads, captured.err.splitlines())
    )
    assert (root.handlers, root.level) == (original_handlers, original_level)
    assert not output.exists()


def test_missing_config_cli_is_nonzero(tmp_path: Path) -> None:
    result = _run_cli(tmp_path / "missing.yaml")
    assert result.returncode == 1
    assert json.loads(result.stderr)["stage"] == "config"
    assert "Cannot read config" in result.stderr


def test_partial_write_is_not_published(
    tmp_path: Path,
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = replace(config, artifact_dir=str(tmp_path))

    def broken_dump(model: object, path: Path, **kwargs: object) -> None:
        path.write_bytes(b"partial")
        raise OSError("simulated disk error")

    monkeypatch.setattr(pipeline.joblib, "dump", broken_dump)
    with pytest.raises(pipeline.PipelineError, match="artifacts: simulated disk error"):
        pipeline.run_training(config)
    assert list(tmp_path.iterdir()) == []


def test_concurrent_cli_runs_publish_separate_complete_outputs(
    tmp_path: Path,
    config: Config,
) -> None:
    output = tmp_path / "runs"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(asdict(replace(config, artifact_dir=str(output)))),
        encoding="utf-8",
    )
    with ThreadPoolExecutor(max_workers=2) as executor:
        first, second = executor.map(_run_cli, (config_path, config_path))
    for result in (first, second):
        assert result.returncode == 0, result.stderr
    paths = {Path(result.stdout.strip()) for result in (first, second)}
    assert len(paths) == 2
    assert set(output.iterdir()) == paths
    for path in paths:
        assert {file.name for file in path.iterdir()} == ARTIFACTS
        metadata = json.loads(
            (path / "model_metadata.json").read_text(encoding="utf-8")
        )
        assert verify_model_integrity(path / "model.joblib", metadata["model_sha256"])


def test_run_id_collision_preserves_existing_output(
    tmp_path: Path,
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = replace(config, artifact_dir=str(tmp_path))
    first = pipeline.run_training(config)
    previous_files = {
        file.name: file.read_bytes() for file in first.artifact_dir.iterdir()
    }
    real_writer = pipeline._write_artifacts

    def collide(directory: Path, run_id: str, *args: object) -> Path:
        return real_writer(directory, first.run_id, *args)

    monkeypatch.setattr(pipeline, "_write_artifacts", collide)
    with pytest.raises(pipeline.PipelineError, match="Run directory already exists"):
        pipeline.run_training(config)
    assert list(tmp_path.iterdir()) == [first.artifact_dir]
    assert {
        file.name: file.read_bytes() for file in first.artifact_dir.iterdir()
    } == previous_files
