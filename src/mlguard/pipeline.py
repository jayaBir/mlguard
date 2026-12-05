"""Orchestrate baseline training and publish complete run artifacts."""

import json
import logging
import platform
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from uuid import uuid4

import joblib
import sklearn
import yaml
from sklearn.pipeline import Pipeline

from mlguard.config import Config
from mlguard.data.cohort import development_split
from mlguard.data.ingestion import FEATURE_NAMES, TARGET_LABELS, load_dataset
from mlguard.data.preprocessing import split_dataset
from mlguard.data.validation import ValidationReport, validate_dataset
from mlguard.drift.reference import REFERENCE_FILE, build_reference
from mlguard.integrity import model_sha256
from mlguard.models.evaluation import evaluate_model
from mlguard.models.training import train_model
from mlguard.provenance import collect_build_provenance, collect_git_provenance

LOGGER = logging.getLogger(__name__)


class PipelineError(RuntimeError):
    """A major pipeline stage failed."""


class DataValidationError(PipelineError):
    """Critical dataset checks failed before training."""

    def __init__(self, report: ValidationReport) -> None:
        self.report = report
        super().__init__("; ".join(report.errors))


@dataclass(frozen=True)
class RunResult:
    run_id: str
    artifact_dir: Path
    metrics: dict[str, object]


@contextmanager
def _stage(name: str, run_id: str) -> Iterator[logging.LoggerAdapter]:
    logger = logging.LoggerAdapter(LOGGER, {"stage": name, "run_id": run_id})
    logger.info("Started")
    try:
        yield logger
    except Exception as exc:
        logger.error("Failed: %s", exc)
        if isinstance(exc, PipelineError):
            raise
        raise PipelineError(f"{name}: {exc}") from exc
    logger.info("Completed")


def _write_artifacts(
    directory: Path,
    run_id: str,
    model: Pipeline,
    model_metadata: dict[str, object],
    documents: dict[str, object],
    config: Config,
    capture: Callable[[Path], None] | None = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / run_id
    with TemporaryDirectory(prefix=".staging-", dir=directory) as temporary:
        staging = Path(temporary) / run_id
        staging.mkdir()
        model_path = staging / "model.joblib"
        joblib.dump(model, model_path, compress=3)
        metadata = {**model_metadata, "model_sha256": model_sha256(model_path)}
        for name, document in {**documents, "model_metadata.json": metadata}.items():
            (staging / name).write_text(
                json.dumps(document, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        (staging / "config_snapshot.yaml").write_text(
            yaml.safe_dump(asdict(config), sort_keys=False),
            encoding="utf-8",
        )
        if capture is not None:
            capture(staging)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Run directory already exists: {destination}")
        # A concurrently published run is non-empty, so rename cannot replace it.
        for delay in (0.05, 0.15, 0.4, 1.0, None):
            try:
                staging.rename(destination)
                break
            except PermissionError as exc:
                if (
                    delay is None
                    or getattr(exc, "winerror", None) not in (5, 32)
                    or destination.exists()
                ):
                    raise
                # A file scanner may briefly hold a newly written file open on Windows.
                sleep(delay)
    return destination


def run_training(
    config: Config,
    *,
    candidate_capture: Callable[[Path, Pipeline], None] | None = None,
) -> RunResult:
    """Train, evaluate, and publish a unique baseline run from validated configuration."""
    started = datetime.now(UTC)
    run_id = f"{started:%Y%m%dT%H%M%S%fZ}-{uuid4().hex}"
    context = {"stage": "pipeline", "run_id": run_id}
    LOGGER.info("Started training run", extra=context)
    provenance = collect_git_provenance(Path(__file__))
    build = collect_build_provenance() if provenance["git_commit_sha"] is None else {}
    manifest = None

    with _stage("ingestion", run_id) as logger:
        dataset = load_dataset(config.dataset_name)
        logger.info(
            "Loaded %s rows and %s features, fingerprint %s",
            dataset.metadata["rows"],
            dataset.metadata["feature_count"],
            dataset.metadata["fingerprint"],
        )
    with _stage("validation", run_id) as logger:
        validation = validate_dataset(
            dataset.features,
            dataset.target,
            expected_features=FEATURE_NAMES,
            expected_labels=tuple(TARGET_LABELS),
            rules=config.validation,
        )
        for warning in validation.warnings:
            logger.warning("%s", warning)
        if not validation.valid:
            raise DataValidationError(validation)
        features = dataset.features.loc[:, list(FEATURE_NAMES)]
    with _stage("split", run_id) as logger:
        if candidate_capture is None:
            split = split_dataset(
                features,
                dataset.target,
                test_size=config.test_size,
                seed=config.random_seed,
            )
        else:
            if config.evaluation.positive_label != 0:
                raise ValueError("Development evaluation requires positive label 0")
            split, manifest = development_split(
                features,
                dataset.target,
                ratio=config.test_size,
                seed=config.random_seed,
                dataset_fingerprint=str(dataset.metadata["fingerprint"]),
            )
        logger.info(
            "Partitioned %d training and %d test rows",
            len(split.train_target),
            len(split.test_target),
        )
    with _stage("training", run_id) as logger:
        training_timestamp = datetime.now(UTC).isoformat()
        logger.info("Fitting %s with seed %d", config.model.type, config.random_seed)
        model = train_model(
            split.train_features,
            split.train_target,
            config=config.model,
            seed=config.random_seed,
        )
    with _stage("evaluation", run_id) as logger:
        metrics = evaluate_model(
            model,
            split.test_features,
            split.test_target,
            positive_label=config.evaluation.positive_label,
        )
        logger.info(
            "Held-out accuracy %.4f, ROC-AUC %.4f",
            metrics["accuracy"],
            metrics["roc_auc"],
        )
    with _stage("artifacts", run_id):
        directory = Path(config.artifact_dir).resolve()
        metadata = {
            "run_id": run_id,
            "training_timestamp_utc": training_timestamp,
            "model_type": config.model.type,
            "hyperparameters": config.model.hyperparameters,
            "dataset_fingerprint": dataset.metadata["fingerprint"],
            "random_seed": config.random_seed,
            "feature_schema": [
                {"name": name, "dtype": str(dtype)}
                for name, dtype in features.dtypes.items()
            ],
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn.__version__,
            **provenance,
            **(
                {"source_provenance": "native_git_checkout"}
                if provenance["git_commit_sha"]
                else {}
            ),
            **build,
            "metrics_file": "metrics.json",
            "training_rows": len(split.train_target),
            "test_rows": len(split.test_target),
        }
        documents: dict[str, object] = {
            "metrics.json": metrics,
            "data_validation.json": asdict(validation),
            "dataset_metadata.json": dataset.metadata,
        }
        if manifest is not None:
            documents["split_manifest.json"] = manifest
            metadata["split_fingerprint"] = manifest["split_fingerprint"]
            documents[REFERENCE_FILE] = build_reference(
                split.train_features, model, manifest, run_id
            )

        def capture(path: Path) -> None:
            if candidate_capture is not None:
                candidate_capture(path, model)

        destination = _write_artifacts(
            directory,
            run_id,
            model,
            metadata,
            documents,
            config,
            capture,
        )
    LOGGER.info("Completed training run. Artifacts: %s", destination, extra=context)
    return RunResult(run_id, destination, metrics)
