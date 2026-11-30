"""Tracked training with explicit run IDs and a checksummed evidence bundle."""

import json
import os
import shutil
import sys
import time
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlparse

import mlflow.sklearn
import pandas as pd
from mlflow.entities import Metric, Param, RunTag
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.pipeline import Pipeline

from mlguard.config import MODEL_TYPE, Config, skops_trusted_types
from mlguard.data.cohort import fingerprint
from mlguard.data.ingestion import FEATURE_NAMES
from mlguard.governance.audit import Audit
from mlguard.governance.policy import METRICS
from mlguard.integrity import model_sha256
from mlguard.pipeline import run_training

EXPERIMENT = "mlguard-development"
BUNDLE = "bundle"
DIGEST_TAG = "mlguard.bundle_sha256"


KUBERNETES_TRACKING_URI = "http://mlflow.mlguard.svc.cluster.local:5000"


def validate_tracking_uri(
    uri: str, *, allow_compose: bool = False, allow_kubernetes: bool = False
) -> str:
    """Accept loopback or an explicitly enabled fixed local deployment service."""
    endpoint = urlparse(uri)
    if allow_compose and uri == "http://mlflow:5000":
        return uri
    if allow_kubernetes and uri == KUBERNETES_TRACKING_URI:
        return uri
    if (
        endpoint.scheme not in ("http", "https")
        or endpoint.hostname not in ("localhost", "127.0.0.1", "::1")
        or endpoint.username is not None
        or endpoint.password is not None
        or endpoint.path not in ("", "/")
        or endpoint.params
        or endpoint.query
        or endpoint.fragment
        or endpoint.port == 0
        or any(char.isspace() or char == "\\" for char in uri)
    ):
        raise ValueError(
            "Tracking URI must identify a trusted localhost MLflow service"
        )
    return uri


def local_client(
    uri: str,
    *,
    allow_compose: bool | None = None,
    allow_kubernetes: bool | None = None,
) -> MlflowClient:
    """Scope clients explicitly to trusted deployment endpoints."""
    if allow_compose is None:
        allow_compose = os.getenv("MLGUARD_TRUST_COMPOSE") == "1"
    if allow_kubernetes is None:
        allow_kubernetes = os.getenv("MLGUARD_TRUST_KUBERNETES") == "1"
    validate_tracking_uri(
        uri, allow_compose=allow_compose, allow_kubernetes=allow_kubernetes
    )
    return MlflowClient(tracking_uri=uri, registry_uri=uri)


def file_digests(root: Path) -> dict[str, str]:
    """Digest every file under a bundle, rejecting symbolic links."""
    if root.is_symlink() or root.is_junction() or not root.is_dir():
        raise ValueError("Expected a regular evidence bundle directory")
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or path.is_junction():
            raise ValueError("Unexpected link in evidence bundle")
        if path.is_file():
            files[path.relative_to(root).as_posix()] = model_sha256(path)
        elif not path.is_dir():
            raise ValueError("Unexpected special file in evidence bundle")
    return files


def read_json(path: Path) -> dict:
    """Read a JSON object from a tracked evidence file."""
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"Expected JSON object in {path.name}")
    return result


def _experiment(client: MlflowClient) -> str:
    existing = client.get_experiment_by_name(EXPERIMENT)
    if existing is not None:
        return existing.experiment_id
    try:
        return client.create_experiment(EXPERIMENT)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
        return client.get_experiment_by_name(EXPERIMENT).experiment_id


def train_candidate(client: MlflowClient, config: Config, audit: Audit) -> dict:
    """Train through the baseline pipeline and track an immutable candidate bundle."""
    run_id = client.create_run(_experiment(client)).info.run_id
    versions = {
        "python_version": ".".join(map(str, sys.version_info[:3])),
        **{
            package.replace("-", "_") + "_version": version(package)
            for package in (
                "mlflow",
                "numpy",
                "pandas",
                "scikit-learn",
                "skops",
                "joblib",
            )
        },
    }

    artifact_digest = ""

    def capture(local: Path, model: Pipeline) -> None:
        nonlocal artifact_digest
        manifest = read_json(local / "split_manifest.json")
        metadata = read_json(local / "model_metadata.json")
        metadata.update(versions, mlflow_run_id=run_id)
        metadata_path = local / "model_metadata.json"
        metadata_path.write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        metrics = read_json(local / "metrics.json")
        params = {
            "model_type": config.model.type,
            "random_seed": config.random_seed,
            "dataset": config.dataset_name,
            "validation_ratio": config.test_size,
            "split_protocol": manifest["protocol"],
            "positive_label": 0,
            "preprocessing": "standard_scaler"
            if config.model.type == MODEL_TYPE
            else "passthrough",
            **versions,
            **{
                f"model.{name}": value
                for name, value in config.model.hyperparameters.items()
            },
        }
        tags = {
            f"mlguard.{name}": json.dumps(metadata[name])
            if metadata[name] is None
            else str(metadata[name])
            for name in (
                "run_id",
                "mlflow_run_id",
                "dataset_fingerprint",
                "split_fingerprint",
                "git_commit_sha",
                "git_branch",
                "git_dirty",
                "training_timestamp_utc",
            )
        }
        timestamp = time.time_ns() // 1_000_000
        client.log_batch(
            run_id,
            metrics=[Metric(name, metrics[name], timestamp, 0) for name in METRICS],
            params=[Param(name, str(value)) for name, value in params.items()],
            tags=[RunTag(name, value) for name, value in tags.items()],
            synchronous=True,
        )
        with TemporaryDirectory(prefix=".candidate-bundle-", dir=local.parent) as temp:
            bundle = Path(temp)
            for file in local.iterdir():
                if file.name != "model.joblib":
                    shutil.copyfile(file, bundle / file.name)
            # A synthetic input describes the contract without logging a source observation.
            example = pd.DataFrame(
                [[0.0] * len(FEATURE_NAMES)], columns=list(FEATURE_NAMES)
            )
            mlflow.sklearn.save_model(
                model,
                str(bundle / "model"),
                serialization_format="skops",
                skops_trusted_types=skops_trusted_types(config.model.type),
                signature=infer_signature(example, model.predict(example)),
                input_example=example,
                pip_requirements=[
                    f"{package}=={version(package)}"
                    for package in (
                        "mlflow",
                        "scikit-learn",
                        "numpy",
                        "pandas",
                        "scipy",
                        "skops",
                    )
                ],
            )
            digests = file_digests(bundle)
            (bundle / "integrity.json").write_text(
                json.dumps(digests, indent=2), encoding="utf-8"
            )
            client.log_artifacts(run_id, str(bundle), artifact_path=BUNDLE)
            artifact_digest = fingerprint(digests)
            client.set_tag(run_id, DIGEST_TAG, artifact_digest)

    try:
        result = run_training(config, candidate_capture=capture)
        client.set_terminated(run_id, "FINISHED")
        audit.append(
            {
                "type": "training",
                "outcome": "SUCCESS",
                "mlflow_run_id": run_id,
                "run_id": result.run_id,
                "sha256": artifact_digest,
            }
        )
    except Exception:
        client.set_terminated(run_id, "FAILED")
        raise
    return {
        "mlflow_run_id": run_id,
        "run_id": result.run_id,
        "artifact_dir": str(result.artifact_dir),
    }
