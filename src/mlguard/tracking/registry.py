"""Resolve exact registry versions and verify their tracked artifact identities."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from mlflow.entities import Run
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from mlguard.data.cohort import fingerprint
from mlguard.governance.audit import Audit, Evidence
from mlguard.governance.policy import Policy
from mlguard.tracking.client import BUNDLE, DIGEST_TAG, file_digests, read_json

MODEL = "mlguard-classifier"
ALIAS = "champion"


class EvidenceError(ValueError):
    """Required evidence is missing or inconsistent."""


def champion(client: MlflowClient) -> str | None:
    """Resolve the canonical alias, distinguishing missing state from failed lookups."""
    try:
        version = client.get_registered_model(MODEL).aliases.get(ALIAS)
        return None if version is None else str(version)
    except MlflowException as exc:
        if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
            return None
        raise


def model_source(run: Run) -> str:
    return f"{run.info.artifact_uri.rstrip('/')}/{BUNDLE}/model"


def registered_candidate(
    client: MlflowClient,
    evidence: Evidence,
    version: str,
) -> tuple[ModelVersion, Run, dict]:
    """Bind a registry version to the recorded registration, run and training seal."""
    candidate = client.get_model_version(MODEL, version)
    recorded = evidence.registration(version)
    if (
        recorded is None
        or candidate.name != MODEL
        or str(candidate.version) != version
        or recorded["source"] != candidate.source
        or recorded["run_id"] != candidate.run_id
        or client.get_model_version_download_uri(MODEL, version) != candidate.source
    ):
        raise EvidenceError("Exact version does not match local registration evidence")
    seal = evidence.training(candidate.run_id)
    if seal is None or recorded.get("sha256") != seal.get("sha256"):
        raise EvidenceError("Registration does not match the local training seal")
    return candidate, client.get_run(candidate.run_id), seal


@contextmanager
def verified_bundle(
    client: MlflowClient,
    run: Run,
    expected_digest: str,
    candidate: ModelVersion | None = None,
) -> Iterator[tuple[Path, str]]:
    """Verify the complete downloaded bundle before exposing it to gates."""
    run_id = run.info.run_id
    digest = run.data.tags.get(DIGEST_TAG)
    if run.info.status != "FINISHED" or not digest or digest != expected_digest:
        raise EvidenceError("Run does not match the locally sealed MLGuard candidate")
    if candidate is not None and (
        candidate.run_id != run_id
        or candidate.source != model_source(run)
        or candidate.tags.get(DIGEST_TAG) != digest
        or candidate.status != "READY"
    ):
        raise EvidenceError(
            "Registry version does not match its tracked model identity"
        )
    with TemporaryDirectory() as temp:
        root = Path(client.download_artifacts(run_id, BUNDLE, dst_path=temp))
        try:
            if (
                root.resolve(strict=True) != Path(temp).resolve() / BUNDLE
                or root.is_junction()
            ):
                raise EvidenceError("Downloaded evidence escaped its staging directory")
            actual = file_digests(root)
            recorded = read_json(root / "integrity.json")
            actual.pop("integrity.json", None)
        except (OSError, ValueError) as exc:
            raise EvidenceError(
                f"Cannot read candidate integrity evidence: {exc}"
            ) from exc
        if actual != recorded or fingerprint(actual) != digest:
            raise EvidenceError("Candidate bundle checksum mismatch")
        yield root, digest


def register_model(
    client: MlflowClient, run_id: str, policy: Policy, audit: Audit
) -> ModelVersion:
    """Register a finished run's immutable model package as an unapproved candidate."""
    run = client.get_run(run_id)
    seal = audit.training(run_id)
    if seal is None:
        raise EvidenceError("No local training seal for this MLflow run")
    with verified_bundle(client, run, seal["sha256"]) as (root, digest):
        metadata = read_json(root / "model_metadata.json")
        if (
            metadata.get("mlflow_run_id") != run_id
            or metadata.get("run_id") != seal["run_id"]
        ):
            raise EvidenceError(
                "Candidate metadata does not match the local training seal"
            )
        from mlguard.governance.gates import inspect_model

        inspect_model(root, metadata)
        try:
            client.create_registered_model(MODEL)
        except MlflowException as exc:
            if exc.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
        return client.create_model_version(
            MODEL,
            model_source(run),
            run_id=run_id,
            tags={
                DIGEST_TAG: digest,
                "mlguard.dataset_fingerprint": metadata["dataset_fingerprint"],
                "mlguard.split_fingerprint": metadata["split_fingerprint"],
                "mlguard.policy_version": policy.settings["version"],
                "mlguard.registration_policy_sha256": policy.fingerprint,
                "mlguard.status": "REGISTERED",
            },
        )
