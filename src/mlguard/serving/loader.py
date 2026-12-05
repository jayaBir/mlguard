"""Resolve an approved immutable identity and verify it before publication."""

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import PurePosixPath
from urllib.parse import unquote, urlsplit

from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from sklearn.pipeline import Pipeline

from mlguard.drift.reference import REFERENCE_FILE, verify_reference
from mlguard.governance.audit import EvidenceReader
from mlguard.governance.gates import inspect_model, schema_check
from mlguard.governance.lifecycle import GovernanceError, approved_champion
from mlguard.governance.policy import Policy
from mlguard.serving.errors import ServingError
from mlguard.tracking.client import DIGEST_TAG, read_json
from mlguard.tracking.registry import (
    MODEL,
    EvidenceError,
    registered_candidate,
    verified_bundle,
)


@dataclass(frozen=True)
class ModelSnapshot:
    model: Pipeline
    name: str
    version: str
    model_type: str
    run_id: str
    artifact_digest: str
    decision_id: str
    policy_fingerprint: str
    dataset_fingerprint: str
    split_fingerprint: str
    feature_schema: tuple[tuple[str, str], ...]
    loaded_at: datetime
    verified_at: datetime
    revision: str | None
    drift_reference: dict | None = None


class ChampionLoader:
    def __init__(
        self, client: MlflowClient, reader: EvidenceReader, policy: Policy
    ) -> None:
        self.client = client
        self.reader = reader
        self.policy = policy
        self.observe_registry: Callable[[bool], None] | None = None

    def _approved(self, evidence):
        try:
            approval = approved_champion(self.client, evidence)
        except MlflowException:
            if self.observe_registry:
                self.observe_registry(False)
            raise
        except GovernanceError as exc:
            if self.observe_registry and exc.code in {
                "unauthorized_alias",
                "approval_missing",
                "governance_invalid",
            }:
                self.observe_registry(True)
            raise
        if self.observe_registry:
            self.observe_registry(True)
        return approval

    def revision(self) -> str | None:
        try:
            return self.reader.revision()
        except (sqlite3.Error, OSError, ValueError) as exc:
            raise ServingError("evidence_unavailable") from exc

    def _evidence(self):
        try:
            return self.reader.snapshot()
        except (sqlite3.Error, OSError, ValueError) as exc:
            raise ServingError("evidence_unavailable") from exc

    def load(self, previous: ModelSnapshot | None) -> ModelSnapshot:
        try:
            return self._load(previous)
        except ServingError:
            raise
        except GovernanceError as exc:
            raise ServingError(exc.code) from exc
        except EvidenceError as exc:
            raise ServingError("artifact_verification_failed") from exc
        except MlflowException as exc:
            raise ServingError("registry_unavailable") from exc
        except (sqlite3.Error, OSError) as exc:
            raise ServingError("dependency_unavailable") from exc
        except Exception as exc:
            raise ServingError("model_verification_failed") from exc

    def _load(self, previous: ModelSnapshot | None) -> ModelSnapshot:
        evidence = self._evidence()
        approval = self._approved(evidence)
        if approval is None:
            raise ServingError("no_champion")
        if approval["policy_fingerprint"] != self.policy.fingerprint:
            raise ServingError("policy_mismatch")
        version = approval["version"]
        candidate, run, seal = registered_candidate(self.client, evidence, version)
        if urlsplit(self.client.tracking_uri).scheme in {"http", "https"}:
            artifact_uri = urlsplit(run.info.artifact_uri)
            if (
                artifact_uri.scheme != "mlflow-artifacts"
                or artifact_uri.netloc
                or artifact_uri.query
                or artifact_uri.fragment
                or not artifact_uri.path.startswith("/")
                or ".." in PurePosixPath(unquote(artifact_uri.path)).parts
            ):
                raise EvidenceError(
                    "Serving requires artifacts proxied by the trusted MLflow endpoint"
                )
        artifact = {
            "source": candidate.source,
            "run_id": run.info.run_id,
            "sha256": seal["sha256"],
        }
        if approval["artifact"] != artifact:
            raise EvidenceError("Approved artifact identity differs from the registry")

        with verified_bundle(self.client, run, seal["sha256"], candidate) as (
            root,
            digest,
        ):
            metadata = read_json(root / "model_metadata.json")
            manifest = read_json(root / "split_manifest.json")
            dataset = read_json(root / "dataset_metadata.json")
            context = approval["context"]
            if (
                any(manifest.get(key) != value for key, value in context.items())
                or any(
                    metadata.get(key) != manifest[key]
                    for key in ("dataset_fingerprint", "split_fingerprint")
                )
                or dataset.get("fingerprint") != manifest["dataset_fingerprint"]
                or metadata.get("mlflow_run_id") != run.info.run_id
                or metadata.get("run_id") != seal["run_id"]
            ):
                raise EvidenceError("Approved lineage differs from the package")
            if (
                previous is not None
                and previous.version == version
                and previous.run_id == run.info.run_id
                and previous.artifact_digest == digest
                and previous.decision_id == approval["decision_id"]
            ):
                snapshot = previous
            else:
                model, checks = inspect_model(root, metadata)
                if schema_check(checks, dataset, self.policy).status != "PASS":
                    raise ServingError("model_schema_invalid")
                reference = None
                if (root / REFERENCE_FILE).is_file():
                    try:
                        reference = read_json(root / REFERENCE_FILE)
                        verify_reference(reference, metadata)
                    except (ValueError, KeyError, TypeError):
                        reference = None
                now = datetime.now(UTC)
                snapshot = ModelSnapshot(
                    model=model,
                    name=MODEL,
                    version=version,
                    model_type=metadata["model_type"],
                    run_id=run.info.run_id,
                    artifact_digest=digest,
                    decision_id=approval["decision_id"],
                    policy_fingerprint=self.policy.fingerprint,
                    dataset_fingerprint=manifest["dataset_fingerprint"],
                    split_fingerprint=manifest["split_fingerprint"],
                    feature_schema=tuple(
                        (item["name"], item["dtype"])
                        for item in metadata["feature_schema"]
                    ),
                    loaded_at=now,
                    verified_at=now,
                    revision=evidence.revision,
                    drift_reference=reference,
                )

        # Check the exact version again; check the alias between two fresh local snapshots.
        latest = self._evidence()
        latest_candidate, latest_run, latest_seal = registered_candidate(
            self.client, latest, version
        )
        if (
            latest.revision != evidence.revision
            or self._approved(latest) != approval
            or latest_candidate.source != candidate.source
            or latest_candidate.status != candidate.status
            or latest_candidate.tags.get(DIGEST_TAG) != digest
            or latest_run.info.run_id != run.info.run_id
            or latest_run.info.status != run.info.status
            or latest_run.info.artifact_uri != run.info.artifact_uri
            or latest_run.data.tags.get(DIGEST_TAG) != digest
            or latest_seal != seal
            or self.revision() != latest.revision
        ):
            raise ServingError("governance_changed")
        return replace(
            snapshot, verified_at=datetime.now(UTC), revision=latest.revision
        )
