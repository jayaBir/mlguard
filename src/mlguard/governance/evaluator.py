"""Recompute governance evidence against the exact registered model versions."""

from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
from mlflow.tracking import MlflowClient

from mlguard.config import DATASET_NAME, load_config
from mlguard.data.cohort import development_split
from mlguard.data.ingestion import FEATURE_NAMES, load_dataset
from mlguard.governance import gates
from mlguard.governance.audit import Audit
from mlguard.governance.policy import METRICS, Policy
from mlguard.models.evaluation import evaluate_model
from mlguard.tracking.client import DIGEST_TAG, read_json
from mlguard.tracking.registry import MODEL, EvidenceError, verified_bundle


def _reproduce(root: Path, model) -> tuple[dict, dict]:
    manifest = read_json(root / "split_manifest.json")
    config = load_config(root / "config_snapshot.yaml")
    dataset = load_dataset(DATASET_NAME)
    split, actual = development_split(
        dataset.features.loc[:, list(FEATURE_NAMES)],
        dataset.target,
        ratio=config.test_size,
        seed=config.random_seed,
        dataset_fingerprint=dataset.metadata["fingerprint"],
    )
    if config.evaluation.positive_label != 0 or actual != manifest:
        raise EvidenceError("Recorded validation cohort cannot be reproduced")
    metrics = evaluate_model(
        model, split.test_features, split.test_target, positive_label=0
    )
    recorded = read_json(root / "metrics.json")
    if any(
        type(recorded.get(name)) not in (float, int)
        or not 0 <= recorded[name] <= 1
        or not np.isclose(metrics[name], recorded[name], rtol=0, atol=1e-12)
        for name in METRICS
    ) or any(
        recorded.get(name) != metrics[name]
        for name in ("positive_label", "test_rows", "label_order")
    ):
        raise EvidenceError("Metrics do not match the verified model and cohort")
    return metrics, actual


REQUIRED_GATES = (
    "A_data_quality",
    "B_schema",
    "C_integrity",
    "D_performance",
    "E_comparison",
    "F_provenance",
)


def inspect_candidate(
    client: MlflowClient, version: str, policy: Policy, audit: Audit
) -> dict:
    """Resolve exact artifacts and recompute checks and metrics from registered bytes."""
    candidate = client.get_model_version(MODEL, version)
    recorded = audit.registration(version)
    if (
        recorded is None
        or candidate.name != MODEL
        or str(candidate.version) != version
        or recorded["source"] != candidate.source
        or recorded["run_id"] != candidate.run_id
        or client.get_model_version_download_uri(MODEL, version) != candidate.source
    ):
        raise EvidenceError("Exact version does not match local registration evidence")
    seal = audit.training(candidate.run_id)
    if seal is None or recorded.get("sha256") != seal.get("sha256"):
        raise EvidenceError("Registration does not match the local training seal")
    run = client.get_run(candidate.run_id)
    with verified_bundle(client, run, seal["sha256"], candidate) as (root, digest):
        required = policy.settings["integrity"]["required_files"]
        missing = [name for name in required if not (root / name).is_file()]
        if missing:
            raise EvidenceError(f"Required evidence files are missing: {missing}")
        dataset = read_json(root / "dataset_metadata.json")
        metadata = read_json(root / "model_metadata.json")
        model, schema = gates.inspect_model(root, metadata)
        metrics, manifest = _reproduce(root, model)
        expected = {
            "run_id": seal["run_id"],
            "mlflow_run_id": run.info.run_id,
            "dataset_fingerprint": manifest["dataset_fingerprint"],
            "split_fingerprint": manifest["split_fingerprint"],
            "model_type": run.data.params.get("model_type"),
        }
        config = load_config(root / "config_snapshot.yaml")
        expected["hyperparameters"] = config.model.hyperparameters
        if (
            any(
                tags.get(f"mlguard.{name}") != manifest[name]
                for tags in (run.data.tags, candidate.tags)
                for name in ("dataset_fingerprint", "split_fingerprint")
            )
            or dataset.get("fingerprint") != manifest["dataset_fingerprint"]
        ):
            raise EvidenceError("Registry lineage does not match the validation cohort")
        return {
            "artifact": {
                "source": candidate.source,
                "sha256": digest,
                "run_id": run.info.run_id,
            },
            "context": {
                key: manifest[key]
                for key in policy.settings["compatibility"]["required_fields"]
            },
            "metrics": {key: metrics[key] for key in METRICS},
            "warnings": ["Training checkout was dirty"]
            if metadata.get("git_dirty")
            else [],
            "gates": {
                "A_data_quality": gates.data_quality(
                    read_json(root / "data_validation.json"), dataset, policy
                ),
                "B_schema": gates.schema_check(schema, dataset, policy),
                "C_integrity": gates.gate(
                    {"sha256": digest, "smoke_prediction": True},
                    {"verified_files": required},
                    [],
                ),
                "D_performance": gates.absolute(metrics, policy),
                "F_provenance": gates.provenance(metadata, expected, policy),
            },
        }


def evaluate(
    client: MlflowClient,
    version: str,
    incumbent: str | None,
    policy: Policy,
    audit: Audit,
) -> dict:
    """Return a machine-readable decision, with unavailable evidence failing closed."""
    decision = {
        "decision_id": uuid4().hex,
        "timestamp": datetime.now(UTC).isoformat(),
        "model": MODEL,
        "version": version,
        "champion_version": incumbent,
        "policy": {key: policy.settings[key] for key in ("id", "version")},
        "policy_fingerprint": policy.fingerprint,
        "independent_test": "pending",
        "status": "ERROR",
        "gates": {},
        "warnings": [],
        "failure_reasons": [],
    }
    try:
        candidate = client.get_model_version(MODEL, version)
        decision["artifact"] = {
            "source": candidate.source,
            "run_id": candidate.run_id,
            "sha256": candidate.tags.get(DIGEST_TAG),
        }
        result = inspect_candidate(client, version, policy, audit)
        decision.update(result)
        previous = (
            None
            if incumbent is None
            else inspect_candidate(client, incumbent, policy, audit)
        )
        result["gates"]["E_comparison"] = gates.comparison(
            result["metrics"],
            None if previous is None else previous["metrics"],
            result["context"],
            None if previous is None else previous["context"],
            policy,
        )
        failures = [
            reason for gate in result["gates"].values() for reason in gate.failures
        ]
        decision.update(
            status="REJECTED" if failures else "ELIGIBLE", failure_reasons=failures
        )
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        decision["failure_reasons"] = [reason]
        failed_gate = "C_integrity" if not decision["gates"] else "E_comparison"
        decision["gates"][failed_gate] = gates.Gate("ERROR", {}, {}, [reason])
    for name in REQUIRED_GATES:
        decision["gates"].setdefault(
            name, gates.Gate("UNAVAILABLE", {}, {}, ["Evidence unavailable"])
        )
    decision["gates"] = {
        name: asdict(value) for name, value in decision["gates"].items()
    }
    return decision
