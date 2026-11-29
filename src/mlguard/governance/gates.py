"""Independent policy, evidence, and model-contract checks."""

import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from mlguard.config import skops_trusted_types
from mlguard.data.ingestion import FEATURE_NAMES, TARGET_LABELS
from mlguard.governance.policy import METRICS, Policy
from mlguard.provenance import COMMITTED_SOURCE, valid_committed_evidence


@dataclass(frozen=True)
class Gate:
    status: str
    observed: dict
    required: dict
    failures: list[str]


def gate(observed: dict, required: dict, failures: list[str]) -> Gate:
    return Gate("FAIL" if failures else "PASS", observed, required, failures)


def data_quality(report: dict, dataset: dict, policy: Policy) -> Gate:
    rules = policy.settings["data_quality"]
    statuses = {item["name"]: item["status"] for item in report["checks"]}
    counts = report["statistics"]["class_distribution"]
    failures = [
        f"Data check {name} did not pass"
        for name in rules["required_checks"]
        if statuses.get(name) != "pass"
    ]
    if not report["valid"] or report["errors"] or not dataset.get("fingerprint"):
        failures.append("Data validation or dataset fingerprint is invalid")
    if any(
        counts.get(str(label), 0) < rules["min_class_count"] for label in TARGET_LABELS
    ):
        failures.append("Class representation is below policy minimum")
    return gate({"checks": statuses, "class_counts": counts}, rules, failures)


def inspect_model(root: Path, metadata: dict) -> tuple[Pipeline, dict[str, bool]]:
    """Read only built-in Skops types from verified bundle bytes, then smoke-test."""
    import skops.io
    from mlflow.models import Model, infer_signature

    path = root / "model"
    descriptor = Model.load(str(path / "MLmodel"))
    flavor = descriptor.flavors.get("sklearn", {})
    model_data = flavor.get("pickled_model")
    if flavor.get("serialization_format") != "skops" or model_data != "model.skops":
        raise ValueError("Expected a local Skops model payload")
    trusted = skops_trusted_types(metadata.get("model_type", ""))
    if flavor.get("skops_trusted_types", []) != trusted:
        raise ValueError("Unexpected Skops trusted-type declaration")
    model = skops.io.load(path / model_data, trusted=trusted)
    if not isinstance(model, Pipeline):
        raise ValueError("Expected a scikit-learn Pipeline")
    example = pd.DataFrame([[0.0] * len(FEATURE_NAMES)], columns=list(FEATURE_NAMES))
    prediction = model.predict(example)
    probabilities = model.predict_proba(example)
    expected_signature = infer_signature(example, np.zeros(1, dtype=np.int64))
    schema = [{"name": name, "dtype": "float64"} for name in FEATURE_NAMES]
    observed = {
        "feature_contract": metadata.get("feature_schema") == schema
        and tuple(model.feature_names_in_) == FEATURE_NAMES,
        "signature": descriptor.signature == expected_signature,
        "predictions": prediction.shape == (1,)
        and bool(np.isin(prediction, list(TARGET_LABELS)).all()),
        "probabilities": probabilities.shape == (1, len(TARGET_LABELS))
        and bool(
            np.isfinite(probabilities).all()
            and (probabilities >= 0).all()
            and (probabilities <= 1).all()
            and np.allclose(probabilities.sum(axis=1), 1)
        ),
        "labels": list(model.classes_) == list(TARGET_LABELS),
    }
    return model, observed


def schema_check(observed: dict, dataset: dict, policy: Policy) -> Gate:
    required = policy.settings["schema"]
    expected = {str(label): name for label, name in TARGET_LABELS.items()}
    checked = {
        **observed,
        "labels": observed["labels"] and dataset.get("target_labels") == expected,
    }
    return gate(
        checked,
        required,
        [
            f"Failed schema contract: {name}"
            for name in required["required_checks"]
            if not checked.get(name)
        ],
    )


def _metric(value: object) -> bool:
    return type(value) in (float, int) and 0 <= value <= 1


def absolute(metrics: dict, policy: Policy) -> Gate:
    minimum = policy.settings["minimum"]
    observed = {
        name: metrics.get(name) if _metric(metrics.get(name)) else None
        for name in METRICS
    }
    failures = [
        f"{name} is missing, invalid, or below minimum {minimum[name]}"
        for name in METRICS
        if observed[name] is None or observed[name] < minimum[name]
    ]
    return gate(observed, minimum, failures)


def comparison(
    candidate: dict,
    champion: dict | None,
    context: dict,
    champion_context: dict | None,
    policy: Policy,
) -> Gate:
    margins = policy.settings["maximum_regression"]
    if champion is None:
        allowed = policy.settings["initial_champion"]["allow_bootstrap"]
        return gate(
            {"bootstrap": True},
            {"allow_bootstrap": allowed},
            [] if allowed else ["Initial champion bootstrap is disabled"],
        )
    fields = policy.settings["compatibility"]["required_fields"]
    if champion_context is None or any(
        context.get(field) is None or context.get(field) != champion_context.get(field)
        for field in fields
    ):
        return gate(
            {},
            {"compatible_fields": fields},
            ["Champion validation context is incompatible"],
        )
    changes = {}
    failures = []
    for name, margin in margins.items():
        old, new = champion.get(name), candidate.get(name)
        if not _metric(old) or not _metric(new):
            failures.append(f"Invalid comparison metric: {name}")
            continue
        difference = new - old
        changes[name] = {
            "candidate": new,
            "champion": old,
            "difference": difference,
            "absolute_difference": abs(difference),
        }
        if difference < -margin and not math.isclose(
            difference, -margin, rel_tol=0.0, abs_tol=1e-12
        ):
            failures.append(f"{name} regression exceeds {margin}")
    return gate(changes, margins, failures)


def provenance(metadata: dict, expected: dict, policy: Policy) -> Gate:
    required = policy.settings["provenance"]
    observed = {name: metadata.get(name) for name in required["required_fields"]}
    failures = [
        f"Missing required provenance: {name}"
        for name, value in observed.items()
        if value is None or (isinstance(value, str) and not value.strip())
    ]
    failures.extend(
        f"Inconsistent provenance: {name}"
        for name, value in expected.items()
        if metadata.get(name) != value
    )
    if type(metadata.get("git_dirty")) is not bool:
        failures.append("Git dirty status is unknown")
    elif metadata["git_dirty"] and not required["allow_dirty"]:
        failures.append("Policy forbids training with a dirty Git checkout")
    source = metadata.get("source_provenance")
    if source == COMMITTED_SOURCE:
        if metadata.get("git_dirty") is not False or not valid_committed_evidence(
            metadata.get("image_build"),
            metadata.get("git_commit_sha"),
            metadata.get("git_branch"),
        ):
            failures.append("Invalid committed-source build evidence")
    elif "image_build" in metadata and metadata.get("git_dirty") is False:
        failures.append("Operator image metadata cannot establish clean source")
    try:
        timestamp = datetime.fromisoformat(metadata["training_timestamp_utc"])
        if timestamp.utcoffset() is None or timestamp.utcoffset().total_seconds() != 0:
            failures.append("Training timestamp must use UTC")
    except (KeyError, TypeError, ValueError):
        failures.append("Invalid training timestamp")
    for field in ("git_commit_sha", "dataset_fingerprint", "split_fingerprint"):
        value = metadata.get(field)
        length = 40 if field == "git_commit_sha" else 64
        if value is not None and (
            not isinstance(value, str)
            or len(value) != length
            or any(c not in "0123456789abcdef" for c in value)
        ):
            failures.append(f"Malformed provenance digest: {field}")
    return gate(observed, required, failures)
