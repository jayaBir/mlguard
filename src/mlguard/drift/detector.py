"""Strict drift policy and privacy-preserving window reports."""

import json
import math
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import numpy as np
import yaml

from mlguard.config import _ConfigLoader
from mlguard.data.cohort import fingerprint
from mlguard.data.ingestion import FEATURE_NAMES
from mlguard.drift.reference import MAX_REFERENCE_ROWS, holm, psi, test_feature


@dataclass(frozen=True)
class Policy:
    id: str
    version: str
    reference_method: str
    histogram_bins: int
    min_reference: int
    min_current: int
    window_size: int
    max_retained: int
    psi_warning: float
    psi_critical: float
    ks_alpha: float
    ks_effect: float
    prediction_warning: float
    prediction_critical: float
    sustained_windows: int
    smoothing: float

    @property
    def fingerprint(self) -> str:
        return fingerprint(asdict(self))


def load_policy(path: Path) -> Policy:
    with path.open(encoding="utf-8-sig") as stream:
        values = yaml.load(stream, Loader=_ConfigLoader)
    if (
        not isinstance(values, dict)
        or set(values) != Policy.__dataclass_fields__.keys()
    ):
        raise ValueError("Missing or unexpected drift policy fields")
    policy = Policy(**values)
    for name in ("id", "version", "reference_method"):
        if type(values[name]) is not str or not values[name].strip():
            raise ValueError(f"Invalid {name}")
    for name in (
        "histogram_bins",
        "min_reference",
        "min_current",
        "window_size",
        "max_retained",
        "sustained_windows",
    ):
        if type(values[name]) is not int or not 2 <= values[name] <= MAX_REFERENCE_ROWS:
            raise ValueError(f"Invalid {name}")
    for name in (
        "psi_warning",
        "psi_critical",
        "ks_alpha",
        "ks_effect",
        "prediction_warning",
        "prediction_critical",
        "smoothing",
    ):
        value = values[name]
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or not 0 < value <= 1
        ):
            raise ValueError(f"Invalid {name}")
    if not (
        policy.min_current <= policy.window_size
        and 2 * policy.window_size <= policy.max_retained
        and policy.histogram_bins <= 50
        and policy.psi_warning < policy.psi_critical
        and policy.prediction_warning < policy.prediction_critical
        and policy.reference_method == "training-partition-v1"
    ):
        raise ValueError("Inconsistent drift policy thresholds or sample bounds")
    return policy


def evaluate(
    reference, observations, labels, policy: Policy, identity: dict, window: dict
) -> dict:
    current = np.asarray(observations, dtype=np.float64)
    labels = np.asarray(labels)
    if (
        current.shape != (len(labels), len(FEATURE_NAMES))
        or labels.ndim != 1
        or not np.isfinite(current).all()
        or not np.isin(labels, [0, 1]).all()
        or len(labels) > policy.max_retained
    ):
        raise ValueError("Invalid observation window")
    report = {
        "report_id": uuid4().hex,
        "evaluated_at": datetime.now(UTC).isoformat(),
        "window": window,
        "model": identity,
        "policy_fingerprint": policy.fingerprint,
        "reference_digest": reference["digest"] if reference else None,
        "current_count": len(labels),
        "reference_count": sum(reference["prediction_counts"]) if reference else 0,
        "performance_status": "UNAVAILABLE",
        "status": "UNAVAILABLE",
    }
    if reference is None or reference["histogram_bins"] != policy.histogram_bins:
        return report
    if (
        len(labels) < policy.min_current
        or report["reference_count"] < policy.min_reference
    ):
        return {**report, "status": "INSUFFICIENT_DATA"}
    features = {
        name: test_feature(
            reference["features"][name], current[:, index], policy.smoothing
        )
        for index, name in enumerate(FEATURE_NAMES)
    }
    adjusted = holm([value["p_value"] for value in features.values()])
    for value, p_value in zip(features.values(), adjusted, strict=True):
        meaningful = (
            p_value <= policy.ks_alpha and value["ks_statistic"] >= policy.ks_effect
        )
        value.update(
            adjusted_p_value=p_value,
            meaningful_ks=meaningful,
            severity="CRITICAL"
            if meaningful and value["psi"] >= policy.psi_critical
            else "WARNING"
            if meaningful or value["psi"] >= policy.psi_warning
            else "NORMAL",
        )
    counts = [int(np.sum(labels == label)) for label in (0, 1)]
    shift = psi(reference["prediction_counts"], counts, policy.smoothing)
    prediction = (
        "CRITICAL"
        if shift >= policy.prediction_critical
        else ("WARNING" if shift >= policy.prediction_warning else "NORMAL")
    )
    affected = sum(feature["severity"] != "NORMAL" for feature in features.values())
    feature_status = (
        "CRITICAL"
        if any(feature["severity"] == "CRITICAL" for feature in features.values())
        else ("WARNING" if affected else "NORMAL")
    )
    order = ("NORMAL", "WARNING", "CRITICAL")
    return {
        **report,
        "status": max(feature_status, prediction, key=order.index),
        "feature_status": feature_status,
        "features": features,
        "affected": affected,
        "affected_proportion": affected / len(features),
        "prediction": {
            "counts": counts,
            "proportions": [count / len(labels) for count in counts],
            "reference_counts": reference["prediction_counts"],
            "reference_proportions": [
                count / report["reference_count"]
                for count in reference["prediction_counts"]
            ],
            "psi": shift,
            "severity": prediction,
        },
    }


def save_report(directory: Path, report: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / (report["report_id"] + ".json")
    staged = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=directory, delete=False
        ) as output:
            staged = Path(output.name)
            json.dump(report, output, sort_keys=True, allow_nan=False)
        staged.rename(destination)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
    return destination
