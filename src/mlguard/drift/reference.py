"""Deterministic training-cohort reference and bounded distribution tests."""

from collections.abc import Sequence

import numpy as np
from scipy.stats import ks_2samp

from mlguard.data.cohort import fingerprint
from mlguard.data.ingestion import FEATURE_NAMES, TARGET_LABELS

REFERENCE_FILE = "drift_reference.json"
MAX_REFERENCE_ROWS = 1024
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def _vector(values: Sequence) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not array.size or not np.isfinite(array).all():
        raise ValueError("Expected a non-empty finite numeric vector")
    return array


def counts(values: Sequence, cuts: Sequence) -> list[int]:
    """Count against internal cuts with open-ended outer bins."""
    vector = _vector(values)
    edges = np.asarray(cuts, dtype=np.float64)
    if (
        edges.ndim != 1
        or not np.isfinite(edges).all()
        or np.any(edges[1:] <= edges[:-1])
    ):
        raise ValueError("Histogram cuts must be finite and strictly increasing")
    return np.bincount(
        np.searchsorted(edges, vector, side="right"), minlength=len(edges) + 1
    ).tolist()


def psi(reference: Sequence, current: Sequence, smoothing: float = 0.5) -> float:
    """Use normalized additive pseudocounts for empty or sparse bins."""
    p, q = _vector(reference), _vector(current)
    if (
        p.shape != q.shape
        or not np.isfinite(smoothing)
        or smoothing <= 0
        or np.any(p < 0)
        or np.any(q < 0)
        or not p.any()
        or not q.any()
    ):
        raise ValueError("Invalid histogram counts or smoothing")
    if not (np.isfinite(p.sum()) and np.isfinite(q.sum())):
        raise ValueError("Histogram totals must be finite")
    p = p + smoothing
    q = q + smoothing
    p /= p.sum()
    q /= q.sum()
    result = float(np.sum((q - p) * (np.log(q) - np.log(p))))
    if not np.isfinite(result):
        raise ValueError("PSI is outside the supported numeric range")
    return max(0.0, result)


def holm(pvalues: Sequence) -> list[float]:
    values = _vector(pvalues)
    if np.any((values < 0) | (values > 1)):
        raise ValueError("P-values must lie within [0, 1]")
    order = np.argsort(values, kind="stable")
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(
        1, np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1))
    )
    return adjusted.tolist()


def build_reference(
    features, model, manifest: dict, run_id: str, *, bins: int = 10
) -> dict:
    """Use the fitted model and its actual training frame for both references."""
    if tuple(features.columns) != tuple(FEATURE_NAMES) or (
        features.index.tolist() != manifest["training_rows"]
    ):
        raise ValueError("Reference requires the exact ordered training partition")
    if not (2 <= bins <= 50 and 2 <= len(features) <= MAX_REFERENCE_ROWS):
        raise ValueError("Unsupported reference size")
    statistics = {}
    for name in FEATURE_NAMES:
        values = np.sort(_vector(features[name]))
        constant = bool(values[0] == values[-1])
        if constant:
            # Separate below, equal and above observations without an arbitrary tolerance.
            upper = np.nextafter(values[0], np.inf)
            cuts = (
                [float(values[0]), float(upper)]
                if np.isfinite(upper)
                else [float(values[0])]
            )
        else:
            cuts = np.unique(np.quantile(values, np.arange(1, bins) / bins)).tolist()
        statistics[name] = {
            "count": len(values),
            "mean": float(values.mean()),
            "standard_deviation": float(values.std()),
            "min": float(values[0]),
            "max": float(values[-1]),
            "median": float(np.median(values)),
            "quantiles": np.quantile(values, QUANTILES).tolist(),
            "constant": constant,
            "cuts": cuts,
            "histogram": counts(values, cuts),
            "sample": values.tolist(),
        }
    predictions = np.asarray(model.predict(features))
    if predictions.shape != (len(features),) or not np.isin(predictions, [0, 1]).all():
        raise ValueError("Invalid prediction reference")
    evidence = {
        "schema_version": 1,
        "method": "training-partition-v1",
        "run_id": run_id,
        "dataset_fingerprint": manifest["dataset_fingerprint"],
        "split_fingerprint": manifest["split_fingerprint"],
        "feature_schema": [
            {"name": name, "dtype": str(features[name].dtype)} for name in FEATURE_NAMES
        ],
        "target_labels": {str(k): v for k, v in TARGET_LABELS.items()},
        "histogram_bins": bins,
        "quantile_levels": list(QUANTILES),
        "features": statistics,
        "prediction_counts": [int(np.sum(predictions == label)) for label in (0, 1)],
    }
    return {**evidence, "digest": fingerprint(evidence)}


def verify_reference(reference: dict, metadata: dict) -> None:
    evidence = {key: value for key, value in reference.items() if key != "digest"}
    if (
        reference.get("digest") != fingerprint(evidence)
        or reference.get("schema_version") != 1
        or reference.get("method") != "training-partition-v1"
        or type(reference.get("histogram_bins")) is not int
        or not 2 <= reference["histogram_bins"] <= 50
        or reference.get("quantile_levels") != list(QUANTILES)
        or any(
            reference.get(key) != metadata.get(key)
            for key in (
                "run_id",
                "dataset_fingerprint",
                "split_fingerprint",
                "feature_schema",
            )
        )
        or reference.get("target_labels")
        != {str(k): v for k, v in TARGET_LABELS.items()}
        or set(reference["features"]) != set(FEATURE_NAMES)
    ):
        raise ValueError("Reference digest, schema or training identity mismatch")
    prediction_counts = reference["prediction_counts"]
    if len(prediction_counts) != 2 or any(
        type(n) is not int or n < 0 for n in prediction_counts
    ):
        raise ValueError("Invalid prediction counts")
    size = sum(prediction_counts)
    if not 2 <= size <= MAX_REFERENCE_ROWS:
        raise ValueError("Reference sample size is unsupported")
    for feature in reference["features"].values():
        if (
            len(feature["sample"]) != size
            or feature["count"] != size
            or counts(feature["sample"], feature["cuts"]) != feature["histogram"]
        ):
            raise ValueError("Inconsistent feature reference histogram")


def test_feature(reference: dict, current: Sequence, smoothing: float) -> dict:
    result = ks_2samp(reference["sample"], _vector(current), method="auto")
    return {
        "psi": psi(
            reference["histogram"], counts(current, reference["cuts"]), smoothing
        ),
        "ks_statistic": float(result.statistic),
        "p_value": float(result.pvalue),
    }
