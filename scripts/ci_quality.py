"""Run native CI checks and write bounded, non-sensitive evidence."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from mlguard.config import load_config
from mlguard.data.ingestion import load_dataset
from mlguard.data.preprocessing import split_dataset
from mlguard.drift.detector import load_policy as load_drift
from mlguard.drift.recovery import load_policy as load_recovery
from mlguard.governance.policy import load_policy as load_governance
from mlguard.integrity import verify_model_integrity

EXPECTED = {
    "governance": "1b7d36a8a67f243c4f700b127173f2637b587c2e248828908dc0f012a7c2528c",
    "drift": "598260fea583e83a9c3a5a9ff6104fe9b7473243ef575900ab9180b86a2c9a2c",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def check_policies(expected: dict[str, str]) -> dict:
    actual = {
        "governance": load_governance(Path("configs/governance.yaml")).fingerprint,
        "drift": load_drift(Path("configs/drift.yaml")).fingerprint,
    }
    require(actual == expected, f"Canonical policy fingerprints changed: {actual}")
    load_recovery(Path("configs/recovery.yaml"))
    return actual


def baseline(revision: str, *, allow_dirty: bool = False) -> dict:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    require(head == revision, "Checkout does not match requested revision")
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"]))
    require(allow_dirty or not dirty, "CI checkout is dirty")
    config = load_config(Path("configs/baseline.yaml"))
    dataset = load_dataset(config.dataset_name)
    fingerprint = dataset.metadata["fingerprint"]
    split = split_dataset(
        dataset.features,
        dataset.target,
        test_size=config.test_size,
        seed=config.random_seed,
    )
    train_rows = list(split.train_target.index)
    test_rows = list(split.test_target.index)
    require(
        not set(train_rows).intersection(test_rows), "Baseline split crosses partitions"
    )
    with TemporaryDirectory() as directory:
        local = Path(directory) / "baseline.yaml"
        settings = yaml.safe_load(
            Path("configs/baseline.yaml").read_text(encoding="utf-8")
        )
        settings["artifact_dir"] = str(Path(directory) / "runs")
        local.write_text(yaml.safe_dump(settings), encoding="utf-8")
        evidence = []
        for _ in range(2):
            output = subprocess.check_output(
                [sys.executable, "-m", "mlguard.cli", "train", "--config", str(local)],
                text=True,
                encoding="utf-8",
                timeout=90,
            )
            evidence.append(Path(output.strip()))
        require(evidence[0] != evidence[1], "Baseline runs share an artifact directory")
        reports = []
        for path in evidence:
            metadata = json.loads((path / "model_metadata.json").read_text())
            validation = json.loads((path / "data_validation.json").read_text())
            metrics = json.loads((path / "metrics.json").read_text())
            require(validation["valid"], "Data validation failed")
            require(
                metadata["git_commit_sha"] == head
                and metadata["git_dirty"] is dirty
                and metadata["source_provenance"] == "native_git_checkout",
                "Incorrect training provenance",
            )
            require(
                metadata["dataset_fingerprint"] == fingerprint
                and re.fullmatch(r"[0-9a-f]{64}", fingerprint) is not None,
                "Dataset fingerprint mismatch",
            )
            require(
                metadata["training_rows"] == len(train_rows)
                and metadata["test_rows"] == len(test_rows),
                "Unexpected baseline partition sizes",
            )
            require(
                verify_model_integrity(path / "model.joblib", metadata["model_sha256"]),
                "Baseline artifact integrity failed",
            )
            require((path / "config_snapshot.yaml").is_file(), "Missing snapshot")
            reports.append(metrics)
        require(reports[0] == reports[1], "Baseline metrics were not deterministic")
    return {
        "revision": head,
        "dirty": dirty,
        "dataset": fingerprint,
        "baseline_split_sha256": hashlib.sha256(
            json.dumps([train_rows, test_rows], separators=(",", ":")).encode()
        ).hexdigest(),
        "metrics": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--revision")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    report = {"policies": check_policies(EXPECTED)}
    if args.revision:
        report["baseline"] = baseline(args.revision, allow_dirty=args.allow_dirty)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
