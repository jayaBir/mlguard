"""Run bounded drift scenarios against an isolated real MLflow and serving API."""

import argparse
import copy
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import httpx
import numpy as np
from demo_governance import available_port, start_server, stop_server
from demo_recovery import recover_model
from demo_serving import require, start_api, wait_status

from mlguard.config import DATASET_NAME, load_config
from mlguard.data.ingestion import load_dataset
from mlguard.drift.detector import evaluate
from mlguard.drift.detector import load_policy as load_drift
from mlguard.drift.recovery import load_policy as load_recovery
from mlguard.drift.recovery import (
    plan,
)
from mlguard.drift.reference import verify_reference
from mlguard.governance.audit import Audit, EvidenceReader
from mlguard.governance.lifecycle import (
    GovernanceError,
    change_champion,
    evaluate_version,
    register,
)
from mlguard.governance.policy import load_policy
from mlguard.serving.loader import ChampionLoader
from mlguard.tracking.client import local_client, train_candidate
from mlguard.tracking.registry import ALIAS, MODEL


def run(state: Path, *, recover: bool = False, failures: bool = False) -> dict:
    state = state.resolve()
    state.mkdir(parents=True)
    audit_path = state / "audit.sqlite"
    reports = state / "reports"
    tracking_port, api_port = available_port(), available_port()
    uri = f"http://127.0.0.1:{tracking_port}"
    native_policy = load_policy(Path("configs/governance.yaml"))
    drift = load_drift(Path("configs/drift.yaml"))
    recovery = load_recovery(Path("configs/recovery.yaml"))
    audit = Audit(audit_path)
    registry = local_client(uri)
    os.environ["MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT"] = "true"
    tracking, api = None, None
    try:
        tracking = start_server(state, tracking_port)
        config = replace(
            load_config(Path("configs/candidates/logistic.yaml")),
            artifact_dir=str(state / "training"),
        )
        trained = train_candidate(registry, config, audit)
        version = register(registry, audit, trained["mlflow_run_id"], native_policy)[
            "version"
        ]
        decision = evaluate_version(registry, audit, version, native_policy)
        require(decision["status"] == "ELIGIBLE", "Candidate failed governance")
        change_champion(
            registry,
            audit,
            native_policy,
            operation="promotion",
            version=version,
            actor="drift-demo",
            reason="Explicit approval in isolated drift demonstration",
        )
        os.environ["MLGUARD_DRIFT_REPORTS"] = str(reports)
        api = start_api(state, api_port, uri, audit_path)
        snapshot = ChampionLoader(
            registry, EvidenceReader(audit_path), native_policy
        ).load(None)
        manifest = json.loads(
            next((state / "training").glob("*/split_manifest.json")).read_text()
        )
        features = load_dataset(DATASET_NAME).features.loc[manifest["training_rows"]]
        # Stratify the sample positions over the exact training partition.
        reference_like = features.iloc[
            np.linspace(0, len(features) - 1, drift.window_size, dtype=int)
        ].copy()
        shifted = reference_like.copy()
        first, second = shifted.columns[:2]
        shifted[first] += 6 * features[first].std()
        shifted[second] = (
            shifted[second].mean() + (shifted[second] - shifted[second].mean()) * 6
        )
        identity = {
            "version": version,
            "run_id": snapshot.run_id,
            "artifact_digest": snapshot.artifact_digest,
        }
        results = {
            "governance": decision,
            "drift_policy_fingerprint": drift.fingerprint,
        }
        with httpx.Client(
            base_url=f"http://127.0.0.1:{api_port}", timeout=8, trust_env=False
        ) as http:
            wait_status(http, "/model/info", 200, version=version)

            def submit(frame):
                previous = set(reports.glob("*.json"))
                rows = frame.to_dict("records")
                for i in range(0, len(rows), 16):
                    deadline = time.monotonic() + 30
                    while time.monotonic() < deadline:
                        response = http.post(
                            "/predict/batch", json={"observations": rows[i : i + 16]}
                        )
                        if response.status_code == 200:
                            require(
                                response.json()["model_version"] == version,
                                "Wrong snapshot",
                            )
                            break
                        require(
                            response.status_code == 503, "Unexpected prediction failure"
                        )
                        time.sleep(0.2)
                    else:
                        raise RuntimeError("Prediction did not become available")
                deadline = time.monotonic() + 20
                while time.monotonic() < deadline:
                    created = set(reports.glob("*.json")) - previous
                    if created:
                        report = json.loads(created.pop().read_text())
                        if report["model"] == identity:
                            return report
                    time.sleep(0.1)
                raise RuntimeError("Window report did not complete")

            started = time.perf_counter()
            results["reference_like"] = submit(reference_like)
            results["shifted"] = [submit(shifted), submit(shifted)]
            results["workload_seconds"] = time.perf_counter() - started
            results["insufficient"] = evaluate(
                snapshot.drift_reference,
                reference_like.iloc[:10],
                snapshot.model.predict(reference_like.iloc[:10]),
                drift,
                identity,
                {},
            )
            require(
                all(
                    report["feature_status"] == "CRITICAL"
                    for report in results["shifted"]
                ),
                "Controlled shift did not yield critical feature drift",
            )
            metrics = http.get("/metrics").text
            (state / "metrics.txt").write_text(metrics)
            deadline = time.monotonic() + 5
            while (
                'mlguard_drift_consecutive_critical_windows{kind="feature"} 2.0'
                not in metrics
            ):
                require(time.monotonic() < deadline, "Expected two critical windows")
                time.sleep(0.1)
                metrics = http.get("/metrics").text
            (state / "metrics.txt").write_text(metrics)
            results["plan"] = plan(
                "FEATURE_DRIFT",
                version,
                recovery,
                native_policy,
                evidence={
                    "distinct_critical_windows": 2,
                    "reports": [report["report_id"] for report in results["shifted"]],
                },
            )
            require(
                results["plan"]["action"] == "COLLECT_LABELS",
                "Drift is not recovery authorization",
            )
            wait_status(http, "/model/info", 200, version=version)
            if recover:
                results["recovery"] = recover_model(
                    state,
                    http,
                    registry,
                    audit,
                    native_policy,
                    recovery,
                    config,
                    features,
                    snapshot,
                )
            if failures:
                failure_evidence = {}
                absent = evaluate(
                    None,
                    reference_like.to_numpy(),
                    snapshot.model.predict(reference_like),
                    drift,
                    identity,
                    {},
                )
                require(
                    absent["status"] == "UNAVAILABLE",
                    "Missing reference was treated as normal",
                )
                failure_evidence["missing_reference"] = absent["status"]
                copied = copy.deepcopy(snapshot.drift_reference)
                copied["prediction_counts"][0] += 1
                try:
                    verify_reference(copied, {})
                except ValueError:
                    failure_evidence["corrupted_reference_copy"] = "REJECTED"
                else:
                    raise RuntimeError("Corrupted reference copy passed verification")
                # Register a real, deliberately weak version in the disposable registry only.
                weak = replace(
                    load_config(Path("configs/candidates/dummy.yaml")),
                    artifact_dir=str(state / "training"),
                )
                run = train_candidate(registry, weak, audit)
                denied = register(registry, audit, run["mlflow_run_id"], native_policy)[
                    "version"
                ]
                require(
                    evaluate_version(registry, audit, denied, native_policy)["status"]
                    == "REJECTED",
                    "Weak version unexpectedly eligible",
                )
                try:
                    change_champion(
                        registry,
                        audit,
                        native_policy,
                        operation="rollback",
                        version=denied,
                        actor="drift-demo",
                        reason="Isolated unapproved recovery exercise",
                    )
                except GovernanceError:
                    failure_evidence["invalid_rollback_target"] = "REJECTED"
                else:
                    raise RuntimeError("Unapproved rollback was accepted")
                # Outside the application boundary, emulate an administrator assigning
                # the already rejected version. Restore the exact original approved alias.
                registry.set_registered_model_alias(MODEL, ALIAS, denied)
                try:
                    wait_status(http, "/ready", 503, reason="unauthorized_alias")
                    require(
                        http.post(
                            "/predict", json=reference_like.iloc[0].to_dict()
                        ).status_code
                        == 503,
                        "Unexpected inference under unapproved alias",
                    )
                    failure_evidence["unauthorized_alias"] = "BLOCKED"
                finally:
                    registry.set_registered_model_alias(MODEL, ALIAS, version)
                wait_status(http, "/model/info", 200, version=version)
                stop_server(tracking)
                tracking = None
                wait_status(http, "/ready", 503, reason="registry_unavailable")
                require(
                    http.get("/health").status_code == 200
                    and http.get("/metrics").status_code == 200,
                    "Liveness or metrics failed during registry outage",
                )
                failure_evidence["mlflow_outage"] = (
                    "INFERENCE_BLOCKED_METRICS_AVAILABLE"
                )
                tracking = start_server(state, tracking_port)
                wait_status(http, "/model/info", 200, version=version)
                failure_evidence["mlflow_recovery"] = "ORIGINAL_APPROVED_MODEL"
                results["failures"] = failure_evidence
        return results
    finally:
        if api is not None:
            stop_server(api)
        if tracking is not None:
            stop_server(tracking)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--state", type=Path, default=Path(".mlguard/drift-demo") / uuid4().hex
    )
    parser.add_argument("--recover", action="store_true")
    parser.add_argument("--failures", action="store_true")
    args = parser.parse_args()
    report = run(args.state, recover=args.recover, failures=args.failures)
    output = args.state / "report.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(output.resolve())
