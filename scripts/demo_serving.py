"""Demonstrate real API serving through isolated MLflow and governance state."""

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import httpx
import numpy as np
import pandas as pd
from bootstrap_champion import bootstrap
from demo_governance import available_port, start_server, stop_server

from mlguard.cli import main as governance_cli
from mlguard.config import load_config
from mlguard.data.ingestion import FEATURE_NAMES, TARGET_LABELS
from mlguard.governance.audit import Audit, EvidenceReader
from mlguard.governance.lifecycle import change_champion, evaluate_version, register
from mlguard.governance.policy import load_policy
from mlguard.serving.config import Settings
from mlguard.serving.loader import ChampionLoader
from mlguard.tracking.client import local_client, train_candidate
from mlguard.tracking.registry import ALIAS, MODEL


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def wait_status(
    http: httpx.Client,
    route: str,
    status: int,
    *,
    version: str | None = None,
    reason: str | None = None,
) -> dict:
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        try:
            response = http.get(route)
            if response.status_code == status:
                payload = response.json()
                if (version is None or payload.get("version") == version) and (
                    reason is None or payload.get("reason") == reason
                ):
                    return payload
        except httpx.TransportError:
            pass
        time.sleep(0.25)
    raise RuntimeError(
        f"Timed out waiting for {route} status {status} version {version}"
    )


def start_api(
    state: Path, port: int, tracking_uri: str, audit: Path
) -> subprocess.Popen:
    env = {
        **os.environ,
        "MLGUARD_SERVING_PORT": str(port),
        "MLGUARD_SERVING_HOST": "127.0.0.1",
        "MLGUARD_SERVING_CONFIG": str(Path("configs/serving.yaml").resolve()),
        "MLGUARD_SERVING_TRACKING_URI": tracking_uri,
        "MLGUARD_SERVING_AUDIT_PATH": str(audit),
        "MLGUARD_SERVING_REFRESH_INTERVAL": "1",
        "MLGUARD_SERVING_RETRY_INTERVAL": "0.3",
        "MLGUARD_SERVING_VERIFICATION_MAX_AGE": "8",
        "MLGUARD_SERVING_CONNECTION_TIMEOUT": "6",
    }
    with (state / "api.log").open("ab") as log:
        return subprocess.Popen(
            [sys.executable, "-m", "mlguard.serving"],
            env=env,
            stdout=log,
            stderr=log,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            start_new_session=os.name != "nt",
        )


def run_demo(state: Path) -> dict:
    state.mkdir(parents=True)
    os.environ["MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT"] = "true"
    tracking_port, api_port = available_port(), available_port()
    uri = f"http://127.0.0.1:{tracking_port}"
    audit_file = state / "audit.sqlite"
    settings = Settings(tracking_uri=uri, audit_path=str(audit_file))
    audit = Audit(audit_file)
    policy = load_policy(Path(settings.policy_path))
    registry = local_client(uri)
    tracking, api = None, None
    report = {"policy_fingerprint": policy.fingerprint, "scenarios": []}
    first_row = dict.fromkeys(FEATURE_NAMES, 0.0)
    second_row = {**first_row, "mean radius": 30.0}
    rows = [first_row, second_row]

    def scenario(name: str) -> None:
        report["scenarios"].append(name)

    def candidate(config_path: str) -> tuple[str, str]:
        config = replace(
            load_config(Path(config_path)), artifact_dir=str(state / "runs")
        )
        run = train_candidate(registry, config, audit)
        version = register(registry, audit, run["mlflow_run_id"], policy)["version"]
        return version, evaluate_version(registry, audit, version, policy)["status"]

    try:
        tracking = start_server(state, tracking_port)
        api = start_api(state, api_port, uri, audit_file)
        with httpx.Client(
            base_url=f"http://127.0.0.1:{api_port}", timeout=5, trust_env=False
        ) as http:
            wait_status(http, "/health", 200)
            wait_status(http, "/ready", 503)
            require(
                http.post("/predict", json=first_row).status_code == 503,
                "Uninitialized service predicted",
            )
            primary = bootstrap(
                settings,
                str(state / "runs"),
                "serving-demo",
                "Explicit fresh initialization",
            )
            require(
                bootstrap(
                    settings, str(state / "runs"), "serving-demo", "Verify idempotence"
                )
                == primary,
                "Bootstrap was not idempotent",
            )
            wait_status(http, "/model/info", 200, version=primary)
            scenario("fresh_bootstrap")

            # Pause between refreshes only through response retries, never by bypassing readiness.
            def response(path: str, payload: dict, version: str) -> dict:
                deadline = time.monotonic() + 20
                while time.monotonic() < deadline:
                    result = http.post(path, json=payload)
                    if result.status_code == 200:
                        require(
                            result.json()["model_version"] == version,
                            "Wrong prediction version",
                        )
                        return result.json()
                    require(
                        result.status_code == 503,
                        f"Unexpected prediction status {result.status_code}",
                    )
                    time.sleep(0.15)
                raise RuntimeError("Prediction did not become ready")

            snapshot = ChampionLoader(
                registry, EvidenceReader(audit_file), policy
            ).load(None)
            direct = snapshot.model.predict_proba(
                pd.DataFrame(rows, columns=list(FEATURE_NAMES))
            )
            direct_labels = snapshot.model.predict(
                pd.DataFrame(rows, columns=list(FEATURE_NAMES))
            )
            single = response("/predict", first_row, primary)
            batch = response("/predict/batch", {"observations": rows}, primary)
            require(
                single["predicted_class"] == int(direct_labels[0]),
                "Wrong single prediction",
            )
            require(len(batch["predictions"]) == len(rows), "Wrong batch length")
            for i, result in enumerate(batch["predictions"]):
                require(
                    result["predicted_class"] == int(direct_labels[i]),
                    "Wrong batch label or order",
                )
                np.testing.assert_allclose(
                    [
                        result["probabilities"][TARGET_LABELS[label]]
                        for label in snapshot.model.classes_
                    ],
                    direct[i],
                )
            report.update(single=single, batch=batch)
            scenario("prediction")

            missing = first_row.copy()
            missing.pop(FEATURE_NAMES[0])
            for invalid in (
                missing,
                {**first_row, "unknown": 0},
                {**first_row, "mean radius": True},
            ):
                require(
                    http.post("/predict", json=invalid).status_code == 422,
                    "Invalid input was accepted",
                )
            wait_status(http, "/health", 200)
            scenario("invalid_input")

            second, status = candidate("configs/candidates/logistic.yaml")
            require(status == "ELIGIBLE", "Second logistic model rejected")
            change_champion(
                registry,
                audit,
                policy,
                operation="promotion",
                version=second,
                actor="serving-demo",
                reason="Verify serving after promotion",
            )
            wait_status(http, "/model/info", 200, version=second)
            response("/predict", first_row, second)
            scenario("promotion_refresh")

            rollback_status = governance_cli(
                [
                    "rollback",
                    "--tracking-uri",
                    uri,
                    "--audit-db",
                    str(audit_file),
                    "--policy",
                    settings.policy_path,
                    "--version",
                    primary,
                    "--actor",
                    "serving-demo",
                    "--reason",
                    "Verify serving after CLI rollback",
                ]
            )
            require(rollback_status == 0, "Governance CLI rollback failed")
            wait_status(http, "/model/info", 200, version=primary)
            response("/predict", first_row, primary)
            scenario("rollback_refresh")

            rejected, status = candidate("configs/candidates/dummy.yaml")
            require(status == "REJECTED", "Dummy did not receive REJECTED")
            registry.set_registered_model_alias(MODEL, ALIAS, rejected)
            wait_status(http, "/ready", 503, reason="unauthorized_alias")
            require(
                http.post("/predict", json=first_row).status_code == 503,
                "Unauthorized alias was served",
            )
            registry.set_registered_model_alias(MODEL, ALIAS, primary)
            wait_status(http, "/model/info", 200, version=primary)
            scenario("unauthorized_alias")

            stop_server(tracking)
            tracking = None
            wait_status(http, "/ready", 503, reason="registry_unavailable")
            wait_status(http, "/health", 200)
            require(
                http.post("/predict", json=first_row).status_code == 503,
                "Prediction allowed during outage",
            )
            tracking = start_server(state, tracking_port)
            wait_status(http, "/model/info", 200, version=primary)
            response("/predict", first_row, primary)
            scenario("mlflow_outage")
            history_before = [event["event_id"] for event in audit.history()]
            versions_before = sorted(
                str(item.version)
                for item in registry.search_model_versions(f"name = '{MODEL}'")
            )
            stop_server(api)
            api = start_api(state, api_port, uri, audit_file)
            wait_status(http, "/model/info", 200, version=primary)
            response("/predict", first_row, primary)
            require(
                history_before == [event["event_id"] for event in audit.history()],
                "Audit changed at restart",
            )
            require(
                versions_before
                == sorted(
                    str(item.version)
                    for item in registry.search_model_versions(f"name = '{MODEL}'")
                ),
                "Registry changed at restart",
            )
            scenario("native_restart_persistence")
            report.update(
                champion=primary,
                second_version=second,
                rejected_version=rejected,
                audit_events=len(history_before),
            )
    finally:
        for process in (api, tracking):
            if process is not None:
                stop_server(process)
        (state / "serving-report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".mlguard/serving-demos"))
    state = parser.parse_args().output.resolve() / uuid4().hex
    report = run_demo(state)
    print(
        json.dumps(
            {
                "report": str(state / "serving-report.json"),
                "champion": report["champion"],
            }
        )
    )


if __name__ == "__main__":
    main()
