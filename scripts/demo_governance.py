"""Run the full Phase 2 demonstration against fresh persistent local state."""

import argparse
import json
import os
import signal
import socket
import subprocess
import time
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from urllib.request import urlopen
from uuid import uuid4

from mlflow_server import server_command

from mlguard.config import load_config
from mlguard.data.cohort import fingerprint
from mlguard.governance.audit import Audit
from mlguard.governance.evaluator import evaluate
from mlguard.governance.lifecycle import (
    GovernanceError,
    change_champion,
    evaluate_version,
    register,
)
from mlguard.governance.policy import load_policy
from mlguard.tracking.client import EXPERIMENT, local_client, train_candidate
from mlguard.tracking.registry import MODEL, champion


def available_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def start_server(state: Path, port: int) -> subprocess.Popen:
    env = {
        **os.environ,
        "MLFLOW_DISABLE_TELEMETRY": "true",
        "MLFLOW_ENABLE_TELEMETRY": "false",
        "MLFLOW_SERVER_ENABLE_JOB_EXECUTION": "false",
    }
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with (state / "server.log").open("ab") as log:
        process = subprocess.Popen(
            server_command(port),
            cwd=state,
            stdout=log,
            stderr=log,
            env=env,
            creationflags=flags,
            start_new_session=os.name != "nt",
        )
    try:
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline and process.poll() is None:
            try:
                with urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as response:
                    if response.status == 200:
                        return process
            except OSError:
                time.sleep(0.4)
        raise RuntimeError(f"MLflow did not start. See {state / 'server.log'}")
    except BaseException:
        stop_server(process)
        raise


def stop_server(process: subprocess.Popen) -> None:
    if process.poll() is None:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                capture_output=True,
                check=False,
                timeout=10,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        else:
            os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                process.kill()
            else:
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=8)


def run_demo(state: Path, port: int) -> dict:
    os.environ["MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT"] = "true"
    policy = load_policy(Path("configs/governance.yaml"))
    diagnostic = deepcopy(policy.settings)
    diagnostic["id"] = "mlguard-demo-provenance-diagnostic"
    diagnostic["provenance"]["required_fields"].append("independent_test_attestation")
    diagnostic_policy = replace(
        policy, settings=diagnostic, fingerprint=fingerprint(diagnostic)
    )
    state.mkdir(parents=True)
    audit = Audit(state / "audit.sqlite")
    client = local_client(f"http://127.0.0.1:{port}")
    server = None
    result = {
        "state_dir": str(state),
        "policy_fingerprint": policy.fingerprint,
        "candidates": {},
    }

    def candidate(name: str, label: str) -> tuple[str, dict]:
        config = load_config(Path("configs/candidates") / f"{name}.yaml")
        config = replace(config, artifact_dir=str(state / "runs"))
        tracked = train_candidate(client, config, audit)
        registered = register(client, audit, tracked["mlflow_run_id"], policy)
        version = registered["version"]
        decision = evaluate_version(client, audit, version, policy)
        result["candidates"][label] = {
            "tracked": tracked,
            "registered": registered,
            "decision": decision,
        }
        return version, decision

    def change(action: str, version: str, reason: str) -> dict:
        return change_champion(
            client,
            audit,
            policy,
            operation=action,
            version=version,
            actor="demo-operator",
            reason=reason,
        )

    def denied(action: str, version: str) -> str:
        try:
            change(action, version, "Verify negative-control denial")
        except GovernanceError as exc:
            return str(exc)
        raise RuntimeError(f"Unexpectedly allowed {action} for {version}")

    def require(condition: bool, message: str) -> None:
        if not condition:
            raise RuntimeError(message)

    try:
        server = start_server(state, port)
        first, decision = candidate("logistic", "logistic")
        require(
            decision["status"] == "ELIGIBLE",
            "Logistic candidate failed bootstrap checks",
        )
        result["initial_promotion"] = change(
            "promotion", first, "Approve first development champion"
        )
        require(champion(client) == first, "First champion alias mismatch")
        weak, decision = candidate("dummy", "dummy")
        require(
            decision["status"] == "REJECTED",
            "Negative control did not receive REJECTED",
        )
        result["denied_promotion"] = denied("promotion", weak)
        require(champion(client) == first, "Rejected model changed the champion")
        diagnostic_report = evaluate(client, first, first, diagnostic_policy, audit)
        require(
            diagnostic_report["gates"]["F_provenance"]["status"] == "FAIL",
            "Provenance diagnostic did not fail",
        )
        result["provenance_diagnostic"] = diagnostic_report

        second, decision = candidate("random-forest", "random_forest")
        require(
            decision["status"] in ("ELIGIBLE", "REJECTED"),
            "Random Forest comparison did not complete",
        )
        if decision["status"] == "REJECTED":
            second, decision = candidate("logistic", "logistic_retrained")
            require(
                decision["status"] == "ELIGIBLE",
                "Reproducible retrain could not pass policy",
            )
        result["second_promotion"] = change(
            "promotion", second, "Approve second eligible version"
        )
        require(champion(client) == second, "Second champion alias mismatch")
        result["rollback"] = change("rollback", first, "Restore first approved version")
        result["denied_rollback"] = denied("rollback", weak)
        require(
            champion(client) == first, "Rollback did not restore the original champion"
        )

        def snapshot() -> dict:
            experiment = client.get_experiment_by_name(EXPERIMENT)
            return {
                "experiment": experiment.experiment_id,
                "run_ids": sorted(
                    run.info.run_id
                    for run in client.search_runs([experiment.experiment_id])
                ),
                "versions": sorted(
                    str(item.version)
                    for item in client.search_model_versions(f"name = '{MODEL}'")
                ),
                "champion": champion(client),
                "audit_event_ids": [
                    event["event_id"]
                    for event in Audit(state / "audit.sqlite").history()
                ],
            }

        before = snapshot()
        stop_server(server)
        server = start_server(state, port)
        after = snapshot()
        require(before == after, "Persistent state changed after restart")
        result["after_restart"] = after
        result["audit"] = audit.history()
        return result
    finally:
        if server is not None:
            stop_server(server)
        (state / "report.json").write_text(
            json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".mlguard/demos"))
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    state = args.output.resolve() / uuid4().hex
    result = run_demo(state, args.port or available_port())
    print(
        json.dumps(
            {
                "report": str(state / "report.json"),
                "champion": result["after_restart"]["champion"],
            }
        )
    )


if __name__ == "__main__":
    main()
