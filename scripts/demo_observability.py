"""Verify real local Prometheus and Grafana telemetry in an isolated Compose project."""

import argparse
import json
import os
import secrets
import subprocess
import time
from pathlib import Path
from uuid import uuid4

import httpx
from demo_compose import predict
from demo_governance import available_port
from demo_k8s import until
from demo_serving import require, wait_status

from mlguard.data.ingestion import FEATURE_NAMES
from mlguard.governance.evaluator import REQUIRED_GATES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument(
        "--prebootstrap-only",
        action="store_true",
        help="Verify monitoring without training or promotion; suitable for development images",
    )
    parser.add_argument(
        "--drift",
        action="store_true",
        help="Verify Phase 6 drift telemetry and report persistence",
    )
    args = parser.parse_args()
    if args.drift and args.prebootstrap_only:
        parser.error("--drift requires explicit bootstrap")
    project = "mlguard-observed-" + uuid4().hex[:10]
    directory = Path(".mlguard/observability") / project
    directory.mkdir(parents=True)
    password = secrets.token_urlsafe(32)
    password_file = directory / "grafana-password"
    password_file.write_text(password, encoding="utf-8")
    ports = dict.fromkeys(("api", "mlflow", "prometheus", "grafana"))
    for service in ports:
        while (port := available_port()) in ports.values():
            pass
        ports[service] = port
    env = {
        **os.environ,
        "MLGUARD_IMAGE": args.image,
        "MLGUARD_GRAFANA_PASSWORD_FILE": str(password_file.resolve()),
        "MLGUARD_API_PORT": str(ports["api"]),
        "MLFLOW_PORT": str(ports["mlflow"]),
        "MLGUARD_PROMETHEUS_PORT": str(ports["prometheus"]),
        "MLGUARD_GRAFANA_PORT": str(ports["grafana"]),
    }

    def compose(*parts, capture=False):
        return subprocess.run(
            [
                "docker",
                "compose",
                "-p",
                project,
                "-f",
                "compose.yaml",
                "-f",
                "compose.monitoring.yaml",
                *parts,
            ],
            env=env,
            check=True,
            text=True,
            capture_output=capture,
            timeout=250,
        ).stdout

    def client(service, **kwargs):
        return httpx.Client(
            base_url=f"http://127.0.0.1:{ports[service]}",
            timeout=5,
            trust_env=False,
            **kwargs,
        )

    def fetch(http, path, **params):
        try:
            response = http.get(path, params=params)
            return response.json() if response.status_code == 200 else None
        except (httpx.TransportError, ValueError):
            return None

    summary = {
        "project": project,
        "image": args.image,
        "prebootstrap_only": args.prebootstrap_only,
    }
    try:
        compose("up", "-d", "--no-build", "api", "mlflow", "prometheus", "grafana")
        with (
            client("api") as api,
            client("prometheus") as prom,
            client("grafana", auth=("admin", password)) as graf,
        ):

            def query(expr, evaluation_time=None):
                params = {"query": expr}
                if evaluation_time is not None:
                    params["time"] = evaluation_time
                result = fetch(prom, "/api/v1/query", **params)
                return (
                    result["data"]["result"]
                    if result and result["status"] == "success"
                    else []
                )

            def alerts():
                result = fetch(prom, "/api/v1/alerts")
                return (
                    {
                        a["labels"]["alertname"]: a["state"]
                        for a in result["data"]["alerts"]
                    }
                    if result
                    else None
                )

            def alert(name, state):
                return until(
                    lambda: (
                        (observed := alerts()) is not None
                        and observed.get(name) == state
                    ),
                    f"{name} did not become {state}",
                    seconds=120,
                )

            until(lambda: fetch(api, "/health"), "API did not start", seconds=300)
            wait_status(api, "/ready", 503)
            summary["pending_alert"] = alert("MLGuardServingUnavailable", "pending")
            summary["firing_alert"] = alert("MLGuardServingUnavailable", "firing")
            summary["unready_sample"] = until(
                lambda: query("mlguard_admission_state == 0"), "No unready telemetry"
            )
            summary["targets"] = fetch(prom, "/api/v1/targets")["data"]["activeTargets"]
            summary["dashboards"] = {}
            dashboard_uids = ["mlguard-api", "mlguard-governance", "mlguard-runtime"]
            if args.drift:
                dashboard_uids.append("mlguard-drift")
            for uid in dashboard_uids:
                dashboard = until(
                    lambda: fetch(graf, f"/api/dashboards/uid/{uid}"),
                    f"Dashboard {uid} unavailable",
                )
                summary["dashboards"][uid] = dashboard["dashboard"]
            proxy = "/api/datasources/proxy/uid/mlguard-prometheus/api/v1/query"
            summary["grafana_query"] = until(
                lambda: fetch(graf, proxy, query="mlguard_admission_state == 0"),
                "Grafana datasource unavailable",
            )
            require(
                bool(summary["grafana_query"]["data"]["result"]),
                "Grafana received no live telemetry",
            )
            row = dict.fromkeys(FEATURE_NAMES, 0.0)
            invalid = [
                ("/predict", {"content": "{"}, 422),
                ("/predict", {"json": {}}, 422),
                ("/predict", {"json": {**row, "mean radius": True}}, 422),
                ("/predict", {"content": "x" * (2**20 + 1)}, 413),
                ("/predict/batch", {"json": {"observations": [row] * 65}}, 422),
            ]
            for path, kwargs, status in invalid:
                require(
                    api.post(path, **kwargs).status_code == status,
                    f"Unexpected invalid request status for {path}",
                )
            summary["zero_successful_observations"] = until(
                lambda: query("sum(mlguard_inference_observations_total) == 0"),
                "Invalid traffic counted as successful observations",
            )
            if not args.prebootstrap_only:
                with client("mlflow") as tracking:

                    def tracking_ready():
                        try:
                            return tracking.get("/health").is_success
                        except httpx.TransportError:
                            return False

                    until(tracking_ready, "MLflow did not start", seconds=300)
                compose(
                    "run",
                    "--rm",
                    "--no-deps",
                    "--entrypoint",
                    "python",
                    "operator",
                    "/app/scripts/bootstrap_champion.py",
                    "--initialize",
                    "--actor",
                    "observability-demo",
                    "--reason",
                    "Verify monitoring during explicit bootstrap",
                )
                audit = compose(
                    "run",
                    "--rm",
                    "--no-deps",
                    "--entrypoint",
                    "python",
                    "operator",
                    "-c",
                    "import json; from pathlib import Path; from mlguard.governance.audit import EvidenceReader; p=Path('/state'); print(json.dumps({'audit':EvidenceReader(p/'governance/audit.sqlite').snapshot().history(),'metadata':json.loads(next((p/'training').glob('*/model_metadata.json')).read_text())}))",
                    capture=True,
                )
                evidence = json.loads(audit.splitlines()[-1])
                decision = next(
                    event["decision"]
                    for event in evidence["audit"]
                    if event["type"] == "evaluation"
                )
                gates = {
                    key: value["status"] for key, value in decision["gates"].items()
                }
                require(
                    decision["status"] == "ELIGIBLE"
                    and set(gates) == set(REQUIRED_GATES)
                    and set(gates.values()) == {"PASS"},
                    "Bootstrap gate evidence is incomplete",
                )
                summary["bootstrap_gates"] = gates
                summary["policy_fingerprint"] = decision["policy_fingerprint"]
                summary["provenance"] = {
                    key: evidence["metadata"].get(key)
                    for key in (
                        "git_commit_sha",
                        "git_branch",
                        "git_dirty",
                        "source_provenance",
                    )
                }
                wait_status(api, "/ready", 200)
                alert("MLGuardServingUnavailable", None)
                summary["bootstrap_alert_resolved"] = True
                if args.drift:
                    for service in ("api", "mlflow", "prometheus", "grafana"):
                        container = compose("ps", "-q", service, capture=True).strip()
                        summary.setdefault("running_image_ids", {})[service] = (
                            subprocess.check_output(
                                [
                                    "docker",
                                    "inspect",
                                    "--format",
                                    "{{.Image}}",
                                    container,
                                ],
                                text=True,
                                timeout=30,
                            ).strip()
                        )
                    expected_image = subprocess.check_output(
                        [
                            "docker",
                            "image",
                            "inspect",
                            "--format",
                            "{{.Id}}",
                            args.image,
                        ],
                        text=True,
                        timeout=30,
                    ).strip()
                    require(
                        all(
                            summary["running_image_ids"][name] == expected_image
                            for name in ("api", "mlflow")
                        ),
                        "Running application image differs from the requested image",
                    )
                    workload = compose(
                        "run",
                        "--rm",
                        "-T",
                        "--no-deps",
                        "--entrypoint",
                        "python",
                        "operator",
                        "-c",
                        "import json, numpy as np; from pathlib import Path; from mlguard.config import DATASET_NAME; from mlguard.data.ingestion import load_dataset; p=next(Path('/state/training').glob('*/split_manifest.json')); m=json.loads(p.read_text()); x=load_dataset(DATASET_NAME).features.loc[m['training_rows']]; print(json.dumps(x.iloc[np.linspace(0,len(x)-1,128,dtype=int)].to_dict('records')))",
                        capture=True,
                    )
                    observations = json.loads(workload.splitlines()[-1])
                    for i in range(0, len(observations), 16):
                        until(
                            lambda: (
                                api.post(
                                    "/predict/batch",
                                    json={"observations": observations[i : i + 16]},
                                ).status_code
                                == 200
                            ),
                            "Reference-like observations rejected",
                            seconds=45,
                        )
                        if i == 0:
                            summary["partial_window"] = until(
                                lambda: query(
                                    "(mlguard_drift_window_observations == 16) and (mlguard_drift_status == 1)"
                                ),
                                "Partial window did not show insufficient evidence",
                            )
                    summary["reference_like"] = until(
                        lambda: query("mlguard_drift_status == 2"),
                        "Reference-like window did not evaluate as normal",
                    )
                summary["single"] = predict(api)
                summary["batch"] = predict(api, batch=True)
                summary["observation_counts"] = until(
                    lambda: query("mlguard_inference_observations_total > 0"),
                    "Successful observations not scraped",
                )
                if args.drift:

                    def drift_reports():
                        data = compose(
                            "exec",
                            "-T",
                            "api",
                            "python",
                            "-c",
                            "from pathlib import Path; import json; print(json.dumps([json.loads(p.read_text()) for p in sorted(Path('/state/drift/reports').glob('*.json'))]))",
                            capture=True,
                        )
                        return json.loads(data.splitlines()[-1])

                    # The initial single plus batch consumed three window slots.
                    remaining = 128 * 2 - 3
                    shifted = dict.fromkeys(FEATURE_NAMES, 100.0)
                    for expected in (1, 2):
                        count = 125 if expected == 1 else 128
                        for size in [16] * (count // 16) + [count % 16]:
                            if size:
                                until(
                                    lambda: (
                                        api.post(
                                            "/predict/batch",
                                            json={"observations": [shifted] * size},
                                        ).status_code
                                        == 200
                                    ),
                                    "Shifted inference was not accepted",
                                    seconds=45,
                                )
                                remaining -= size
                        until(
                            lambda: query(
                                f'mlguard_drift_consecutive_critical_windows{{kind="feature"}} == {expected}'
                            ),
                            "Shifted window did not produce the expected streak",
                            seconds=60,
                        )
                    require(remaining == 0, "Invalid workload accounting")
                    summary["drift_features"] = query("mlguard_drift_feature_psi")
                    summary["drift_prediction"] = query("mlguard_drift_prediction_psi")
                    summary["grafana_drift_query"] = fetch(
                        graf, proxy, query="mlguard_drift_feature_psi"
                    )
                    require(
                        len(summary["drift_features"]) == len(FEATURE_NAMES),
                        "Prometheus feature series incomplete",
                    )
                    require(
                        bool(summary["grafana_drift_query"]["data"]["result"]),
                        "Grafana drift data unavailable",
                    )
                    summary["drift_firing"] = alert("MLGuardSustainedDrift", "firing")
                    summary["drift_reports"] = drift_reports()
                    require(
                        len(summary["drift_reports"]) == 3,
                        "Expected three completed reports",
                    )
                    compose("up", "-d", "--no-build", "--force-recreate", "api")
                    wait_status(api, "/ready", 200)
                    require(
                        summary["drift_reports"] == drift_reports(),
                        "Completed reports changed after API recreation",
                    )
                    summary["drift_reports_persisted"] = True
                    summary["prediction_after_recreation"] = predict(api)
                    alert("MLGuardSustainedDrift", None)
                    summary["drift_resolved"] = True
                    require(
                        summary["prediction_after_recreation"]["model_version"] == "1",
                        "Feature drift changed the champion without approval",
                    )
                    recovered = compose(
                        "run",
                        "--rm",
                        "-T",
                        "--no-deps",
                        "--entrypoint",
                        "python",
                        "operator",
                        "/app/scripts/demo_recovery.py",
                        "--confirm-isolated",
                        capture=True,
                    )
                    summary["recovery"] = json.loads(recovered.splitlines()[-1])
                    require(
                        summary["recovery"]["resolution"]["status"] == "RESOLVED",
                        "Governed recovery did not resolve through live serving",
                    )
                    persisted = compose(
                        "run",
                        "--rm",
                        "-T",
                        "--no-deps",
                        "--entrypoint",
                        "python",
                        "operator",
                        "-c",
                        "import json; from pathlib import Path; from mlguard.drift.recovery import Store; p=Path('/state/drift/recovery-demo'); r=json.loads((p/'report.json').read_text()); print(json.dumps([e['kind'] for e in Store(p/'incidents.sqlite').history(r['resolution']['incident_id'])]))",
                        capture=True,
                    )
                    summary["persistent_incident_events"] = json.loads(
                        persisted.splitlines()[-1]
                    )
                    require(
                        summary["persistent_incident_events"]
                        == ["plan", "authorized", "governance_outcome", "resolved"],
                        "Incident history did not survive operator recreation",
                    )
                    return
                started = time.monotonic()
                requests = []
                for _ in range(48):
                    begin = time.monotonic()
                    response = api.post(
                        "/predict/batch", json={"observations": [row, row]}
                    )
                    require(
                        response.status_code in (200, 503),
                        "Unexpected workload response",
                    )
                    requests.append(
                        {
                            "status": response.status_code,
                            "seconds": time.monotonic() - begin,
                        }
                    )
                    time.sleep(0.25)
                summary["bounded_traffic"] = {
                    "requests": requests,
                    "duration_seconds": time.monotonic() - started,
                    "observations": 2
                    * sum(request["status"] == 200 for request in requests),
                }
                summary["refresh_metrics"] = query(
                    '{__name__=~"mlguard_model_refresh_duration_seconds_count|mlguard_refresh_interruption_duration_seconds_sum|mlguard_admission_observed:ratio2m"}'
                )
                compose("stop", "mlflow")
                alert("MLGuardMLflowUnavailable", "pending")
                alert("MLGuardMLflowUnavailable", "firing")
                require(
                    api.get("/health").status_code == 200
                    and api.post("/predict", json=row).status_code == 503,
                    "Outage was not fail closed",
                )
                compose("start", "mlflow")
                wait_status(api, "/ready", 200)
                alert("MLGuardMLflowUnavailable", None)
                summary["mlflow_alert_resolved"] = True
            summary["invalid_counts"] = until(
                lambda: query(
                    'sum(mlguard_inference_requests_total{status=~"413|422"}) == 5'
                ),
                "Invalid request counters not scraped",
            )
            sample_time = time.time()
            summary["before_recreation"] = until(
                lambda: query('up{job="mlguard"} == 1', sample_time),
                "No pre-recreation sample",
            )
            compose(
                "up", "-d", "--no-build", "--force-recreate", "prometheus", "grafana"
            )
            summary["after_recreation"] = until(
                lambda: query('up{job="mlguard"} == 1', sample_time),
                "Prometheus history did not survive recreation",
            )
            require(
                summary["before_recreation"] == summary["after_recreation"],
                "Prometheus historical sample changed",
            )
            until(
                lambda: fetch(graf, "/api/dashboards/uid/mlguard-api"),
                "Dashboard provisioning failed after recreation",
            )
            wait_status(api, "/health", 200)
            summary["resources"] = query(
                '{__name__=~"process_resident_memory_bytes|process_cpu_seconds_total|scrape_duration_seconds|up"}'
            )
            containers = compose("ps", "-q", capture=True).split()
            stats = subprocess.run(
                [
                    "docker",
                    "stats",
                    "--no-stream",
                    "--format",
                    "{{json .}}",
                    *containers,
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=30,
            )
            summary["container_resources"] = [
                json.loads(line) for line in stats.stdout.splitlines() if line
            ]
    except Exception as exc:
        summary["error"] = str(exc)
        try:
            logs = compose("logs", "--no-color", "--tail", "40", capture=True)
            (directory / "startup.log").write_text(logs, encoding="utf-8")
        except (subprocess.SubprocessError, OSError):
            pass
        raise
    finally:
        (directory / "report.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(directory / "report.json")
        try:
            compose("down")
        finally:
            password_file.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
