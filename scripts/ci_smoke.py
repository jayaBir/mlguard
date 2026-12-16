"""Check a committed image in a new Compose project and retain selected evidence."""

import argparse
import json
import os
import secrets
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import httpx
from ci_quality import EXPECTED, require
from demo_compose import predict
from demo_governance import available_port
from demo_k8s import until
from demo_serving import wait_status

from mlguard.governance.evaluator import REQUIRED_GATES
from mlguard.provenance import COMMITTED_SOURCE, valid_committed_evidence


def docker(*args, **kwargs):
    return subprocess.check_output(
        ["docker", *args], text=True, encoding="utf-8", timeout=240, **kwargs
    ).strip()


def image_evidence(image: str, revision: str) -> dict:
    inspected = json.loads(docker("image", "inspect", image))[0]
    require(
        inspected["Config"]["Labels"]["org.opencontainers.image.revision"] == revision,
        "OCI revision mismatch",
    )
    runtime = json.loads(
        docker(
            "run",
            "--rm",
            "--network",
            "none",
            "--entrypoint",
            "python",
            image,
            "-c",
            "import json, platform; from importlib.metadata import version;"
            " from mlguard.provenance import collect_build_provenance;"
            " print(json.dumps(dict(provenance=collect_build_provenance(),"
            " python=platform.python_version(), versions={name: version(name) for name in"
            " ('mlguard', 'mlflow', 'scikit-learn', 'skops', 'fastapi', 'numpy')})))",
        )
    )
    provenance = runtime["provenance"]
    context = provenance.get("image_build")
    tree = subprocess.check_output(
        ["git", "rev-parse", f"{revision}^{{tree}}"], text=True
    ).strip()
    require(
        provenance.get("source_provenance") == COMMITTED_SOURCE
        and provenance.get("git_commit_sha") == revision
        and provenance.get("git_dirty") is False
        and valid_committed_evidence(context, revision, provenance.get("git_branch"))
        and context["tree"] == tree,
        "Committed-source evidence did not match tested Git tree",
    )
    return {
        "id": inspected["Id"],
        "platform": f"{inspected['Os']}/{inspected['Architecture']}",
        **runtime,
    }


def smoke(image: str, report: dict, secret: Path) -> None:
    project = "mlguard-ci-" + uuid4().hex
    ports = set()
    while len(ports) < 4:
        ports.add(available_port())
    api_port, tracking_port, prom_port, graf_port = sorted(ports)
    password = secrets.token_urlsafe(32)
    secret.write_text(password, encoding="utf-8")
    env = {
        **os.environ,
        "MLGUARD_IMAGE": image,
        "MLGUARD_GRAFANA_PASSWORD_FILE": str(secret.resolve()),
        "MLGUARD_API_PORT": str(api_port),
        "MLFLOW_PORT": str(tracking_port),
        "MLGUARD_PROMETHEUS_PORT": str(prom_port),
        "MLGUARD_GRAFANA_PORT": str(graf_port),
    }
    prefix = (
        "compose",
        "-p",
        project,
        "-f",
        "compose.yaml",
        "-f",
        "compose.monitoring.yaml",
    )

    def compose(*args):
        return docker(*prefix, *args, env=env)

    def client(port, **kwargs):
        return httpx.Client(
            base_url=f"http://127.0.0.1:{port}", timeout=5, trust_env=False, **kwargs
        )

    def query(http, path, expr):
        try:
            response = http.get(path, params={"query": expr})
            return response.json()["data"]["result"] if response.is_success else []
        except httpx.TransportError:
            return []

    report["project"] = project
    phase = "startup"
    try:
        compose(
            "up",
            "-d",
            "--no-build",
            "--pull",
            "missing",
            "api",
            "mlflow",
            "prometheus",
            "grafana",
        )
        for service in ("api", "mlflow"):
            container = compose("ps", "-q", service)
            require(
                docker("inspect", "--format", "{{.Image}}", container)
                == report["image"]["id"],
                f"{service} image identity mismatch",
            )
        with (
            client(api_port) as api,
            client(tracking_port) as tracking,
            client(prom_port) as prom,
            client(graf_port, auth=("admin", password)) as graf,
        ):
            wait_status(api, "/health", 200)
            wait_status(api, "/ready", 503)

            def tracking_ready():
                try:
                    return tracking.get("/health").status_code == 200
                except httpx.TransportError:
                    return False

            until(tracking_ready, "MLflow health unavailable", seconds=120)
            prom_path = "/api/v1/query"
            until(
                lambda: query(prom, prom_path, "mlguard_admission_state == 0"),
                "No pre-bootstrap scrape",
                seconds=90,
            )
            report["initial"] = {"liveness": 200, "readiness": 503, "scraped": True}
            phase = "bootstrap"
            operator = ("run", "--rm", "--no-deps", "--pull", "never")
            compose(
                *operator,
                "--entrypoint",
                "python",
                "operator",
                "scripts/bootstrap_champion.py",
                "--initialize",
                "--actor",
                "ci-smoke",
                "--reason",
                "Initialize disposable CI registry",
            )
            audit = json.loads(compose(*operator, "operator", "audit"))
            decision = next(
                event["decision"] for event in audit if event["type"] == "evaluation"
            )
            gates = {key: value["status"] for key, value in decision["gates"].items()}
            require(
                decision["status"] == "ELIGIBLE"
                and gates == dict.fromkeys(REQUIRED_GATES, "PASS")
                and decision["policy_fingerprint"] == EXPECTED["governance"],
                "Bootstrap governance evidence failed",
            )
            lifecycle = [
                event
                for event in audit
                if event["type"] in {"approval", "promotion", "rollback"}
            ]
            require(
                [
                    (event["type"], event["outcome"], event["version"])
                    for event in lifecycle
                ]
                == [("approval", "SUCCESS", "1"), ("promotion", "SUCCESS", "1")],
                "Unexpected governance mutations",
            )
            metadata = json.loads(
                compose(
                    *operator,
                    "--entrypoint",
                    "python",
                    "operator",
                    "-c",
                    "from pathlib import Path; print(next(Path('/state/training').glob('*/model_metadata.json')).read_text())",
                )
            )
            provenance = report["image"]["provenance"]
            require(
                all(
                    metadata.get(key) == provenance[key]
                    for key in (
                        "git_commit_sha",
                        "git_dirty",
                        "source_provenance",
                        "image_build",
                    )
                ),
                "Training provenance differs from tested image",
            )
            phase = "inference"
            wait_status(api, "/ready", 200)
            info = wait_status(api, "/model/info", 200, version="1")
            require(
                info["artifact_digest"] == decision["artifact"]["sha256"]
                and info["mlflow_run_id"] == decision["artifact"]["run_id"]
                and info["policy_fingerprint"] == decision["policy_fingerprint"],
                "Serving artifact identity mismatch",
            )
            predict(api)
            predict(api, batch=True)
            require(
                api.post("/predict", json={}).status_code == 422,
                "Invalid input accepted",
            )
            require(
                api.get("/metrics").status_code == 200, "Metrics endpoint unavailable"
            )
            phase = "monitoring"
            until(
                lambda: query(
                    prom, prom_path, "mlguard_drift_reference_available == 1"
                ),
                "Drift reference telemetry missing",
                seconds=90,
            )
            observations = "sum(mlguard_inference_observations_total) == 3"
            until(
                lambda: query(prom, prom_path, observations),
                "Inference metrics mismatch",
                seconds=90,
            )
            dashboards = []
            for name in ("api", "governance", "runtime", "drift"):
                uid = f"mlguard-{name}"
                until(
                    lambda: graf.get(f"/api/dashboards/uid/{uid}").is_success,
                    f"Dashboard missing: {uid}",
                    seconds=60,
                )
                dashboards.append(uid)
            until(
                lambda: query(
                    graf,
                    "/api/datasources/proxy/uid/mlguard-prometheus/api/v1/query",
                    observations,
                ),
                "Grafana live query failed",
                seconds=90,
            )
            report.update(
                gates=gates,
                champion="1",
                artifact_digest=info["artifact_digest"],
                policy=decision["policy_fingerprint"],
                observations=3,
                invalid_status=422,
                dashboards=dashboards,
                live_datasource=True,
                reference_available=True,
            )
            phase = "complete"
    finally:
        report["phase"] = phase
        try:
            report["service_states"] = [
                {key: service.get(key) for key in ("Service", "State", "Health")}
                for line in compose("ps", "-a", "--format", "json").splitlines()
                if line.strip()
                for service in [json.loads(line)]
            ]
        finally:
            compose("down", "--volumes", "--remove-orphans")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--image-only", action="store_true")
    args = parser.parse_args()
    report = {"revision": args.revision}
    try:
        report["image"] = image_evidence(args.image, args.revision)
        if not args.image_only:
            with TemporaryDirectory() as temp:
                smoke(args.image, report, Path(temp) / "grafana-password")
    finally:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
