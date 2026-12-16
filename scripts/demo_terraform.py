"""Exercise Terraform and Compose in two fresh, uniquely named local environments."""

import argparse
import json
import os
import secrets
import subprocess
from contextlib import ExitStack
from uuid import uuid4

import httpx
from demo_compose import predict
from demo_governance import available_port
from demo_k8s import until
from demo_serving import wait_status
from provision_local import ROOT, Foundation, run

from mlguard.governance.evaluator import REQUIRED_GATES

POLICY = "1b7d36a8a67f243c4f700b127173f2637b587c2e248828908dc0f012a7c2528c"
EVIDENCE = """
import json, os
from pathlib import Path
from mlguard.governance.audit import EvidenceReader
from mlguard.tracking.client import EXPERIMENT, local_client
from mlguard.tracking.registry import ALIAS, MODEL
root = Path('/state/training')
meta = sorted(root.glob('*/model_metadata.json'))
audit = EvidenceReader(Path('/state/governance/audit.sqlite')).snapshot()
events = audit.history()
client = local_client(os.environ["MLFLOW_TRACKING_URI"])
champion = client.get_model_version_by_alias(MODEL, ALIAS)
experiment = client.get_experiment_by_name(EXPERIMENT)
print(json.dumps({
    'events': events,
    'metadata': [json.loads(p.read_text()) for p in meta],
    'champion': [champion.version, champion.run_id, champion.source],
    'run_ids': sorted(run.info.run_id for run in client.search_runs([experiment.experiment_id])),
}))
"""


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def provision(foundation, report, *, monitoring=False, disposable=False):
    with foundation.locked():
        foundation.init(monitoring, disposable)
        report["initial_plan"] = foundation.plan(False)
        require(report["initial_plan"] == 2, "Fresh plan must contain creates")
        planned = json.loads(
            foundation.tf("show", "-json", foundation.plan_file).stdout
        )
        report["initial_actions"] = {
            r["address"]: r["change"]["actions"] for r in planned["resource_changes"]
        }
        report["resources"] = foundation.apply(False)
        report["initial_apply"] = 0
        report["outputs"] = json.loads(foundation.tf("output", "-json").stdout)
        report["initial_no_change_plan"] = foundation.plan(False)
        require(
            report["initial_no_change_plan"] == 0, "Initial apply is not idempotent"
        )


def application(foundation, image, report, *, monitoring, image_revision):
    with foundation.locked():
        foundation.export()
    project = foundation.names["network"]
    env_file = foundation.directory / "compose.env"
    password_path = foundation.directory / "grafana-password"
    password = secrets.token_urlsafe(32)
    services = ["mlflow", "api", *(["prometheus", "grafana"] if monitoring else [])]
    files = ["compose.yaml", "compose.terraform.yaml"]
    if monitoring:
        files += ["compose.monitoring.yaml", "compose.terraform.monitoring.yaml"]
        password_path.write_text(password, encoding="utf-8")
    ports = {}
    for name in services:
        while (port := available_port()) in ports.values():
            continue
        ports[name] = port
    variables = {
        "api": "MLGUARD_API_PORT",
        "mlflow": "MLFLOW_PORT",
        "prometheus": "MLGUARD_PROMETHEUS_PORT",
        "grafana": "MLGUARD_GRAFANA_PORT",
    }
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("MLGUARD_TF_", "COMPOSE_"))
    }
    env.update({variables[name]: str(port) for name, port in ports.items()})
    env.update(MLGUARD_IMAGE=image, MLGUARD_GRAFANA_PASSWORD_FILE=str(password_path))
    docker = ["docker", "--host", foundation.connection["endpoint"]]
    compose_base = [*docker, "compose", "-p", project, "--env-file", env_file]
    for file in files:
        compose_base.extend(["-f", file])

    def compose(*args):
        return run([*compose_base, *args], env=env).stdout

    def evidence():
        response = compose(
            "run",
            "--rm",
            "-T",
            "--no-deps",
            "--entrypoint",
            "python",
            "operator",
            "-c",
            EVIDENCE,
        )
        return json.loads(response.splitlines()[-1])

    def get(client, path, **kwargs):
        try:
            response = client.get(path, **kwargs)
            return response.json() if response.is_success else None
        except (httpx.TransportError, ValueError):
            return None

    def container_contract():
        discovered = {}
        for name in services:
            container = compose("ps", "-q", name).strip()
            info = json.loads(run([*docker, "inspect", container]).stdout)[0]
            network = info["NetworkSettings"]["Networks"][foundation.names["network"]]
            require(
                network["NetworkID"] == report["resources"]["network"],
                "Network ID mismatch",
            )
            expected_mounts = {
                "mlflow": {"tracking": ("/state/tracking", True)},
                "api": {
                    "governance": ("/state/governance", False),
                    "drift": ("/state/drift", True),
                },
                "prometheus": {"metrics": ("/prometheus", True)},
                "grafana": {},
            }[name]
            mounts = {m["Destination"]: m for m in info["Mounts"]}
            for role, (destination, writable) in expected_mounts.items():
                require(
                    mounts[destination]["Name"] == foundation.names[role]
                    and mounts[destination]["RW"] is writable,
                    "Volume contract mismatch",
                )
            if name in ("api", "mlflow"):
                require(info["Image"] == image_info["Id"], "Running image ID mismatch")
            discovered[name] = {
                "container": container,
                "image": info["Image"],
                "network": network["NetworkID"],
                "mounts": list(expected_mounts),
            }
        return discovered

    image_info = json.loads(run([*docker, "image", "inspect", image]).stdout)[0]
    revision = image_info["Config"]["Labels"]["org.opencontainers.image.revision"]
    require(revision == image_revision, "Application image OCI revision mismatch")
    report["image"] = {"tag": image, "id": image_info["Id"], "revision": revision}
    report["terraform_checkout"] = {
        "head": run(["git", "rev-parse", "HEAD"]).stdout.strip(),
        "status": run(["git", "status", "--short"]).stdout.splitlines(),
    }
    config = json.loads(compose("--profile", "operator", "config", "--format", "json"))
    require(
        config["networks"]
        in (
            {"local": {"name": project, "external": True}},
            {"local": {"name": project, "external": True, "ipam": {}}},
        ),
        "Merged Compose configuration owns an unexpected network",
    )
    require(
        config["volumes"]
        == {
            role: {"name": name, "external": True}
            for role, name in foundation.names.items()
            if role != "network"
        },
        "Merged Compose configuration contains non-external or unexpected volumes",
    )
    report["external_config"] = {
        "networks": config["networks"],
        "volumes": config["volumes"],
    }
    try:
        compose("up", "-d", "--no-build", *services)
        with ExitStack() as stack:
            clients = {
                service: stack.enter_context(
                    httpx.Client(
                        base_url=f"http://127.0.0.1:{port}",
                        timeout=5,
                        trust_env=False,
                        auth=("admin", password) if service == "grafana" else None,
                    )
                )
                for service, port in ports.items()
            }
            api = clients["api"]
            until(lambda: get(api, "/health"), "API liveness", seconds=240)
            report["before_bootstrap"] = {"health": 200, "ready": 503}
            wait_status(api, "/ready", 503)
            report["running"] = container_contract()
            compose(
                "run",
                "--rm",
                "-T",
                "--entrypoint",
                "python",
                "operator",
                "/app/scripts/bootstrap_champion.py",
                "--initialize",
                "--actor",
                "terraform-demo",
                "--reason",
                "Explicit bootstrap in isolated Terraform demo",
            )
            wait_status(api, "/ready", 200)
            initial = evidence()
            decision = next(
                event["decision"]
                for event in initial["events"]
                if event["type"] == "evaluation"
            )
            gates = {name: item["status"] for name, item in decision["gates"].items()}
            require(
                set(gates) == set(REQUIRED_GATES)
                and set(gates.values()) == {"PASS"}
                and decision["policy_fingerprint"] == POLICY,
                "Bootstrap governance gates failed",
            )
            metadata = initial["metadata"][0]
            require(
                metadata["git_commit_sha"] == revision
                and metadata["git_dirty"] is False
                and metadata["source_provenance"] == "verified_committed_source",
                "Training provenance mismatch",
            )
            # Serving declares reference availability only after verifying the sealed bundle.
            until(
                lambda: (
                    "mlguard_drift_reference_available 1.0" in api.get("/metrics").text
                ),
                "Verified reference unavailable",
            )
            report["governance"] = {
                "gates": gates,
                "decision_id": decision["decision_id"],
                "commit": revision,
                "dirty": False,
                "reference_available": True,
                "audit_events": len(initial["events"]),
            }
            report["single"] = predict(api)
            report["batch"] = predict(api, batch=True)
            if monitoring:
                prom, graf = clients["prometheus"], clients["grafana"]

                def query():
                    return get(
                        prom,
                        "/api/v1/query",
                        params={"query": 'up{job="mlguard"} == 1'},
                    )

                report["prometheus"] = until(
                    lambda: (query() or {}).get("data", {}).get("result"),
                    "Prometheus scrape unavailable",
                )
                report["dashboards"] = [
                    until(
                        lambda: get(graf, f"/api/dashboards/uid/{uid}"),
                        f"Dashboard {uid} missing",
                    )["dashboard"]["uid"]
                    for uid in (
                        "mlguard-api",
                        "mlguard-governance",
                        "mlguard-runtime",
                        "mlguard-drift",
                    )
                ]
            compose("up", "-d", "--no-build", *services)
            require(
                container_contract() == report["running"],
                "Repeated up replaced resources",
            )
            compose("up", "-d", "--no-build", "--force-recreate", *services)
            wait_status(api, "/ready", 200)
            report["recreated"] = container_contract()
            require(
                all(
                    report["running"][name]["container"]
                    != report["recreated"][name]["container"]
                    for name in services
                ),
                "Containers were not recreated",
            )
            require(
                evidence() == initial, "Audit, training or champion evidence changed"
            )
            report["restored"] = predict(api)
            require(
                foundation.inventory(foundation.state(), complete=True)
                == report["resources"],
                "Terraform resource identities changed",
            )
            report["application_no_change_plan"] = foundation.plan(False)
            require(
                report["application_no_change_plan"] == 0,
                "Application caused infrastructure drift",
            )
    finally:
        try:
            compose("down")
        finally:
            password_path.unlink(missing_ok=True)


def disposable_demo(foundation, report):
    provision(foundation, report, disposable=True)
    before = report["resources"]
    require(
        not foundation.docker(
            "ps", "-aq", "--filter", f"network={foundation.names['network']}"
        ).strip(),
        "Disposable network has attached containers",
    )
    foundation.docker("network", "rm", before["network"])
    with foundation.locked():
        report["drift_plan"] = foundation.plan(False)
        document = json.loads(
            foundation.tf("show", "-json", foundation.plan_file).stdout
        )
        changes = [
            r
            for r in document["resource_changes"]
            if r["change"]["actions"] != ["no-op"]
        ]
        require(
            report["drift_plan"] == 2
            and len(changes) == 1
            and changes[0]["address"] == "module.foundation.docker_network.local"
            and changes[0]["change"]["actions"] == ["create"],
            "Unexpected drift repair plan",
        )
        report["repaired"] = foundation.apply(False)
        require(
            report["repaired"]["network"] != before["network"]
            and all(
                report["repaired"][role] == name
                for role, name in before.items()
                if role != "network"
            ),
            "Drift repair changed unexpected resource identities",
        )
        report["repaired_no_change_plan"] = foundation.plan(False)
        require(
            report["repaired_no_change_plan"] == 0, "Repaired state is not idempotent"
        )
        report["destroy_plan"] = foundation.plan(True)
        require(report["destroy_plan"] == 2, "Expected a destroy plan")
        foundation.apply(True)
        report["destroy_apply"] = 0
        report["destroyed_inventory"] = list(foundation.state())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--image-revision", required=True)
    runtime = parser.add_mutually_exclusive_group()
    runtime.add_argument("--terraform", default="terraform")
    runtime.add_argument("--terraform-image")
    parser.add_argument("--no-monitoring", action="store_true")
    parser.add_argument("--skip-disposable", action="store_true")
    parser.add_argument("--apply-isolated", action="store_true", required=True)
    options = parser.parse_args()
    token = uuid4().hex[:10]
    app = Foundation(f"app-{token}", options.terraform, options.terraform_image)
    disposable = Foundation(
        f"scratch-{token}", options.terraform, options.terraform_image
    )
    report = {"application": {}, "disposable": {}}
    path = ROOT / f".mlguard/terraform/demo-{token}.json"
    try:
        if not options.skip_disposable:
            disposable_demo(disposable, report["disposable"])
        provision(app, report["application"], monitoring=not options.no_monitoring)
        application(
            app,
            options.image,
            report["application"],
            monitoring=not options.no_monitoring,
            image_revision=options.image_revision,
        )
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        report["error"] = str(error)
        raise
    finally:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
