"""Validate the rendered Kubernetes workload contracts without a cluster."""

import json
import subprocess
from pathlib import Path

import yaml


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(overlay):
    rendered = subprocess.check_output(
        ["kubectl", "kustomize", f"k8s/overlays/{overlay}"],
        text=True,
        encoding="utf-8",
        timeout=45,
    )
    items = list(yaml.safe_load_all(rendered))
    definitions = {(item["kind"], item["metadata"]["name"]): item for item in items}
    require(len(definitions) == len(items), "Duplicate rendered object")
    require(("Namespace", "mlguard") in definitions, "Wrong namespace")
    require(
        all(
            item["metadata"].get("namespace") == "mlguard"
            for item in items
            if item["kind"] != "Namespace"
        ),
        "Object escaped the MLGuard namespace",
    )
    claims = {"mlguard-tracking", "mlguard-governance", "mlguard-training"}
    workloads = [("Deployment", "api"), ("StatefulSet", "mlflow")]
    if overlay == "observed":
        claims.add("prometheus-metrics")
        workloads.extend([("Deployment", "prometheus"), ("Deployment", "grafana")])
    require(
        claims
        == {name for kind, name in definitions if kind == "PersistentVolumeClaim"},
        "Unexpected persistent storage contract",
    )
    for kind, name in workloads:
        pod = definitions[kind, name]["spec"]["template"]["spec"]
        require(pod["automountServiceAccountToken"] is False, f"{name} mounts token")
        security = pod["containers"][0]["securityContext"]
        require(
            security["allowPrivilegeEscalation"] is False, f"{name} allows escalation"
        )
    api = definitions["Deployment", "api"]["spec"]["template"]["spec"]["containers"][0]
    require(
        api["readinessProbe"]["httpGet"]["path"] == "/ready",
        "Inference readiness missing",
    )
    require(
        any(
            mount["name"] == "governance" and mount.get("readOnly") is True
            for mount in api["volumeMounts"]
        ),
        "API governance volume is writable",
    )
    require(
        not definitions["Service", "api"]["spec"].get("publishNotReadyAddresses"),
        "Inference Service advertises unready Pods",
    )
    require(
        ("ServiceAccount", "mlguard-operator") in definitions,
        "Missing operator identity",
    )
    if overlay == "observed":
        require(
            definitions["Service", "api-metrics"]["spec"]["publishNotReadyAddresses"],
            "Metrics cannot discover unready Pods",
        )
        board = next(
            item["data"]
            for (kind, name), item in definitions.items()
            if kind == "ConfigMap" and name.startswith("grafana-dashboards-")
        )
        require(
            {json.loads(value)["uid"] for value in board.values()}
            == {
                f"mlguard-{name}" for name in ("api", "governance", "runtime", "drift")
            },
            "Provisioned dashboards mismatch",
        )
        for prefix, key, field, expected in (
            (
                "grafana-datasource-",
                "prometheus.yml",
                "datasources",
                "mlguard-prometheus",
            ),
            (
                "grafana-provider-",
                "mlguard.yml",
                "providers",
                "/var/lib/grafana/dashboards",
            ),
        ):
            config = next(
                item["data"][key]
                for (kind, name), item in definitions.items()
                if kind == "ConfigMap" and name.startswith(prefix)
            )
            entry = yaml.safe_load(config)[field][0]
            actual = (
                entry["uid"] if field == "datasources" else entry["options"]["path"]
            )
            require(actual == expected, f"Incorrect Grafana provisioning: {field}")
    print(f"{overlay}: verified {len(items)} manifests, {len(claims)} PVCs")


def main():
    for overlay in ("local", "observed"):
        validate(overlay)
    job = yaml.safe_load(Path("k8s/jobs/operator.yaml").read_text(encoding="utf-8"))
    pod = job["spec"]["template"]["spec"]
    require(
        job["metadata"]["namespace"] == "mlguard"
        and job["spec"]["backoffLimit"] == 0
        and pod["automountServiceAccountToken"] is False
        and pod["serviceAccountName"] == "mlguard-operator",
        "Operator Job contract changed",
    )
    for file, expected in (("recording_rules.yml", 17), ("alert_rules.yml", 9)):
        rules = yaml.safe_load(
            (Path("monitoring/prometheus") / file).read_text(encoding="utf-8")
        )
        require(
            sum(len(group["rules"]) for group in rules["groups"]) == expected,
            f"Unexpected rule count in {file}",
        )


if __name__ == "__main__":
    main()
