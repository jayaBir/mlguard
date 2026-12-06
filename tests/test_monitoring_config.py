import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_grafana_dashboards_use_the_provisioned_datasource():
    grafana = ROOT / "monitoring/grafana"
    source = yaml.safe_load(
        (grafana / "provisioning/datasources/prometheus.yml").read_text()
    )
    uid = source["datasources"][0]["uid"]
    dashboards = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (grafana / "dashboards").glob("*.json")
    ]
    assert {view["uid"] for view in dashboards} == {
        "mlguard-api",
        "mlguard-governance",
        "mlguard-runtime",
        "mlguard-drift",
    }
    for view in dashboards:
        assert all(
            panel["datasource"]["uid"] == uid and panel["targets"][0]["expr"]
            for panel in view["panels"]
        )


def test_observed_overlay_separates_monitoring_and_inference_endpoints():
    if not shutil.which("kubectl"):
        pytest.skip("kubectl is required for observed Kustomize rendering")
    manifests = list(
        yaml.safe_load_all(
            subprocess.check_output(
                ["kubectl", "kustomize", str(ROOT / "k8s/overlays/observed")],
                encoding="utf-8",
                timeout=30,
            )
        )
    )
    definitions = {(item["kind"], item["metadata"]["name"]): item for item in manifests}
    api = definitions["Service", "api"]["spec"]
    metrics = definitions["Service", "api-metrics"]["spec"]
    assert api["selector"] == metrics["selector"]
    assert not api.get("publishNotReadyAddresses")
    assert metrics["publishNotReadyAddresses"] and metrics["clusterIP"] == "None"
    assert not any(item["kind"].endswith("Role") for item in manifests)
    settings = definitions["ConfigMap", "mlguard-settings"]["data"]
    assert settings["OPENBLAS_NUM_THREADS"] == settings["OMP_NUM_THREADS"] == "1"
    for kind, workload in (
        ("Deployment", "api"),
        ("StatefulSet", "mlflow"),
        ("Deployment", "grafana"),
    ):
        runtime = definitions[kind, workload]["spec"]["template"]["spec"]["containers"][
            0
        ]
        startup = runtime["startupProbe"]
        assert startup["periodSeconds"] * startup["failureThreshold"] == 420
        assert startup["httpGet"]["path"]
        assert runtime["livenessProbe"]["httpGet"]["path"]
        if workload == "grafana":
            assert {
                entry.get("value")
                for entry in runtime["env"]
                if entry["name"] == "GF_PLUGINS_PREINSTALL_DISABLED"
            } == {"true"}
    for workload in ("prometheus", "grafana"):
        pod = definitions["Deployment", workload]["spec"]["template"]["spec"]
        assert pod["automountServiceAccountToken"] is False
        assert pod["containers"][0]["resources"]["limits"]["memory"] == "256Mi"
        assert "@sha256:" in pod["containers"][0]["image"]
