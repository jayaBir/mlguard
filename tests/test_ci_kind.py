import importlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def staging(monkeypatch):
    pytest.importorskip("httpx")
    pytest.importorskip("mlflow")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("ci_kind")


def test_staging_refuses_unscoped_cluster(staging, tmp_path):
    with pytest.raises(RuntimeError, match="Invalid staging name"):
        staging.StagingCluster("minikube", tmp_path / "config")
    cluster = staging.StagingCluster("mlguard-ci-0123456789abcdef", tmp_path / "config")
    assert cluster.command("get", "pods")[:7] == [
        "kubectl",
        "--kubeconfig",
        str(tmp_path / "config"),
        "--context",
        "kind-mlguard-ci-0123456789abcdef",
        "--namespace",
        "mlguard",
    ]


@pytest.mark.parametrize("remote", [False, True])
def test_staging_pins_workload_and_init_images(staging, remote):
    spec = {
        "containers": [{"name": "api"}],
        "initContainers": [{"name": "permissions"}],
    }
    image = (
        f"ghcr.io/jayabir/mlguard@sha256:{'a' * 64}"
        if remote
        else "mlguard-ci:sha-test"
    )
    staging.configure_pod(spec, image, remote)
    for container in [*spec["containers"], *spec["initContainers"]]:
        assert container["image"] == image
        assert container["imagePullPolicy"] == ("IfNotPresent" if remote else "Never")
    assert ("imagePullSecrets" in spec) is remote
