import json
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts.provision_local import (
    Foundation,
    check_plan,
    compose_values,
    expected_addresses,
    resource_names,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("environment", ["", "../escape", "A", "a-", "1x", "x" * 25])
def test_environment_rejects_unsafe_names(environment):
    with pytest.raises(ValueError, match="identifier"):
        resource_names(environment, True)


@pytest.mark.parametrize("monitoring", [False, True])
def test_compose_outputs_are_bound_to_inventory(monitoring):
    names = resource_names("qa-2", monitoring)
    assert names["network"] == "mlguard-tf-qa-2"
    assert ("metrics" in names) is monitoring
    live = {**names, "network": "verified-id"}
    outputs = {
        "environment": {"value": "qa-2"},
        "network": {"value": {"name": names["network"], "id": live["network"]}},
        "volumes": {"value": {k: v for k, v in names.items() if k != "network"}},
    }
    assert (
        compose_values(outputs, names, live, "qa-2")["MLGUARD_TF_TRACKING"]
        == "mlguard-tf-qa-2-tracking"
    )
    with pytest.raises(ValueError):
        compose_values(outputs, names, names, "qa-2")
    outputs.pop("network")
    with pytest.raises(ValueError):
        compose_values(outputs, names, live, "qa-2")


@pytest.mark.parametrize("actions", [["delete"], ["delete", "create"], ["update"]])
def test_ordinary_plan_rejects_unexpected_actions(actions):
    names = resource_names("qa", False)
    config = {"environment": "qa"}
    changes = [
        {
            "address": address,
            "mode": "managed",
            "change": {
                "actions": ["create"],
                "after": {"name": names[role]},
            },
        }
        for address, role in expected_addresses(names).items()
    ]
    plan = {"variables": {"environment": {"value": "qa"}}, "resource_changes": changes}
    check_plan(plan, names, config, {})
    changes[0]["change"]["actions"] = actions
    with pytest.raises(ValueError, match="Unexpected action"):
        check_plan(plan, names, config, {})


def test_name_collision_and_cleanup_are_rejected(monkeypatch):
    foundation = Foundation("qa", "terraform")
    foundation.names = resource_names("qa", False)
    foundation.config = {"foundation_id": "abc"}
    name = foundation.names["network"]

    def docker(kind, command, *args):
        if kind == "ps":
            return "attached-container"
        if command == "ls":
            return name if kind == "network" else ""
        return json.dumps(
            [
                {
                    "Name": name,
                    "Id": "id",
                    "Labels": {
                        "org.mlguard.application": "MLGuard",
                        "org.mlguard.managed-by": "Terraform",
                        "org.mlguard.environment": "qa",
                        "org.mlguard.purpose": "network",
                        "org.mlguard.foundation": "abc",
                    },
                }
            ]
        )

    monkeypatch.setattr(foundation, "docker", docker)
    with pytest.raises(ValueError, match="collision"):
        foundation.inventory({})
    owned = {"module.foundation.docker_network.local": {"id": "id"}}
    assert foundation.inventory(owned) == {"network": "id"}
    with pytest.raises(ValueError, match="attached"):
        foundation.inventory(owned, destroy=True)


@pytest.mark.parametrize("monitoring", [False, True])
def test_compose_external_mapping(monkeypatch, tmp_path, monitoring):
    if not shutil.which("docker"):
        pytest.skip("Docker Compose CLI unavailable")
    names = resource_names("qa", monitoring)
    for role, value in names.items():
        monkeypatch.setenv(f"MLGUARD_TF_{role.upper()}", value)
    secret = tmp_path / "grafana-password"
    secret.write_text("test-only", encoding="utf-8")
    monkeypatch.setenv("MLGUARD_GRAFANA_PASSWORD_FILE", str(secret))
    base = ["docker", "compose", "-f", "compose.yaml"]
    monitoring_files = ["-f", "compose.monitoring.yaml"] if monitoring else []
    args = ["--profile", "operator", "config", "--format", "json"]
    overrides = ["-f", "compose.terraform.yaml"]
    if monitoring:
        overrides += ["-f", "compose.terraform.monitoring.yaml"]
    plain = json.loads(
        subprocess.check_output(
            [*base, *monitoring_files, *args],
            cwd=ROOT,
            timeout=30,
        )
    )
    merged = json.loads(
        subprocess.check_output(
            [*base, *monitoring_files, *overrides, *args],
            cwd=ROOT,
            timeout=30,
        )
    )
    assert not plain["networks"]["local"].get("external")
    assert set(merged["networks"]) == {"local"}
    network = dict(merged["networks"]["local"])
    assert not network.pop("ipam", {})
    assert network == {"name": names["network"], "external": True}
    assert merged["volumes"] == {
        role: {"name": name, "external": True}
        for role, name in names.items()
        if role != "network"
    }
    assert merged["services"] == plain["services"]


def test_terraform_generated_files_are_ignored():
    paths = [
        ".mlguard/terraform/a/compose.env",
        "infra/terraform/test.tfstate",
        "infra/terraform/test.tfstate.backup",
        "infra/terraform/test.tfplan",
        "infra/terraform/.terraform/providers/example",
        "infra/terraform/crash.log",
        "infra/terraform/local.tfvars.json",
    ]
    found = subprocess.check_output(
        ["git", "check-ignore", *paths], cwd=ROOT, text=True
    )
    assert found.splitlines() == paths
    locked = subprocess.run(
        [
            "git",
            "check-ignore",
            "infra/terraform/environments/local/.terraform.lock.hcl",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
    )
    assert locked.returncode == 1
