import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts.ci_quality import EXPECTED, check_policies

ROOT = Path(__file__).resolve().parents[1]


def test_policy_gate_checks_canonical_fingerprints():
    assert check_policies(EXPECTED) == EXPECTED
    with pytest.raises(RuntimeError, match="fingerprints changed"):
        check_policies({**EXPECTED, "governance": "0" * 64})


def load_workflow():
    path = ROOT / ".github/workflows/ci.yml"
    if not path.is_file():
        pytest.skip(
            "GitHub workflow sources are outside the allowlisted Docker context"
        )
    return yaml.load(
        path.read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )


def test_workflow_limits_publishing_and_fails_closed():
    workflow = load_workflow()
    assert set(workflow["on"]) == {"pull_request", "push", "workflow_dispatch"}
    assert workflow["on"]["pull_request"]["branches"] == ["main"]
    assert "edited" in workflow["on"]["pull_request"]["types"]
    assert workflow["permissions"] == {"contents": "read"}
    assert "paths" not in workflow["on"]["push"]
    jobs = workflow["jobs"]
    assert set(jobs["gate"]["needs"]) == {
        "python",
        "quality",
        "infrastructure",
        "smoke",
    }
    assert jobs["gate"]["if"] == "always()"
    assert jobs["publish"]["needs"] == "gate"
    for restriction in (
        "github.event_name == 'workflow_dispatch'",
        "github.ref == 'refs/heads/main'",
        "inputs.publish == true",
        "inputs.integrated_acceptance != true",
        "needs.gate.result == 'success'",
    ):
        assert restriction in jobs["publish"]["if"]
    for identifier, job in jobs.items():
        if identifier == "publish":
            assert job["permissions"] == {"contents": "read", "packages": "write"}
        elif identifier == "delivered-staging":
            assert job["permissions"] == {"contents": "read", "packages": "read"}
            assert job["needs"] == "publish"
            assert "needs.publish.result == 'success'" in job["if"]
        elif identifier == "integrated-acceptance":
            assert job["permissions"] == {"contents": "read", "packages": "read"}
            assert job["needs"] == "gate"
            assert job["uses"] == "./.github/workflows/integrated-demo.yml"
            assert job["with"]["authorize_recovery"] == "true"
            assert "inputs.publish != true" in job["if"]
            assert "needs.gate.result == 'success'" in job["if"]
            integrated = yaml.load(
                (ROOT / ".github/workflows/integrated-demo.yml").read_text(
                    encoding="utf-8"
                ),
                Loader=yaml.BaseLoader,
            )
            assert set(integrated["on"]) == {"workflow_call"}
            stage = integrated["jobs"]["integrated"]
            assert stage["permissions"] == {"contents": "read", "packages": "read"}
            assert "inputs.authorize_recovery == true" in stage["if"]
        else:
            assert "permissions" not in job
        for step in job.get("steps", []):
            if "uses" in step:
                assert re.fullmatch(r"[\w/-]+@[0-9a-f]{40}", step["uses"])
            if step.get("uses", "").startswith("actions/checkout@"):
                assert step["with"]["persist-credentials"] == "false"
            assert ("GHCR_TOKEN" in step.get("env", {})) == (
                identifier == "publish"
                and step.get("name") == "Push and verify immutable digest"
            )
            if "STAGING_REGISTRY_TOKEN" in step.get("env", {}):
                assert identifier == "delivered-staging"


@pytest.mark.parametrize(
    "quality", ["success", "failure", "skipped", "cancelled", None]
)
def test_aggregate_command_blocks_delivery_on_failed_or_missing_quality(quality):
    jobs = load_workflow()["jobs"]
    required = jobs["gate"]["needs"]
    command = shlex.split(jobs["gate"]["steps"][0]["run"])
    results = {job: {"result": "success"} for job in required if job != "quality"}
    if quality is not None:
        results["quality"] = {"result": quality}
    result = subprocess.run(
        [sys.executable, *command[1:]],
        env={**os.environ, "RESULTS": json.dumps(results)},
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == (0 if quality == "success" else 1), result.stderr
