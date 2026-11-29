"""End-to-end request and governance changes through a real local HTTP service."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("httpx")

ROOT = Path(__file__).resolve().parents[1]


def test_isolated_serving_demo(tmp_path):
    scratch = tmp_path / "tmp"
    scratch.mkdir()
    result = subprocess.run(
        [sys.executable, "scripts/demo_serving.py", "--output", str(tmp_path / "demo")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
        env={
            **os.environ,
            "TMP": str(scratch),
            "TEMP": str(scratch),
            "MLFLOW_DISABLE_AGENT_HINT": "1",
            "MLFLOW_DISABLE_TELEMETRY": "true",
        },
    )
    logs = "\n".join(
        file.read_text(encoding="utf-8", errors="replace")[-5000:]
        for file in tmp_path.rglob("*.log")
    )
    assert result.returncode == 0, result.stdout + result.stderr + logs
    summary = json.loads(result.stdout.splitlines()[-1])
    report = json.loads(Path(summary["report"]).read_text(encoding="utf-8"))
    assert report["champion"] == "1"
    assert report["scenarios"] == [
        "fresh_bootstrap",
        "prediction",
        "invalid_input",
        "promotion_refresh",
        "rollback_refresh",
        "unauthorized_alias",
        "mlflow_outage",
        "native_restart_persistence",
    ]
