"""Start a persistent local MLflow server from the current Python environment."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def server_command(port: int) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "mlflow",
        "server",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--workers",
        "1",
        "--backend-store-uri",
        "sqlite:///tracking.sqlite",
        "--registry-store-uri",
        "sqlite:///tracking.sqlite",
        "--serve-artifacts",
        "--artifacts-destination",
        "./tracked-artifacts",
    ]
    if os.name == "nt":
        command.append("--waitress-opts=--threads=4")
    else:
        command.append("--gunicorn-opts=--threads=4")
    return command


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, default=Path(".mlguard"))
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    args.state_dir.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "MLFLOW_DISABLE_TELEMETRY": "true",
        "MLFLOW_SERVER_ENABLE_JOB_EXECUTION": "false",
    }
    try:
        return subprocess.call(server_command(args.port), cwd=args.state_dir, env=env)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
