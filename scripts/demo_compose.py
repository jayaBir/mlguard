"""Verify an isolated Compose deployment and persistence without deleting volumes."""

import argparse
import json
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import httpx
from build_images import image_dirty, source_state
from demo_governance import available_port
from demo_serving import require, wait_status

from mlguard.data.ingestion import FEATURE_NAMES


def predict(http: httpx.Client) -> dict:
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        response = http.post("/predict", json=dict.fromkeys(FEATURE_NAMES, 0.0))
        if response.status_code == 200:
            prediction = response.json()
            require(prediction["model_version"] == "1", "Unexpected prediction version")
            return prediction
        require(response.status_code == 503, f"Prediction failed: {response.text}")
        time.sleep(0.25)
    raise RuntimeError("Prediction did not become ready")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--remove-volumes",
        action="store_true",
        help="Delete this new demo's state afterwards",
    )
    parser.add_argument(
        "--image", help="Use an already built MLGuard image from this checkout"
    )
    args = parser.parse_args()
    project = "mlguard-p3-" + uuid4().hex[:10]
    directory = Path(".mlguard/compose-demos") / project
    directory.mkdir(parents=True)
    api_port, mlflow_port = available_port(), available_port()
    while mlflow_port == api_port:
        mlflow_port = available_port()
    image = args.image or project + ":runtime"
    sha, branch, status = source_state()
    env = {
        **os.environ,
        "MLGUARD_API_PORT": str(api_port),
        "MLFLOW_PORT": str(mlflow_port),
        "MLGUARD_IMAGE": image,
        "SOURCE_COMMIT": sha,
        "SOURCE_BRANCH": branch,
        "SOURCE_DIRTY": image_dirty(status),
        "IMAGE_CREATED": datetime.now(UTC).isoformat(),
    }
    summary = {"project": project, "image": image, "source": env["SOURCE_COMMIT"]}

    def compose(*parts: str, capture: bool = False) -> str:
        result = subprocess.run(
            ["docker", "compose", "-p", project, *parts],
            env=env,
            check=True,
            text=True,
            encoding="utf-8",
            capture_output=capture,
        )
        return result.stdout.strip() if capture else ""

    def run_operator(*parts: str) -> str:
        return compose("run", "--rm", "--no-deps", "operator", *parts, capture=True)

    def launch(*options: str) -> None:
        compose(
            "up",
            "-d",
            "--no-build",
            "--wait",
            "--wait-timeout",
            "180",
            *options,
            "mlflow",
            "api",
        )

    active = False
    try:
        compose("config", "--quiet")
        if args.image is None:
            compose("build", "mlflow")
        summary["image_info"] = json.loads(
            subprocess.check_output(
                ["docker", "image", "inspect", image],
                text=True,
                encoding="utf-8",
            )
        )[0]
        active = True
        launch()
        with httpx.Client(
            base_url=f"http://127.0.0.1:{api_port}", timeout=6, trust_env=False
        ) as http:
            wait_status(http, "/health", 200)
            wait_status(http, "/ready", 503)
            runtime_check = compose(
                "exec",
                "-T",
                "api",
                "python",
                "-c",
                "import os,socket; assert os.getuid()!=0; socket.getaddrinfo('mlflow',5000); "
                "assert os.statvfs('/state/governance').f_flag & os.ST_RDONLY; print(os.getuid())",
                capture=True,
            )
            summary["api_uid"] = int(runtime_check)
            compose(
                "run",
                "--rm",
                "--no-deps",
                "--entrypoint",
                "python",
                "operator",
                "scripts/bootstrap_champion.py",
                "--initialize",
                "--actor",
                "compose-demo",
                "--reason",
                "Initialize isolated demonstration",
            )
            info = wait_status(http, "/model/info", 200, version="1")
            summary.update(prediction=predict(http), model=info)
            metadata = json.loads(
                compose(
                    "run",
                    "--rm",
                    "--no-deps",
                    "--entrypoint",
                    "python",
                    "operator",
                    "-c",
                    "from pathlib import Path; print(next(Path('/state/training').glob('*/model_metadata.json')).read_text())",
                    capture=True,
                )
            )
            require(
                metadata["git_commit_sha"] == env["SOURCE_COMMIT"]
                and metadata["git_branch"] == env["SOURCE_BRANCH"]
                and metadata["git_dirty"]
                is (True if env["SOURCE_DIRTY"] == "true" else None)
                and metadata["source_provenance"] == "operator_supplied_image_build",
                "Training provenance does not match the build context",
            )
            summary["container_provenance"] = {
                key: metadata[key]
                for key in (
                    "git_commit_sha",
                    "git_branch",
                    "git_dirty",
                    "source_provenance",
                    "image_build",
                )
            }
            before_models = json.loads(run_operator("models"))
            before_audit = json.loads(run_operator("audit"))
            summary["services"] = compose("ps", "--format", "json", capture=True)
            launch("--force-recreate")
            after_info = wait_status(http, "/model/info", 200, version="1")
            require(
                info["artifact_digest"] == after_info["artifact_digest"],
                "Artifact changed across recreation",
            )
            require(
                before_models == json.loads(run_operator("models")),
                "Registry changed across recreation",
            )
            require(
                before_audit == json.loads(run_operator("audit")),
                "Audit changed across recreation",
            )
            summary["prediction_after_recreation"] = predict(http)
            summary.update(
                recreated=True,
                audit_events=len(before_audit),
                volumes_removed=args.remove_volumes,
            )
    finally:
        if active:
            try:
                summary["logs"] = compose("logs", "--tail", "50", capture=True)
            finally:
                compose("down", *(["--volumes"] if args.remove_volumes else []))
        (directory / "report.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
    print(
        json.dumps(
            {"project": project, "report": str(directory.resolve() / "report.json")}
        )
    )


if __name__ == "__main__":
    main()
