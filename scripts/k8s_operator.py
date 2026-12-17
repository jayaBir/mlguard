"""Run a single explicit governance operation as a bounded Kubernetes Job."""

import argparse
import json
import subprocess
import time
from uuid import uuid4

import yaml
from deploy_k8s import ROOT, Cluster, pin_image, scope_options, transient_api_error

COMMANDS = {
    "train-candidate",
    "register",
    "evaluate",
    "promote",
    "champion",
    "rollback",
    "audit",
    "models",
    "decision",
    "drift-reference",
    "drift-evaluate",
    "drift-report",
    "performance-evaluate",
    "incident-list",
    "incident-show",
    "recovery-plan",
    "recovery-execute",
    "recovery-verify",
}


def job_spec(
    image: str,
    arguments: list[str],
    *,
    bootstrap: bool = False,
    diagnostic: bool = False,
) -> dict:
    job = yaml.safe_load((ROOT / "k8s/jobs/operator.yaml").read_text(encoding="utf-8"))
    kind = "bootstrap" if bootstrap else "operator"
    job["metadata"]["name"] = f"mlguard-{kind}-{uuid4().hex[:12]}"
    pod = job["spec"]["template"]["spec"]
    if bootstrap:
        pod["containers"][0]["command"] = [
            "python",
            "/app/scripts/bootstrap_champion.py",
        ]
    elif diagnostic:
        pod["containers"][0]["command"] = ["python", "-c"]
    elif not arguments or arguments[0] not in COMMANDS:
        raise ValueError("Supply a supported governance CLI command")
    pin_image(pod, image)
    pod["containers"][0]["args"] = list(arguments)
    return job


def run_job(
    cluster: Cluster,
    image: str,
    arguments: list[str],
    *,
    bootstrap: bool = False,
    diagnostic: bool = False,
) -> tuple[str, str]:
    cluster.verify()
    workload = cluster.get("deployment", "api")
    running_image = workload["spec"]["template"]["spec"]["containers"][0]["image"]
    if image != running_image:
        raise ValueError("The operator must use the deployed API image")
    spec = job_spec(image, arguments, bootstrap=bootstrap, diagnostic=diagnostic)
    name = spec["metadata"]["name"]
    try:
        cluster.run("create", "-f", "-", data=yaml.safe_dump(spec))
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        if not transient_api_error(exc):
            raise
        # A timed-out create may already have reached the API server.
        try:
            cluster.get("job", name)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            raise RuntimeError(
                f"Could not confirm creation of Job {name}. Inspect its status before retrying."
            ) from exc
    return name, wait_job(cluster, name)


def wait_job(cluster: Cluster, name: str) -> str:
    """Poll an existing Job through transient API errors without resubmitting it."""
    deadline = time.monotonic() + 510
    while time.monotonic() < deadline:
        try:
            status = cluster.get("job", name).get("status", {})
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            if not transient_api_error(exc):
                raise
            time.sleep(2)
            continue
        settled = next(
            (
                c["type"]
                for c in status.get("conditions", [])
                if c["status"] == "True" and c["type"] in {"Complete", "Failed"}
            ),
            None,
        )
        if settled:
            try:
                logs = cluster.run("logs", "job/" + name, "-c", "operator")
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                if not transient_api_error(exc):
                    raise
                time.sleep(2)
                continue
            if settled == "Failed":
                raise RuntimeError(f"Job {name} failed:\n{logs}")
            return logs
        time.sleep(2)
    raise TimeoutError(
        f"Job {name} did not finish. Inspect its retained Pods and logs."
    )


def result(logs: str):
    """Extract the CLI's final JSON result from combined Kubernetes logs."""
    decoder = json.JSONDecoder()
    lines = logs.splitlines()
    for index in range(len(lines) - 1, -1, -1):
        if lines[index].startswith(("{", "[")):
            try:
                payload, _ = decoder.raw_decode("\n".join(lines[index:]))
            except ValueError:
                continue
            return payload
    raise ValueError("Job did not emit a JSON result")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    scope_options(parser)
    parser.add_argument("command", choices=sorted(COMMANDS | {"bootstrap"}))
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    try:
        bootstrap = args.command == "bootstrap"
        passed = args.arguments
        if passed and passed[0] == "--":
            passed = passed[1:]
        _, logs = run_job(
            Cluster(args.context, args.namespace),
            args.image,
            ["--initialize", *passed] if bootstrap else [args.command, *passed],
            bootstrap=bootstrap,
        )
        print(logs, end="")
    except subprocess.CalledProcessError as exc:
        parser.exit(exc.returncode, (exc.stderr or str(exc)) + "\n")


if __name__ == "__main__":
    main()
