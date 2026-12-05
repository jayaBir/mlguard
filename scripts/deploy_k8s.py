"""Render and deploy MLGuard to the dedicated local Minikube profile."""

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCOPE = "mlguard"
OBSERVED_PROFILES = frozenset(
    {"mlguard-observed", "mlguard-observed-retry", "mlguard-observed-final"}
)
PROFILES = (
    frozenset(
        {
            "mlguard",
            "mlguard-final",
            "mlguard-final-retry",
            "mlguard-closure",
        }
    )
    | OBSERVED_PROFILES
)
IMAGE = re.compile(r"[a-z0-9][a-z0-9./_-]*:[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


class Cluster:
    def __init__(self, context: str, namespace: str):
        if context not in PROFILES or namespace != SCOPE:
            raise ValueError(
                "Use a dedicated MLGuard Minikube context and the mlguard namespace"
            )
        self.context = context
        self.namespace = namespace

    def command(self, *args: str) -> list[str]:
        return [
            "kubectl",
            "--context",
            self.context,
            "--namespace",
            self.namespace,
            "--request-timeout=25s",
            *args,
        ]

    def run(self, *args: str, data: str | None = None, timeout: int = 60) -> str:
        return subprocess.run(
            self.command(*args),
            input=data,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
        ).stdout

    def get(self, *args: str) -> dict:
        for attempt in range(3):
            try:
                return json.loads(self.run("get", *args, "-o", "json"))
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                if attempt == 2 or not transient_api_error(exc):
                    raise
                time.sleep(1)

    def verify(self) -> None:
        config = json.loads(self.run("config", "view", "-o", "json"))
        context = next(
            (
                r["context"]
                for r in config.get("contexts", [])
                if r["name"] == self.context
            ),
            {},
        )
        if context.get("cluster") != self.context:
            raise RuntimeError(
                "Dedicated kubeconfig context is missing or points elsewhere"
            )
        nodes = self.get("nodes")["items"]
        if (
            len(nodes) != 1
            or nodes[0]["metadata"]["labels"].get("minikube.k8s.io/name")
            != self.context
        ):
            raise RuntimeError("Expected the single-node MLGuard Minikube profile")
        namespace = self.run(
            "get", "namespace", self.namespace, "--ignore-not-found", "-o", "json"
        )
        if (
            namespace
            and json.loads(namespace)["metadata"]
            .get("labels", {})
            .get("app.kubernetes.io/name")
            != SCOPE
        ):
            raise RuntimeError("Refusing to use an existing unmanaged namespace")


def transient_api_error(exc: Exception) -> bool:
    return isinstance(exc, subprocess.TimeoutExpired) or any(
        marker in (getattr(exc, "stderr", None) or "").lower()
        for marker in (
            "timeout",
            "context deadline exceeded",
            "connection refused",
            "temporarily unavailable",
            "unexpected eof",
        )
    )


def pin_image(spec: dict, image: str) -> None:
    if not IMAGE.fullmatch(image) or image.endswith(":latest"):
        raise ValueError("Supply an explicit versioned local image")
    for key in ("initContainers", "containers"):
        for item in spec.get(key, []):
            item["image"] = image


def render(
    image: str, *, phase3_compatible: bool = False, observed: bool = False
) -> list[dict]:
    overlay = "observed" if observed else "local"
    output = subprocess.check_output(
        ["kubectl", "kustomize", str(ROOT / "k8s/overlays" / overlay)],
        encoding="utf-8",
        timeout=30,
    )
    docs = list(yaml.safe_load_all(output))
    for doc in docs:
        if doc["kind"] in {"Deployment", "StatefulSet"} and doc["metadata"]["name"] in {
            "api",
            "mlflow",
        }:
            pin_image(doc["spec"]["template"]["spec"], image)
        if (
            phase3_compatible
            and doc["kind"] == "ConfigMap"
            and "MLGUARD_TRUST_KUBERNETES" in doc.get("data", {})
        ):
            data = doc["data"]
            for key in ("MLGUARD_TRUST_KUBERNETES", "MLGUARD_SERVING_ALLOW_KUBERNETES"):
                del data[key]
            data.update(
                MLGUARD_TRUST_COMPOSE="1",
                MLGUARD_SERVING_ALLOW_COMPOSE="true",
                MLFLOW_TRACKING_URI="http://mlflow:5000",
                MLGUARD_SERVING_TRACKING_URI="http://mlflow:5000",
            )
    return docs


def load_image(cluster: Cluster, image: str) -> str:
    value = subprocess.check_output(
        ["docker", "image", "inspect", image, "--format", "{{json .Config.Labels}}"],
        encoding="utf-8",
        timeout=30,
    )
    revision = (json.loads(value) or {}).get("org.opencontainers.image.revision", "")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("The local image has no valid OCI source revision")
    exe = os.getenv("MLGUARD_MINIKUBE", "minikube")

    def loaded() -> bool:
        images = subprocess.check_output(
            [exe, "-p", cluster.context, "image", "ls"], encoding="utf-8", timeout=60
        )
        return any(
            line.strip() in (image, f"docker.io/library/{image}")
            for line in images.splitlines()
        )

    if not loaded():
        subprocess.run(
            [exe, "-p", cluster.context, "image", "load", image],
            check=True,
            timeout=900,
        )
        if not loaded():
            raise RuntimeError("Loaded image is absent from the cluster runtime")
    return revision


def deploy(
    cluster: Cluster,
    image: str,
    *,
    phase3_compatible: bool = False,
    observed: bool = False,
    timings: dict | None = None,
) -> str:
    cluster.verify()
    if (
        cluster.get("storageclass", "standard")["provisioner"]
        != "k8s.io/minikube-hostpath"
    ):
        raise RuntimeError("Expected the local Minikube host-path provisioner")
    docs = render(image, phase3_compatible=phase3_compatible, observed=observed)
    started = time.monotonic()
    revision = load_image(cluster, image)
    if timings is not None:
        timings["image_load_seconds"] = round(time.monotonic() - started, 2)
    for doc in docs:
        if doc["kind"] in {"Deployment", "StatefulSet"}:
            doc["spec"]["template"]["metadata"]["labels"][
                "app.kubernetes.io/version"
            ] = revision[:12]
    # Create the namespace first so the namespaced server dry-run can resolve it.
    namespace, *resources = docs
    if namespace["kind"] != "Namespace":
        raise ValueError("Expected the namespace first")
    cluster.run("apply", "-f", "-", data=yaml.safe_dump(namespace))
    manifest = yaml.safe_dump_all(resources)
    cluster.run("apply", "--dry-run=server", "-f", "-", data=manifest)
    monitoring = []
    if observed:
        application_names = {
            (doc["kind"], doc["metadata"]["name"])
            for doc in render(image, phase3_compatible=phase3_compatible)
        }
        application = []
        for resource in resources:
            identity = (resource["kind"], resource["metadata"]["name"])
            (application if identity in application_names else monitoring).append(
                resource
            )
        manifest = yaml.safe_dump_all(application)
    cluster.run("apply", "-f", "-", data=manifest)
    rollout_timeout = 420 if observed else 240
    cluster.run(
        "rollout",
        "status",
        "statefulset/mlflow",
        f"--timeout={rollout_timeout}s",
        "--request-timeout=0",
        timeout=rollout_timeout + 15,
    )
    if monitoring:
        cluster.run("apply", "-f", "-", data=yaml.safe_dump_all(monitoring))
    return revision


def scope_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--context", required=True)
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--image", required=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    scope_options(parser)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--observed", action="store_true")
    parser.add_argument(
        "--phase3-compatible",
        action="store_true",
        help="Provisional orchestration using the verified Phase 3 image",
    )
    args = parser.parse_args()
    cluster = Cluster(args.context, args.namespace)
    try:
        if args.render:
            print(
                yaml.safe_dump_all(
                    render(
                        args.image,
                        phase3_compatible=args.phase3_compatible,
                        observed=args.observed,
                    )
                )
            )
        else:
            print(
                deploy(
                    cluster,
                    args.image,
                    phase3_compatible=args.phase3_compatible,
                    observed=args.observed,
                )
            )
    except subprocess.CalledProcessError as exc:
        parser.exit(1, (exc.stderr or str(exc)) + "\n")


if __name__ == "__main__":
    main()
