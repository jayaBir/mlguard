"""Exercise the application in one disposable, runner-owned Kind cluster."""

import argparse
import base64
import json
import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import httpx
import yaml
from ci_quality import EXPECTED
from ci_smoke import image_evidence
from demo_k8s import (
    DIAGNOSTICS,
    active_pod,
    endpoint_ready,
    forward,
    inference,
    request,
    until,
)
from deploy_k8s import Cluster, render
from k8s_operator import job_spec, result, wait_job

from mlguard.governance.evaluator import REQUIRED_GATES

NODE_IMAGE = "kindest/node:v1.35.0@sha256:452d707d4862f52530247495d180205e029056831160e22870e37e3f6c1ac31f"
REGISTRY_IMAGE = re.compile(r"ghcr\.io/jayabir/mlguard@sha256:[0-9a-f]{64}")
PLACEHOLDER = "mlguard-staging:local"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def command(*args, timeout=90):
    return subprocess.check_output(
        args, timeout=timeout, text=True, encoding="utf-8"
    ).strip()


class StagingCluster(Cluster):
    def __init__(self, name, kubeconfig):
        require(re.fullmatch(r"mlguard-ci-[0-9a-f]{16}", name), "Invalid staging name")
        self.name = name
        self.context = f"kind-{name}"
        self.namespace = "mlguard"
        self.kubeconfig = kubeconfig
        self.node = f"{name}-control-plane"
        self.node_id = None

    def command(self, *args):
        return [
            "kubectl",
            "--kubeconfig",
            str(self.kubeconfig),
            *super().command(*args)[1:],
        ]

    def verify(self, *, fresh=False):
        node = json.loads(command("docker", "inspect", self.node))[0]
        require(
            node["Config"]["Labels"].get("io.x-k8s.kind.cluster") == self.name,
            "Unexpected Kind Docker node",
        )
        if self.node_id is None:
            require(
                node["Image"]
                == command(
                    "docker", "image", "inspect", "--format", "{{.Id}}", NODE_IMAGE
                ),
                "Kind node image differs from the pinned image",
            )
        require(
            self.node_id is None or self.node_id == node["Id"], "Kind node was replaced"
        )
        self.node_id = node["Id"]
        config = json.loads(self.run("config", "view", "--minify", "-o", "json"))
        require(
            config["current-context"] == self.context
            and config["contexts"][0]["context"]["cluster"] == self.context,
            "Unexpected private kubeconfig context",
        )
        nodes = self.get("nodes")["items"]
        require(
            [item["metadata"]["name"] for item in nodes] == [self.node],
            "Kubernetes node does not match the created Kind cluster",
        )
        namespace = self.run(
            "get", "namespace", self.namespace, "--ignore-not-found", "-o", "json"
        )
        if namespace:
            require(
                not fresh
                and json.loads(namespace)["metadata"]["labels"].get(
                    "mlguard.io/staging-owner"
                )
                == self.name,
                "Unexpected namespace owner",
            )

    def container_configs(self, pod):
        statuses = (
            pod["status"].get("initContainerStatuses", [])
            + pod["status"]["containerStatuses"]
        )
        ids = {}
        for status in statuses:
            identity = status["containerID"].removeprefix("containerd://")
            runtime = json.loads(
                command("docker", "exec", self.node, "crictl", "inspect", identity)
            )
            image_ref = runtime["status"]["imageRef"]
            image = json.loads(
                command("docker", "exec", self.node, "crictl", "inspecti", image_ref)
            )
            ids[status["name"]] = image["status"]["id"]
        return ids


def configure_pod(spec, image, remote):
    for field in ("initContainers", "containers"):
        for container in spec.get(field, []):
            container["image"] = image
            container["imagePullPolicy"] = "IfNotPresent" if remote else "Never"
    if remote:
        spec["imagePullSecrets"] = [{"name": "staging-registry"}]


def stage(cluster, image, evidence, report, token):
    remote = bool(REGISTRY_IMAGE.fullmatch(image))
    cluster.verify(fresh=True)
    require(
        cluster.get("storageclass", "standard")["provisioner"]
        == "rancher.io/local-path",
        "Expected Kind local-path storage",
    )
    if not remote:
        command(
            "kind", "load", "docker-image", image, "--name", cluster.name, timeout=240
        )
    namespace, *resources = render(PLACEHOLDER)
    require(
        namespace["kind"] == "Namespace"
        and namespace["metadata"]["name"] == cluster.namespace,
        "Unexpected rendered namespace",
    )
    namespace["metadata"]["labels"]["mlguard.io/staging-owner"] = cluster.name
    cluster.run("create", "-f", "-", data=yaml.safe_dump(namespace))
    cluster.verify()
    if remote:
        auth = base64.b64encode(
            f"{os.environ['GITHUB_ACTOR']}:{token}".encode()
        ).decode()
        encoded = base64.b64encode(
            json.dumps({"auths": {"ghcr.io": {"auth": auth}}}).encode()
        ).decode()
        secret = {
            "apiVersion": "v1",
            "kind": "Secret",
            "metadata": {"name": "staging-registry"},
            "type": "kubernetes.io/dockerconfigjson",
            "data": {".dockerconfigjson": encoded},
        }
        cluster.run("create", "-f", "-", data=json.dumps(secret))
    for resource in resources:
        require(
            resource["metadata"]["namespace"] == cluster.namespace,
            "Manifest escaped staging",
        )
        if resource["kind"] in {"Deployment", "StatefulSet"}:
            configure_pod(resource["spec"]["template"]["spec"], image, remote)
    manifest = yaml.safe_dump_all(resources)
    cluster.run("apply", "--dry-run=server", "-f", "-", data=manifest)
    cluster.run("apply", "-f", "-", data=manifest)
    cluster.run(
        "rollout",
        "status",
        "statefulset/mlflow",
        "--timeout=240s",
        "--request-timeout=0",
        timeout=255,
    )

    def bound_claims():
        return {
            item["metadata"]["name"]
            for item in cluster.get("pvc")["items"]
            if item.get("status", {}).get("phase") == "Bound"
        }

    claims = {"mlguard-tracking", "mlguard-governance"}
    until(lambda: claims <= bound_claims(), "Application PVCs did not bind")
    api = until(lambda: active_pod(cluster, "api"), "API did not start")
    tracking = until(lambda: active_pod(cluster, "mlflow"), "MLflow did not start")
    for pod in (api, tracking):
        identities = cluster.container_configs(pod)
        require(
            identities and set(identities.values()) == {evidence["id"]},
            "Running container image configuration mismatch",
        )
        report.setdefault("runtime_images", {})[pod["metadata"]["name"]] = identities
    with forward(cluster, "pod/" + api["metadata"]["name"]) as http:
        request(http, "GET", "/health", 200)
        request(http, "GET", "/ready", 503)
        require(not endpoint_ready(cluster), "Unbootstrapped API is exposed as ready")
    report["initial"] = {"liveness": 200, "readiness": 503}

    def job(arguments, **kwargs):
        cluster.verify()
        spec = job_spec(PLACEHOLDER, arguments, **kwargs)
        configure_pod(spec["spec"]["template"]["spec"], image, remote)
        name = spec["metadata"]["name"]
        cluster.run("create", "-f", "-", data=yaml.safe_dump(spec))
        data = result(wait_job(cluster, name))
        pods = cluster.get("pods", "-l", f"batch.kubernetes.io/job-name={name}")[
            "items"
        ]
        require(
            len(pods) == 1
            and set(cluster.container_configs(pods[0]).values()) == {evidence["id"]},
            "Operator did not run the verified image",
        )
        return data

    boot = job(
        [
            "--initialize",
            "--actor",
            "ci-kind",
            "--reason",
            "Initialize isolated CI staging",
        ],
        bootstrap=True,
    )
    require(boot["champion"] == "1", "Bootstrap did not establish champion 1")
    claims.add("mlguard-training")
    require(claims == bound_claims(), "Bootstrap did not bind all expected claims")
    report["claims"] = sorted(claims)
    state = job([DIAGNOSTICS], diagnostic=True)
    decision = next(
        event["decision"] for event in state["audit"] if event["type"] == "evaluation"
    )
    gates = {key: value["status"] for key, value in decision["gates"].items()}
    require(
        decision["status"] == "ELIGIBLE"
        and gates == dict.fromkeys(REQUIRED_GATES, "PASS")
        and decision["policy_fingerprint"] == EXPECTED["governance"],
        "Staging governance failed",
    )
    approved = {
        event["type"]
        for event in state["audit"]
        if event["outcome"] == "SUCCESS" and event["version"] == "1"
    }
    require(
        state["champion"] == "1" and {"approval", "promotion"} <= approved,
        "Approved champion evidence missing",
    )
    require(
        state["metadata"]
        == [
            {
                key: evidence["provenance"][key]
                for key in ("git_commit_sha", "git_dirty", "source_provenance")
            }
        ],
        "Training provenance mismatch",
    )
    info, _ = inference(cluster, "1", {"http_503": 0})
    require(
        info["artifact_digest"] == decision["artifact"]["sha256"]
        and info["mlflow_run_id"] == decision["artifact"]["run_id"],
        "Serving identity mismatch",
    )
    with forward(cluster, "service/api") as http:

        def reference():
            try:
                response = http.get("/metrics")
                return (
                    response.is_success
                    and "mlguard_drift_reference_available 1.0" in response.text
                )
            except httpx.TransportError:
                return False

        until(reference, "Reference-bearing metrics unavailable", seconds=30)
    report.update(
        champion="1",
        gates=gates,
        policy=decision["policy_fingerprint"],
        training_provenance=state["metadata"][0],
        artifact_digest=info["artifact_digest"],
        single_and_batch=True,
        reference_available=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--delivery-evidence", type=Path)
    args = parser.parse_args()
    require(
        os.getenv("GITHUB_ACTIONS") == "true" and os.getenv("RUNNER_OS") == "Linux",
        "Staging is restricted to the Linux Actions runner",
    )
    require(re.fullmatch(r"[0-9a-f]{40}", args.revision), "Invalid source revision")
    token = os.environ.pop("STAGING_REGISTRY_TOKEN", "")
    if args.delivery_evidence:
        receipt = json.loads(args.delivery_evidence.read_text(encoding="utf-8"))
        require(
            REGISTRY_IMAGE.fullmatch(args.image)
            and token
            and receipt["image"] == args.image
            and receipt["revision"] == args.revision,
            "Invalid or missing delivery authorization",
        )
    else:
        require(
            args.image == f"mlguard-ci:sha-{args.revision}" and not token,
            "Only the local CI test image is allowed before publication",
        )
    name = "mlguard-ci-" + uuid4().hex[:16]
    report = {"cluster": name, "reference": args.image, "revision": args.revision}
    with TemporaryDirectory(prefix="mlguard-stage-") as temp:
        kubeconfig = Path(temp) / "kubeconfig"
        cluster = StagingCluster(name, kubeconfig)
        try:
            evidence = image_evidence(args.image, args.revision)
            if args.delivery_evidence:
                require(
                    evidence["id"] == receipt["configuration_id"],
                    "Registry receipt mismatch",
                )
            report["image"] = evidence
            command(
                "kind",
                "create",
                "cluster",
                "--name",
                name,
                "--kubeconfig",
                str(kubeconfig),
                "--image",
                NODE_IMAGE,
                "--wait",
                "180s",
                timeout=360,
            )
            stage(cluster, args.image, evidence, report, token)
        finally:
            try:
                command(
                    "kind",
                    "delete",
                    "cluster",
                    "--name",
                    name,
                    "--kubeconfig",
                    str(kubeconfig),
                    timeout=120,
                )
                report["cluster_removed"] = True
            finally:
                args.report.parent.mkdir(parents=True, exist_ok=True)
                args.report.write_text(
                    json.dumps(report, indent=2) + "\n", encoding="utf-8"
                )


if __name__ == "__main__":
    main()
