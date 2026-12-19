"""Exercise Phase 4 on a fresh dedicated namespace and retain evidence and volumes."""

import argparse
import json
import re
import subprocess
import time
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import httpx
from deploy_k8s import Cluster, deploy, load_image, scope_options
from k8s_operator import result, run_job

from mlguard.data.ingestion import FEATURE_NAMES
from mlguard.governance.audit import EvidenceSnapshot
from mlguard.governance.evaluator import REQUIRED_GATES

POLICY = "1b7d36a8a67f243c4f700b127173f2637b587c2e248828908dc0f012a7c2528c"
ROW = dict.fromkeys(FEATURE_NAMES, 0.0)
DIAGNOSTICS = """
import json, os, socket
from pathlib import Path
from mlguard.governance.audit import EvidenceReader
from mlguard.tracking.client import EXPERIMENT, local_client
from mlguard.tracking.registry import ALIAS, MODEL
client = local_client(os.environ["MLFLOW_TRACKING_URI"])
socket.getaddrinfo("mlflow.mlguard.svc.cluster.local", 5000)
experiment = client.get_experiment_by_name(EXPERIMENT)
print(json.dumps({
    "tracking_uri": client.tracking_uri,
    "runs": sorted(r.info.run_id for r in client.search_runs([experiment.experiment_id])),
    "champion": str(client.get_model_version_by_alias(MODEL, ALIAS).version),
    "versions": sorted((str(v.version), v.run_id, v.source, v.tags.get("mlguard.bundle_sha256"))
                       for v in client.search_model_versions("name = 'mlguard-classifier'")),
    "audit": EvidenceReader(Path("/state/governance/audit.sqlite")).snapshot().history(),
    "metadata": [
        {key: data.get(key) for key in ("git_commit_sha", "git_dirty", "source_provenance")}
        for path in sorted(Path("/state/training").glob("*/model_metadata.json"))
        for data in [json.loads(path.read_text())]
    ]
}))
"""
ALIAS_PATH = "/api/2.0/mlflow/registered-models/alias"
ALIAS_QUERY = {"name": "mlguard-classifier", "alias": "champion"}
CANONICAL_TRACKING_URI = "http://mlflow.mlguard.svc.cluster.local:5000"


def require(condition, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def until(check, description: str, seconds: int = 180):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = check()
        if value:
            return value
        time.sleep(0.3)
    raise TimeoutError(description)


def pods(cluster, component):
    return cluster.get("pods", "-l", f"app.kubernetes.io/component={component}")[
        "items"
    ]


def active_pod(cluster, component, previous=None):
    return next(
        (
            p
            for p in pods(cluster, component)
            if not p["metadata"].get("deletionTimestamp")
            and p["metadata"]["uid"] != previous
            and p["status"].get("phase") == "Running"
        ),
        None,
    )


def endpoint_ready(cluster):
    slices = cluster.get("endpointslices", "-l", "kubernetes.io/service-name=api")[
        "items"
    ]
    return any(
        e["conditions"].get("ready") is True
        for item in slices
        for e in item.get("endpoints", [])
    )


def pod_ready(cluster):
    p = active_pod(cluster, "api")
    return bool(
        p
        and any(
            c["type"] == "Ready" and c["status"] == "True"
            for c in p["status"].get("conditions", [])
        )
    )


def wait_for_forward(process, log, target, remote_port, timeout):
    """Read kubectl's listener announcement without sending application traffic."""
    listener = re.compile(
        rb"(?m)^Forwarding from 127\.0\.0\.1:([0-9]{1,5}) -> "
        + str(remote_port).encode("ascii")
        + rb"\r?\n"
    )
    deadline = time.monotonic() + timeout
    while True:
        exited = process.poll()
        with log.open("rb") as diagnostics:
            diagnostics.seek(max(0, log.stat().st_size - 8192))
            output = diagnostics.read(8192)
        if exited is not None:
            reason = f"kubectl exited with status {exited}"
            break
        match = listener.search(output)
        if match and 0 < (port := int(match[1])) <= 65535:
            return port
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            reason = f"listener not announced within {timeout:g}s"
            break
        time.sleep(min(remaining, 0.05))
    diagnostics = (
        output.decode("utf-8", errors="replace").strip() or "(no kubectl output)"
    )
    raise RuntimeError(
        f"Port-forward to {target}:{remote_port} failed: {reason}\n{diagnostics}"
    )


@contextmanager
def forward(cluster, target, remote_port=8000, *, startup_timeout=30):
    with TemporaryDirectory(prefix="mlguard-port-forward-") as directory:
        log = Path(directory) / "kubectl.log"
        with log.open("wb") as output:
            process = subprocess.Popen(
                cluster.command(
                    "port-forward",
                    "--request-timeout=0",
                    "--address=127.0.0.1",
                    target,
                    f":{remote_port}",
                ),
                stdout=output,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        try:
            port = wait_for_forward(process, log, target, remote_port, startup_timeout)
            with httpx.Client(
                base_url=f"http://127.0.0.1:{port}", timeout=3, trust_env=False
            ) as http:
                yield http
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


def request(
    http,
    method,
    path,
    status,
    *,
    payload=None,
    params=None,
    headers=None,
    version=None,
    reason=None,
    stats=None,
    seconds=180,
):
    safe_read = method in ("GET", "HEAD")
    inference = method == "POST" and path in ("/predict", "/predict/batch")

    def check():
        try:
            r = http.request(method, path, json=payload, params=params, headers=headers)
        except httpx.TransportError as exc:
            if safe_read or isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
                return None
            raise
        if r.status_code == 503 and stats is not None:
            stats["http_503"] += 1
        if r.status_code != status:
            if safe_read or (inference and r.status_code == 503):
                return None
            raise RuntimeError(
                f"{method} {path} returned HTTP {r.status_code}, expected {status}"
            )
        value = r.json()
        if (
            version is not None
            and str(value.get("model_version", value.get("version"))) != version
            or reason is not None
            and value.get("reason") != reason
        ):
            if safe_read:
                return None
            raise RuntimeError(f"{method} {path} returned unexpected model or reason")
        return (value,)

    return until(
        check,
        f"{method} {path} did not reach HTTP {status}, version={version}, reason={reason}",
        seconds=seconds,
    )[0]


def inference(cluster, version, report):
    until(lambda: endpoint_ready(cluster), "API Service has no ready endpoint")
    with forward(cluster, "service/api") as http:
        single = request(
            http, "POST", "/predict", 200, payload=ROW, version=version, stats=report
        )
        other_row = {**ROW, FEATURE_NAMES[0]: 100.0}
        other = request(
            http,
            "POST",
            "/predict",
            200,
            payload=other_row,
            version=version,
            stats=report,
        )
        batch = request(
            http,
            "POST",
            "/predict/batch",
            200,
            payload={"observations": [ROW, other_row]},
            version=version,
            stats=report,
        )
        require(
            len(batch["predictions"]) == 2
            and all(
                row["model_version"] == version
                and row["probabilities"] == expected["probabilities"]
                for row, expected in zip(
                    batch["predictions"], (single, other), strict=True
                )
            ),
            "Unexpected batch response",
        )
        require(
            abs(sum(single["probabilities"].values()) - 1) < 1e-9
            and single["request_id"],
            "Invalid response shape",
        )
        request(http, "POST", "/predict", 422, payload={"invalid": 1})
        return request(http, "GET", "/model/info", 200, version=version), single


def run_demo(
    cluster,
    image,
    phase3_compatible,
    report,
    *,
    observe=None,
    deploy_fn=deploy,
    rollback_fn=None,
    outage=None,
):
    cluster.verify()
    existing = cluster.run(
        "get", "namespace", cluster.namespace, "--ignore-not-found", "-o", "name"
    )
    require(
        not existing.strip() or (observe is not None and observe.fresh_namespace),
        "Demo requires a fresh mlguard namespace in the dedicated profile",
    )
    if observe is not None and observe.resume_uninitialized:
        revision = load_image(cluster, image)
        for kind, name in (("deployment", "api"), ("statefulset", "mlflow")):
            deployed = cluster.get(kind, name)["spec"]["template"]["spec"][
                "containers"
            ][0]["image"]
            require(deployed == image, f"Unexpected image for {name}")
        require(
            not cluster.get("jobs")["items"],
            "Cannot resume after a Job has been created",
        )
        cluster.run(
            "rollout",
            "status",
            "statefulset/mlflow",
            "--timeout=420s",
            "--request-timeout=0",
            timeout=435,
        )
    else:
        revision = deploy_fn(
            cluster,
            image,
            phase3_compatible=phase3_compatible,
            timings=report,
            observed=observe is not None,
        )
    report.update(
        revision=revision,
        provisional=phase3_compatible
        or (observe is not None and (observe.development or observe.prebootstrap_only)),
    )
    claims = {"mlguard-governance", "mlguard-tracking"}
    if observe is not None:
        claims.add("prometheus-metrics")
    until(
        lambda: (
            claims
            <= {
                p["metadata"]["name"]
                for p in cluster.get("pvc")["items"]
                if p.get("status", {}).get("phase") == "Bound"
            }
        ),
        "Required PVCs did not bind",
    )

    def job(*args, bootstrap=False, diagnostic=False):
        name, logs = run_job(
            cluster, image, list(args), bootstrap=bootstrap, diagnostic=diagnostic
        )
        report["jobs"].append({"name": name, "logs": logs})
        return result(logs)

    def bootstrap():
        return job(
            "--initialize",
            "--actor",
            "k8s-demo",
            "--reason",
            "Verify explicit local initialization",
            bootstrap=True,
        )

    def state():
        snapshot = job(DIAGNOSTICS, diagnostic=True)
        return {"audit": snapshot.pop("audit"), "tracking": snapshot}

    api = until(lambda: active_pod(cluster, "api"), "API Pod did not start")
    if observe is not None and observe.resume_uninitialized:
        cluster.run(
            "exec",
            "pod/" + api["metadata"]["name"],
            "-c",
            "api",
            "--",
            "python",
            "-c",
            "from pathlib import Path; assert not Path('/state/governance/audit.sqlite').exists()",
        )
    image_provenance = json.loads(
        cluster.run(
            "exec",
            "pod/" + api["metadata"]["name"],
            "-c",
            "api",
            "--",
            "python",
            "-c",
            "import json; from mlguard.provenance import collect_build_provenance; "
            "print(json.dumps(collect_build_provenance()))",
        )
    )
    require(
        image_provenance.get("git_commit_sha") == revision
        and (
            image_provenance.get("source_provenance") == "verified_committed_source"
            or (
                observe is not None
                and (observe.prebootstrap_only or observe.development)
                and image_provenance.get("source_provenance")
                == "dirty_development_build"
                and image_provenance.get("git_dirty") is True
            )
        ),
        "Running image does not match the inspected committed source",
    )
    report["running_image"] = {
        "provenance": image_provenance,
        "image_id": api["status"]["containerStatuses"][0]["imageID"],
    }
    with forward(cluster, "pod/" + api["metadata"]["name"]) as http:
        request(http, "GET", "/health", 200)
        request(http, "GET", "/ready", 503)
    require(
        not pod_ready(cluster) and not endpoint_ready(cluster),
        "Uninitialized API received traffic",
    )
    report["initial_state"] = {"live": True, "pod_ready": False, "service_ready": False}
    if observe is not None:
        observe("initial", api=api)
        if observe.prebootstrap_only:
            return
    started = time.monotonic()
    primary = str(bootstrap()["champion"])
    require(
        cluster.get("pvc", "mlguard-training")["status"]["phase"] == "Bound",
        "Bootstrap did not bind the training PVC",
    )
    report["bootstrap_seconds"] = round(time.monotonic() - started, 2)
    initial, report["initial_prediction"] = inference(cluster, primary, report)
    bootstrap_pod = cluster.get("pods", "-l", f"job-name={report['jobs'][0]['name']}")[
        "items"
    ][0]
    require(
        bootstrap_pod["spec"]["nodeName"] == api["spec"]["nodeName"],
        "API and operator used different nodes",
    )
    report["governance_mount"] = json.loads(
        cluster.run(
            "exec",
            "pod/" + api["metadata"]["name"],
            "-c",
            "api",
            "--",
            "python",
            "-c",
            "import json,os; p='/state/governance'; s=os.stat(p); "
            "assert os.getuid()==10001 and s.st_uid==10001 and s.st_gid==10001; "
            "assert not s.st_mode & 2 and os.statvfs(p).f_flag & os.ST_RDONLY; "
            "print(json.dumps(dict(uid=os.getuid(),owner=s.st_uid,group=s.st_gid,read_only=True)))",
        )
    )
    proof = state()
    report["tracking_uri"] = proof["tracking"]["tracking_uri"]
    if not phase3_compatible:
        require(
            report["tracking_uri"] == CANONICAL_TRACKING_URI,
            "Wrong operator tracking endpoint",
        )
        require(
            cluster.run(
                "exec",
                "pod/" + api["metadata"]["name"],
                "-c",
                "api",
                "--",
                "printenv",
                "MLGUARD_SERVING_TRACKING_URI",
            ).strip()
            == CANONICAL_TRACKING_URI,
            "Wrong API tracking endpoint",
        )
    events = proof["audit"]
    decision = next(e["decision"] for e in events if e["type"] == "evaluation")
    require(
        decision["status"] == "ELIGIBLE"
        and decision["policy_fingerprint"] == POLICY
        and set(decision["gates"]) == set(REQUIRED_GATES)
        and all(g["status"] == "PASS" for g in decision["gates"].values()),
        "Bootstrap gates failed",
    )
    require(
        {"approval", "promotion"}
        <= {e["type"] for e in events if e["outcome"] == "SUCCESS"},
        "Missing approval or promotion",
    )
    metadata = proof["tracking"]["metadata"]
    require(
        len(metadata) == 1
        and metadata[0]
        == {
            "git_commit_sha": revision,
            "git_dirty": image_provenance["git_dirty"],
            "source_provenance": image_provenance["source_provenance"],
        },
        "Invalid training provenance",
    )
    report.update(
        bootstrap_gates={k: g["status"] for k, g in decision["gates"].items()},
        policy_fingerprint=POLICY,
        bootstrap_provenance=metadata[0],
    )
    require(
        str(bootstrap()["champion"]) == primary and state() == proof,
        "Bootstrap retrained",
    )
    report["bootstrap_idempotent"] = True
    if observe is not None:
        observe("bootstrapped", version=primary)
    run_lifecycle(
        cluster,
        primary,
        initial["artifact_digest"],
        report,
        job,
        state,
        observe=observe,
        rollback_fn=rollback_fn,
        outage=outage,
    )


def run_lifecycle(
    cluster,
    primary,
    baseline_digest,
    report,
    job,
    state,
    *,
    observe=None,
    rollback_fn=None,
    outage=None,
):
    def candidate(config):
        run = job("train-candidate", "--config", config)
        return str(job("register", "--run-id", run["mlflow_run_id"])["version"])

    second = candidate(
        "configs/candidates/recovery-logistic.yaml"
        if rollback_fn is not None
        else "configs/candidates/logistic.yaml"
    )
    require(
        job("evaluate", "--version", second)["status"] == "ELIGIBLE",
        "Second model is ineligible",
    )
    job(
        "promote",
        "--version",
        second,
        "--actor",
        "k8s-demo",
        "--reason",
        "Verify serving refresh",
    )
    inference(cluster, second, report)
    if observe is not None:
        observe("promoted", version=second)
    if rollback_fn is not None:
        rollback_fn(primary, second, job)
    else:
        job(
            "rollback",
            "--version",
            primary,
            "--actor",
            "k8s-demo",
            "--reason",
            "Restore approved version",
        )
    inference(cluster, primary, report)
    report["model_lifecycle"] = [primary, second, primary]
    if observe is not None:
        observe("rolled_back", version=primary)

    unauthorized = candidate("configs/candidates/dummy.yaml")
    before = state()
    run_alias_check(
        cluster, primary, unauthorized, before["audit"], report, observe=observe
    )
    run_recovery(
        cluster,
        primary,
        baseline_digest,
        report,
        state,
        before,
        observe=observe,
        outage=outage,
    )


def run_alias_check(cluster, primary, unauthorized, events, report, *, observe=None):
    evidence = EvidenceSnapshot(events)
    latest = next(
        e
        for e in reversed(events)
        if e["type"] in ("promotion", "rollback") and e["outcome"] == "SUCCESS"
    )
    approval = evidence.approval(primary)
    require(
        not evidence.pending()
        and approval
        and not evidence.approval(unauthorized)
        and latest["resulting_champion"] == primary
        and latest["artifact"] == approval["artifact"],
        "Cannot establish audited restoration target",
    )

    def restore(registry):
        # Recheck exact run and recorded package digest even when reopening the tunnel.
        version = request(
            registry,
            "GET",
            "/api/2.0/mlflow/model-versions/get",
            200,
            params={"name": ALIAS_QUERY["name"], "version": primary},
            headers=host,
            seconds=30,
        )
        model = version["model_version"]
        tags = {tag["key"]: tag["value"] for tag in model.get("tags", [])}
        require(
            model["run_id"] == approval["artifact"]["run_id"]
            and model["source"] == approval["artifact"]["source"]
            and tags.get("mlguard.bundle_sha256") == approval["artifact"]["sha256"],
            "Registry target no longer matches audited evidence",
        )
        current = request(
            registry,
            "GET",
            ALIAS_PATH,
            200,
            params=ALIAS_QUERY,
            headers=host,
            seconds=30,
        )
        current_version = current["model_version"]["version"]
        require(
            current_version in (primary, unauthorized),
            "Alias changed outside the demonstration",
        )
        if current_version != primary:
            request(
                registry,
                "POST",
                ALIAS_PATH,
                200,
                payload={**ALIAS_QUERY, "version": primary},
                headers=host,
                seconds=30,
            )
        confirmed = request(
            registry,
            "GET",
            ALIAS_PATH,
            200,
            params=ALIAS_QUERY,
            headers=host,
            seconds=30,
        )
        require(
            confirmed["model_version"]["version"] == primary,
            "Audited alias not restored",
        )

    host = {"Host": "mlflow.mlguard.svc.cluster.local:5000"}
    api = until(lambda: active_pod(cluster, "api"), "API Pod unavailable")
    with (
        forward(cluster, "pod/" + api["metadata"]["name"]) as http,
        forward(cluster, "service/mlflow", 5000) as registry,
    ):
        current = request(
            registry, "GET", ALIAS_PATH, 200, params=ALIAS_QUERY, headers=host
        )
        require(
            current["model_version"]["version"] == primary,
            "Expected audited alias before test",
        )
        # The fault and its recovery use an already-open localhost tunnel. No
        # separate Kubernetes Job needs to schedule during the fault window.
        try:
            request(
                registry,
                "POST",
                ALIAS_PATH,
                200,
                payload={**ALIAS_QUERY, "version": unauthorized},
                headers=host,
                seconds=30,
            )
            request(http, "GET", "/ready", 503, reason="unauthorized_alias")
            until(
                lambda: not pod_ready(cluster) and not endpoint_ready(cluster),
                "Unauthorized alias Pod still routed",
            )
            request(http, "POST", "/predict", 503, payload=ROW)
            report["unauthorized_alias_blocked"] = unauthorized
            if observe is not None:
                observe("unauthorized_alias")
        finally:
            try:
                restore(registry)
            except (httpx.TransportError, TimeoutError):
                with forward(cluster, "service/mlflow", 5000) as recovery:
                    restore(recovery)
    inference(cluster, primary, report)
    report["audited_alias_restored"] = True
    if observe is not None:
        observe("alias_restored", version=primary)


def run_recovery(
    cluster,
    primary,
    baseline_digest,
    report,
    state,
    before,
    *,
    observe=None,
    outage=None,
):
    api = until(lambda: active_pod(cluster, "api"), "API Pod unavailable")
    api_uid = api["metadata"]["uid"]
    if outage is not None and observe is not None:
        observe("before_api_recreation", api=api)
    cluster.run("delete", "pod", api["metadata"]["name"], "--wait=false")
    replacement = until(
        lambda: active_pod(cluster, "api", api_uid), "API replacement absent"
    )
    inference(cluster, primary, report)
    if observe is not None:
        observe("api_recreated", api=replacement)
    mlflow = until(lambda: active_pod(cluster, "mlflow"), "MLflow Pod unavailable")
    with forward(cluster, "pod/" + replacement["metadata"]["name"]) as http:
        request(http, "GET", "/health", 200)
        if outage is None:
            cluster.run("delete", "pod", mlflow["metadata"]["name"], "--wait=false")
        with outage() if outage is not None else nullcontext():
            request(
                http, "GET", "/ready", 503, reason="registry_unavailable", seconds=90
            )
            request(http, "GET", "/health", 200)
            request(http, "POST", "/predict", 503, payload=ROW)
            report["mlflow_outage"] = {
                "liveness": 200,
                "prediction": 503,
                "reason": "registry_unavailable",
            }
            if observe is not None:
                observe("mlflow_outage")
    new_tracking = until(
        lambda: active_pod(cluster, "mlflow", mlflow["metadata"]["uid"]),
        "MLflow replacement absent",
    )
    inference(cluster, primary, report)
    if observe is not None:
        observe("mlflow_recovered", version=primary)
    report["replacement"] = {
        "api": replacement["metadata"]["uid"],
        "mlflow": new_tracking["metadata"]["uid"],
    }

    rollout = "review-" + uuid4().hex[:12]
    deployment = cluster.get("deployment", "api")
    original = deployment["spec"]["template"].get("metadata", {}).get("annotations", {})
    patch = {
        "spec": {
            "template": {
                "metadata": {"annotations": {"mlguard.local/release": rollout}}
            }
        }
    }
    cluster.run(
        "patch", "deployment", "api", "--type", "merge", "-p", json.dumps(patch)
    )
    rollout_timeout = 420 if observe is not None else 240
    cluster.run(
        "rollout",
        "status",
        "deployment/api",
        f"--timeout={rollout_timeout}s",
        "--request-timeout=0",
        timeout=rollout_timeout + 15,
    )
    upgraded = until(
        lambda: active_pod(cluster, "api", replacement["metadata"]["uid"]),
        "Updated API Pod absent",
    )
    inference(cluster, primary, report)
    report["rollout_history"] = cluster.run("rollout", "history", "deployment/api")
    cluster.run("rollout", "undo", "deployment/api")
    cluster.run(
        "rollout",
        "status",
        "deployment/api",
        f"--timeout={rollout_timeout}s",
        "--request-timeout=0",
        timeout=rollout_timeout + 15,
    )
    until(
        lambda: active_pod(cluster, "api", upgraded["metadata"]["uid"]),
        "Rollback Pod absent",
    )
    restored = cluster.get("deployment", "api")
    require(
        restored["spec"]["template"].get("metadata", {}).get("annotations", {})
        == original,
        "Rollout undo did not restore the original Pod template",
    )
    final, report["final_prediction"] = inference(cluster, primary, report)
    if observe is not None:
        observe("persistent", version=primary)
        final, report["post_monitoring_prediction"] = inference(
            cluster, primary, report
        )
    require(
        state() == before and final["artifact_digest"] == baseline_digest,
        "Workload recreation changed protected governance or registry state",
    )
    report["persistence"] = {
        "champion": primary,
        "artifact_digest": final["artifact_digest"],
        "audit_events": len(before["audit"]),
        "runs": len(before["tracking"]["runs"]),
    }
    for kind in (
        "pods",
        "services",
        "statefulsets",
        "deployments",
        "pvc",
        "endpointslices",
        "storageclass",
    ):
        report[kind] = cluster.get(kind)
    try:
        report["metrics"] = cluster.run("top", "pods")
    except subprocess.CalledProcessError:
        report["metrics"] = "Metrics API unavailable"
        report["cgroups"] = {}
        for component in ("api", "mlflow"):
            pod = until(
                lambda: active_pod(cluster, component), f"{component} Pod missing"
            )
            report["cgroups"][component] = json.loads(
                cluster.run(
                    "exec",
                    "pod/" + pod["metadata"]["name"],
                    "-c",
                    component,
                    "--",
                    "python",
                    "-c",
                    "import json; from pathlib import Path; p=Path('/sys/fs/cgroup'); "
                    "print(json.dumps({n:(p/n).read_text().strip() for n in "
                    "('memory.current','memory.peak','memory.events','cpu.stat') if (p/n).is_file()}))",
                )
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    scope_options(parser)
    parser.add_argument("--phase3-compatible", action="store_true")
    args = parser.parse_args()
    report = {"jobs": [], "http_503": 0}
    root = Path(".mlguard/k8s-demos")
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid4().hex[:8]}.json"
    try:
        run_demo(
            Cluster(args.context, args.namespace),
            args.image,
            args.phase3_compatible,
            report,
        )
    except subprocess.CalledProcessError as exc:
        report["error"] = exc.stderr or str(exc)
        raise
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
