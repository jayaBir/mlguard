"""Phase 4 endpoint, manifest, and operator safety contracts."""

import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_alias_restoration_runs_when_fault_assertion_fails(scripts, monkeypatch):
    httpx = pytest.importorskip("httpx")
    pytest.importorskip("mlflow")
    import demo_k8s

    artifact = {"run_id": "run1", "source": "runs:/run1/model", "sha256": "expected"}
    event = {
        "version": "1",
        "resulting_champion": "1",
        "outcome": "SUCCESS",
        "action_id": "operation1",
        "artifact": artifact,
        "timestamp": "timestamp",
    }
    events = [
        {**event, "type": kind, "event_id": kind} for kind in ("approval", "promotion")
    ]
    alias = ["1"]

    def tracking(request):
        assert request.headers["host"] == "mlflow.mlguard.svc.cluster.local:5000"
        if request.url.path.endswith("/get"):
            return httpx.Response(
                200,
                json={
                    "model_version": {
                        **artifact,
                        "tags": [{"key": "mlguard.bundle_sha256", "value": "expected"}],
                    }
                },
            )
        if request.method == "POST":
            import json

            alias[0] = json.loads(request.content)["version"]
            return httpx.Response(200, json={})
        return httpx.Response(200, json={"model_version": {"version": alias[0]}})

    @contextmanager
    def forward(cluster, target, remote_port=8000):
        def unavailable(request):
            assert alias[0] == "3"
            raise RuntimeError("simulated probe failure")

        with httpx.Client(
            base_url="http://127.0.0.1",
            transport=httpx.MockTransport(
                tracking if remote_port == 5000 else unavailable
            ),
        ) as client:
            yield client

    monkeypatch.setattr(
        demo_k8s, "active_pod", lambda *_: {"metadata": {"name": "api"}}
    )
    monkeypatch.setattr(demo_k8s, "forward", forward)
    with pytest.raises(RuntimeError, match="simulated probe failure"):
        demo_k8s.run_alias_check(object(), "1", "3", events, {})
    assert alias == ["1"]


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import deploy_k8s
    import k8s_operator

    return deploy_k8s, k8s_operator


@pytest.mark.parametrize("mode", ["ready", "exit", "timeout"])
def test_forward_waits_for_listener_and_cleans_up(scripts, monkeypatch, mode):
    pytest.importorskip("httpx")
    pytest.importorskip("mlflow")
    import demo_k8s

    class Cluster:
        def command(self, *args):
            assert args[-2:] == ("pod/api", ":8000")
            return args

    class Process:
        stopped = False
        announced = False

        def poll(self):
            return 19 if mode == "exit" else (0 if self.stopped else None)

        def terminate(self):
            self.stopped = True

        def wait(self, timeout):
            assert self.stopped and timeout == 5

    process = Process()

    def start(args, *, stdout, stderr, creationflags):
        assert stderr == subprocess.STDOUT
        if mode == "exit":
            stdout.write(b"error: pod not found\r\n")
        return process

    clock = [0.0]

    def sleep(seconds):
        clock[0] += seconds
        if mode == "ready":
            assert not process.announced
            path = next(log_root.glob("mlguard-port-forward-*/kubectl.log"))
            path.write_bytes(b"Forwarding from 127.0.0.1:41234 -> 8000\r\n")
            process.announced = True

    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as directory:
        log_root = Path(directory)
        monkeypatch.setattr(
            demo_k8s,
            "TemporaryDirectory",
            lambda **kw: TemporaryDirectory(dir=directory, **kw),
        )
        monkeypatch.setattr(demo_k8s.subprocess, "Popen", start)
        monkeypatch.setattr(demo_k8s.time, "monotonic", lambda: clock[0])
        monkeypatch.setattr(demo_k8s.time, "sleep", sleep)
        if mode == "ready":
            with demo_k8s.forward(Cluster(), "pod/api") as http:
                assert process.announced
                assert str(http.base_url) == "http://127.0.0.1:41234"
        else:
            match = (
                "status 19.*pod not found" if mode == "exit" else "not announced within"
            )
            with pytest.raises(RuntimeError, match="(?s)" + match):
                with demo_k8s.forward(Cluster(), "pod/api", startup_timeout=0.1):
                    pytest.fail("Unready tunnel yielded a client")
        assert process.stopped is (mode != "exit")
        assert not list(log_root.iterdir())


def test_prediction_does_not_retry_after_an_ambiguous_transport_error(scripts):
    httpx = pytest.importorskip("httpx")
    pytest.importorskip("mlflow")
    import demo_k8s

    attempts = []

    def response(request):
        attempts.append(request)
        raise httpx.ReadError("response lost", request=request)

    with httpx.Client(
        base_url="http://127.0.0.1", transport=httpx.MockTransport(response)
    ) as http:
        with pytest.raises(httpx.ReadError, match="response lost"):
            demo_k8s.request(http, "POST", "/predict/batch", 200)
    assert len(attempts) == 1


def test_prediction_does_not_replay_success_for_an_unexpected_model(scripts):
    httpx = pytest.importorskip("httpx")
    pytest.importorskip("mlflow")
    import demo_k8s

    attempts = []

    def response(request):
        attempts.append(request)
        return httpx.Response(200, json={"model_version": "1"})

    with httpx.Client(
        base_url="http://127.0.0.1", transport=httpx.MockTransport(response)
    ) as http:
        with pytest.raises(RuntimeError, match="unexpected model"):
            demo_k8s.request(http, "POST", "/predict/batch", 200, version="2")
    assert len(attempts) == 1


@pytest.mark.parametrize("suffix", ["", "/", "?x=1", "#x", "/artifacts"])
def test_kubernetes_tracking_endpoint_is_exact(suffix):
    pytest.importorskip("mlflow")
    from mlguard.tracking.client import KUBERNETES_TRACKING_URI, validate_tracking_uri

    with pytest.raises(ValueError):
        validate_tracking_uri(KUBERNETES_TRACKING_URI + suffix)
    if suffix:
        with pytest.raises(ValueError):
            validate_tracking_uri(
                KUBERNETES_TRACKING_URI + suffix, allow_kubernetes=True
            )
    else:
        assert (
            validate_tracking_uri(KUBERNETES_TRACKING_URI, allow_kubernetes=True)
            == KUBERNETES_TRACKING_URI
        )


@pytest.mark.parametrize(
    "url",
    [
        "https://mlflow.mlguard.svc.cluster.local:5000",
        "http://operator@mlflow.mlguard.svc.cluster.local:5000",
        "http://mlflow.other.svc.cluster.local:5000",
        "http://mlflow.mlguard.svc.cluster.local:5001",
        "http://mlflow.mlguard.svc.cluster.local.example.org:5000",
    ],
)
def test_kubernetes_does_not_expand_trust(url):
    pytest.importorskip("mlflow")
    from mlguard.tracking.client import validate_tracking_uri

    with pytest.raises(ValueError):
        validate_tracking_uri(url, allow_kubernetes=True, allow_compose=True)


def test_kubernetes_settings_and_backward_compatible_endpoints(monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("mlflow")
    from mlguard.serving.config import load_settings
    from mlguard.tracking.client import KUBERNETES_TRACKING_URI, validate_tracking_uri

    data = yaml.safe_load((ROOT / "k8s/base/configmap.yaml").read_text())["data"]
    for key, value in data.items():
        if key.startswith("MLGUARD_SERVING_"):
            monkeypatch.setenv(key, value)
    cfg = load_settings(ROOT / "configs/serving.yaml")
    assert cfg.environment == "kubernetes" and cfg.allow_kubernetes
    assert cfg.tracking_uri == KUBERNETES_TRACKING_URI
    assert validate_tracking_uri("http://127.0.0.1:9345")
    assert validate_tracking_uri("http://mlflow:5000", allow_compose=True)


def test_scope_and_job_arguments(scripts):
    deploy, operator = scripts
    with pytest.raises(ValueError):
        deploy.Cluster("docker-desktop", "mlguard")
    with pytest.raises(ValueError):
        deploy.Cluster("mlguard", "default")
    assert deploy.Cluster("mlguard-final", "mlguard").context == "mlguard-final"
    assert (
        deploy.Cluster("mlguard-final-retry", "mlguard").context
        == "mlguard-final-retry"
    )
    cluster = deploy.Cluster("mlguard", "mlguard")
    assert cluster.command("get", "pods")[1:5] == [
        "--context",
        "mlguard",
        "--namespace",
        "mlguard",
    ]
    args = ["promote", "--reason", "literal ; | $()", "--actor", "review"]
    job = operator.job_spec("mlguard-runtime:rev1", args)
    pod = job["spec"]["template"]["spec"]
    assert pod["containers"][0]["args"] == args
    assert pod["containers"][0]["command"] == ["python", "-m", "mlguard.cli"]
    assert pod["restartPolicy"] == "Never" and job["spec"]["backoffLimit"] == 0
    env = {entry["name"]: entry["value"] for entry in pod["containers"][0]["env"]}
    assert env["MLGUARD_INCIDENTS"] == "/state/governance/incidents.sqlite"
    assert any(
        mount["name"] == "governance" and mount["mountPath"] == "/state/governance"
        for mount in pod["containers"][0]["volumeMounts"]
    )
    for name in (
        "recovery-plan",
        "recovery-execute",
        "recovery-verify",
        "incident-show",
    ):
        recovery_job = operator.job_spec("mlguard-runtime:rev1", [name])
        assert recovery_job["spec"]["template"]["spec"]["containers"][0]["args"] == [
            name
        ]
    assert job["spec"]["activeDeadlineSeconds"] <= 480
    assert (
        operator.job_spec("mlguard-runtime:rev1", args)["metadata"]["name"]
        != job["metadata"]["name"]
    )
    with pytest.raises(ValueError):
        operator.job_spec("mlguard-runtime:latest", args)
    with pytest.raises(ValueError):
        operator.job_spec("mlguard-runtime:rev1", ["shell"])


def test_context_cannot_alias_unrelated_cluster(scripts, monkeypatch):
    deploy, _ = scripts
    cluster = deploy.Cluster("mlguard", "mlguard")
    monkeypatch.setattr(
        cluster,
        "run",
        lambda *args: '{"contexts":[{"name":"mlguard","context":{"cluster":"other"}}]}',
    )
    with pytest.raises(RuntimeError, match="points elsewhere"):
        cluster.verify()


def test_rendered_manifests(scripts):
    if not shutil.which("kubectl"):
        pytest.skip("kubectl is needed to render Kustomize")
    deploy, _ = scripts
    docs = deploy.render("mlguard-runtime:rev1")
    provisional = deploy.render("mlguard-runtime:rev1", phase3_compatible=True)
    assert (
        next(x for x in provisional if x["kind"] == "ConfigMap")["data"][
            "MLFLOW_TRACKING_URI"
        ]
        == "http://mlflow:5000"
    )
    assert len(docs) == 13 and all(x["kind"] != "Job" for x in docs)
    assert all(
        x["metadata"]["namespace"] == "mlguard"
        for x in docs
        if x["kind"] != "Namespace"
    )
    by_name = {
        (x["kind"], x["metadata"]["name"]): x["spec"] for x in docs if "spec" in x
    }
    for component, kind in (("api", "Deployment"), ("mlflow", "StatefulSet")):
        spec = by_name[(kind, component)]
        template = spec["template"]
        pod = template["spec"]
        app = pod["containers"][0]
        assert spec["replicas"] == 1
        assert pod["securityContext"]["runAsUser"] == 10001
        assert pod["automountServiceAccountToken"] is False
        assert app["securityContext"]["allowPrivilegeEscalation"] is False
        assert app["resources"]["requests"] and app["resources"]["limits"]
        assert app["imagePullPolicy"] == "Never"
        assert all(
            template["metadata"]["labels"][key] == value
            for key, value in by_name[("Service", component)]["selector"].items()
        )
    assert {
        x["metadata"]["name"] for x in docs if x["kind"] == "PersistentVolumeClaim"
    } == {"mlguard-tracking", "mlguard-training", "mlguard-governance"}
    api = by_name[("Deployment", "api")]["template"]["spec"]["containers"][0]
    assert {
        key: api[key]["httpGet"]["path"]
        for key in ("startupProbe", "livenessProbe", "readinessProbe")
    } == {
        "startupProbe": "/health",
        "livenessProbe": "/health",
        "readinessProbe": "/ready",
    }
    assert next(m for m in api["volumeMounts"] if m["name"] == "governance")["readOnly"]
    assert by_name[("Service", "mlflow-headless")]["clusterIP"] == "None"
    tracking = by_name[("StatefulSet", "mlflow")]["template"]["spec"]["containers"][0]
    for probe in ("startupProbe", "livenessProbe", "readinessProbe"):
        assert tracking[probe]["httpGet"]["path"] == "/health"
        assert tracking[probe]["httpGet"]["httpHeaders"] == [
            {"name": "Host", "value": "127.0.0.1:5000"}
        ]


def test_cli_failures_propagate(scripts, monkeypatch):
    deploy, operator = scripts
    cluster = deploy.Cluster("mlguard", "mlguard")

    def call(cmd, **kwargs):
        assert kwargs["check"] and kwargs["timeout"] <= 60
        raise subprocess.CalledProcessError(4, cmd)

    monkeypatch.setattr(deploy.subprocess, "run", call)
    with pytest.raises(subprocess.CalledProcessError):
        cluster.run("get", "pods")

    attempts = iter([False, True, True])
    log_attempts = iter([False, True])

    def status(*args):
        assert args == ("job", "existing")
        if not next(attempts):
            raise subprocess.CalledProcessError(
                1,
                args,
                stderr="Unable to connect to the server: context deadline exceeded",
            )
        return {"status": {"conditions": [{"type": "Complete", "status": "True"}]}}

    def logs(*args):
        assert args == ("logs", "job/existing", "-c", "operator")
        if not next(log_attempts):
            raise subprocess.CalledProcessError(1, args, stderr="TLS handshake timeout")
        return '{"champion":"1"}'

    monkeypatch.setattr(cluster, "get", status)
    monkeypatch.setattr(cluster, "run", logs)
    monkeypatch.setattr(operator.time, "sleep", lambda _: None)
    assert operator.result(operator.wait_job(cluster, "existing")) == {"champion": "1"}
