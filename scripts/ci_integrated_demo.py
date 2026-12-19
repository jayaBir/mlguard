"""Run the full governance and observability lifecycle on a disposable CI Kind node."""

import argparse
import base64
import json
import os
import secrets
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import httpx
import numpy as np
import yaml
from ci_kind import NODE_IMAGE, StagingCluster, command, configure_pod
from ci_smoke import image_evidence
from demo_k8s import active_pod, forward, inference, request, require, run_demo, until
from demo_observability_k8s import Observations
from deploy_k8s import render

from mlguard.config import DATASET_NAME
from mlguard.data.ingestion import load_dataset
from mlguard.drift.commands import KUBERNETES_SERVING_URI
from mlguard.drift.detector import load_policy

EXPORT_DIR = "/tmp/mlguard-drift/reports"


class IntegratedObservations(Observations):
    dashboard_views = ("api", "governance", "runtime", "drift")

    def __init__(self, cluster, report, password, image_id, export):
        super().__init__(cluster, report, password, False)
        self.image_id = image_id
        self.export = export

    def sample(self, expression):
        pod = self.ready_pod("prometheus")["metadata"]["name"]
        with forward(self.cluster, "pod/" + pod, 9090) as http:

            def check():
                data = self.get(http, "/api/v1/query", {"query": expression})
                return data["data"]["result"] if data else None

            return until(
                check, f"Missing live Prometheus result: {expression}", seconds=100
            )

    def alert(self, name, state):
        selector = f'ALERTS{{alertname="{name}",alertstate="{state}"}}'
        query = (
            f"max_over_time({selector}[5m]) == 1" if state == "pending" else selector
        )
        return self.sample(query)

    def resolved(self, name):
        return self.sample(
            f'absent(ALERTS{{alertname="{name}"}}) and on() (max(up{{job="mlguard"}}) == 1)'
        )

    def __call__(self, scenario, **context):
        super().__call__(scenario, **context)
        if scenario in {"initial", "persistent"}:
            for name in ("api", "mlflow"):
                pod = until(lambda: active_pod(self.cluster, name), f"No {name} Pod")
                ids = self.cluster.container_configs(pod)
                require(
                    set(ids.values()) == {self.image_id},
                    "Running application image mismatch",
                )
                self.report.setdefault("running_configuration_ids", {}).setdefault(
                    scenario, {}
                )[name] = ids
        if scenario == "mlflow_outage":
            self.report["mlflow_alert"] = {
                state: self.alert("MLGuardMLflowUnavailable", state)
                for state in ("pending", "firing")
            }
        if scenario == "mlflow_recovered":
            self.report["mlflow_alert"]["resolved"] = self.resolved(
                "MLGuardMLflowUnavailable"
            )
        if scenario == "before_api_recreation":
            pod = context["api"]["metadata"]["name"]
            reports = self.reports(pod)
            require(
                bool(reports), "No completed reports to export before Pod replacement"
            )
            path = self.export.with_name("pod-local-report-export.json")
            path.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
            self.report["reports_before_replacement"] = {
                "file": path.name,
                "ids": sorted(reports),
            }
        if scenario == "api_recreated":
            pod = context["api"]["metadata"]["name"]
            require(
                not self.reports(pod),
                "Pod-local reports unexpectedly survived replacement",
            )
            self.report["pod_local_reports_removed_on_replacement"] = True

    def reports(self, pod):
        raw = self.cluster.run(
            "exec",
            "pod/" + pod,
            "-c",
            "api",
            "--",
            "python",
            "-c",
            "import json; from pathlib import Path; "
            f"print(json.dumps([json.loads(p.read_text()) for p in Path({EXPORT_DIR!r}).glob('*.json')]))",
        )
        return {item["report_id"]: item for item in json.loads(raw)}

    def rollback(self, target, incumbent, job):
        require(
            job("drift-reference", "--version", incumbent)["status"] == "AVAILABLE",
            "Incumbent has no sealed drift reference",
        )
        paths = job(
            "import runpy,sys; "
            "sys.path.insert(0,'/app/scripts'); "
            f"sys.argv=['integrated_cohorts.py',{target!r},{incumbent!r}]; "
            "runpy.run_path('/app/scripts/integrated_cohorts.py',run_name='__main__')",
            diagnostic=True,
        )["paths"]
        previous = job("champion")
        history = job("audit")
        require(str(previous["version"]) == incumbent, "Unexpected starting champion")
        evidence = self.drift_windows(incumbent, job)
        require(
            job("champion") == previous and job("audit") == history,
            "Drift changed governance state",
        )
        encoded = base64.b64encode(json.dumps(evidence["shifted"]).encode()).decode()
        windows = job(
            "import base64,json; from pathlib import Path; "
            f"data=json.loads(base64.b64decode({encoded!r})); "
            "paths=[Path('/state/training/integrated-simulation')/f'window-{i}.json' for i in range(len(data))]; "
            "[p.write_text(json.dumps(d)) for p,d in zip(paths,data,strict=True)]; "
            "print(json.dumps(list(map(str,paths))))",
            diagnostic=True,
        )
        drift_plan = job(
            "recovery-plan",
            "--category",
            "FEATURE_DRIFT",
            *[argument for p in windows for argument in ("--window-report", p)],
        )
        require(
            drift_plan["action"] == "COLLECT_LABELS"
            and job("audit") == history
            and job("champion") == previous,
            "Drift planning changed governance state",
        )
        plan = job(
            "recovery-plan",
            "--category",
            "PERFORMANCE_DEGRADATION",
            "--target",
            target,
            "--observations",
            paths[0],
            "--reference-cohort",
            paths[1],
            "--cohort-kind",
            "simulation",
        )
        require(
            plan["action"] == "RECOMMEND_ROLLBACK"
            and datetime.fromisoformat(plan["expires_at"]) > datetime.now(UTC)
            and [
                item["kind"]
                for item in job("incident-show", "--incident", plan["incident_id"])
            ]
            == ["plan"]
            and job("champion") == previous,
            "Recovery plan is invalid or already acted upon",
        )
        job(
            "recovery-execute",
            "--incident",
            plan["incident_id"],
            "--plan-id",
            plan["plan_id"],
            "--actor",
            "phase9-operator",
            "--reason",
            "Authorized isolated synthetic recovery",
        )
        info, _ = inference(self.cluster, target, {"http_503": 0})
        resolved = until(
            lambda: self.verify_incident(job, plan["incident_id"]),
            "Recovery verification did not obtain a stable serving snapshot",
            seconds=100,
        )
        require(
            resolved["status"] == "RESOLVED"
            and resolved["governance_event"]["artifact"]["sha256"]
            == info["artifact_digest"],
            "Rollback did not match serving and governance evidence",
        )
        kinds = [
            event["kind"]
            for event in job("incident-show", "--incident", plan["incident_id"])
        ]
        require(
            {"plan", "authorized", "resolved"} <= set(kinds),
            "Incident history incomplete",
        )
        self.report["recovery"] = {
            "plan": plan,
            "resolved": resolved,
            "incident_events": kinds,
            "drift_only_action": drift_plan["action"],
            "restored": target,
            "artifact_digest": info["artifact_digest"],
        }
        self.report["drift_alert"]["resolved"] = self.resolved("MLGuardSustainedDrift")
        self.report["observation_reset"] = self.sample(
            "mlguard_drift_window_observations < 16 and on(job,instance) "
            f"(mlguard_drift_consecutive_critical_windows == 0) and on(job,instance) "
            f'mlguard_loaded_model_info{{version="{target}"}}'
        )

    @staticmethod
    def verify_incident(job, incident):
        try:
            return job(
                "recovery-verify",
                "--incident",
                incident,
                "--serving-url",
                KUBERNETES_SERVING_URI,
            )
        except RuntimeError as exc:
            if not any(
                message in str(exc)
                for message in (
                    "did not return bounded smoke evidence",
                    "Serving model changed during",
                )
            ):
                raise
            return None

    def drift_windows(self, version, job):
        started = time.monotonic()
        pod = until(lambda: active_pod(self.cluster, "api"), "No API Pod")["metadata"][
            "name"
        ]
        training = job(
            "import json; from pathlib import Path; "
            "p=sorted(Path('/state/training').glob('*/split_manifest.json'))[0]; "
            "print(json.dumps(json.loads(p.read_text())['training_rows']))",
            diagnostic=True,
        )
        data = load_dataset(DATASET_NAME).features.loc[training]
        policy = load_policy(Path("configs/drift.yaml"))
        reference = data.iloc[
            np.linspace(0, len(data) - 1, policy.window_size, dtype=int)
        ]
        shifted = reference.copy()
        first, second = shifted.columns[:2]
        shifted[first] += 6 * data[first].std()
        shifted[second] = (
            shifted[second].mean() + (shifted[second] - shifted[second].mean()) * 6
        )
        incumbent = job("drift-reference", "--version", version)["model"]
        tiny = job(
            "import json; from pathlib import Path; "
            "from mlguard.config import DATASET_NAME; from mlguard.data.ingestion import load_dataset; "
            f"p=Path('/state/training/integrated-simulation/insufficient.csv'); "
            f"load_dataset(DATASET_NAME).features.loc[{training[:10]!r}].to_csv(p,index=False); "
            "print(json.dumps({'path':str(p)}))",
            diagnostic=True,
        )["path"]
        short = job("drift-evaluate", "--version", version, "--observations", tiny)
        require(
            short["status"] == "INSUFFICIENT_DATA",
            "Small offline window was not classified correctly",
        )
        with forward(self.cluster, "pod/" + pod) as http:

            def submit(frame):
                rows = frame.to_dict("records")
                for start in range(0, len(rows), 16):
                    request(
                        http,
                        "POST",
                        "/predict/batch",
                        200,
                        version=version,
                        payload={"observations": rows[start : start + 16]},
                    )

            def window(frame):
                previous = self.reports(pod)
                submit(frame)
                return until(
                    lambda: next(
                        (
                            r
                            for key, r in self.reports(pod).items()
                            if key not in previous and r["model"] == incumbent
                        ),
                        None,
                    ),
                    "No completed model-bound online drift window",
                    seconds=45,
                )

            # A few inference requests already exercised the promoted snapshot.
            # Feed one reference-like window to align the next windows to a known boundary.
            def metrics():
                try:
                    response = http.get("/metrics")
                    return response.text if response.is_success else None
                except httpx.TransportError:
                    return None

            metric = until(metrics, "No metrics")
            line = next(
                x
                for x in metric.splitlines()
                if x.startswith("mlguard_drift_window_observations ")
            )
            partial = int(float(line.split()[1]))
            normal = window(reference.iloc[: policy.window_size - partial])
            require(
                normal["status"] in ("NORMAL", "WARNING"),
                "Reference-like window was critical",
            )
            critical = [window(shifted), window(shifted)]
        require(
            all(r["feature_status"] == "CRITICAL" for r in critical),
            "Shifted windows did not measure critical feature drift",
        )
        self.report["drift_alert"] = {
            state: self.alert("MLGuardSustainedDrift", state)
            for state in ("pending", "firing")
        }
        self.report["drift_telemetry"] = {
            "features": self.sample("mlguard_drift_feature_psi > 0"),
            "prediction": self.sample("mlguard_drift_prediction_psi >= 0"),
            "seconds": time.monotonic() - started,
        }
        self.grafana()
        pod_name = self.ready_pod("grafana")["metadata"]["name"]
        with forward(self.cluster, "pod/" + pod_name, 3000) as grafana:

            def drift_datasource():
                response = self.get(
                    grafana,
                    "/api/datasources/proxy/uid/mlguard-prometheus/api/v1/query",
                    {"query": "mlguard_drift_feature_psi > 0"},
                    ("admin", self.password),
                )
                return response["data"]["result"] if response else None

            self.report["grafana_drift_datasource"] = until(
                drift_datasource, "Grafana drift datasource returned no live data"
            )
        latest = {"reference_like": normal, "shifted": critical, "insufficient": short}
        self.export.write_text(json.dumps(latest, indent=2) + "\n", encoding="utf-8")
        self.report["exported_drift_reports"] = self.export.name
        return latest


@contextmanager
def tracking_outage(cluster):
    cluster.verify()
    cluster.run("scale", "statefulset/mlflow", "--replicas=0")
    try:
        yield
    finally:
        cluster.run("scale", "statefulset/mlflow", "--replicas=1")


def deploy_observed(
    cluster, image, *, observed, phase3_compatible, timings, password, revision
):
    require(
        observed and not phase3_compatible, "Expected the committed observed overlay"
    )
    cluster.verify(fresh=True)
    require(
        cluster.get("storageclass", "standard")["provisioner"]
        == "rancher.io/local-path",
        "Expected Kind local-path storage",
    )
    command("kind", "load", "docker-image", image, "--name", cluster.name, timeout=300)
    namespace, *manifests = render(image, observed=True)
    require(
        namespace["kind"] == "Namespace"
        and namespace["metadata"]["name"] == cluster.namespace,
        "Unexpected rendered namespace",
    )
    namespace["metadata"]["labels"]["mlguard.io/staging-owner"] = cluster.name
    cluster.run("create", "-f", "-", data=yaml.safe_dump(namespace))
    cluster.verify()
    secret = {
        "apiVersion": "v1",
        "kind": "Secret",
        "metadata": {"name": "grafana-admin"},
        "stringData": {"password": password},
        "type": "Opaque",
    }
    cluster.run("create", "-f", "-", data=yaml.safe_dump(secret))
    for manifest in manifests:
        require(
            manifest["metadata"]["namespace"] == cluster.namespace,
            "Manifest escaped staging",
        )
        if manifest["kind"] in ("Deployment", "StatefulSet") and manifest["metadata"][
            "name"
        ] in ("api", "mlflow"):
            configure_pod(manifest["spec"]["template"]["spec"], image, False)
    manifest = yaml.safe_dump_all(manifests)
    cluster.run("apply", "--dry-run=server", "-f", "-", data=manifest)
    cluster.run("apply", "-f", "-", data=manifest)
    cluster.run(
        "rollout",
        "status",
        "statefulset/mlflow",
        "--timeout=300s",
        "--request-timeout=0",
        timeout=315,
    )
    return revision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-recovery", action="store_true", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    require(
        os.getenv("GITHUB_ACTIONS") == "true"
        and os.getenv("RUNNER_OS") == "Linux"
        and args.revision == os.getenv("GITHUB_SHA")
        and args.revision == command("git", "rev-parse", "HEAD"),
        "Expected a dedicated Actions runner and exact committed source",
    )
    image = f"mlguard-integrated:sha-{args.revision}"
    evidence = image_evidence(image, args.revision)
    password = secrets.token_urlsafe(32)
    name = "mlguard-ci-" + uuid4().hex[:16]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "cluster": name,
        "image": evidence,
        "jobs": [],
        "http_503": 0,
        "monitoring": {},
    }
    with TemporaryDirectory(prefix="mlguard-integrated-") as temp:
        config = Path(temp) / "kubeconfig"
        cluster = StagingCluster(name, config)
        observe = IntegratedObservations(
            cluster,
            report["monitoring"],
            password,
            evidence["id"],
            args.report.with_name("drift-reports.json"),
        )
        try:
            command(
                "kind",
                "create",
                "cluster",
                "--name",
                name,
                "--kubeconfig",
                str(config),
                "--image",
                NODE_IMAGE,
                "--wait",
                "180s",
                timeout=360,
            )
            run_demo(
                cluster,
                image,
                False,
                report,
                observe=observe,
                deploy_fn=lambda *a, **kw: deploy_observed(
                    *a, **kw, password=password, revision=args.revision
                ),
                rollback_fn=observe.rollback,
                outage=lambda: tracking_outage(cluster),
            )
            report["completed"] = True
        finally:
            try:
                command(
                    "kind",
                    "delete",
                    "cluster",
                    "--name",
                    name,
                    "--kubeconfig",
                    str(config),
                    timeout=120,
                )
                report["cluster_removed"] = True
            finally:
                selected = (
                    "cluster",
                    "image",
                    "initial_state",
                    "monitoring",
                    "bootstrap_gates",
                    "bootstrap_provenance",
                    "bootstrap_seconds",
                    "model_lifecycle",
                    "persistence",
                    "mlflow_outage",
                    "audited_alias_restored",
                    "replacement",
                    "rollout_history",
                    "completed",
                    "cluster_removed",
                    "cgroups",
                )
                args.report.write_text(
                    json.dumps(
                        {key: report[key] for key in selected if key in report},
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )


if __name__ == "__main__":
    main()
