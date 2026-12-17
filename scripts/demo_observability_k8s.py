"""Run the existing governance demonstration with real monitoring observations."""

import argparse
import base64
import hashlib
import json
import secrets
import subprocess
import tarfile
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import httpx
import yaml
from demo_k8s import ROW, active_pod, forward, require, run_demo, until
from deploy_k8s import OBSERVED_PROFILES, Cluster, render, scope_options


def configuration_digest(image, architecture):
    with TemporaryDirectory(prefix="mlguard-image-identity-") as scratch:
        archive = Path(scratch) / "image.tar"
        subprocess.run(
            [
                "docker",
                "image",
                "save",
                "--platform",
                f"linux/{architecture}",
                "--output",
                str(archive),
                image,
            ],
            check=True,
            timeout=300,
        )
        with tarfile.open(archive) as exported:
            manifest = json.load(exported.extractfile("manifest.json"))
            if len(manifest) != 1:
                raise ValueError("Expected exactly one platform image manifest")
            config = exported.extractfile(manifest[0]["Config"]).read()
    return "sha256:" + hashlib.sha256(config).hexdigest()


class Observations:
    dashboard_views = ("api", "governance", "runtime")

    def __init__(self, cluster, report, password, prebootstrap_only, development=False):
        self.cluster = cluster
        self.report = report
        self.password = password
        self.prebootstrap_only = prebootstrap_only
        self.development = development
        self.fresh_namespace = False
        self.resume_uninitialized = False

    def ready_pod(self, name):
        return until(lambda: self._running(name), f"{name} Pod not ready", seconds=420)

    def _running(self, name):
        for pod in self.cluster.get(
            "pods", "-l", f"app.kubernetes.io/component={name}"
        )["items"]:
            if any(
                c["type"] == "Ready" and c["status"] == "True"
                for c in pod.get("status", {}).get("conditions", [])
            ):
                return pod
        return None

    @staticmethod
    def get(http, path, params=None, auth=None):
        try:
            response = http.get(path, params=params, auth=auth)
            return response.json() if response.is_success else None
        except (httpx.TransportError, ValueError):
            return None

    def __call__(self, scenario, **context):
        target = self.ready_pod("prometheus")["metadata"]["name"]
        with forward(self.cluster, "pod/" + target, 9090) as prom:

            def query(expression, timestamp=None):
                params = {"query": expression}
                if timestamp is not None:
                    params["time"] = timestamp
                result = self.get(prom, "/api/v1/query", params)
                return result["data"]["result"] if result else []

            def wait(expression):
                return until(
                    lambda: query(expression),
                    f"Missing telemetry: {expression}",
                    seconds=120,
                )

            if scenario in {"initial", "api_recreated"}:
                address = context["api"]["status"]["podIP"]
                self.report[scenario] = wait(
                    f'up{{job="mlguard",instance="{address}:8000"}} == 1'
                )
                if scenario == "api_recreated":
                    old_target = self.report["initial"][0]["metric"]["instance"]
                    if old_target != f"{address}:8000":
                        self.report["old_target_removed"] = wait(
                            f'absent(up{{job="mlguard",instance="{old_target}"}})'
                        )
                    else:
                        old_start = self.report["api_process_start"][0]["value"][1]
                        self.report["replacement_process_start"] = wait(
                            f'process_start_time_seconds{{job="mlguard",instance="{old_target}"}} > {old_start}'
                        )
                if scenario == "initial":
                    self.report["api_process_start"] = wait(
                        f'process_start_time_seconds{{job="mlguard",instance="{address}:8000"}}'
                    )
                    self.report["initial_admission"] = wait(
                        "mlguard_admission_state == 0"
                    )
                    self.report["pending_alert"] = wait(
                        'max_over_time(ALERTS{alertname="MLGuardServingUnavailable",alertstate="pending"}[10m]) == 1'
                    )
                    self.report["firing_alert"] = wait(
                        'ALERTS{alertname="MLGuardServingUnavailable",alertstate="firing"}'
                    )
                    self.grafana()
                    if self.prebootstrap_only:
                        pod = context["api"]
                        self.cluster.run(
                            "delete", "pod", pod["metadata"]["name"], "--wait=false"
                        )
                        replacement = until(
                            lambda: active_pod(
                                self.cluster, "api", pod["metadata"]["uid"]
                            ),
                            "No replacement API Pod",
                        )
                        self("api_recreated", api=replacement)
            elif scenario in {
                "bootstrapped",
                "promoted",
                "rolled_back",
                "alias_restored",
                "mlflow_recovered",
            }:
                version = context["version"]
                self.report[scenario] = wait(
                    f'mlguard_loaded_model_info{{version="{version}"}} and on(instance,job) (mlguard_admission_state == 1)'
                )
                until(
                    lambda: query(
                        'absent(ALERTS{alertname="MLGuardServingUnavailable",alertstate="firing"}) and on() (max(up{job="mlguard"}) == 1)'
                    ),
                    "Serving-unavailable alert did not resolve",
                    seconds=120,
                )
                if scenario == "bootstrapped":
                    self.traffic()
                    self.report["observations"] = wait(
                        "mlguard_inference_observations_total > 0"
                    )
                    self.report["validation_rejections"] = wait(
                        'sum(mlguard_inference_rejections_total{reason=~"invalid_json|invalid_input|request_too_large|batch_limit_exceeded"}) >= 5'
                    )
                    self.report["execution_latency"] = wait(
                        "sum(mlguard_inference_duration_seconds_count) > 0"
                    )
                    self.report["refresh_interruptions"] = wait(
                        "mlguard_refresh_interruptions_total > 0"
                    )
            elif scenario == "unauthorized_alias":
                self.report[scenario] = wait(
                    'mlguard_model_verification_failures_total{reason="unauthorized_alias"} > 0'
                )
                self.report["alias_alert"] = wait(
                    'ALERTS{alertname="MLGuardServingUnavailable",alertstate="firing"}'
                )
            elif scenario == "mlflow_outage":
                self.report[scenario] = wait(
                    'increase(mlguard_registry_interactions_total{outcome="failure"}[2m]) > 0 and on(instance,job) (up{job="mlguard"} == 1)'
                )
            elif scenario == "persistent":
                expression = 'up{job="mlguard"} == 1'
                previous = wait(expression)
                stamp = previous[0]["value"][0]
                replacement_started = time.time()
                for component in ("prometheus", "grafana"):
                    old = self.ready_pod(component)
                    self.cluster.run(
                        "delete", "pod", old["metadata"]["name"], "--wait=false"
                    )
                    until(
                        lambda: (
                            (pod := self._running(component))
                            and pod["metadata"]["uid"] != old["metadata"]["uid"]
                        ),
                        f"{component} did not restart",
                        seconds=420,
                    )
                new = self.ready_pod("prometheus")["metadata"]["name"]
                with forward(self.cluster, "pod/" + new, 9090) as restored:

                    def samples(query, **params):
                        result = self.get(
                            restored, "/api/v1/query", {"query": query, **params}
                        )
                        return result["data"]["result"] if result else None

                    until(
                        lambda: samples(expression, time=stamp) == previous,
                        "Historical scrape was lost",
                    )
                    self.report["target_after_recreation"] = until(
                        lambda: samples(
                            f'timestamp(up{{job="mlguard"}} == 1) > {replacement_started}'
                        ),
                        "API scrape did not recover",
                    )
                self.grafana()
                self.report[scenario] = previous
                self.report["monitoring_cgroups"] = {
                    component: self.cluster.run(
                        "exec",
                        "pod/" + self.ready_pod(component)["metadata"]["name"],
                        "--",
                        "sh",
                        "-c",
                        "for i in memory.current memory.peak memory.events cpu.stat; do if [ -r /sys/fs/cgroup/$i ]; then echo $i; cat /sys/fs/cgroup/$i; fi; done",
                    )
                    for component in ("prometheus", "grafana")
                }

    def grafana(self):
        pod = self.ready_pod("grafana")["metadata"]["name"]
        auth = ("admin", self.password)
        with forward(self.cluster, "pod/" + pod, 3000) as grafana:
            self.report["dashboards"] = {
                view: until(
                    lambda: self.get(
                        grafana, f"/api/dashboards/uid/mlguard-{view}", auth=auth
                    ),
                    f"Missing Grafana dashboard {view}",
                )["dashboard"]
                for view in self.dashboard_views
            }
            query = "/api/datasources/proxy/uid/mlguard-prometheus/api/v1/query"
            self.report["grafana_query"] = until(
                lambda: self.get(
                    grafana, query, {"query": "mlguard_admission_state"}, auth
                ),
                "Grafana could not query Prometheus",
            )
            require(
                bool(self.report["grafana_query"]["data"]["result"]),
                "Grafana query returned no serving data",
            )

    def traffic(self):
        pod = until(lambda: active_pod(self.cluster, "api"), "Missing API Pod")
        results = []
        with forward(self.cluster, "pod/" + pod["metadata"]["name"]) as api:
            for payload, status in (
                ({"content": "{"}, 422),
                ({"json": {}}, 422),
                ({"json": {**ROW, "mean radius": True}}, 422),
                ({"content": "x" * 262145}, 413),
            ):
                require(
                    api.post("/predict", **payload).status_code == status,
                    "Invalid traffic was not rejected",
                )
            require(
                api.post(
                    "/predict/batch", json={"observations": [ROW] * 65}
                ).status_code
                == 422,
                "Oversized batch was not rejected",
            )
            start = time.monotonic()
            for _ in range(48):
                began = time.monotonic()
                response = api.post("/predict/batch", json={"observations": [ROW, ROW]})
                require(
                    response.status_code in (200, 503),
                    "Unexpected bounded workload status",
                )
                results.append(
                    {
                        "status": response.status_code,
                        "seconds": time.monotonic() - began,
                    }
                )
                time.sleep(0.25)
        self.report["bounded_traffic"] = {
            "observations": 2 * sum(r["status"] == 200 for r in results),
            "seconds": time.monotonic() - start,
            "requests": results,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    scope_options(parser)
    parser.add_argument("--prebootstrap-only", action="store_true")
    parser.add_argument(
        "--resume-uninitialized",
        action="store_true",
        help="Resume a provisional rollout with no bootstrap Job and no audit database",
    )
    parser.add_argument(
        "--development",
        action="store_true",
        help="Allow explicitly dirty development evidence for a provisional run",
    )
    args = parser.parse_args()
    cluster = Cluster(args.context, args.namespace)
    if cluster.context not in OBSERVED_PROFILES:
        parser.error("Use an allowlisted dedicated observability profile")
    cluster.verify()
    exists = bool(
        cluster.run(
            "get", "namespace", cluster.namespace, "--ignore-not-found", "-o", "name"
        ).strip()
    )
    if args.resume_uninitialized and not args.development:
        parser.error(
            "Uninitialized rollout recovery is for provisional development verification only"
        )
    if exists != args.resume_uninitialized:
        parser.error(
            "Use a fresh profile, or explicitly resume a provisional uninitialized rollout"
        )
    architecture = cluster.get("nodes")["items"][0]["status"]["nodeInfo"][
        "architecture"
    ]
    digest = configuration_digest(args.image, architecture)
    if args.resume_uninitialized:
        password = base64.b64decode(
            cluster.get("secret", "grafana-admin")["data"]["password"], validate=True
        ).decode()
    else:
        password = secrets.token_urlsafe(32)
        namespace = render(args.image, observed=True)[0]
        cluster.run("apply", "-f", "-", data=yaml.safe_dump(namespace))
        secret = {
            "apiVersion": "v1",
            "kind": "Secret",
            "metadata": {"name": "grafana-admin"},
            "type": "Opaque",
            "data": {"password": base64.b64encode(password.encode()).decode()},
        }
        cluster.run("create", "-f", "-", data=yaml.safe_dump(secret))
    report = {
        "jobs": [],
        "http_503": 0,
        "monitoring": {},
        "prebootstrap_only": args.prebootstrap_only,
        "development": args.development,
        "resumed_uninitialized": args.resume_uninitialized,
    }
    observe = Observations(
        cluster,
        report["monitoring"],
        password,
        args.prebootstrap_only,
        args.development,
    )
    observe.fresh_namespace = True
    observe.resume_uninitialized = args.resume_uninitialized
    directory = Path(".mlguard/observability")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"k8s-{uuid4().hex[:12]}.json"
    try:
        run_demo(cluster, args.image, False, report, observe=observe)
        require(
            report["running_image"]["image_id"].endswith(digest),
            "Initial API Pod image differs from the local exported image configuration",
        )
        for pod in cluster.get("pods")["items"]:
            for status in pod.get("status", {}).get("containerStatuses", []):
                if status["image"].rsplit("/", 1)[-1] == args.image.rsplit("/", 1)[-1]:
                    require(
                        status["imageID"].endswith(digest),
                        "A workload used a different application image",
                    )
        report["verified_image_configuration"] = digest
    except subprocess.CalledProcessError as exc:
        report["error"] = exc.stderr.strip() if exc.stderr else str(exc)
        raise
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
