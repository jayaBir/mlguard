# Local observability

MLGuard exposes an application-scoped Prometheus registry at `GET /metrics`. Prometheus 3.13.5 scrapes every five seconds with a three-second timeout, evaluates 17 recording and seven alert rules every five seconds, and retains up to two days or approximately 256 MB of TSDB blocks. Allow additional disk for the WAL and head block. Grafana 12.4.16 provisions the API, governance, and runtime views using datasource UID `mlguard-prometheus`. Both container images are digest-pinned. The Python client is pinned at 0.26.0.

```mermaid
flowchart LR
    Client --> ReadyService[Readiness-filtered inference Service] --> API[FastAPI]
    API --> Loader[Governed champion verification]
    API --> Registry[Read-only metric registry]
    Loader --> Registry
    Prometheus -->|pull via unready Pod DNS| Registry
    Prometheus --> TSDB[(Local samples and rule results)]
    Grafana -->|PromQL| Prometheus
```

```mermaid
flowchart LR
    Boundary[HTTP boundary] --> HTTP[Request count, status and latency]
    Execution[Admitted model execution] --> Inference[Model latency and successful observations]
    Manager[Manager state machine] --> State[State time, refresh interruption and freshness]
    Alias[Read-only registry lookup] --> Dependency[Observed lookup outcome]
```

## Metric contract

The names below have the `mlguard_` prefix. Standard Linux process CPU, RSS and start time and Python GC metrics are collected where supported. RSS, container working set, resource limits and node capacity are distinct measurements.

| Metric | Type | Labels and meaning |
| --- | --- | --- |
| `http_requests_total` | Counter | Bounded method, route and observed status. Unknown routes use `unmatched`, unknown methods `OTHER`. |
| `http_request_duration_seconds` | Histogram | Method and route, complete request-boundary duration. |
| `http_requests_in_flight` | Gauge | Current request boundaries, including the active scrape. |
| `inference_requests_total` | Counter | `operation` (`single`, `batch`) and status. One batch is one HTTP request. |
| `inference_observations_total` | Counter | Operation and successful model observations associated with an HTTP 200 response start. The count can include observations whose response body fails during delivery, and gives no guarantee of client receipt. |
| `inference_duration_seconds` | Histogram | Operation and model execution latency after admission, including execution failures. |
| `inference_batch_size` | Histogram | Successful batch sizes with upper bounds 1, 2, 4, 8, 16, 32, 64, 128 and 256. |
| `inference_rejections_total` | Counter | Operation and bounded rejection reason for HTTP 413, 422 and 503. |
| `inference_execution_failures_total` | Counter | Operation and exceptions during model execution. |
| `model_refresh_total` | Counter | `outcome` (`attempt`, `success`, `failure`, `cancelled`). |
| `model_refresh_duration_seconds` | Histogram | Monotonic elapsed refresh duration. |
| `serving_state`, `serving_state_transitions_total`, `serving_state_duration_seconds_total` | Gauge, counters | Recorded state, entries and time, labeled by `state`. |
| `admission_duration_seconds_total` | Counter | `status` (`eligible`, `blocked`). Recorded manager time clipped to freshness expiration. |
| `refresh_interruptions_total`, `refresh_interruption_duration_seconds` | Counter, histogram | Refreshes entered from fresh READY, and their completed interruption duration. |
| `model_verification_failures_total` | Counter | Bounded `reason` for verification failure or invalidation. |
| `cached_model`, `verification_fresh`, `admission_state` | Gauges | Snapshot presence, deadline freshness, and recorded READY combined with freshness. |
| `readiness_observed` | Gauge | Last completed `/ready` result, `probe="http"`; absent before a check. |
| `last_successful_verification_timestamp_seconds`, `verification_max_age_seconds` | Gauges | Unix time of the last published verification and configured maximum age. The timestamp is absent before success. |
| `loaded_model_info` | Gauge | Current cached `version` only. Replacing the cache removes the previous live series. |
| `registry_interactions_total`, `registry_last_observation` | Counter, gauge | Observed alias lookup outcomes, and last outcome for `dependency="mlflow"`. Absent before a lookup. |

The HTTP and inference histograms use the client defaults from 0.005 through 10 seconds. Refresh histograms use 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 30 and 60 seconds. Histograms also include `+Inf`. A disconnect delivered before response headers is counted as `status="disconnect"`; after headers the observed status is retained. Labels omit raw paths, request IDs, input values, probabilities, hashes and exception text.

Liveness, inference readiness and scrape health serve different purposes. The Kubernetes `api-metrics` headless Service publishes unready addresses; the inference Service continues to filter them. DNS discovery needs no token or RBAC. Scraping reads memory without verifying artifacts or altering audit state. Manager state durations record observed transitions, freshness clips eligibility at the deadline, and sampled admission can miss brief transitions and unobserved evidence changes. Quantiles are histogram estimates. Rules apply `rate` to individual counters before aggregation, and no-data ratios remain absent when the denominator is zero.

## Run and validate

```powershell
python -m pip install -c constraints-serving.txt -e '.[dev,serving,serving-test]'
python -m mlguard.serving
curl.exe http://127.0.0.1:8000/metrics

$rules = (Resolve-Path monitoring/prometheus).Path
$prom = 'prom/prometheus:v3.13.5@sha256:aafa9d694e6a883c02db516d9f6e5b84e14195f49a2a6456a4cca815edda72b9'
$mount = "type=bind,source=$rules,target=/rules,readonly"
docker run --rm --network none --entrypoint /bin/promtool --mount $mount $prom check config /rules/prometheus.yml /rules/kubernetes.yml
docker run --rm --network none --entrypoint /bin/promtool --mount $mount $prom check rules /rules/recording_rules.yml /rules/alert_rules.yml
docker run --rm --network none --entrypoint /bin/promtool --mount $mount $prom test rules /rules/rules_test.yml
```

For Compose create a private password file under `.mlguard`, set `MLGUARD_GRAFANA_PASSWORD_FILE` to its absolute path, and set `MLGUARD_IMAGE` to the instrumented image. PowerShell uses `$env:NAME`; Linux shells use `export NAME=value` and `curl`. The monitoring interfaces bind to loopback. Use Grafana's `admin` account with the supplied password. Both deployments disable anonymous access and automatic optional plugin installation. Grafana's writable data is ephemeral; its dashboards return from provisioning. Prometheus keeps its data on a named volume or PVC.

```powershell
docker compose -f compose.yaml -f compose.monitoring.yaml up -d
docker compose -f compose.yaml -f compose.monitoring.yaml stop prometheus grafana
python scripts/demo_observability.py --image IMAGE
```

The isolated Compose demo checks prebootstrap alerting, explicit bootstrap, controlled traffic, MLflow outage and monitoring recreation. Pass `--prebootstrap-only` to exercise monitoring before training. The application's original Compose command requires no monitoring services.

```powershell
minikube start -p mlguard-observed-final --driver=docker --container-runtime=containerd --nodes=1 --cpus=3 --memory=2750 --kubernetes-version=v1.35.1 --keep-context
kubectl kustomize k8s/overlays/observed
python scripts/demo_observability_k8s.py --context mlguard-observed-final --namespace mlguard --image IMAGE
kubectl --context mlguard-observed-final -n mlguard port-forward --address=127.0.0.1 service/prometheus 9090:9090
kubectl --context mlguard-observed-final -n mlguard port-forward --address=127.0.0.1 service/grafana 3000:3000
```

The demo creates its own local Grafana secret. For manual deployment use the managed namespace and `kubectl -n mlguard create secret generic grafana-admin --from-file=password=PATH_TO_PRIVATE_FILE` in the dedicated context before running `scripts/deploy_k8s.py --observed`. Stop monitoring with `kubectl --context mlguard-observed-final -n mlguard scale deployment/prometheus deployment/grafana --replicas=0` to retain the PVC. A provisional demonstration can use `--development` with a unique image from the development builder. The guarded `--resume-uninitialized` option also requires development mode, exact matching workloads, no Jobs and no audit database. An uninterrupted final acceptance run requires the committed-source image and fresh storage.

The observed overlay caps numerical-library threads and stages monitoring after MLflow becomes ready. API, MLflow and Grafana retain their health probes with a seven-minute startup allowance. Prometheus and Grafana each request 50m CPU and 96 MiB of memory, with limits of 500m CPU and 256 MiB. Local PVCs and SQLite remain single-node. Prometheus and `/metrics` expose operational metadata within the trusted local network and have no perimeter authentication. Kubernetes container measurements can be collected with the node runtime when the Metrics API is absent.

## Queries and runbooks

```powershell
curl.exe -G http://127.0.0.1:9090/api/v1/query --data-urlencode 'query=mlguard:inference_success:ratio1m'
curl.exe -G http://127.0.0.1:9090/api/v1/query --data-urlencode 'query=mlguard:refresh_duration:p95_2m'
curl.exe http://127.0.0.1:9090/api/v1/targets
curl.exe http://127.0.0.1:9090/api/v1/alerts
```

### Target down

Check `up{job="mlguard"}`, the target page, the metrics EndpointSlice and DNS, and API liveness. Check Pod events and requests if recreation stalls.

### Serving unavailable

Compare scrape health with admission, freshness, `/ready`, and verification failure reasons. Inspect audit history and exact champion identity before authorized recovery. Treat development alert thresholds as local examples. Prometheus evaluates them locally without external notifications.

### MLflow unavailable

Inspect the actual alias lookup counters, MLflow logs and tracking Service reachability. An unauthorized alias indicates the registry answered. Audit evidence failure can prevent a lookup entirely. Last-observed outcomes describe actual interactions rather than continuous dependency probes.

## Observed verification

- `promtool` validated both configurations, 17 recording rules, seven alerts, and rule evaluation tests. Windows Python 3.13 passed 140 tests in the complete run and 54 final targeted checks. The final manifest assertions passed. The focused Linux run passed 49 tests and skipped two Kustomize checks because kubectl was absent; both rendered on Windows. Ruff, dependency integrity and Git whitespace passed. The native offline baseline reached 0.9825 accuracy and 0.9954 ROC-AUC.
- The isolated Compose run verified prebootstrap scraping, all three provisioned Grafana views with live Prometheus data, all six bootstrap gates, five invalid requests, MLflow fail-closed behavior, and monitoring recreation. A replay from a read-only mount of the retained TSDB corroborated pending, firing and resolved states for both serving and MLflow unavailability. The bounded workload completed 40 of 48 batch requests with 80 successful observations. Eight returned HTTP 503 over 13.35 seconds. HTTP p50/p95/p99 were 17.8/95.8/146.3 ms. The run retained its historical sample through recreation. Its report is `.mlguard/observability/mlguard-observed-8dd537f16f/report.json`.
- In Kubernetes all four PVCs bound. The ordinary inference EndpointSlice marked `10.244.0.7` unready and the metrics EndpointSlice published the same IP. PromQL returned `up=1` and `mlguard_admission_state=0`. Grafana served the three provisioned views and returned live query data. MLflow originally restarted during initialization under host load. Its subsequent startup failed with `table mcp_servers already exists`. After confirming there were no Jobs or audit database, the recovery retained the original tracking files and used a new SQLite file and artifact directory on the same claim. Grafana became Ready in under a minute after optional plugin downloads were disabled.
- The Kubernetes bootstrap Job completed in 4m04s, passed all six gates, and was idempotent. Training recorded `dirty_development_build` and `git_dirty: true` at base `cac2ce40a1e6d10f435ddc4ebf43998e21df07bb`. The policy fingerprint remained `1b7d36a8a67f243c4f700b127173f2637b587c2e248828908dc0f012a7c2528c`. Promotion and rollback moved champion `1 → 2 → 1`. The demo blocked and restored the unauthorized alias, rediscovered replacement API target `10.244.0.23:8000`, and verified MLflow replacement with liveness 200, prediction 503, actual registry lookup failures, and subsequent recovery. Historical PromQL recorded pending and firing for both incidents, 17 alias verification failures, all four exercised rejection categories, and execution histogram samples. See `.mlguard/observability/phase5-k8s-historical-promql.json` and `.mlguard/observability/k8s-27150636b1a4.json`.
- The Kubernetes bounded workload logged 39 successful batch requests and nine HTTP 503 responses across 48 requests in 15.19 seconds. It processed 78 successful observations. HTTP p50/p95/p99 were 39.4/133.1/565.8 ms. A later sample recorded 117.18 cumulative seconds of refresh interruption on one API process. Container working sets were approximately 89 MiB for Prometheus, 191 MiB for Grafana, 182 MiB for the API, and 374 MiB for MLflow. Point CPU usage was 69m, 99m, 56m and 73m respectively. These are local measurements.
- The API release update completed and Kubernetes accepted undo. The status wait expired. Subsequent reads returned EOF, request deadlines and TLS handshake timeouts. Earlier ten-second pressure was 94.86% for CPU and 54.02% for memory. The last sample measured 232% CPU and 1.26 GiB used against the 2.69 GiB Docker limit. That provisional run left the post-undo checks and Prometheus/Grafana recreation unverified. Earlier profiles, volumes and reports were retained.

## Committed-image verification

The runtime image was built from `2b3ee44622be3a89a979b6dab88bbed33e336b0d` using the verified Git archive procedure. Its OCI index was `sha256:b2fc37edc638db1038a7fa83cd418f9ef12788d9cb288bf717be7177c53b7780`. The OCI revision, embedded archive evidence, and in-container evidence agreed. The fresh Kubernetes API and MLflow Pod image IDs matched the build configuration digest `sha256:2c249c431021798ed7f7efc3aaed9cebdcc49d175c333b79ab272a2201703712`. The running API reported `verified_committed_source` and `git_dirty: false`.

Windows Python 3.13 passed all 142 tests. The relevant Linux suite passed 52 tests and skipped two Kustomize checks because the test image lacks kubectl. The Windows run exercised both. The native offline baseline reached 0.9825 accuracy and 0.9954 ROC-AUC. Ruff, dependency integrity, Git whitespace, and pinned `promtool` configuration, rule validation, and rule evaluation passed. `MLGuardTargetDown` was exercised by a rule test. Other alerts outside the two availability scenarios received syntax validation. The original governance policy fingerprint was unchanged.

On the fresh `mlguard-observed-final` profile all four claims bound, MLflow was Ready, and the API was live and unready before bootstrap. Prometheus successfully scraped the dedicated unready target and returned `up=1` and `mlguard_admission_state=0`. `MLGuardServingUnavailable` reached pending and firing. The demonstration stalled before bootstrap because the Grafana dashboard endpoint failed to return a usable response within the wait. Logs showed canceled requests, and Grafana subsequently logged completed provisioning. A bounded read-only follow-up also expired. There were no bootstrap or operator Jobs in this profile. The report is `.mlguard/observability/k8s-ea58f70da490.json`.

The Docker engine supplied four logical CPUs and about 3.70 GiB of memory. Prior profiles were stopped before testing, and the fresh profile retained its three-CPU, 2750 MiB allocation. During image import, Kubernetes API reads experienced TLS handshake timeouts. A containerized Linux pressure sample recorded 93.52% CPU pressure and 9.16% memory pressure over ten seconds before application startup. Windows reported approximately 673 MiB free during import. The import wall-clock measurement spans a host interruption and is unsuitable as a performance baseline. The independent final Kubernetes lifecycle and monitoring recreation remain unverified. The fresh profile was stopped with its claims and reports retained.

The isolated Compose run passed on the exact committed image. All six governance gates passed with the expected revision and `git_dirty: false`. The serving and MLflow unavailability alerts each moved through pending and firing and resolved after recovery. Grafana served all three dashboards and live telemetry before recreation. After recreation the script verified the provisioned API dashboard and compared the same historical Prometheus sample at the original timestamp. The API remained live. Grafana user settings were outside the verification scope. See `.mlguard/observability/mlguard-observed-50d3d5f41e/report.json`.

The committed-image Compose workload attempted 48 batch requests in 16.29 seconds. Thirty-two succeeded, producing 64 observations, and 16 returned HTTP 503. HTTP p50, p95 and p99 were 28.5, 573.7 and 838.2 ms. The post-recreation Docker sample showed 270.9 MiB used by the API, 361.5 MiB by MLflow, 44.45 MiB by Prometheus and 143.3 MiB by Grafana. These are point samples and bounded workload timings from the local host. They do not establish a production availability or latency baseline.

## Phase 5 acceptance exception

Completed committed-image Compose checks include all six governance gates, Prometheus scraping and live telemetry, Grafana dashboard provisioning, pending, firing and resolved alert states, and historical Prometheus data persistence. Provisional Kubernetes monitoring and governance lifecycle checks passed through MLflow recovery. The fresh committed-image Kubernetes run verified pre-bootstrap scraping only within the monitoring lifecycle described above. These results precede the targeted route-accounting correction, which was verified by regression tests.

Phase 9 integrated verification must close the following outstanding criteria:

- Complete the fresh committed-image Kubernetes observability lifecycle.
- Verify Kubernetes Deployment undo with champion identity preserved.
- Recreate Prometheus and verify both historical data and fresh scraping.
- Recreate Grafana and verify all three provisioned dashboards and live datasource queries.

The exception reflects the local resource constraints recorded above. In the committed-image run, CPU pressure reached 93.52% in a ten-second sample, Windows had approximately 673 MiB free during image import, and Kubernetes API reads experienced TLS handshake timeouts. Keep the deferred checks open until Phase 9 verifies them. See the [roadmap](roadmap.md).

See the [drift and recovery guide](drift_and_recovery.md) for Phase 6 evidence, operator commands and verification scope.
