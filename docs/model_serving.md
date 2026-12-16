# Governance-aware model serving

MLGuard serves the approved champion through FastAPI. The dataset and model are for engineering demonstration only. Do not use them for clinical diagnosis.

## Architecture and consistency

```mermaid
flowchart LR
    Operator[Governance CLI or explicit bootstrap] --> Tracking[MLflow tracking and registry]
    Operator --> Audit[(Governance SQLite)]
    Tracking --> Files[(Tracking SQLite and model files)]
    API[FastAPI and Uvicorn] --> Loader[Champion verifier]
    Loader --> Tracking
    Loader --> Reader[SQLite read-only evidence reader]
    Reader --> Audit
    Loader --> Manager[In-memory snapshot]
    Manager --> Prediction[Fitted pipeline inference]
```

```mermaid
sequenceDiagram
    participant Client
    participant API
    participant Audit
    participant Model
    Client->>API: Named JSON observation or batch
    API->>API: Bound and validate JSON and feature types
    API->>Audit: Read latest audit revision
    API->>API: Acquire fresh, eligible snapshot
    API->>Model: Predict and get probabilities
    Model-->>API: Ordered results
    API-->>Client: Labels, probabilities, version and request ID
```

The refresh worker takes one read-only audit snapshot. It uses Phase 2's approval interpretation to match the registry alias to the last audited success, check pending intents, and resolve the exact approved version. Registration, run identity, download URI, training seal, bundle digest, dataset and split fingerprints, and the configured policy must match the approved decision. Loading uses Phase 2 Skops restrictions, the canonical schema and signature, and smoke prediction. Pickle and Joblib files are outside the serving path. The reader uses SQLite `mode=ro` and does not initialize schema, create the writer-lock database, or change the audit. A read blocked by a write or hot journal fails closed. Use a local Docker named volume, where SQLite can coordinate locks. Keep the tracking and governance volumes paired. Distributed control and multi-host SQLite are outside this deployment.

The verifier drops its read connection before network I/O. It rechecks the exact version, alias and audit revision before publication. An unchanged snapshot still has its registered bytes rehashed on refresh. Its in-memory model is reused. Each request reads the latest audit revision, then acquires one fresh snapshot. The lock protects publication and acquisition only. Predictions can run concurrently on a fitted, read-only pipeline. In-flight requests may finish on their previously acquired model. Model changes become visible to new eligible requests after verification. Each Uvicorn process has an independent cache, so the default uses one worker.

A privileged external registry operation that leaves the audit unchanged is detectable on a subsequent refresh if the change is still present. The alias can change immediately after a check or change and return between checks. An audit write can likewise commit just after a request's last revision read. An admitted request may finish on its original snapshot. The freshness deadline caps the age of a verification, and an expired refresh cannot publish. An external writer with privileges over the registry or filesystem can bypass local controls. Digests provide integrity against the locally recorded identity without authenticating a publisher. The local Docker network and localhost bindings are deployment boundaries. They provide no production user authentication.

## State and endpoints

| State | Prediction behavior |
| --- | --- |
| STARTING | HTTP 503 until first successful verification. |
| REFRESHING | HTTP 503 while checking evidence or a replacement. |
| READY | Allowed while verification is fresh and the local audit revision matches. |
| NOT_READY | HTTP 503. A failed refresh, expired verification, unresolved intent, alias mismatch, policy mismatch, or dependency outage can cause this state. |
| STOPPING | HTTP 503 for new admissions. |

Transient dependency errors also fail closed. Bounded stale serving is disabled. The API never changes approval state or moves an alias. A legitimate restoration must pass verification.

Every scheduled refresh blocks new admissions for the verification window, including a successful recheck of the same model. The API downloads and hashes the registered bytes and rereads approval before reopening. Measure the interruption from the structured `REFRESHING` and subsequent `READY` timestamps with the same model version. Timing depends on package size, storage and workload. Container shutdown drains admitted requests within the container grace period. A refresh already doing synchronous I/O may finish during shutdown, but it cannot publish after the manager stops.

The Windows Python 3.13 final-review lifecycle recorded five successful same-version refresh windows. They lasted 0.55 to 2.94 seconds, with a median of 0.56 seconds, while other verification jobs were active. This measures the duration of withheld admissions during verification.

| Method and path | Result |
| --- | --- |
| GET /health | Process liveness independent of the model and MLflow. |
| GET /ready | Eligibility and a safe readiness reason. |
| GET /model/info | Approved model identity, read-only fingerprints and verification timestamps. |
| GET /model/schema | Canonical names, order, numeric types and labels. |
| POST /predict | One named observation. |
| POST /predict/batch | An object with an `observations` array, processed with one snapshot. |

Use `/docs` for OpenAPI and `/openapi.json` for its schema. Each observation requires all 30 names from `/model/schema`. Order in the JSON object is arbitrary. Unknown features, strings, booleans, nulls, non-finite numbers, and duplicate JSON keys fail with 422. JSON bodies are streamed and bounded before application parsing. Oversized bodies fail with 413. Batch observations are validated before inference. Unavailable serving returns 503 and unexpected inference errors return a sanitized 500. Logs contain UTC timestamps, request IDs, safe endpoint paths, status, elapsed time, selected model version, and state changes. They omit feature rows and internal exception messages. Uvicorn access and proxy header handling are disabled by the bundled runner.

A single request is a JSON object of named values. The commands below construct a complete, synthetic example by using the schema. A batch payload is `{"observations": [first_observation, second_observation]}`. A response has the following fields:

```json
{
  "predicted_class": 1,
  "label": "benign",
  "probabilities": {"malignant": 0.1, "benign": 0.9},
  "model_version": "1",
  "request_id": "example"
}
```

Probabilities are illustrative. The class map is 0 malignant and 1 benign, independent of probability column order.

## Configuration

With an HTTP tracking URI, serving requires MLflow-proxied artifact locations.
It will not fetch approved bundles directly from arbitrary filesystem paths or remote storage URLs.

Defaults in the settings model are overridden by `configs/serving.yaml`, then by individual environment variables. Select the YAML file with `MLGUARD_SERVING_CONFIG` or `python -m mlguard.serving --config PATH`. Variables use `MLGUARD_SERVING_` plus the uppercase field name. Boolean and numeric overrides use JSON spelling.

| YAML field | Default | Purpose |
| --- | --- | --- |
| host, port | 127.0.0.1, 8000 | API bind address and port. |
| tracking_uri | http://127.0.0.1:5000 | Trusted loopback MLflow URI. |
| allow_compose | false | Explicitly allow the fixed URI `http://mlflow:5000`. |
| audit_path | .mlguard/audit.sqlite | Live governance evidence database. |
| policy_path | configs/governance.yaml | Policy whose fingerprint must match approval. |
| model_name, alias | mlguard-classifier, champion | Fixed identifiers checked by configuration. |
| refresh_interval | 5 | Seconds between successful checks. Zero allows startup verification only. |
| retry_interval | 2 | Seconds between failed checks, capped by the refresh interval. |
| verification_max_age | 30 | Maximum verified age in seconds. |
| connection_timeout | 5 | MLflow timeout per HTTP operation, with MLflow retries disabled for the API process. |
| wait_for_initial | false | Wait for the first verification at startup. |
| max_batch_size | 64 | Maximum observations in a batch. |
| max_body_bytes | 262144 | Maximum raw JSON bytes. |
| logging_level | INFO | Structured serving log level. |
| environment | local | Runtime configuration identifier. |

Governance commands use `MLFLOW_TRACKING_URI`, `MLGUARD_AUDIT_DB`, and `MLGUARD_TRAIN_ARTIFACTS`. Exact Compose DNS is enabled for operators via `MLGUARD_TRUST_COMPOSE=1`. The serving process only uses its explicit settings.

## Windows and Linux native operation

Activate a Python 3.13 virtual environment from the repository root and install dependencies:

```sh
python -m pip install -c constraints-serving.txt -e ".[dev,serving,serving-test]"
```

Start MLflow and the API in separate terminals, then opt in to initialization from a third:

```sh
python scripts/mlflow_server.py
python -m mlguard.serving
python scripts/bootstrap_champion.py --initialize --actor local-operator --reason "Initialize empty local store"
```

Bootstrap returns the existing managed champion on repeat. A partially initialized store with no audited champion is refused. Inspect the audit and registry before selecting an authorized recovery action. Normal API startup never bootstraps.

PowerShell prediction example:

```powershell
$row = @{}
(Invoke-RestMethod http://127.0.0.1:8000/model/schema).features | ForEach-Object { $row[$_.name] = 0 }
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType 'application/json' -Body ($row | ConvertTo-Json)
```

Linux prediction example:

```sh
python -c 'import httpx; api="http://127.0.0.1:8000"; row={item["name"]:0.0 for item in httpx.get(api+"/model/schema").json()["features"]}; print(httpx.post(api+"/predict",json=row).json())'
```

The HTTP example uses the optional HTTPX extra. Stop foreground services with Ctrl+C. Run the isolated lifecycle with `python scripts/demo_serving.py`; it preserves its reports and logs under `.mlguard/serving-demos`.

## Docker Compose

The same inference image and champion checks also run under the [local Kubernetes deployment](kubernetes.md). There, workload readiness controls Service routing and operator Jobs remain responsible for bootstrap and governance writes.

The native tracking launcher uses MLflow's WSGI mode with Gunicorn on Linux and Waitress on Windows. Compose runs MLflow with Uvicorn and its allowed-host middleware. It disables the tracking server's ASGI lifespan hooks and job execution because this deployment uses tracking, registry and artifact APIs. The inference service runs its own FastAPI lifespan on Uvicorn.

Use Docker Desktop with a Linux engine on Windows, or Docker Engine and Compose on Linux. The image uses a pinned Python 3.13.18 slim Bookworm manifest, pinned dependency constraints and UID/GID 10001. The final target excludes tests, development dependencies, and generated model files. The optional test target adds development packages. Compose reuses the same runtime image for MLflow, inference, and the one-shot operator.

```sh
python scripts/build_images.py --revision HEAD
docker compose up -d --no-build --wait
docker compose run --rm --entrypoint python operator scripts/bootstrap_champion.py --initialize --actor operator --reason "Initialize empty Compose store"
docker compose run --rm operator champion
docker compose run --rm operator audit
docker compose logs api mlflow
docker compose restart api mlflow
docker compose down
```

`api` accesses `mlflow:5000` over the local bridge and mounts the governance volume read-only. The operator is the only service with writable governance and training mounts. MLflow uses a separate writable tracking volume for its SQLite metadata and artifacts. Health checks use liveness for the API, so it may be healthy while `/ready` returns 503. Published ports bind to 127.0.0.1. Optional overrides in `.env.example` document the host ports and image name. Access Swagger at `http://127.0.0.1:8000/docs` and the MLflow UI at `http://127.0.0.1:5000` with defaults.

The default build resolves an exact commit, exports it with `git archive`, and compares every selected file against its committed Git blob. It sends only allowlisted Docker inputs and a manifest to Docker from a temporary directory. A build stage independently checks the Docker-visible file set and SHA-256 digests before installing evidence at `/app/committed-source.json`. The helper removes its temporary directory on success or failure. The OCI revision and evidence record the same commit. The evidence also records the export method, Git tree, archive and context digests, and file count. The committed export includes only source and build inputs. Keep credentials out of committed source.

Native training still records Git checkout status. In a committed image, the fixed evidence file supplies `verified_committed_source` and `git_dirty: false`. Gate F checks that the evidence matches the model metadata. The optional `python scripts/build_images.py --development` uses the live checkout and records visible changes as dirty. An apparently clean live context and arbitrary operator-supplied clean claims remain unknown and fail the existing mandatory provenance check. The policy and its fingerprint are unchanged.

This evidence establishes what the trusted local builder exported and checked. The builder, Docker daemon, image storage, and privileged container operators remain trusted. It provides neither authenticated publisher identity nor independent remote attestation. Future Kubernetes bootstrap Jobs and CI builds should use an image produced by the committed-source path and reference its immutable image digest. Deployment-level signing or remote attestation would be a separate control.

```sh
python scripts/demo_compose.py
docker build --target test --build-arg SOURCE_COMMIT=<sha> --build-arg SOURCE_BRANCH=<branch> --build-arg SOURCE_DIRTY=<true-or-unknown> -t mlguard-local:test .
docker run --rm mlguard-local:test --basetemp=/tmp/mlguard-tests -o cache_dir=/tmp/mlguard-pytest-cache
```

Use the actual source values for the development test build. The Compose demo builds the current commit by default. It selects a fresh project and host ports, runs the standard in-container bootstrap, checks all gates and the approval history, and verifies single and batch predictions before and after recreation. With `--image`, supply a committed-source image for the current commit. Reports are local in `.mlguard/compose-demos`. The demo stops the containers and keeps the volumes. To intentionally remove a demo's stored models and audit history, use `docker compose -p PROJECT down --volumes` for that exact isolated project or pass `--remove-volumes` when creating an isolated demo. **Deleting volumes removes stored registry, models and governance history.**

If startup is unavailable, inspect `/ready`, container logs and the selected audit path first. Confirm the API and operator use the same audit storage and that MLflow is reachable from the API network. For an unauthorized alias restore the last audited version through a trusted operator action and allow refresh to verify it. If an interrupted lifecycle left a pending intent, use the Phase 2 operator workflow for recovery. Inspect the [governance guide](model_governance.md) before changing registry state. Automatic recovery remains future work.

The [observability guide](observability.md) describes the optional Prometheus and Grafana deployment, inference metrics, and strict refresh measurements.

See the [drift and recovery guide](drift_and_recovery.md) for Phase 6 evidence, operator commands and verification scope.

To deploy against Terraform-managed external Docker resources, use the optional Compose overrides in the [infrastructure guide](infrastructure.md).

## CI-built images

After authorized GHCR delivery, use the verified manifest digest as
`MLGUARD_IMAGE` for operator-controlled Compose deployments. The disposable
CI registry has its own explicit bootstrap. Each operator environment keeps its
own governed model registry. See the [CI and delivery guide](cicd.md).
