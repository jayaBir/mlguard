# Local Kubernetes deployment

MLGuard uses the `mlguard` namespace on a dedicated single-node Minikube profile. The deployment scripts accept `mlguard` and `mlguard-final`. The separate final profile keeps provisional volumes intact. Keep their kubeconfig separate from any existing Docker Desktop or remote context. The scripts validate the profile name, kubeconfig cluster binding, single-node identity, and namespace ownership before writes.

## Architecture

```mermaid
flowchart LR
    Client -->|localhost port-forward| Service["api ClusterIP Service"]
    Service -->|ready EndpointSlice| API["FastAPI Deployment"]
    API -->|read-only SQLite| Gov["Governance PVC"]
    API -->|registry + proxied artifacts| Tracking["mlflow ClusterIP Service"]
    Tracking --> Store["MLflow StatefulSet, one Pod"]
    Store --> Data["Tracking and artifacts PVC"]
    Operator["Explicit bootstrap or operator Job"] --> Tracking
    Operator -->|read/write SQLite| Gov
    Operator --> Training["Training artifacts PVC"]
```

```mermaid
stateDiagram-v2
    [*] --> LiveUnready: workloads start
    LiveUnready --> Ready: explicit Job passes six gates and promotes
    Ready --> LiveUnready: refresh, intent, invalid artifact, or outage
    LiveUnready --> Ready: verification succeeds
    Ready --> LiveUnready: Pod replacement or release rollback
```

The API is a one-replica Deployment with one Uvicorn worker. MLflow is a one-replica StatefulSet with a governing headless Service and a client ClusterIP Service. The StatefulSet replaces its named Pod without scaling out the SQLite writer. Bootstrap and governance commands run as short-lived Jobs with no automatic retry. Their logs are retained for investigation. The base apply creates no Job.

The ConfigMap supplies the exact opt-in endpoint `http://mlflow.mlguard.svc.cluster.local:5000`. MLflow host validation permits that name, the local compatibility name, and a fixed loopback Host header for direct HTTP probes. The kubelet connects to the Pod IP. The API retains proxied artifact restrictions. The image supplies the serving YAML and governance policy. Environment variables override serving YAML fields. Restart Pods after ConfigMap changes. New Jobs read the current ConfigMap. The policy file and fingerprint remain unchanged.

### Storage and security

Three filesystem ReadWriteOnce PVCs use Minikube's `standard` local host-path provisioner. A claim can be mounted by multiple Pods on the same node. The operator mounts governance and training read-write. The API mounts governance read-only and has a read-only root filesystem with writable temporary storage. MLflow alone mounts the tracking PVC. SQLite depends on local filesystem locking and the existing governance writer lock. Local PVCs preserve state across normal workload replacement and Minikube stop/start. They offer neither database high availability nor node-loss durability.

Main containers use UID/GID 10001, RuntimeDefault seccomp, dropped capabilities and no privilege escalation. Scoped init containers set the root directory ownership and mode 0750 for writable host-path volumes, with only CHOWN and FOWNER. The API has no volume-permission init container. Dedicated ServiceAccounts have token mounting disabled. No application workload receives Kubernetes RBAC, host credentials, or Docker sockets. This local setup assumes trusted node and cluster administrators. No enforced NetworkPolicy has been established for the default driver.

### Probes and resources

API startup and liveness use `/health`. Readiness uses `/ready` every two seconds and fails on the first missed check. An initial or failed verification leaves the process live and removes the endpoint once Kubernetes observes the condition. EndpointSlice propagation can lag, and an admitted connection can receive HTTP 503 during strict refresh. The demonstration checks both the Pod condition and EndpointSlice state and retries expected refresh interruptions within bounded deadlines. The API uses the Recreate strategy, so release updates and rollbacks have a brief period without an API Pod.

| Workload | CPU request / limit | Memory request / limit |
| --- | --- | --- |
| MLflow | 200m / 1 | 256Mi / 768Mi |
| API | 150m / 1 | 256Mi / 640Mi |
| Bootstrap and operator | 250m / 1 | 384Mi / 896Mi |

These are starting allocations. The demo records Pod statuses and `kubectl top` output or available cgroup memory and throttling counters when the metrics API is missing. Review resource utilization, pending Pod events, restarts and OOM status before changing limits.

During provisional verification, 35 successful same-version checks blocked new admissions for 0.38–11.57 seconds, with a 1.34-second median. The sample includes host contention and is specific to the local run. MLflow exec probes timed out under load and triggered restarts, so the deployed manifest now uses direct HTTP probes. The dedicated node started with two CPUs and 2500 MiB. Its Docker CPU allowance was increased to three during recovery from control-plane stalls.

## Windows setup and execution

Use a compatible Minikube and kubectl pair and the Docker Linux engine. For example, kubectl 1.34 and Kubernetes 1.35 are within the supported minor-version skew. The following allocates two CPU cores and 2500 MiB to the isolated node. Confirm available Docker resources first. [Minikube Docker driver](https://minikube.sigs.k8s.io/docs/drivers/docker/) · [Kubernetes version skew](https://kubernetes.io/releases/version-skew-policy/)

```powershell
docker info --format '{{.OSType}} {{.NCPU}} {{.MemTotal}}'
kubectl version --client
kubectl config get-contexts
New-Item -ItemType Directory -Force .mlguard/k8s-local | Out-Null
$env:MINIKUBE_HOME = (Resolve-Path .mlguard/k8s-local).Path
$env:KUBECONFIG = Join-Path $env:MINIKUBE_HOME kubeconfig
minikube start -p mlguard --driver=docker --container-runtime=containerd --nodes=1 --cpus=2 --memory=2500 --kubernetes-version=v1.35.1 --keep-context
python -m pip install -c constraints-serving.txt -e ".[dev,serving,serving-test]"
$sha = git rev-parse HEAD
$image = "mlguard-runtime:$sha"
python scripts/build_images.py --revision $sha --image $image
python scripts/deploy_k8s.py --context mlguard --namespace mlguard --image $image --render
python scripts/deploy_k8s.py --context mlguard --namespace mlguard --image $image
python scripts/k8s_operator.py --context mlguard --namespace mlguard --image $image bootstrap --actor local-operator --reason "Initialize the local cluster"
kubectl --context mlguard -n mlguard rollout status deployment/api --timeout=240s
kubectl --context mlguard -n mlguard port-forward --address=127.0.0.1 service/api 8000:8000
```

Use `MLGUARD_MINIKUBE` to select a checksum-verified portable executable if Minikube is unavailable on PATH. The deploy helper loads a versioned local image, confirms its presence in the node runtime, and applies server-side dry-run validation before namespaced workloads. The image uses `imagePullPolicy: Never`. The OCI revision label and bootstrap metadata identify the committed source. Image labels and local export evidence rely on the trusted local builder and Docker runtime.

For final committed-image verification, leave the provisional profile stopped with its volumes intact. In the isolated kubeconfig, start the separate profile and run the standard demo from the commit:

```powershell
minikube start -p mlguard-final --driver=docker --container-runtime=containerd --nodes=1 --cpus=3 --memory=2500 --kubernetes-version=v1.35.1 --keep-context
$sha = git rev-parse HEAD
$image = "mlguard-runtime:$sha"
python scripts/build_images.py --revision $sha --image $image
python scripts/demo_k8s.py --context mlguard-final --namespace mlguard --image $image
```

Run `python scripts/demo_k8s.py --context mlguard --namespace mlguard --image $image` **instead of deploying manually** to exercise a fresh environment. The demo intentionally refuses an existing namespace. It writes logs and results under `.mlguard/k8s-demos` and keeps Kubernetes resources and PVCs. Before Phase 4 is committed, use a verified Phase 3 image with `--phase3-compatible` for provisional orchestration. This switches only endpoint settings to the Phase 3-compatible short DNS name. It preserves the policy and verified Phase 3 training provenance. After approval and commit, use a new committed image and omit that flag to verify the Phase 4 endpoint end to end.

Use the operator script with `train-candidate --config configs/candidates/logistic.yaml`, `register --run-id RUN_ID`, `evaluate --version VERSION`, `promote --version VERSION --actor NAME --reason TEXT`, `rollback --version VERSION --actor NAME --reason TEXT`, `champion`, or `audit`. Supply the same context, namespace and image flags as bootstrap. Each invocation creates a unique Job and passes CLI arguments as an array. If initialization fails, inspect the Job logs and governance evidence before retrying. A completed legitimate bootstrap is idempotent.

## Diagnostics and release management

```powershell
kubectl --context mlguard -n mlguard get pods,services,statefulsets,deployments,jobs,pvc,endpointslices
kubectl --context mlguard -n mlguard get storageclass
kubectl --context mlguard -n mlguard describe pod mlflow-0
kubectl --context mlguard -n mlguard logs statefulset/mlflow
kubectl --context mlguard -n mlguard logs job/JOB_NAME -c operator
kubectl --context mlguard -n mlguard rollout status deployment/api --timeout=240s
kubectl --context mlguard -n mlguard rollout history deployment/api
kubectl --context mlguard -n mlguard rollout undo deployment/api
kubectl --context mlguard -n mlguard port-forward --address=127.0.0.1 service/api 8000:8000
```

A Kubernetes rollout undo restores the API Pod template. Model rollback uses the governed operator command and updates the audited champion alias without changing the image. The isolated demo covers actual operator promotion and rollback, intentional external alias modification and restoration, Pod deletion, release rollout and undo, bootstrap idempotency, and persistence. Use `minikube stop -p mlguard` to stop the cluster while keeping state. Restart with the same profile and settings. Removing workload objects leaves the PVCs. Deleting PVCs, the namespace, or the Minikube profile can destroy all stored tracking, governance, and training evidence. The scripts leave cleanup to the operator.

The alias fault check uses a localhost tunnel opened before the fault and restores in a finally block. Restoration verifies the approved run and digest and refuses to overwrite an unexpected alias. It can reopen the tunnel if the first connection drops. This avoids scheduling a separate restorative Job under control-plane load. A fully unavailable registry or control plane still requires operator recovery. Inspect the last audited champion and exact artifact before manual restoration. Read-only Job polling can retry temporary API failures. An inconclusive Job creation is reconciled by its original name, with no duplicate submission.

If scheduling stalls, inspect Pod events, node capacity and PVC binding. If an image is missing, compare the exact tag against `minikube -p mlguard image ls`. If readiness fails, inspect the API logs and champion status, then verify the Job and API use the same shared PVC on the same node. Check the tracked alias and pending governance intents before changing model state.

## Provisional local verification

Minikube 1.38.1 with Kubernetes 1.35.1 and containerd 2.2.1 ran the committed Phase 3 image on the Docker driver. The verification used kubectl 1.34.1 and Kustomize 5.7.1. All three PVCs bound to the Minikube host-path StorageClass. Bootstrap completed in 64 seconds and passed all six gates. Repeating initialization returned the original champion with unchanged tracking and audit state. The API ran as UID 10001 and observed the shared governance mount as read-only with directory mode 0750.

Operator Jobs promoted version 2 and restored version 1 through governed rollback. The API rejected a direct alias assignment to unapproved version 3. The local control plane stalled during the restoration Job. After a node restart preserved the volumes, the recovery check matched the last audited rollback, exact run ID, and digest before restoring the alias. The resumed demonstration replaced both Pods, verified the MLflow outage and recovery, and rolled the Deployment forward and back. It finished on version 1 with the same digest, three tracking runs, and 19 audit events.

The final replacement Pods had zero container restarts at sampling time. The Metrics API was unavailable. Container cgroups showed approximately 206 MiB peak memory for the API and 417 MiB for MLflow, with three API throttling periods and one MLflow throttling period in that sample. Earlier control-plane stalls and probe restarts remain relevant for this host. These observations describe the local run and provide inputs for later resource tuning.

The provisional image used the compatibility hostname for application traffic. A separate request from the API Pod reached the full Kubernetes MLflow DNS name with HTTP 200. The committed-image run below exercises the canonical hostname for application traffic.

## Committed Phase 4 verification

The first fresh run used `mlguard-final` with three CPUs and 2500 MiB. It imported the image for `fe7084f0d2101792a30237738b0c372231e8f13a` in 331 seconds. The OCI revision and the in-container committed-source evidence agreed. All three PVCs bound. The API reported liveness while its Pod remained unready and the Service had no ready endpoint.

The explicit bootstrap took 108 seconds. All six gates passed. Training metadata recorded the exact Phase 4 revision with `verified_committed_source` and `git_dirty: false`. The policy fingerprint remained `1b7d36a8a67f243c4f700b127173f2637b587c2e248828908dc0f012a7c2528c`. The API and operator used `http://mlflow.mlguard.svc.cluster.local:5000`. Single and batch predictions succeeded via the Service, and malformed input returned HTTP 422. The API verified that it ran as UID 10001 and that the governance mount was read-only. Repeating bootstrap left the original champion and governance and tracking state intact.

The run stopped at the version 2 evaluation Job after Kubernetes reported `context deadline exceeded`. Windows power events recorded suspension during evaluation, and kubelet diagnostics showed TLS handshake timeouts and missed lease updates against the node's API server. The first sample had no application container restarts or scheduling failures. Across 34 completed same-version refreshes on the first API Pod, strict admission interruptions ranged from 0.55 to 13.98 seconds, with a 2.68-second median. One node sample during bootstrap showed about 1.54 GiB of 2.44 GiB in use and 178% CPU. The resource sample, refresh timings, and interrupted run are specific to this host.

The retry correction handles the observed deadline error in read-only polling and retries temporary failures fetching Job logs within the same deadline. The Job keeps its original name. A separate allowlisted `mlguard-final-retry` profile can run the standard demo against empty storage while the two earlier profiles remain stopped with their volumes retained. Use the final verification commands above with `mlguard-final-retry` as both the profile and context, and build the exact corrective commit.

The fresh retry ran the standard demo from start to finish on `f9024e835469b2f7629f2794ce9f3fc95b2f3f0a`, with three CPUs and 2500 MiB allocated. The OCI manifest list digest was `sha256:1c38562e2ac5e8639ead5b5b11cd6ab3b3dde11fae81bbde086ac67dec096c83`. The running image reported verified Git archive context SHA-256 `3758055316356d98aa7bdf183689be85cdac9eda7ee7a27943b6f4d5c9a2e2c1`. Image import took 174 seconds and bootstrap took 171 seconds. All six gates passed with the original policy fingerprint and clean corrective-commit provenance. The demo verified canonical MLflow DNS, all three bound PVCs, initial liveness with no ready Service endpoint, single and batch inference through the Service, and HTTP 422 for malformed input. A second bootstrap left tracking and audit state unchanged.

Operator Jobs promoted version 2 and rolled back to version 1. A direct alias change to unapproved version 3 removed readiness and blocked prediction. The demo restored the audited alias through the pre-opened registry tunnel and verified inference recovered. Replacing the API and MLflow Pods exercised fail-closed predictions (HTTP 503) while direct liveness returned HTTP 200. Deployment rollout and undo restored the original Pod template without changing the champion. The final prediction used version 1. The registry retained all three tracked runs and model versions, the verified champion artifact digest, and all 19 audit events.

The final Pod sample showed zero container restarts and no OOM kills. No `FailedScheduling` event was observed in the captured namespace events. The Kubernetes Metrics API was unavailable, so the container cgroups supplied memory observations. The API peaked at about 200 MiB and MLflow at about 413 MiB, with zero cgroup OOM events. On the first API Pod, 52 successful same-version refreshes blocked new admissions for 0.40–12.64 seconds, with a 1.52-second median. Startup and readiness probe warnings were observed under local load. A temporary Windows wake request kept the host awake during the retry without changing persistent power settings. The profiles and claims were retained after verification.

The complete Python 3.13 suite on the Phase 4 implementation commit passed 134 tests on Windows and 132 on Linux. Linux skipped the committed export test because Git was absent and the Kustomize render test because kubectl was absent. Both passed on Windows. The corrective change passed all 16 targeted Kubernetes tests, and the full in-cluster workflow ran from its committed image. Native baseline training completed with 0.9825 accuracy and 0.9954 ROC-AUC and verified clean implementation-commit provenance. The isolated Compose run on the corrective image passed explicit bootstrap, all six gates, single and batch inference, and state persistence after both containers were recreated.

For Phase 5 planning, use four CPUs and 4 GiB allocated to the node as an initial estimate and verify adequate host headroom first. Reassess after measuring metrics ingestion, retention, and dashboard workloads. An isolated Docker engine or a larger host is appropriate when the current node already shows control-plane timeouts. These are planning estimates, and Phase 4 does not deploy observability components.

## Optional monitoring

The observed overlay adds Prometheus and Grafana and a separate headless metrics Service for unready API Pods. See the [observability guide](observability.md) for the supported verification profile, resource limits, local access, and alert runbooks.

See the [drift and recovery guide](drift_and_recovery.md) for Phase 6 evidence, operator commands and verification scope.
