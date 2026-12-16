# Local infrastructure with Terraform

Phase 7 uses the `kreuzwerker/docker` provider to provision a local Docker foundation. Terraform plans and reconciles the foundation against current Docker state. Infrastructure drift concerns those Docker resources. MLGuard model drift concerns inference observations and predictions.

```mermaid
flowchart LR
  TF[Terraform local state and reviewed plan] --> P[Docker provider]
  P --> N[Docker bridge network]
  P --> V[Tracking, governance, training, drift and optional metrics volumes]
  C[Docker Compose] --> N
  C --> V
  C --> S[MLflow, API, operator, Prometheus and Grafana]
  K[Kustomize] --> K8[Kubernetes workloads and storage]
```

| Owner | Resources and responsibilities |
| --- | --- |
| Terraform | A labeled bridge and four named local volumes. Monitoring adds a Prometheus history volume. |
| Compose | Containers, services, health checks, localhost ports, and external network and volume attachments. Grafana provisions its dashboards from tracked configuration and has ephemeral writable state. |
| Kustomize | Existing Kubernetes deployment and storage definitions. |

The reusable module creates Docker network and volume resources. The local root selects the provider and local backend. The module outputs reference resource attributes so Terraform resolves the dependency graph. Compose consumes the verified output names after apply. Docker inspection in the helper confirms actual resource IDs, ownership labels and the Docker engine identity.

| Input | Meaning |
| --- | --- |
| `environment` | Required, 1–24 lowercase letters, digits or hyphens, starting with a letter and ending with a letter or digit. |
| `monitoring` | Boolean, defaults to false. Enables the metrics volume. |
| `foundation_id` | Random nonsecret ownership identifier generated at initialization. |
| `docker_host` | Explicit, validated local Unix socket or Docker Desktop Linux named pipe. |

Outputs contain the environment identifier, bridge name and ID, and a map of volume roles to names. The helper validates those values against state and Docker before generating a credential-free Compose environment file. The provider has Docker daemon authority. Run the helper only with a trusted local engine and trusted local operators. Docker administrators can change resources outside Terraform. Coordinate changes during lifecycle operations.

## Prerequisites

Use Terraform 1.13.x, Docker with a local Linux engine, Docker Compose 2.24.4 or later for the `!override` tag, and the project Python environment. Terraform 1.13.5 generated the lock file through the official registry. The root requires `kreuzwerker/docker` exactly at 4.7.0. The lock records the selected provider version and package checksums for Windows AMD64 and Linux AMD64. Initialization uses `-lockfile=readonly`. The CLI version governs configuration and plan compatibility independently of the provider version.

The default Windows Docker Desktop path uses the named pipe. Linux can use its selected local Unix socket with the native CLI. If Windows Application Control blocks the Windows provider, the helper supports the official digest-pinned Linux tool image. The tool container binds only the infrastructure configuration, the selected environment state directory, and the local Docker socket. Application containers have no Docker socket mount. This mode adds a trusted Docker administration container for each Terraform command and uses the same Docker engine as the host CLI. Use it with Docker Desktop and its standard Linux engine socket. No insecure Docker TCP listener is required.

```powershell
$tf = (Resolve-Path .mlguard/tools/terraform-1.13.5/terraform.exe).Path
& $tf fmt -check -recursive infra/terraform
python scripts/provision_local.py --terraform $tf example init --monitoring
python scripts/provision_local.py --terraform $tf example plan
# Review the printed plan. Exit 2 means changes are planned.
python scripts/provision_local.py --terraform $tf example apply --approve
python scripts/provision_local.py --terraform $tf example plan
# Exit 0 confirms a refreshed no-change plan.
python scripts/provision_local.py --terraform $tf example export
```

On Linux with a native CLI on PATH, omit `--terraform $tf`. On Windows with the Linux tool image, select it consistently at initialization and on every subsequent operation.

```powershell
docker pull hashicorp/terraform:1.13.5
$tool = 'hashicorp/terraform@sha256:6bbb82d575aa7bd4f0a2c6e3a0838ab9590426c08a71d7a2783643f01004d356'
python scripts/provision_local.py --terraform-image $tool example init --monitoring
python scripts/provision_local.py --terraform-image $tool example plan
python scripts/provision_local.py --terraform-image $tool example apply --approve
python scripts/provision_local.py --terraform-image $tool example export
```

## Compose deployment

Supply a verified local application image, unused localhost ports, and the existing private Grafana password file when using monitoring. Use the same Docker context validated by the helper. An application-only deployment uses `compose.yaml` and `compose.terraform.yaml`. The monitoring variant adds both monitoring files as shown below.

```powershell
$env:MLGUARD_IMAGE = 'mlguard-local:phase6-611722a'
$env:MLGUARD_GRAFANA_PASSWORD_FILE = '<absolute private password-file path>'
$compose = @('-p','mlguard-tf-example','--env-file','.mlguard/terraform/example/compose.env',
    '-f','compose.yaml','-f','compose.terraform.yaml',
    '-f','compose.monitoring.yaml','-f','compose.terraform.monitoring.yaml')
docker compose @compose config
docker compose @compose up -d --no-build
docker compose @compose run --rm --entrypoint python operator /app/scripts/bootstrap_champion.py --initialize --actor local-operator --reason 'Initialize isolated Terraform environment'
docker compose @compose down
```

Use the existing serving guide for liveness, readiness and prediction commands. The API mounts governance read-only. Authorized Compose operator runs retain writable governance access, and drift reports and incident evidence use their own volume. Docker initializes fresh named volumes with the mountpoint contents and permissions from the application image. Compose stops or recreates its containers while the external foundation stays available.

## State, review and teardown

Each environment uses its own ignored `.mlguard/terraform/<environment>/` directory. Initialization supplies the absolute local backend path. The directory holds state, provider cache, generated inputs, a saved plan, and the Compose environment file. State and plan files may contain sensitive information. Treat them as private. Terraform locking stays enabled with bounded waits. The helper also serializes workflows per directory. If a hard interruption leaves an operation directory behind, verify that all Terraform processes have stopped before removing that environment's empty operation directory.

Review the printed plan before running the explicit apply command. The helper rejects unexpected resource addresses, replacements, updates, deletions during ordinary apply, and name collisions with resources outside the selected state. It checks ownership and the local Docker target again before applying the saved plan. Terraform rejects a stale state snapshot. Review a new plan after stale-plan or collision errors. Resources retain their state identity across a normal refreshed no-change plan.

Application environments are protected by the helper's teardown refusal. Only select `init --disposable` for infrastructure-only experiments. The helper refuses Compose export from these environments. Stop any explicitly attached disposable containers and verify that the volumes contain no valuable data before proceeding. The teardown guard checks both Docker labels and state ownership, and refuses resources with attached containers. The flag to apply a reviewed destroy plan explicitly authorizes deletion of that disposable environment's volumes. Keep application state by using Compose down without volume deletion.

```powershell
python scripts/provision_local.py scratch init --disposable
python scripts/provision_local.py scratch plan
python scripts/provision_local.py scratch apply --approve
python scripts/provision_local.py scratch plan --destroy
python scripts/provision_local.py scratch apply --destroy --approve
```

## Automated demonstration

```powershell
python scripts/build_images.py --revision 611722aefffc04a5ea4af8f311329b2f0b0e8163 --image mlguard-local:phase6-611722a
python scripts/demo_terraform.py --terraform-image $tool --image mlguard-local:phase6-611722a --image-revision 611722aefffc04a5ea4af8f311329b2f0b0e8163 --apply-isolated
```

The explicit flag permits the demonstration to apply reviewed, policy-checked plans in newly generated environments. The scratch environment contains no application data. It removes only its unattached bridge to exercise refresh, repairs it through a saved plan, and destroys the scratch foundation. The separate application environment keeps its state, volumes and report. Add `--no-monitoring` for the application-only variant. The Phase 6 image remains the application image during provisional Phase 7 verification. The report identifies the implementation image separately from the Terraform checkout.

The deployment is local and single-node. Terraform adds no cloud resources, remote backend or Kubernetes cluster. The Phase 9 roadmap retains the Phase 5 and Phase 6 Kubernetes acceptance exceptions, including Pod-local report export and loss on Pod replacement. See the [roadmap](roadmap.md).

## Verification evidence

The Windows CLI reported Terraform 1.13.5 and generated the Windows AMD64 and Linux AMD64 provider hashes. Windows Application Control blocked the native provider executable during schema validation. The official Linux AMD64 Terraform 1.13.5 container initialized the locked Docker 4.7.0 provider and validated the configuration. Docker Desktop used the `desktop-linux` context and the `dockerDesktopLinuxEngine` named pipe, with Engine 29.1.3 and Compose 2.40.3. One environment sample showed four engine CPUs, 3.70 GiB of engine memory, about 629 MiB of available Windows memory and 279 GiB free on the workspace drive.

For `scratch-8562d08512`, the reviewed initial plan exited 2 with five creates. Apply added the bridge and all four volumes. The refreshed plan exited 0. Removing the unattached bridge produced a refreshed plan with exit 2 and one create. Apply restored the bridge under ID `2a00ce3045946bd8981f5e97bf2d816a5c7a40e5465ba796820e160324dd754c`, replacing bridge ID `45f883dbc93df3a4a17591f84c1f3316e2f28cfa13988cf93023f8cdd9a3e442`. The four volume identities stayed the same and the next plan exited 0. The reviewed destroy plan removed all five scratch resources. An independent Docker inventory check found no remaining scratch resources and verified all nine unrelated networks and 61 unrelated volumes.

The Windows Python 3.13 regression selection passed 77 tests, including 15 Terraform-focused cases and the existing training, governance, serving, drift and monitoring coverage. Ruff linting and formatting, dependency integrity, Git whitespace and Terraform formatting passed. The policy fingerprints were `1b7d36a8a67f243c4f700b127173f2637b587c2e248828908dc0f012a7c2528c` for governance and `598260fea583e83a9c3a5a9ff6104fe9b7473243ef575900ab9180b86a2c9a2c` for drift.

For the separate monitoring-enabled environment `app-8562d08512`, the initial plan exited 2 and applied six creates. The bridge ID was `00d0a943c9ee8f9512800e2d0138194fc47d04b22d71be574fdbc92516996b83`. The five retained volumes use the prefix `mlguard-tf-app-8562d08512-` followed by `tracking`, `governance`, `training`, `drift` or `metrics`. The generated configuration used external resources. All four running services joined that bridge and published ports only on loopback. Container inspection verified the read-only governance mount and the Prometheus metrics volume.

The API returned liveness 200 and readiness 503 before bootstrap. The operator explicitly bootstrapped a reference-bearing champion, and all six gates passed in decision `b67655d5c14b4243be20fb1e981e7c43`. Single and batch predictions served version 1. Prometheus returned `up{job="mlguard"} = 1`, and Grafana served the API, governance, runtime and drift dashboards. Repeated Compose startup retained the original containers. Forced recreation replaced all four containers while preserving the bridge, volumes, registry run, champion identity, training metadata and seven audit events. Version 1 served again and the final refreshed plan exited 0. The demo stopped the Compose containers and kept the application foundation and its state.

A separate teardown check rejected destroy planning for the application environment. All five application volumes remained present, and the final unrelated inventory matched the earlier snapshot.

Application verification used the previously verified Phase 6 image ID `sha256:df380f7011ff0eb0fd834ece8dd792584b7dcc7e1a7e87e1966e8d292bc058a7`. The running API and MLflow identities matched that image, and the OCI revision and bootstrap provenance both recorded `611722aefffc04a5ea4af8f311329b2f0b0e8163` with clean committed-source evidence. The infrastructure checkout had base SHA `b3cf205f310a5f8096ffcbf2a3a4876405a7400b` and uncommitted Phase 7 changes. The local replay evidence is in `.mlguard/terraform/demo-8562d08512.json`. The final Phase 7 committed-source run is recorded below.

Terraform enforces backend locking and rejects saved plans when their state lineage or serial is stale. The provisioning helper adds Docker engine and ownership checks, reviewed-action checks, attached-container checks and the disposable-only destroy guard. The module has no Terraform-native prevent_destroy lifecycle rule. A trusted operator with direct Terraform CLI access and the backend and inputs can bypass the helper and destroy application resources. Use the helper for lifecycle operations.

The recorded provider lock includes package hashes for Windows AMD64 and Linux AMD64: h1:5Ja6Ls3U05S22eICsWOoJSbkOfNIbvCwtgylDlywZ/w= and h1:HzzytbpOhZJuIsTJsxq0iN/mtrTkktS+goYm0+fBV9o=. Terraform generated these from the provider registry.

## Final Phase 7 committed-source verification

The implementation commit and OCI revision were `127611f3c923b6ad4ada25d2eaf886094ec5f505`. The standard Git-archive build produced image `mlguard-local:phase7-127611f` with ID `sha256:cf02d104de4339bd14627331601897564a0e5e57ed459fb07d2c963ad2efc3f4`. Its embedded evidence covered 93 files and carried context digest `5cdcdad902ea939f6613d25aea26350b51e29c6857108d1f6696ede4ba90f9a4`. Both running API and MLflow containers matched that image ID before and after recreation. Bootstrap metadata recorded the exact commit, `verified_committed_source`, and `git_dirty: false`.

In fresh environment `app-780b425288`, Terraform 1.13.5 on Linux AMD64 initialized Docker provider 4.7.0 using the committed lock in read-only mode and validated the configuration. The saved plan exited 2 with six creates, and apply exited 0. The bridge ID was `4ad865d1bd6e50dea891e09055168ba011097437340133acb9e92580b1caebb6`. The five volumes used the environment prefix and the tracking, governance, training, drift and metrics suffixes. Ownership labels and identities matched state and outputs. Both refreshed plans exited 0.

The merged Compose configuration used external resources. All four services published loopback-only ports. The API governance mount was read-only, and Prometheus mounted the Terraform metrics volume. Before explicit bootstrap the API was live and unready. The reference-bearing champion passed all six governance gates in decision `f54434d85af848f7b015ddba46d87060`. Single and batch inference served version 1, Prometheus reported a successful scrape, and Grafana served all four dashboards. Recreation preserved the champion, registry, training metadata, seven audit events, and Terraform identities. Version 1 inference resumed. Compose teardown kept the application bridge and all five volumes. Evidence is under `.mlguard/terraform/demo-780b425288.json`. The earlier disposable drift, repair and destroy run remained the verification evidence for scratch operations.

Windows Python 3.13.5 passed all 171 tests, including the 15 Terraform-focused tests, with one Starlette TestClient deprecation warning. Linux passed 22 focused tests. Two Compose cases were skipped because the runtime image lacks the Docker CLI, and the Git ignore test was deselected. The Windows suite covered all three. Ruff, dependency checks, Git whitespace, Terraform formatting, Kustomize rendering and both policy fingerprints passed. The native offline baseline recorded accuracy 0.9825 and ROC-AUC 0.9954, with the exact implementation SHA and clean native Git provenance.

```powershell
$sha = '127611f3c923b6ad4ada25d2eaf886094ec5f505'
$tool = 'hashicorp/terraform@sha256:6bbb82d575aa7bd4f0a2c6e3a0838ab9590426c08a71d7a2783643f01004d356'
python scripts/build_images.py --revision $sha --image mlguard-local:phase7-127611f
python scripts/demo_terraform.py --terraform-image $tool --image mlguard-local:phase7-127611f --image-revision $sha --apply-isolated --skip-disposable
```
