# CI and controlled container delivery

MLGuard validates code and configuration on GitHub-hosted runners. Delivery creates an image in GHCR only when an operator explicitly dispatches the workflow from `main` with publishing enabled. Installation into an application environment remains operator-controlled. Image delivery grants no approval to models in an operator's registry.

```mermaid
flowchart LR
  A["PR to main, push to main, or manual dispatch"] --> P["Python regression matrix"]
  A --> Q["Source, baseline and policy checks"]
  A --> I["Terraform, Kubernetes and monitoring configuration"]
  A --> S["Committed image, Compose smoke and isolated Kind staging"]
  P --> G["Required quality gates"]
  Q --> G
  I --> G
  S --> G
  G --> D["Manual main delivery"]
  D --> T["Smoke-test the release image, push, pull and verify digest"]
  T --> K["Ephemeral Kind staging by digest"]
  K --> O["Operator-controlled deployment by digest"]
```

## Triggers, permissions and runners

The workflow has no path exclusions. PR runs test GitHub's checkout of the synthetic merge commit and record the PR head separately. Main push and dispatch runs use the event commit. Superseded runs for the same PR are cancelled. Delivery dispatches use a separate concurrency group with in-progress cancellation disabled.

| Scope | Runner | Permissions |
| --- | --- | --- |
| Regression | Ubuntu 24.04 / Python 3.13 and 3.14, Windows 2025 / Python 3.13 | `contents: read` |
| Code and configuration, baseline, smoke, aggregate | Ubuntu 24.04 | `contents: read` |
| Explicit main delivery | Ubuntu 24.04 | `contents: read`, `packages: write` |
| Post-delivery Kind staging | Ubuntu 24.04 | `contents: read`, `packages: read` |

Checkout v4.2.2 (`11bd71901bbe5b1630ceea73d27597364c9af683`) disables persisted credentials. Setup Python v5.6.0 (`a26af69be951a213d495a4c3e4e4022e16d87065`) caches pip downloads for the test matrix and native quality job using the OS, Python runtime and dependency files. Upload Artifact v4.6.2 (`ea165f8d65b6e75b540449e92b4886f43607fa02`) uploads only explicit evidence paths. Fork PRs run on disposable hosted runners with ordinary read-only permissions. The project uses the existing pip constraints with the development, governance, serving and test extras. This provides version constraints without a hash-locked wheelhouse.

Public GitHub metadata reported a public repository, zero registered workflows before Phase 8, and `main` reported as unprotected. Actions administrative permissions, rulesets and package grants must be confirmed with appropriate access or through the authorized hosted run. Standard runners on public repositories are currently free under GitHub's Actions terms. Artifact storage, package policy and package access remain subject to GitHub limits. [GitHub Actions billing](https://docs.github.com/en/billing/concepts/product-billing/github-actions) · [Package permissions](https://docs.github.com/en/packages/managing-github-packages-using-github-actions-workflows/publishing-and-installing-a-package-with-github-actions)

To require these checks at merge time, configure a ruleset that requires PRs and the stable **Required quality gates** check and restricts direct changes to `main`. Workflow results alone provide check reporting. Repository protections require separate administrative authorization.

## Quality gates

- **Native checks.** Run Ruff lint and formatting, Git whitespace checks and the existing offline baseline pipeline. The baseline report verifies actual run metadata, validation results, the dataset fingerprint, deterministic partition identity, metrics and Joblib file integrity. The Wisconsin dataset and its partitions are for engineering demonstration only. Independent final evaluation remains pending.
- **Regression.** Install the actual extras, check dependencies with `pip check`, add checksum-verified kubectl 1.34.1, and run pytest with real skip reasons and JUnit XML. Ubuntu supplies Docker Compose for its config tests. The Windows job reports Compose-dependent skips if Compose is unavailable.
- **Policy.** Load the governance and drift configs through the production canonical fingerprint implementations and compare against fixed expected values. Load and validate the independent recovery policy. A policy change requires a reviewed update to the expected fingerprint.
- **Terraform.** Run fmt, read-only provider lock initialization and validate inside digest-pinned Terraform 1.13.5. The actual local configuration mounts read-only, plugin data stays in the disposable container, and the daemon socket is absent.
- **Kubernetes.** Render both Kustomize overlays and validate the namespaced workloads, PVCs, read-only governance mount, readiness routing, account settings, operator Job and dashboard definitions. This is a static check.
- **Monitoring.** Use the pinned Prometheus image to check both scrape configurations, all 17 recording rules, nine alert rules and rule test cases, including sustained drift. Dashboard checks cover provisioning and datasource references.
- **Image and integration.** Use the existing Git-archive builder on the exact tested commit. Verify the OCI revision and the embedded context manifest, compare its tree to Git and retain the context digest, local configuration ID, platform and package versions. The allowlisted committed context and pinned image identify the inputs. Independent builds can have different image digests.

## Smoke test, diagnostics and cleanup

The smoke test creates a unique Compose project with empty volumes and isolated loopback ports. It verifies live MLflow, HTTP 200 liveness and HTTP 503 readiness before bootstrap, and an actual Prometheus scrape while the API is unready. It explicitly bootstraps a reference-bearing candidate in the disposable registry. All six gates, one successful approval and promotion, the matching commit, model version, run and artifact digest are verified before delivery. The test checks single and batch inference, 422 rejection, three successful observations, reference availability, four Grafana dashboard UIDs and a live datasource query.

### Ephemeral Kubernetes staging

The PR image job runs the same tested image in a dedicated one-node Kind cluster after Compose. Ubuntu uses Kind v0.31.0, an official SHA-256-verified binary, and the digest-pinned Kubernetes v1.35.0 node image. The staging helper creates a private kubeconfig and checks the generated context, the matching Docker node and a fresh, owned `mlguard` namespace. It uses the existing local overlay, local-path PVC provisioning, canonical MLflow DNS and the existing operator Job template. It compares each running container's CRI image configuration ID to the tested image, checks all three PVCs and the unbootstrapped readiness boundary, and verifies governed bootstrap, training provenance, single and batch inference, and reference availability through live metrics. The helper deletes only its randomly named Kind cluster and retains a bounded evidence report.

After a separately authorized trusted-main delivery, a separate package-read job pulls and stages the exact GHCR manifest digest. The fresh namespace uses a short-lived registry pull secret. Its content and the private kubeconfig are excluded from artifacts. Existing Minikube scripts retain their own context, provisioner and image-loading checks. Staging exercises an ephemeral application instance and does not complete the Phase 9 persistent monitoring and recovery scenarios.

Job timeouts and bounded commands limit failures. Reports include the last smoke phase and selected Compose service states. The cleanup runs in a `finally` block and targets only that run's project and volumes. Runner teardown provides isolation if a job is cancelled before cleanup. A failed bootstrap exits without retrying promotion. JUnit reports, selected baseline and infra results, image evidence and registry identity are retained for seven days. The workflow excludes databases, model reference rows, environment dumps, credentials and raw service logs from uploads.

## Local reproduction and controlled delivery

From the repository root with Python, Bash, Docker and kubectl available:

```bash
python -m pip install -e '.[dev,governance,serving,serving-test]' -c constraints-serving.txt
python -m pip check
python -m ruff check .
python -m ruff format --check .
python -m pytest -ra --junitxml=.mlguard/ci/junit.xml
python scripts/ci_quality.py --revision "$(git rev-parse HEAD)" --report .mlguard/ci/baseline.json
bash scripts/ci_infra.sh
GITHUB_SHA="$(git rev-parse HEAD)" bash scripts/ci_image.sh
```

Use `--allow-dirty` with the baseline command for pre-commit verification. The report records the actual dirty state. The committed-source smoke build still uses only files from the specified revision.

An isolated same-repository PR can use the exact title `[verify-failed-gate]` to fail the source job after its normal checks. The other expensive jobs are skipped in this mode. Restore the descriptive title to run ordinary verification. On trusted `main`, an operator can exercise the same failure with `publish=true` and `exercise_failure=true`. Review the failed aggregate and skipped delivery. For the release run, dispatch `main` with `publish=true` and `exercise_failure=false`. The aggregate requires success of all four upstream jobs. The publishing job independently builds and tests the exact local image it pushes.

The release job uses its repository-scoped token and publishes `ghcr.io/jayabir/mlguard:sha-<full-commit>`. It checks the tag's manifest against the digest returned by the push, then pulls by digest and verifies the configuration ID, platform, OCI revision and source evidence. Use the verified `image` field from `registry.json` as the immutable deployment reference.

```bash
export MLGUARD_IMAGE='ghcr.io/jayabir/mlguard@sha256:<verified-manifest-digest>'
docker pull "$MLGUARD_IMAGE"
docker compose up -d --no-build mlflow api
```

Run deployment only from an authorized environment. For Kubernetes, the existing Minikube deploy helper expects a locally loaded, tagged image and keeps its context and workload safeguards. Pull by digest first, verify the image as above, then assign a local commit-specific tag to that exact image before passing it to the helper. Managed-cluster digest integration and private package credentials remain deployment concerns. The image's Git export evidence relies on the builder, runtime and access controls, without independent publisher attestation.

## Acceptance and deferred integration

The [hosted failure-path run](https://github.com/jayaBir/mlguard/actions/runs/49849308392) completed the normal source checks, failed at the intentional check, failed the required aggregate and skipped delivery. The [first ordinary PR run](https://github.com/jayaBir/mlguard/actions/runs/49849759132) passed source, baseline, policy and infrastructure validation. Its Ubuntu 3.13 and 3.14 jobs each recorded 177 passes and four governance integration failures because the detached native checkout had no branch name. The regression job now creates a runner-local branch at the exact event SHA before testing. The model governance policy and its provenance requirements are unchanged.

The [feature-branch dispatch with publishing requested](https://github.com/jayaBir/mlguard/actions/runs/49849747988) passed all required jobs and skipped delivery. Ubuntu CPython 3.13.18, Ubuntu CPython 3.14.10 and Windows CPython 3.13.17 each passed 181 tests with zero skips. Ruff and dependency integrity passed. The hosted baseline recorded accuracy 0.9825 and ROC-AUC 0.9954. The canonical policies, read-only Terraform provider initialization, Kustomize overlays, Grafana definitions, both Prometheus configuration files and rule evaluations passed.

The dispatch verified the image built from `f81e4f5de60c4eae121c35700ecaa25ddd8e84c1` with clean committed-source evidence. Compose saw HTTP 200 liveness and HTTP 503 readiness before bootstrap, then all six governance gates passed. Predictions, three observed inferences, the four dashboards and the live Grafana datasource query passed. Kind verified the same image configuration in its running containers, bound three PVCs, bootstrapped an approved reference-bearing champion, passed all six gates and served single and batch inference. The report confirms cluster removal. The local Docker BuildKit gRPC error and cached-image startup timeout remain local limitations.

The [corrected ordinary PR run](https://github.com/jayaBir/mlguard/actions/runs/49850612345) restored all 181 tests on both Ubuntu runtimes and passed the hosted Compose and Kind checks on the GitHub-generated PR merge commit.

## Merged-main delivery verification

PR #8 merged at `5b0e556b32dd5e2ca790f52e407daf0ae62bc2e1`. The [main push run](https://github.com/jayaBir/mlguard/actions/runs/49854436880) and [delivery dispatch, attempt 2](https://github.com/jayaBir/mlguard/actions/runs/49854528330/attempts/2) passed all mandatory jobs on that exact revision. Ubuntu 24.04 with CPython 3.13.18 and 3.14.10 and Windows Server 2025 with CPython 3.13.17 each passed 181 tests with zero skips. The first delivery attempt timed out after 30 seconds in a Windows Docker Compose configuration test. The aggregate blocked publication, and a failed-job retry passed on the same commit with unchanged checks.

The native baseline recorded accuracy 0.9825 and ROC-AUC 0.9954. Canonical governance and drift fingerprints matched the pinned values. Locked Terraform initialization and validation, both Kustomize overlays, four Grafana dashboard definitions and the Prometheus configuration and rule checks passed. The hosted Compose run verified initial liveness and unavailable readiness, all six governance gates, live inference, three observed inferences and a live Grafana datasource.

| Published evidence | Value |
| --- | --- |
| Commit-specific tag | `ghcr.io/jayabir/mlguard:sha-5b0e556b32dd5e2ca790f52e407daf0ae62bc2e1` |
| Immutable registry reference | `ghcr.io/jayabir/mlguard@sha256:5c71e21355ca62ab55c5f03ae1919b66900f696320cc9d4952cd4561deb672c5` |
| Smoke-tested and pulled configuration ID | `sha256:0f0da63df64be5973389efa8c99190fca72ac5bb66d4f7588f5305ff884840c0` |
| OCI source revision | `5b0e556b32dd5e2ca790f52e407daf0ae62bc2e1` |
| Git tree | `ec4d6a93ed2aa5fc3322ff7eb74fcf4cdfecd042` |
| Verified context SHA-256 | `ac2edf91636cbd89c9f223e952f86c52f11241c4fcc44b37c0ba0a80ae290667` |
| Git archive SHA-256 | `859f727f83ef43fd418a1a7893a514ed1e2fa469632ab4b4bf227ecce5cd4108` |
| Runtime platform and provenance | `linux/amd64`, `verified_committed_source`, branch `main`, `git_dirty: false` |

The push digest matched the remote tag manifest. The pull by digest matched the exact image smoke-tested in the publishing job. A separate anonymous manifest lookup returned the same digest. The authenticated pull verified the image configuration and embedded source evidence. A later documentation-only commit does not change the source revision embedded in the already published image.

The package-read staging job used the published digest in a fresh Kind cluster. It verified the pinned node image, private kubeconfig and namespace ownership. All three PVCs bound, and the API, MLflow and operator Jobs ran the expected configuration ID. Before bootstrap, liveness returned HTTP 200 and readiness returned HTTP 503. Explicit bootstrap passed all six governance gates and established reference-bearing champion version 1. Single and batch inference, the governed artifact identity, the metrics endpoint and reference telemetry passed. Cleanup recorded `cluster_removed: true` for `mlguard-ci-b988d616c0624e78`. [Registry-digest staging job](https://github.com/jayaBir/mlguard/actions/runs/49854528330/job/153632977382)

Hosted evidence expires after seven days. A sanitized verification summary is retained locally under `.mlguard/phase8-closure/`. The earlier local BuildKit frontend error, local Docker startup timeout and local full-suite Kustomize timeout remain local verification limitations. The Phase 5 and 6 Kubernetes lifecycle, deployment undo, monitoring recreation, drift and governed rollback requirements remain [Phase 9 verification debt](roadmap.md).
