# Integrated operational demonstration

Phase 9 ties immutable software delivery to a governed model lifecycle in a disposable Kind cluster. All nine demonstration phases received final technical acceptance on December 19, 2026. The [Phase 8 delivery](https://github.com/jayaBir/mlguard/actions/runs/49854528330/attempts/2) verified the published predecessor, its immutable registry pull and a separate package-read staging deployment.

## Architecture and operator boundaries

GitHub Actions validates source and delivers images through a separately authorized main workflow. GHCR identifies delivered software by manifest digest. Disposable staging proves deployment and serving behavior without modifying a persistent environment. An operator selects an immutable image for an application environment and owns its deployment. An operator separately approves a model or authorizes a particular expiring recovery plan. Software rollout and undo change a Pod template, while model rollback changes the audited champion.

Terraform owns optional local Docker foundations, Docker Compose owns local service orchestration, and Kustomize owns Kubernetes resources. The MLflow StatefulSet retains tracking and registered artifact evidence. The API serves a verified in-memory snapshot, with governance storage mounted read-only. Operator Jobs write training, governance and incident evidence. The observed overlay gives Prometheus its own volume and a readiness-independent metrics Service. The inference Service routes through readiness. Grafana consumes the provisioned Prometheus datasource. See the [component architecture](architecture.md), [infrastructure ownership](infrastructure.md) and [delivery trust boundaries](cicd.md).

```mermaid
sequenceDiagram
  participant CI as GitHub Actions
  participant Registry as GHCR
  participant Jobs as Operator Jobs
  participant ML as MLflow and governance audit
  participant API as FastAPI on Kind
  participant Obs as Prometheus and Grafana
  CI->>Registry: Deliver verified immutable software
  CI->>API: Load exact committed image into isolated staging
  Obs->>API: Scrape metrics while inference is unready
  Jobs->>ML: Explicit bootstrap and six governance gates
  ML->>API: Refresh approved champion
  API->>Obs: Serve predictions and publish model-bound telemetry
  Obs->>Jobs: Investigate sustained drift and distinguish simulated labelled evidence
  Jobs->>ML: Authorize one expiring recovery plan and audit rollback
  ML->>API: Refresh restored model
  Jobs->>API: Verify audited identity and successful inference
  CI->>Obs: Verify monitoring recreation and retain aggregate evidence
```

## Reproduce on an authorized hosted runner

After review and explicit commit, push and dispatch authorization, dispatch **MLGuard CI and controlled delivery** from the reviewed branch with **Run the isolated Phase 9 demonstration and authorize its governed rollback** enabled. The integrated job requires the normal aggregate CI gate and has repository and package read permissions. It pulls the Phase 8 predecessor by digest for lineage verification and builds an isolated image from the exact Phase 9 commit. It keeps both image identities separate in the report. Package publishing stays in the Phase 8 trusted-main delivery workflow.

```bash
# Run only after the corresponding hosted dispatch is authorized.
gh workflow run ci.yml \
  --repo jayaBir/mlguard \
  --ref feature/phase-9-integrated-demo \
  -f integrated_acceptance=true -f publish=false
gh run list --repo jayaBir/mlguard --workflow ci.yml \
  --branch feature/phase-9-integrated-demo
gh run watch RUN_ID --repo jayaBir/mlguard --exit-status
gh run download RUN_ID --repo jayaBir/mlguard --name integrated-evidence
```

For local source checks, install the existing constrained serving and development extras and run:

```bash
python -m pip install -e '.[dev,governance,serving,serving-test]' -c constraints-serving.txt
python -m pip check
python -m ruff check .
python -m ruff format --check .
git diff --check
python -m pytest -ra
python scripts/ci_quality.py --revision "$(git rev-parse HEAD)" --allow-dirty --report .mlguard/phase9-baseline.json
bash scripts/ci_infra.sh
```

The local policy and baseline report captures actual checkout cleanliness. Hosted committed-image approval requires clean embedded provenance. The integrated driver uses a private kubeconfig and a fresh, randomly named cluster, verifies context and namespace ownership, and reports cleanup. It reuses the existing overlays, security settings, alerts and governance thresholds. The recovery verifier accepts the exact internal API Service only when Kubernetes trust is enabled. It accepts no redirects. Incident SQLite state is shared by operator Jobs on the governance PVC. Drift reports under the API Pod's temporary filesystem must be exported before Pod replacement.

Local pre-commit evidence includes the deterministic baseline in `.mlguard/phase9-baseline.json`. The two CLI runs recorded accuracy 0.9825 and ROC-AUC 0.9954, with the actual dirty source state. Both canonical policy fingerprints matched. Both Kustomize overlays rendered, the pinned Prometheus tool passed both scrape configs and all rule evaluations, and Terraform passed locked provider initialization and configuration validation.

The predecessor was pulled by its published digest and locally verified as clean committed source from `5b0e556b32dd5e2ca790f52e407daf0ae62bc2e1`. The registry manifest's configuration descriptor is `sha256:0f0da63df64be5973389efa8c99190fca72ac5bb66d4f7588f5305ff884840c0`, matching Phase 8 staged container evidence. Docker Desktop returned the manifest digest as its local image ID. The local provenance report is `.mlguard/phase9-predecessor.json`.

The complete local Windows Python 3.13 run reported 185 passes and one failure in the existing standalone MLflow test. The health deadline expired after the server logged SQLite initialization. The test passed in an isolated rerun in 150.50 seconds with the same readiness and test thresholds. The focused set passed 43 tests, and workflow assertions passed again after the final dispatch guard changes. The Windows tool host blocked the native actionlint executable. The checksum-verified Linux actionlint 1.7.11 release passed both workflows in a disposable container.

An offline smoke check generated 128 affected and 256 comparison rows. Agreement with the synthetic affected labels was 100% for the model that generated those labels and 35.94% for the alternate. The alternate matched all its generated comparison labels. These deliberately selected cohorts exercise the recovery decision, and the percentages are synthetic label agreement rather than estimates of real-world accuracy.

## Acceptance matrix

The [first hosted integration attempt](https://github.com/jayaBir/mlguard/actions/runs/50090929045) reached governed bootstrap. Its [retained evidence](https://github.com/jayaBir/mlguard/actions/runs/50090929045/artifacts/17132179856) records all six gates passing, live initial scraping, the first serving alert, four provisioned dashboards and disposable cluster removal. It stopped at the first monitoring traffic request with a refused connection on a newly started port-forward. The shared helper now waits for kubectl to announce its dynamically assigned loopback listener, reports premature exit or timeout, and cleans up the subprocess. Prediction requests with ambiguous transport outcomes fail without replay.

| Phase | Evidence or remaining verification |
| --- | --- |
| 1. Baseline | Existing deterministic offline CLI and integrity reports. The integrated workflow runs it twice and checks provenance. |
| 2. Governance | Hosted bootstrap passed six gates. Promotion and explicitly authorized rollback matched the registered artifact and audit trail. |
| 3. Serving | Phase 8 and earlier demonstrations verified readiness, single and batch inference and committed-source images. |
| 4. Kubernetes | Kind verified readiness routing, API and MLflow Pod replacement, rollout and undo, and unchanged champion, registry and audit evidence. |
| 5. Observability | Kind verified live scrapes, serving and MLflow alert transitions, historical Prometheus samples and fresh scrapes after recreation, and dashboard reprovisioning with a live Grafana datasource. |
| 6. Drift and recovery | Kind verified model-specific windows, sustained drift alert transitions, drift-only advice, separately authorized rollback, incident persistence across Jobs, report export and Pod-local loss on replacement. |
| 7. Terraform | Previously verified local Docker provisioning and recreation. Phase 9 checks formatting, the locked provider and configuration validation without provisioning. |
| 8. CI and delivery | Hosted regression, failure-path and feature-branch publication denial, trusted-main immutable delivery and digest-based staging passed. [Phase 8 evidence](cicd.md#merged-main-delivery-verification) |
| 9. Integrated lifecycle | Hosted exact-commit verification, merged-main delivery and digest-based Kind staging passed. The project is closed. |

## Corrected hosted acceptance evidence

The [ordinary PR run](https://github.com/jayaBir/mlguard/actions/runs/50326018383) passed all mandatory jobs on GitHub merge revision `eb16dfe04bcfe16fce3b64b908cb1a921cde186b`. Ubuntu Python 3.13.18, Ubuntu Python 3.14.10 and Windows Python 3.13.17 each passed 191 tests with zero skips. The [authorized dispatch](https://github.com/jayaBir/mlguard/actions/runs/50326023100) also passed its mandatory gates, then ran the full lifecycle from committed revision `5b86861b9bf5c831de32c73fb44d74a1515c55b2`.

- **Image and bootstrap.** The Kind API and MLflow configurations matched `sha256:2c1973631470baf1f2189cd33ed11f536dc79d76839d3f5243c10c5756894d25` before and after replacement. The build recorded `verified_committed_source`, `git_dirty: false`, and context digest `a3990f16cf99f8dacce2558f160452821fd54abd740678044a9dc1e5c2781348`. Bootstrap took 12.62 seconds. The API was live and the inference Service had no ready endpoints before bootstrap.
- **Serving and monitoring.** The bounded load produced 47 successful batches, one readiness rejection and 94 observations. Serving and MLflow alerts crossed pending, firing and resolution. An unauthorized alias blocked admission and the audited alias was restored. Rollout and undo preserved champion 1, its artifact digest, three tracking runs and 19 governance events. Prometheus retained a historical scrape and recorded a new sample after replacement. Grafana reprovisioned all four dashboards and returned live datasource results.
- **Drift and authorized recovery.** The reference-like window was normal, the short offline cohort was insufficient, and both shifted windows showed critical feature drift and normal prediction drift with live telemetry. The sustained drift alert went pending, firing and resolved. The drift-only plan returned `COLLECT_LABELS` with the champion and audit unchanged. A separate expiring synthetic performance plan restored version 1 through an operator Job. Separate Jobs read the same incident in its planned, authorized, governance-outcome and resolved states. Serving verification matched the audited rollback and successful inference.
- **Export and cleanup.** Three completed Pod-local reports were exported and their absence in the replacement Pod was verified. Kind reported removal of `mlguard-ci-20712ebae3a04680`. The [retained artifact](https://github.com/jayaBir/mlguard/actions/runs/50326023100/artifacts/17239779089) contains the sanitized evidence and exported reports. A local copy is under `.mlguard/phase9-hosted/50326023100/`. The drift workload took 63.66 seconds in this run.

## Final delivery and closure

[PR #9](https://github.com/jayaBir/mlguard/pull/9) merged at `8e025af1fae0de848539949dd055d4aba56e45e0`. The full integrated lifecycle ran on `5b86861b9bf5c831de32c73fb44d74a1515c55b2`. Only documentation changed between that revision and the reviewed PR head, `38c9395addf7f6ed7bf468372b488c8c369e1b86`. The later closure documentation commit leaves the published image's embedded source revision unchanged.

The [final PR checks](https://github.com/jayaBir/mlguard/actions/runs/50329377662), [merged-main CI](https://github.com/jayaBir/mlguard/actions/runs/50455241017) and [authorized delivery](https://github.com/jayaBir/mlguard/actions/runs/50455775637) passed. The merge and delivery runs each recorded 191 passing tests with zero skips on Ubuntu Python 3.13.18, Ubuntu Python 3.14.10 and Windows Python 3.13.17. The source, policy, Terraform, Kustomize, monitoring, Compose and Kind checks passed. Delivery used the exact PR merge commit with integrated recovery disabled.

| Release evidence | Value |
| --- | --- |
| Published tag | `ghcr.io/jayabir/mlguard:sha-8e025af1fae0de848539949dd055d4aba56e45e0` |
| Immutable image | `ghcr.io/jayabir/mlguard@sha256:72737a9c67b4a3f2d38c6c1b90fc3ac261993effd896dccf4e889207366c5ddb` |
| Image configuration ID | `sha256:2879b360f7b060499d4a2d09c678c38947579df3ba5294cc18e061a4b9f6c6f2` |
| Verified context digest | `eb7b20e57e0b0bb4192fb87c9b857e6cb44b89a4b39bff62365ff8414882ddf0` |
| Provenance | `verified_committed_source`, branch `main`, `git_dirty: false`, platform `linux/amd64` |

The authenticated digest pull and an independent verification of the anonymous registry manifest bytes agreed on the digest and configuration ID. The package-read staging job matched the configuration ID in the running API and MLflow containers. All three PVCs bound. Pre-bootstrap liveness was HTTP 200 and readiness was HTTP 503. Bootstrap passed all six gates, established champion version 1 and served single and batch inference with reference telemetry. The report confirms cleanup of disposable cluster `mlguard-ci-ee4dc4d144e34af4`.

Both canonical policy fingerprints remained unchanged. Local evidence is retained under `.mlguard/phase9-hosted/50326023100/` and `.mlguard/phase9-closure/`, including the integrated artifact, final PR JUnit reports, and verified delivery and staging records. Hosted artifacts have a seven-day retention period.

### Remaining limitations

Kind uses single-node local-path storage, and MLflow and governance use SQLite. The demonstration establishes local durability and governed recovery behavior within its scope. Production use would require multi-node storage, availability and concurrency testing, stronger service authentication and authorization, and a durable drift report store. Drift reports from an API Pod are lost when it is replaced unless exported. Independent model evaluation requires a held-out cohort with appropriate labels. Clinical validation and production-readiness evidence remain outside the accepted scope.

## Failure injection and interview walkthrough

1. Open the CI evidence and show the difference between the delivered predecessor digest, the accepted source commit and the running image configuration ID.
2. Show API liveness, blocked readiness and a live metrics scrape before any operator Job initializes the registry. Explicitly bootstrap and inspect the six gates and model identity.
3. Send predictions and examine reference-like and shifted windows. The small evaluation uses a bounded offline cohort. The online collector publishes completed windows at the configured size. The labelled recovery cohorts are deliberately simulated from development features and model-generated labels. Independent final evaluation remains pending, and these runs provide no clinical validation.
4. Show pending, firing and resolved alerts for serving, MLflow and sustained drift. Show the drift-only recommendation and unchanged governance audit. Then inspect the separate labelled performance plan, expiring plan ID and explicit authorization before rollback.
5. Show the restored version, exact registered artifact, matching audit and incident evidence and successful inference. Compare the exported reports with the replacement Pod's local report directory.
6. Recreate API, MLflow, Prometheus and Grafana, exercise rollout and undo, and check historical and fresh scrapes, live dashboards and unchanged protected governance evidence.

The run retains bounded JSON reports, regression results and aggregate telemetry for seven days. Capture the verified report IDs, timings and resource evidence before expiry. Kubernetes uses single-node local-path storage and SQLite. Production authentication, multi-node storage, independent clinical evaluation, service-level guarantees and durable report retention require separate work.
