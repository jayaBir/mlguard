# Integrated operational demonstration

Phase 9 ties immutable software delivery to a governed model lifecycle in a disposable Kind cluster. Hosted Phase 9 execution and final acceptance are pending. The [Phase 8 delivery](https://github.com/jayaBir/mlguard/actions/runs/49854528330/attempts/2) already verified the published predecessor, its immutable registry pull and a separate package-read staging deployment.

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
| 2. Governance | Existing real MLflow lifecycle and audit tests. Integrated bootstrap, promotion and scoped rollback require hosted execution. |
| 3. Serving | Phase 8 and earlier demonstrations verified readiness, single and batch inference and committed-source images. |
| 4. Kubernetes | Existing committed-image lifecycle, with Phase 9 rerunning rollout and undo alongside monitoring and recovery. |
| 5. Observability | Compose acceptance passed. The full Kubernetes lifecycle and recreation remain pending the integrated run. |
| 6. Drift and recovery | Compose acceptance passed. Kubernetes reference, live windows, alerts, operator recovery and evidence export remain pending. |
| 7. Terraform | Previously verified local Docker provisioning and recreation. Phase 9 checks formatting, the locked provider and configuration validation without provisioning. |
| 8. CI and delivery | Hosted regression, failure-path and feature-branch publication denial, trusted-main immutable delivery and digest-based staging passed. [Phase 8 evidence](cicd.md#merged-main-delivery-verification) |
| 9. Integrated lifecycle | Implementation for review. Hosted exact-commit integrated evidence remains pending. |

## Failure injection and interview walkthrough

1. Open the CI evidence and show the difference between the delivered predecessor digest, the accepted source commit and the running image configuration ID.
2. Show API liveness, blocked readiness and a live metrics scrape before any operator Job initializes the registry. Explicitly bootstrap and inspect the six gates and model identity.
3. Send predictions and examine reference-like and shifted windows. The small evaluation uses a bounded offline cohort. The online collector publishes completed windows at the configured size. The labelled recovery cohorts are deliberately simulated from development features and model-generated labels. Independent final evaluation remains pending, and these runs provide no clinical validation.
4. Show pending, firing and resolved alerts for serving, MLflow and sustained drift. Show the drift-only recommendation and unchanged governance audit. Then inspect the separate labelled performance plan, expiring plan ID and explicit authorization before rollback.
5. Show the restored version, exact registered artifact, matching audit and incident evidence and successful inference. Compare the exported reports with the replacement Pod's local report directory.
6. Recreate API, MLflow, Prometheus and Grafana, exercise rollout and undo, and check historical and fresh scrapes, live dashboards and unchanged protected governance evidence.

The run retains bounded JSON reports, regression results and aggregate telemetry for seven days. Capture the verified report IDs, timings and resource evidence before expiry. Kubernetes uses single-node local-path storage and SQLite. Production authentication, multi-node storage, independent clinical evaluation, service-level guarantees and durable report retention require separate work.
