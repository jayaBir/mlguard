# MLGuard roadmap

All nine phases received final technical acceptance for the local-first
demonstration on December 19, 2026. The [closure record](integrated_demo.md#final-delivery-and-closure)
identifies the tested and delivered revisions and the remaining production limitations.

| Phase | Status | Scope |
| --- | --- | --- |
| 1. Foundation and baseline ML pipeline | Implemented | Local package, reproducible data ingestion, validation, training, evaluation, run artifacts, and tests. |
| 2. MLflow and model governance | Implemented | Local tracking and registry, policy decisions, explicit champion approval, rollback, and audit history. |
| 3. Model serving and containerization | Implemented | Governance-aware FastAPI, strict readiness and refresh, explicit bootstrap, and local Docker Compose deployment. See the [serving guide](model_serving.md) for verification and limitations. |
| 4. Kubernetes deployment | Implemented | Local Minikube workloads, persistent storage, operator Jobs, and a committed-image recovery demonstration. See the [Kubernetes guide](kubernetes.md). |
| 5. Prometheus and Grafana observability | Accepted | Compose and the Phase 9 Kubernetes monitoring lifecycle passed, including history retention and live scraping and dashboard reprovisioning after recreation. |
| 6. Drift detection, failure simulation and recovery | Accepted | Phase 9 verified live Kubernetes drift telemetry and alerts, separately authorized recovery, incident evidence across Jobs, and report export. |
| 7. Terraform and Infrastructure as Code | Implemented | Local Docker foundations with isolated state and optional Compose integration. See the [infrastructure guide](infrastructure.md). |
| 8. CI/CD and automated quality gates | Implemented | Hosted quality gates, verified GHCR delivery and ephemeral Kind staging from the published digest. See the [CI and delivery guide](cicd.md#merged-main-delivery-verification). |
| 9. End-to-end ML lifecycle demonstration | Accepted and closed | The integrated hosted lifecycle and immutable delivery of the PR #9 merge both passed. See the [closure record](integrated_demo.md#final-delivery-and-closure). |

## Previously deferred Phase 6 Kubernetes verification

The corrected hosted run verified the following criteria. See the [integrated evidence](integrated_demo.md#corrected-hosted-acceptance-evidence).

- Bootstrap a reference-bearing candidate from a verified committed image.
- Collect live model-specific observations through inference and verify feature and prediction drift telemetry.
- Verify the fourth Grafana dashboard against live datasource telemetry.
- Exercise sustained drift alert pending, firing and resolution.
- Verify recovery CLI integration with the Kubernetes operator command allowlist.
- Verify secure serving-endpoint checks for recovery.
- Execute an explicitly authorized rollback through isolated Kubernetes operator Jobs.
- Verify incident evidence storage and accessibility across operator Jobs.
- Verify governance audit evidence and restored model identity through inference.
- Export completed reports before replacing the API Pod and verify the recreation boundary. Pod-local reports are lost on replacement. Choose persistent storage only if the integrated workflow requires it.
