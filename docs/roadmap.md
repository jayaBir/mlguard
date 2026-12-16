# MLGuard roadmap

| Phase | Status | Scope |
| --- | --- | --- |
| 1. Foundation and baseline ML pipeline | Implemented | Local package, reproducible data ingestion, validation, training, evaluation, run artifacts, and tests. |
| 2. MLflow and model governance | Implemented | Local tracking and registry, policy decisions, explicit champion approval, rollback, and audit history. |
| 3. Model serving and containerization | Implemented | Governance-aware FastAPI, strict readiness and refresh, explicit bootstrap, and local Docker Compose deployment. See the [serving guide](model_serving.md) for verification and limitations. |
| 4. Kubernetes deployment | Implemented | Local Minikube workloads, persistent storage, operator Jobs, and a committed-image recovery demonstration. See the [Kubernetes guide](kubernetes.md). |
| 5. Prometheus and Grafana observability | Acceptance exception | Compose verified on the committed image. Kubernetes lifecycle and monitoring recreation verification debt carries forward to Phase 9. See the [observability guide](observability.md#phase-5-acceptance-exception). |
| 6. Drift detection, failure simulation and recovery | Merged with Kubernetes acceptance exception | Committed-image Compose verification passed. Live Kubernetes verification remains assigned to Phase 9. See the [Phase 6 guide](drift_and_recovery.md). |
| 7. Terraform and Infrastructure as Code | Implemented | Local Docker foundations with isolated state and optional Compose integration. See the [infrastructure guide](infrastructure.md). |
| 8. CI/CD and automated quality gates | Implemented | Hosted quality gates, verified GHCR delivery and ephemeral Kind staging from the published digest. See the [CI and delivery guide](cicd.md#merged-main-delivery-verification). |
| 9. End-to-end ML lifecycle demonstration | Planned | Demonstrate the full workflow from data and training to governed deployment and operations. Close the [Phase 5 Kubernetes verification debt](observability.md#phase-5-acceptance-exception), including Deployment undo with champion identity preserved, fresh and historical Prometheus scrapes after recreation, and all three Grafana dashboards with live datasource verification after recreation. Verify the Phase 6 drift dashboard and governed recovery lifecycle on the integrated Kubernetes deployment. |

## Phase 9 live Phase 6 Kubernetes verification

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
