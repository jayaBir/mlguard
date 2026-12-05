# MLGuard roadmap

| Phase | Status | Scope |
| --- | --- | --- |
| 1. Foundation and baseline ML pipeline | Implemented | Local package, reproducible data ingestion, validation, training, evaluation, run artifacts, and tests. |
| 2. MLflow and model governance | Implemented | Local tracking and registry, policy decisions, explicit champion approval, rollback, and audit history. |
| 3. Model serving and containerization | Implemented | Governance-aware FastAPI, strict readiness and refresh, explicit bootstrap, and local Docker Compose deployment. See the [serving guide](model_serving.md) for verification and limitations. |
| 4. Kubernetes deployment | Implemented | Local Minikube workloads, persistent storage, operator Jobs, and a committed-image recovery demonstration. See the [Kubernetes guide](kubernetes.md). |
| 5. Prometheus and Grafana observability | Acceptance exception | Compose verified on the committed image. Kubernetes lifecycle and monitoring recreation verification debt carries forward to Phase 9. See the [observability guide](observability.md#phase-5-acceptance-exception). |
| 6. Drift detection, failure simulation and recovery | Planned | Detect distribution shifts, exercise failures, and demonstrate recovery behavior. |
| 7. Terraform and Infrastructure as Code | Planned | Define reproducible infrastructure configuration. |
| 8. CI/CD and automated quality gates | Planned | Automate checks and delivery workflows with GitHub Actions. |
| 9. End-to-end ML lifecycle demonstration | Planned | Demonstrate the full workflow from data and training to governed deployment and operations. Close the [Phase 5 Kubernetes verification debt](observability.md#phase-5-acceptance-exception), including Deployment undo with champion identity preserved, fresh and historical Prometheus scrapes after recreation, and all three Grafana dashboards with live datasource verification after recreation. |
