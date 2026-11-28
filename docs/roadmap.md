# MLGuard roadmap

| Phase | Status | Scope |
| --- | --- | --- |
| 1. Foundation and baseline ML pipeline | Implemented | Local package, reproducible data ingestion, validation, training, evaluation, run artifacts, and tests. |
| 2. MLflow and model governance | Implemented | Local tracking and registry, policy decisions, explicit champion approval, rollback, and audit history. |
| 3. Model serving and containerization | Planned | Serve predictions through FastAPI and package the service with Docker and local Compose tooling where useful. |
| 4. Kubernetes deployment | Planned | Deploy and operate the service in a local Kubernetes environment. |
| 5. Prometheus and Grafana observability | Planned | Collect service metrics and create operational dashboards. |
| 6. Drift detection, failure simulation and recovery | Planned | Detect distribution shifts, exercise failures, and demonstrate recovery behavior. |
| 7. Terraform and Infrastructure as Code | Planned | Define reproducible infrastructure configuration. |
| 8. CI/CD and automated quality gates | Planned | Automate checks and delivery workflows with GitHub Actions. |
| 9. End-to-end ML lifecycle demonstration | Planned | Demonstrate the full workflow from data and training to governed deployment and operations. |
