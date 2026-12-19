# mlguard
Failure-aware ML deployment, governance, observability and reliability platform.

All nine demonstration phases were technically accepted on December 19, 2026.
The [integrated demonstration](docs/integrated_demo.md#final-delivery-and-closure)
records the hosted verification, immutable release and remaining production
limitations.

MLGuard is a local-first portfolio project for ML platform engineering. Phase 1
builds a reproducible baseline with validation before training, a held-out
evaluation, and per-run provenance. The model and its supporting records give
later governance and operations workflows a traceable starting point.

## Current status

Phase 1 delivers an installable training package, a CLI, a logistic regression
baseline, local artifacts, and automated tests. Phase 2 adds local MLflow
tracking, registry versions, policy evaluation, explicit champion promotion,
rollback, and a persistent audit trail. Phase 3 adds a governance-aware
prediction API, controlled bootstrap, and local Docker Compose deployment.
Phases 4 through 7 add Kubernetes, observability, drift and recovery, and local
Terraform infrastructure. Phase 8 completed [hosted CI, immutable delivery and
digest-based Kind staging](docs/cicd.md#merged-main-delivery-verification). The
[roadmap](docs/roadmap.md) records final acceptance, including the Kubernetes
observability and recovery criteria verified in Phase 9.

Install the optional Phase 2 dependencies from the pinned constraints file:

```bash
python -m pip install -c constraints-governance.txt -e ".[dev,governance]"
python scripts/demo_governance.py
```

The demonstration creates an isolated MLflow server and registry. See
[model governance](docs/model_governance.md) for the persistent service,
candidate commands, evaluation boundaries, and operational limitations.

Install the serving extra to run the isolated native demo.

```sh
python -m pip install -c constraints-serving.txt -e ".[dev,serving,serving-test]"
python scripts/demo_serving.py
```

The [serving guide](docs/model_serving.md) covers the API contract, Docker build,
explicit champion bootstrap, Compose persistence and cleanup.

For a fresh governance-controlled Compose deployment, build the exact committed
source first:

```sh
python scripts/build_images.py --revision HEAD
docker compose up -d --no-build --wait
docker compose run --rm --entrypoint python operator scripts/bootstrap_champion.py --initialize --actor operator --reason "Initialize fresh deployment"
```

Use `python scripts/demo_compose.py` to build and verify an isolated deployment.
The opt-in `--development` build uses live files and can report dirty or unknown
source. Only the committed-source path establishes a clean container build.

Phase 4 adds a single-node Kubernetes deployment with persistent MLflow,
read-only governance evidence for FastAPI, and explicit bootstrap and operator
Jobs. See the [Kubernetes guide](docs/kubernetes.md) for local setup, image
loading, and the isolated Kubernetes demonstration.

## Architecture and stack

The CLI loads and validates YAML, then runs ingestion, data validation,
stratified splitting, training, held-out evaluation, and artifact publication.
The saved scikit-learn Pipeline combines the fitted StandardScaler and
LogisticRegression estimator. See the [architecture](docs/architecture.md)
for the component boundaries and reproducibility strategy.

The runtime uses Python 3.13 or 3.14, NumPy, Pandas, scikit-learn, Joblib, and PyYAML.
Pytest and Ruff are development dependencies.

| Path | Purpose |
| --- | --- |
| `configs/baseline.yaml` | Baseline settings for data, validation, splitting, training, evaluation, logging, and artifact output. |
| `src/mlguard/` | Installable package with separate data and model modules, orchestration, and CLI. |
| `tests/` | Offline unit and integration tests. |
| `artifacts/` | Local run output and a tracked directory placeholder. |
| `docs/` | Architecture and nine-phase roadmap. |
| `pyproject.toml`, `constraints.txt` | Package metadata, tools, and exact dependency versions. |

## Install and run

Use CPython 3.13 (the primary runtime) or 3.14 from the repository root.
Phase 3 serving was exercised on Windows with Python 3.13 and 3.14 and in a
Linux amd64 container with Python 3.13. Both Windows runtimes passed the full
suite. Python 3.12 is outside the package's supported range.
The commands use the virtual environment's Python directly. Installing
dependencies normally requires a package index. Baseline training uses bundled
data offline, and governance and serving integration tests start local services.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -c constraints.txt -e ".[dev]"
.\.venv\Scripts\python -m mlguard.cli train --config configs/baseline.yaml
.\.venv\Scripts\python -m pytest
.\.venv\Scripts\python -m ruff check .
```

### Linux

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -c constraints.txt -e '.[dev]'
.venv/bin/python -m mlguard.cli train --config configs/baseline.yaml
.venv/bin/python -m pytest
.venv/bin/python -m ruff check .
```

Use `-e .` in place of the development extra for a runtime-only install.
With the virtual environment active, the equivalent training command is
`mlguard train --config configs/baseline.yaml`.

## Dataset and evaluation

The Wisconsin Diagnostic Breast Cancer dataset is bundled with scikit-learn.
It contains 569 observations and 30 numeric features derived from images of
fine needle aspirates. Label `0` represents malignant (212 rows) and label
`1` represents benign (357 rows). The baseline treats malignant as positive
and orders confusion matrix rows and columns as malignant, benign.
Rows are actual labels and columns are predictions. ROC-AUC uses the
probability assigned to the configured positive label.

The feature groups follow scikit-learn's names and order. For each measurement,
`mean <feature>` is the mean, `<feature> error` is the standard error, and
`worst <feature>` is the mean of the three largest values in the image.

| Measurement | Definition |
| --- | --- |
| Radius | Average distance from the center to the contour. |
| Texture | Standard deviation of grayscale intensity. |
| Perimeter | Length of the nucleus boundary. |
| Area | Area enclosed by the boundary. |
| Smoothness | Local variation in radius lengths. |
| Compactness | Squared perimeter divided by area, minus one. |
| Concavity | Severity of inward portions of the contour. |
| Concave points | Count of inward portions of the contour. |
| Symmetry | Symmetry of the nucleus shape. |
| Fractal dimension | Contour complexity measured by a coastline approximation, minus one. |

This dataset and the trained model are for demonstrating ML engineering and
reliability concepts. They must never be used for clinical decisions.

## Run artifacts

Each successful command prints its unique directory under `artifacts/` by
default. Generated runs are ignored by Git.

| File | Contents |
| --- | --- |
| `model.joblib` | Fitted scaling and classification pipeline. |
| `metrics.json` | Accuracy, precision, recall, F1, ROC-AUC, confusion matrix, and classification report. |
| `data_validation.json` | Validation status, individual checks, warnings, errors, and dataset statistics. |
| `dataset_metadata.json` | Dataset shape, feature names, label mapping, class counts, and SHA-256 fingerprint. |
| `model_metadata.json` | Run ID, UTC training time, model settings, seed, feature schema, dependency versions, Git provenance when available, model SHA-256, and metrics reference. |
| `config_snapshot.yaml` | Effective settings used for training. |

A dirty checkout can contain changes absent from the recorded commit. Verify
model files against their recorded SHA-256 before loading them from a trusted
source. See the [architecture notes](docs/architecture.md) for verification
and Joblib trust requirements.

## Observability

See the [local observability guide](docs/observability.md) for Prometheus, Grafana, and the optional Compose and Minikube monitoring deployments.

The optional Terraform workflow provisions the Docker network and persistent volumes consumed by Compose. See the [infrastructure guide](docs/infrastructure.md).

See the [drift and recovery guide](docs/drift_and_recovery.md) for sealed model references, drift telemetry and explicit recovery.
