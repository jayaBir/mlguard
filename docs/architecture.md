# Phase 1 architecture

The [CI and delivery workflow](cicd.md) verifies source, infrastructure
configuration and the committed image before a separately dispatched delivery.
The hosted smoke test has its own disposable tracking and governance stores.

The [local Kubernetes deployment](kubernetes.md) orchestrates the existing API,
tracking service and operator workflows. A Deployment serves inference, a
single-replica StatefulSet owns MLflow's SQLite and artifact storage, and
explicit Jobs hold write access to governance and training volumes.

The baseline is an installable Python package that runs in a single local process. The CLI reads YAML, configures logging, and delegates training to the pipeline. Library callers can load configuration and run the pipeline directly.

## Data flow and boundaries

| Component | Responsibility |
| --- | --- |
| `config` | Parse the YAML with a safe loader, validate fields and supported values, and return typed settings. |
| `cli`, `logging_utils` | Provide the command and exit status, and emit UTC JSON events to stderr with severity, module, stage, and run ID. Successful commands print the run directory to stdout. |
| `data.ingestion` | Load the packaged WDBC dataset, preserve named features and the separate target, and create content metadata. |
| `data.validation` | Inspect schema, values, target alignment, class representation, and row counts. Return checks, warnings, errors, and statistics. The caller supplies the expected schema and policy. |
| `data.preprocessing` | Split into seeded, stratified train and test partitions and provide a fresh scaler. Reject a split that leaves a class out of either partition. |
| `models.training` | Fit one scikit-learn pipeline containing a StandardScaler and LogisticRegression. Fit both steps on the training partition and surface estimator and convergence failures. |
| `models.evaluation` | Score predictions on held-out rows. Precision, recall, F1, and probability-based ROC-AUC use the configured positive class. |
| `pipeline` | Sequence stages, stop on critical errors, collect metadata, and publish complete runs. |

## Configuration and data policy

`configs/baseline.yaml` is the baseline configuration. The CLI takes an explicit path, and relative artifact paths resolve from the command's working directory. All fields are required, including the optional class weighting setting, which accepts YAML `null`. Unknown and duplicate keys are rejected. Phase 1 supports one dataset and classifier, with configurable regularization strength, solver, convergence tolerance, maximum iterations, and binary class weighting.

The expected feature list is defined independently of the data returned from scikit-learn. Validation checks data before selecting the canonical feature order, splitting, or fitting. If enabled, unexpected numeric columns are validated and then excluded from the model. The default policy rejects duplicate canonical feature vectors so identical inputs cannot cross the split. YAML also supports warning and allow modes, which can admit repeated feature vectors across partitions if the input changes. The bundled baseline has no duplicates. Missing or non-finite values fail validation. There is no imputation step.

## Artifact lifecycle

Each run receives a UTC timestamp and UUID. After evaluation, the pipeline writes the model, metrics, validation report, dataset and model metadata, and effective YAML snapshot under a private staging directory inside the output directory. A same-filesystem rename publishes the completed directory after every write succeeds. Concurrent CLI processes stage separately. An existing run directory is preserved even if a run identifier collides, since published directories are non-empty. Normal exceptions clean up staging files. A hard interruption may leave a hidden `.staging-*` directory, which can be removed once the training process has stopped. The rename provides atomic visibility on the local filesystem. Power-loss durability would require additional filesystem guarantees. The default output path is Git-ignored.

The model file contains both fitted steps and expects a DataFrame with the feature names and order recorded in `model_metadata.json`. New runs store the SHA-256 of `model.joblib` as `model_sha256` in that metadata. To check for corruption, pass the model path and a trusted recorded digest to `mlguard.integrity.verify_model_integrity` before deserialization. A matching digest checks the model bytes against that digest. An unsigned digest stored beside the model provides no authenticity if an attacker can change both files. Joblib deserialization can execute code, so load only trusted model files and use the same Python and pinned dependencies captured for the run. Metrics and validation output are JSON and can be consumed without loading a model.

## Reproducibility and trade-offs

- The scikit-learn distribution includes the dataset. A versioned SHA-256 fingerprint covers row count and order, feature names and order, the label mapping, and little-endian buffers for feature and target values.
- A single random seed governs the split and model. The configuration snapshot, package versions in the dependency files, and dataset fingerprint explain how to reproduce a run. The timestamp, run identifier, and serialized bytes can vary.
- Model metadata records Python and scikit-learn versions and snapshots Git HEAD, branch, and dirty status from the editable source checkout at run start. Dirty status includes staged, unstaged, and non-ignored untracked files. Missing or unavailable values are JSON `null`, including the branch for a detached HEAD and dirty status when Git status fails. A dirty run's commit identifies its base revision. Reproducing the source requires the uncommitted changes too.
- A single stratified holdout keeps the baseline easy to inspect. Metric values reflect that partition and can vary with the seed, dataset, platform, and numeric libraries.
- Filesystem storage keeps the workflow local. It provides per-run records and complete-directory publication, with no shared tracking service.

## Phase 2 tracking and governance

Phase 1 uses a development baseline with a single reported holdout. Because its scores have already been inspected, it cannot serve as a fresh independent final test for later candidates.

Tracked candidates use the shared pipeline with a fingerprinted development split and a separate MLflow model package. The evaluator reproduces cohort membership and scores verified model artifacts. SQLite stores MLflow registry metadata and, in a separate database, governance decisions and audit events. Explicit promotion and rollback manage the champion alias. An independent final evaluation remains pending until there is an untouched cohort and a frozen selection. See [model governance](model_governance.md) for the lifecycle, diagrams, and trust boundary.

## Phase 3 serving boundary

The API reads the shared audit in SQLite read-only mode. It checks the audited
champion against the registry, verifies the exact registered bundle and policy,
and publishes the resulting fitted pipeline as one in-memory snapshot. New
requests require fresh evidence and use one internally consistent model version.
The local Compose operator writes governance state, and the API receives a
read-only mount. See [model serving](model_serving.md) for diagrams and the
refresh, outage, and concurrency behavior.

## Operational telemetry

The request boundary and model manager publish bounded metrics in a per-application registry. Prometheus pulls the same `/metrics` endpoint whether inference is ready or blocked. The observed Kubernetes overlay uses dedicated headless DNS discovery while preserving the readiness-filtered inference Service. Grafana consumes the versioned recording rules and dashboards. See the [observability guide](observability.md) for metric semantics and trust boundaries.

See the [drift and recovery guide](drift_and_recovery.md) for Phase 6 evidence, operator commands and verification scope.

The optional Terraform foundation owns the local Docker bridge and named storage volumes. Compose owns the services and their external attachments. Kustomize owns Kubernetes deployment resources. See the [infrastructure guide](infrastructure.md).
