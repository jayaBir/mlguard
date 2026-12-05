# Local model governance

Phase 2 adds experiment tracking, versioned model candidates, and explicit governance operations to the offline Phase 1 baseline. These operations demonstrate approval mechanics on development data.

## Architecture

```mermaid
flowchart LR
    CLI[MLGuard CLI] --> Train[Shared training pipeline]
    Train --> Local[Local run artifacts]
    Train --> Tracking[MLflow on localhost]
    Tracking --> SQL[(Tracking and registry SQLite)]
    Tracking --> Files[Proxied model and evidence files]
    CLI --> Gates[Governance evaluator]
    Gates --> Tracking
    Gates --> Audit[(Governance audit SQLite)]
    CLI --> Writer[Serialized approval and rollback writer]
    Writer --> Audit
    Writer --> Alias[MLflow champion alias]
```

MLflow stores experiments, runs, metrics, versions, and aliases in `tracking.sqlite`. The server writes artifact bytes to `tracked-artifacts/` beside that database and serves them over its local HTTP API. Keep both together when retaining or backing up state. The CLI uses explicit clients and a configurable localhost tracking URI. MLflow is optional for the original `train` command. On Windows, atomic local publication briefly retries a sharing or access error when the destination does not exist.

The governance extra pins MLflow 3.18.0, Skops 0.16.0, and transitive packages separately from the offline installation. SQLAlchemy 2.0.51 and Pydantic 2.13.4 are pinned within MLflow's supported ranges. The standalone MLflow launcher uses Waitress on Windows and Gunicorn on Linux. Phase 2 verified the governance lifecycle and restart on Windows with Python 3.13.5 and 3.14.6. Phase 3 also exercised those checks in a Linux amd64 container on Python 3.13. Python 3.13 remains the primary runtime. See the [serving guide](model_serving.md) for the optional API and Compose deployment.

One MLGuard run maps to one MLflow run ID. The model version points to that run's `bundle/model` directory. Each candidate bundle includes the configuration, dataset and model metadata, split manifest, validation and evaluation results, and a file-level SHA-256 manifest. The MLflow package includes the estimator with preprocessing, model signature, and a synthetic input example. Governance reports are written under per-decision MLflow paths and persisted in the audit database. The local `model.joblib` digest refers to the Phase 1-style local model file. The registered bundle digest covers the separate MLflow package and its evidence.

## Lifecycle

```mermaid
flowchart LR
    Trained --> Registered
    Registered --> Validated
    Registered --> Rejected
    Validated --> Approved[Explicit approval]
    Approved --> Champion[Champion alias]
    Champion --> Previous[Previously approved]
    Previous -->|Explicit rollback| Champion
```

Train and register are separate commands. A tracked run must finish and provide a verified package before registration. Evaluation produces an `ELIGIBLE`, `REJECTED`, or `ERROR` decision. Promotion requires an exact version, an eligible decision under the current policy and champion, successful fresh validation, and an operator-supplied actor and reason. Approval and the successful promotion event are recorded together after the alias is verified. The current champion is determined by `models:/mlguard-classifier@champion`. Previously approved versions remain available as rollback targets under the current policy and compatible validation contract.

## Policy and evaluation

`configs/governance.yaml` contains the frozen demonstration thresholds, required reports and fields, class coverage, schema, comparison context, bootstrap behavior, decision age, and rollback rules. A canonical SHA-256 fingerprint binds decisions to their effective policy. Dirty training is allowed by this demonstration policy and shown as a warning. Set `provenance.allow_dirty` to `false` when clean-checkout provenance is required. Decisions evaluated under a changed policy require reevaluation.

| Gate | Evidence |
| --- | --- |
| A Data quality | Required checks, no critical errors, dataset fingerprint, and minimum class counts. |
| B Schema | Named and ordered float64 input contract, MLflow signature, label mapping, predictions, and probability output. |
| C Integrity | Exact registry version and run, trusted bundle bytes, required files, Skops loading, and smoke prediction. |
| D Absolute performance | Recomputed metrics and all configured floors. |
| E Champion comparison | Compatible dataset, split, protocol, and positive label. A drop equal to the margin passes, with an absolute floating-point tolerance of `1e-12`. The bootstrap rule permits an initial champion only when every mandatory gate passes. |
| F Provenance | Run identity, dataset and split fingerprints, configuration, dependency versions, and required Git fields. |

The protocol stores and fingerprints ordered training and validation row IDs, uses a fixed stratified split, excludes duplicate feature vectors, and uses label 0 (malignant) as positive. The evaluator reproduces the validation partition and checks the logged metrics against predictions from the registered artifact. Missing evidence and infrastructure failures fail closed. Development scores cannot establish clinical safety or independent generalization. Phase 1 already used this dataset, so final independent evaluation stays pending. Use a genuinely untouched cohort after freezing the selected model, thresholds, and evaluation criteria.

## Auditing, concurrency, and trust

One MLGuard audit database serves each tracking environment. Use the same audit path for every operator. A SQLite writer lock serializes MLGuard alias writes, and a durable intent precedes each mutation. If the alias update succeeds and the audit write fails, MLGuard attempts to restore and verify the old alias and returns an error. An unresolved intent is reconciled before the next mutation. If an administrator has independently changed the alias to a different version, MLGuard blocks and requires manual reconciliation using the audit history and registry. Keep the audit database alongside the server's other state. Local SQLite is suitable for this single-host demonstration; the registry and audit databases have no shared transaction.

Before registration, MLGuard compares MLflow's digest with a training seal recorded in the local audit database. Evaluation also checks the exact version, run ID, registry download location, and local registration record before using the verified bundle. Rollback and repeat promotion trace prior approval back to the original passing decision and its artifact, policy, cohort, and incumbent. Status tags are informational. For stores created before the training seal was introduced, preserve the old state and start with a fresh paired tracking and audit store. Candidates need retraining and fresh decisions before approval.

A pending intent is an intent whose action has no terminal promotion or rollback event. Status and evaluation commands surface it as an error. The next mutation takes the writer lock and reconciles first. If the alias still points to the prior champion, recovery closes the intent as failed. If it points to the intended target, recovery restores and verifies the prior alias before recording failure. If restoration or audit persistence fails, the intent remains open and blocks further changes. A different alias blocks automatic recovery. An operator must inspect the audit and registry and restore the expected alias before retrying. Without a pending intent, MLGuard compares the alias against the last audited success. Changes that yield the same observed alias are indistinguishable because MLflow does not provide an atomic compare-and-set for aliases.

The operator-supplied actor is a label. Privileged users can change the registry, filesystem, or local audit database outside MLGuard. The localhost endpoint, local filesystem and registry are a trust boundary. Checksums detect changes against the locally recorded identity and provide no signature or publisher authentication. The evaluator loads only the verified model package's exact `model.skops` file. Logistic Regression and DummyClassifier need no extra trusted types. Random Forest allows only the native scikit-learn Tree type, and only after verifying the locally sealed bundle. Skops is not a sandbox for malicious native tree state. Do not use an untrusted service or copy unknown packages into the store.

## Run locally

From the repository root, activate a CPython 3.13 virtual environment and run:

```bash
python -m pip install -c constraints-governance.txt -e ".[dev,governance]"
python scripts/mlflow_server.py
```

The second command is the same on PowerShell and Linux after activation. Stop the foreground service with Ctrl+C. Restart with the same `--state-dir` to retain history. The default is `.mlguard`, ignored by Git. Change the port with `--port` and pass the matching `--tracking-uri` or set `MLFLOW_TRACKING_URI`. When isolating stores, also pass `--audit-db` or set `MLGUARD_AUDIT_DB`.

In another activated terminal at the repository root:

```bash
python -m mlguard.cli train-candidate --config configs/candidates/logistic.yaml
python -m mlguard.cli register --run-id RUN_ID
python -m mlguard.cli evaluate --version 1 --policy configs/governance.yaml
python -m mlguard.cli promote --version 1 --actor operator --reason "Initial approval"
python -m mlguard.cli champion
python -m mlguard.cli models
python -m mlguard.cli decision --version 1
python -m mlguard.cli audit
python -m mlguard.cli rollback --version PREVIOUSLY_APPROVED_VERSION --actor operator --reason "Restore approved version"
```

Use the actual MLflow run ID and version printed by earlier commands. Evaluation exits 2 for an ordinary policy rejection and 1 for unavailable evidence or infrastructure errors. Other failed commands exit nonzero. If connection fails, check the server terminal, port, and selected URI. If a decision is stale, reevaluate under the current champion and policy. If a registry mutation needs reconciliation, inspect the audit history and current alias before issuing another mutation.

Run the complete isolated demonstration with `python scripts/demo_governance.py`. It creates a fresh state directory under `.mlguard/demos`, starts its own server, and writes a JSON report. The standalone test suite uses a separate store. Use `python -m pytest --basetemp=.venv/pytest-phase2` if the system temporary directory is restricted.

The Phase 3 [serving API](model_serving.md) reads this same audit database
through SQLite's read-only mode. Serving snapshots bind the approved alias and
signature to the verified package. Promotion, rollback and recovery remain
operator actions through the governance CLI.

See the [drift and recovery guide](drift_and_recovery.md) for Phase 6 evidence, operator commands and verification scope.
