# Drift detection and governed recovery

Phase 6 treats a distribution shift as a reason to investigate. Ground truth is
required to measure performance. Feature and prediction distributions alone
cannot establish concept drift, loss of accuracy or clinical suitability.

## Evidence flow

```mermaid
flowchart LR
  T[Actual training partition] --> R[Deterministic reference]
  R --> B[Sealed MLflow bundle]
  B --> C[Verified champion snapshot]
  C --> W[Bounded observation windows]
  W --> D[Background detector]
  D --> J[Aggregate JSON reports]
  D --> P[Prometheus]
  P --> G[Grafana]
```

Tracked training writes `drift_reference.json` from the exact ordered training
rows and fitted model. No validation rows are used. Predicted-class proportions
are also measured on training rows, so they describe the fitted model's output
distribution on that cohort. The reference includes schema version, counting
method, run and split identity, feature schema, label mapping, and a canonical
JSON SHA-256 digest. The MLflow training seal hashes the file and the model in
the same bundle without creating a circular digest. The serving loader checks
the verified bundle before reading reference evidence. Legacy approved bundles
remain serveable with drift unavailable.

Each feature records count, mean, population standard deviation, range, median,
quantiles, open-ended histogram bins and a constant-feature indicator. Its
sorted sample is limited to 1,024 observations. This is marginal raw data and
can reveal individual feature values. Keep sealed bundles within the trusted
local artifact boundary. The operator's reference summary omits these samples.
Use of these reference artifacts with private production data needs a separate
privacy review.

## Detection policy and windows

`configs/drift.yaml` is strict and has an independent fingerprint. Ten
training-quantile bins make the histogram interpretable at demonstration sample
sizes. Duplicate cuts collapse. A constant feature separates lower and greater
values from equality using adjacent floating-point boundaries, where
representable. Both cohorts use the same fixed cuts. PSI compares normalized
bin proportions after adding 0.5 pseudocount to each bin. The default warning
and critical cutoffs are 0.10 and 0.25. The exact retained samples enable
SciPy's two-sample KS statistic using its automatic p-value implementation.
Holm correction controls the family-wise error across features. Ties and
non-independent observations limit p-value interpretation. A critical feature
requires both a critical PSI and adjusted significance at 0.05 with KS
statistic at least 0.15. Prediction PSI uses the two class bins separately
from feature severity. These values were selected for the engineering
demonstration and are unsuitable as clinical decision thresholds.

At least 100 current and 100 reference observations are required. An online
window closes every 128 successful observations. It is evaluated once by a
single background worker. One closed window and one partial window are the
maximum retained workload. If the worker is busy, the newly closed window is
skipped, the streak resets, and a counter records the skip. A model identity
change discards the partial window and clears model-specific series. An
in-flight result from an old snapshot cannot populate a new window. The
detector reports two distinct consecutive critical windows before the default
sustained threshold is met. Restart loses the partial window and streak.
Completed aggregate reports survive native process and Compose recreation.
Kubernetes currently uses Pod-local temporary report storage. Pods do not
aggregate observations or share streaks.

```mermaid
stateDiagram-v2
  [*] --> Unavailable
  Unavailable --> Collecting: Approved snapshot with compatible reference
  Collecting --> Evaluating: Distinct count window closes
  Evaluating --> Collecting: Persist report and publish telemetry
  Evaluating --> Unavailable: Detector execution fails
  Collecting --> Unavailable: Reference unavailable on next snapshot
```

Serving collects successful model predictions from the exact admitted snapshot.
It never persists or logs raw current inference features. Detection runs in the
background without the serving admission lock. A detector failure is recorded
separately from governance admission. `/metrics` reads in-process collectors
without retrieving artifacts or depending on MLflow.

## Operator workflows

Use the standard isolated MLflow environment and set `MLFLOW_TRACKING_URI`
and `MLGUARD_AUDIT_DB` for the intended registry and audit store.

```powershell
.venv/py313/Scripts/python.exe scripts/demo_drift.py
mlguard drift-reference --version 1
mlguard drift-evaluate --version 1 --observations observations.csv
mlguard drift-report PATH_TO_REPORT
mlguard performance-evaluate --version 1 --observations labelled.csv --cohort-kind simulation
mlguard recovery-plan --category FEATURE_DRIFT --evidence REPORT_ID
mlguard incident-list
mlguard incident-show --incident INCIDENT_ID
```

CSV columns must match the canonical feature order. Labelled CSV ends with an
integer `label` column. Class 0 (malignant) is positive. Both classes and the
policy minimum sample count are required. When labels are absent, performance
is unavailable. The same affected cohort is evaluated against the exact
incumbent and alternative. A separate explicitly supplied reference cohort
must be relevant to the same task. The operator is responsible for cohort
representativeness and label provenance. The Wisconsin development data does
not provide independent clinical validation.

| Evidence | Initial action |
| --- | --- |
| Transient distribution shift | Observe |
| Sustained feature or prediction shift | Collect labels or investigate |
| Performance degradation | Evaluate approved alternatives on the affected cohort |
| MLflow outage | Restore the dependency |
| Unauthorized alias or invalid governance evidence | Reconcile governance |
| Integrity failure | Keep serving fail-closed and verify prior approvals |
| Uncertain recovery outcome | Inspect governance audit before further action |

`recovery-plan --category PERFORMANCE_DEGRADATION --target VERSION
--observations AFFECTED_CSV --reference-cohort REFERENCE_CSV` compares verified
packages. It can recommend rollback when the incumbent's malignant-class F1
drops by at least 0.05 and an approved target improves F1 by at least 0.05 on
the same affected cohort without reducing recall. Planning writes a separate
incident record and never changes registry state. Execute only after reviewing
the exact plan:

```text
mlguard recovery-execute --incident INCIDENT_ID --plan-id PLAN_ID --actor ACTOR --reason REASON
```

```mermaid
flowchart LR
  I[Incident evidence] --> P[Persist plan]
  P --> A[Explicit operator authorization]
  A --> V[Verify expiry, champion, target and policies]
  V --> R[Governance rollback with durable intent]
  R --> S[Verify serving and reconcile outcome]
```

Authorization binds an expiring plan, exact target and incumbent identities,
policy fingerprints and the actor's reason. The governance writer lock guards
the expected incumbent and verified target before alias mutation. An incident
can only be authorized once. Governance audit is authoritative for lifecycle
changes. A separate incident SQLite transaction records authorization and
outcome. If an interruption falls between stores, match the incident and plan
IDs in the governance reason, inspect pending intents, and verify the exact
model in serving before declaring recovery resolved. A successful registry
rollback alone is recorded as awaiting serving verification. Local storage
and operator-supplied identities assume trusted administration. Archive
completed reports and incident records according to local retention needs.
There is no automatic pruning or authenticated recovery API.

## Metrics and deployment

The `mlguard_drift_*` gauges cover reference availability, open-window count,
status (0 unavailable, 1 insufficient, 2 normal, 3 warning, 4 critical), PSI,
KS statistic, affected feature count, last evaluation UTC Unix timestamp,
consecutive critical windows and policy threshold. Performance availability
is zero for online inference because labels are collected offline. Evaluation
counters distinguish completion, failure and skipped work. The evaluation
histogram measures seconds including report persistence. Feature labels use
the 30 canonical feature names. No series uses incident IDs, run IDs or
prediction probabilities as labels. Grafana provisions the `mlguard-drift`
dashboard. Sustained drift and detector failure alerts require continued
evidence during their pending interval.

Compose shares a dedicated writable drift volume between the API and operator.
The API's governance mount remains read-only. Kubernetes keeps reports under
its existing writable `/tmp` mount. Reference evidence travels with the
registry bundle. Phase 9 retains all four Phase 5 Kubernetes checks and adds
drift dashboard and Phase 6 lifecycle verification.

## Native verification evidence

The isolated Windows Python 3.13 demonstration passed all six governance
gates. It sent 24 successful batches of 16 observations, producing three
completed online windows in 2.82 seconds during the bounded workload. The
three detector evaluations took 0.38 seconds total including report writes.
No collection failures were recorded. The open-window maximum was 127
observations and the configured retention ceiling across open and closed work
was 256. These timings are a single observation and do not quantify the
latency difference with collection disabled.

| Scenario | Status | Mean radius PSI / KS | Mean texture PSI / KS | Prediction PSI |
| --- | --- | --- | --- | --- |
| Reference-like | Normal | 0.063 / 0.054 | 0.066 / 0.065 | 0.0043 |
| Controlled mean and variance shift, two windows | Critical feature drift | 4.790 / 1.000 | 1.978 / 0.384 | 0.0807 |
| Ten observations | Insufficient data | unavailable | unavailable | unavailable |

Drift alone recommended collecting labels. The version 1 champion remained in
place. A separate, explicitly simulated recovery run promoted version 2 under
the same six governance gates, planned a rollback on paired labelled evidence,
authorized it, and verified the exact version 1 package through actual API
inference. The simulation selected interpolated examples to exercise model
disagreements and assigned affected-cohort labels using version 1. The results
therefore demonstrate recovery mechanics, not model superiority or independent
performance. On the same affected cohort, version 2 measured 0.3881 malignant
F1 and version 1 measured 1.0000. The SQLite incident history contained plan,
authorization, governance outcome and resolved events.

```powershell
.venv/py313/Scripts/python.exe scripts/demo_drift.py --recover
.venv/py313/Scripts/python.exe scripts/build_images.py --development --image mlguard-local:phase6-dev
.venv/py313/Scripts/python.exe scripts/demo_observability.py --drift --image mlguard-local:phase6-dev
kubectl kustomize k8s/overlays/observed
```

Use `recovery-plan --window-report PATH` for each contiguous online report to
bind the recommendation to its report IDs and hashes. Use
`recovery-verify --incident INCIDENT_ID --serving-url http://127.0.0.1:8000`
to check exact serving identity and smoke inference after an authorized rollback.

The final combined native run used `scripts/demo_drift.py --recover --failures`.
It saved three distinct window reports and a governance-linked incident in
`.mlguard/phase6-final-native`. The two consecutive critical windows passed
the report-evidence check, including shared session, contiguous sequence,
unchanged model identity, and distinct report hashes. Incident
`76395e2b5d0c47bf9fa4fd79f3e13c50` resolved through governance action
`43c8258d42ac427f954ccf8f618341bb`. The run verified missing reference
availability, rejection of a deliberately altered reference copy, rejection
of an unapproved rollback target, serving denial during unauthorized alias
and MLflow outage exercises, successful metrics scraping during the outage,
and recovery to the approved model.

Windows Python 3.13 passed 155 tests, including all 146 original tests with
the dashboard inventory assertion extended for the fourth dashboard. Ruff,
Ruff formatting, dependency integrity, and Git whitespace checks passed. The
offline baseline retained 0.9825 held-out accuracy and 0.9954 ROC-AUC.
Promtool accepted both scrape configurations, 17 recording rules and nine
alerts. Its rule fixtures exercised pending, firing and resolution for
sustained drift. The observed Kubernetes overlay rendered with its existing
governance volume read-only and the separate readiness-independent metrics
service. No new live Kubernetes run was performed.

| Policy | Fingerprint |
| --- | --- |
| Governance | `1b7d36a8a67f243c4f700b127173f2637b587c2e248828908dc0f012a7c2528c` |
| Drift | `598260fea583e83a9c3a5a9ff6104fe9b7473243ef575900ab9180b86a2c9a2c` |
| Recovery | `cd1b434f4e0ad569b75608d4fd7e05a55867c31828fa0ff5eb1cf4ce224e99ef` |

## Compose verification

The isolated Compose run used development image
`sha256:af2beb9ef69e4854e11d4fe58b1b660e76d2527c47e207f6172a566db758624c`.
The image reported `dirty_development_build` and `git_dirty: true` against
base revision `c3eed3cccda37af3d10a47835685cee1209d1d25`. Explicit bootstrap
passed all six governance gates under the original policy. Prometheus and
Grafana each returned 30 live feature PSI series. Both shifted windows
contained 128 observations, affected all 30 features, and had prediction PSI
1.8192. The sustained drift alert fired and resolved after API recreation.
Both aggregate reports persisted, and version 1 served inference after the
recreation. The demo project and volume evidence were retained.

A single startup resource sample recorded approximately 300 MiB for the API,
331 MiB for MLflow, 94 MiB for Prometheus and 255.3 MiB for Grafana. Grafana
was close to its 256 MiB limit at that instant. These values are point samples.
The final native workload completed in 1.82 seconds and accumulated 0.216
seconds of detector and publication time across the three windows, with zero
collection failures. Native peak RSS and collection-disabled request latency
were not measured. The later focused run passed 12 tests, including a
simulated report-publication failure with explicit unavailable telemetry.

The Compose evidence is provisional development-image verification.
Repeat committed-image and live Kubernetes Phase 6 verification during the
integrated lifecycle in Phase 9. Existing Phase 5 exceptions remain open.

The isolated Compose project was then restarted with its retained volumes.
The one-shot operator promoted an eligible second model, recorded a recovery
plan from the explicitly simulated same-cohort comparison, and authorized a
rollback through governance. The live API verified and served version 1.
Incident `e9b986fe5111413d81ccfd0f22243540` resolved. A fresh operator container
reopened the report and SQLite incident history and verified all four events.

For a fresh isolated project with only its bootstrap champion, run
`docker compose -p PROJECT run --rm -T --entrypoint python operator
/app/scripts/demo_recovery.py --confirm-isolated` after starting MLflow and
the API. For the earlier development image, the local source script was piped
to `python - --confirm-isolated` inside its one-shot operator container.

## Committed-source closure verification

The implementation commit was `611722aefffc04a5ea4af8f311329b2f0b0e8163`.
The standard Git-archive build produced `mlguard-local:phase6-611722a` with
OCI revision matching that commit and image ID
`sha256:df380f7011ff0eb0fd834ece8dd792584b7dcc7e1a7e87e1966e8d292bc058a7`.
The API and MLflow containers ran that exact image ID. The embedded verified
evidence covered 90 committed files. Its context digest was
`bcf6b94a0926e044434bf075984d1b4fdc51dd8f56eb0eb4f5964c2e97c64dcf`.
Bootstrap recorded `verified_committed_source` and `git_dirty: false` and
passed all six gates.

Fresh isolated project `mlguard-observed-0a303fcebc` exposed liveness before
bootstrap and reported insufficient evidence at 16 observations. One completed
128-observation reference-like window was normal, with zero affected features
and prediction PSI 0.0043. Two distinct shifted windows each affected 30
features and had prediction PSI 1.8192. All three reports carried the same
sealed reference digest
`0a69f8005de3dace4617be334199b8702e86843d31dc981a468eb8e4b16c8b3d`.
Prometheus and the Grafana datasource each returned 30 feature PSI series.
The sustained alert fired and resolved after API recreation. Reports survived
recreation. The original champion retained its alias throughout the drift exercise.

The operator approved and promoted version 2 and compared it with version 1 on
one explicitly synthetic labelled cohort. Malignant F1 was 0.3881 for version 2
and 1.0000 for version 1. Authorization used the existing protected lifecycle
and restored version 1. The live metrics trace recorded zero open observations
and zero carried feature series for version 2. After rollback, version 1 had one
new observation and zero carried feature series. Incident
`232541cd030f4963a8adaa062b01bcac` resolved against audit action
`d0e20425fe6d46afa7610084082b3cbf` after successful inference. A fresh operator
verified the four persisted incident events. The project volumes and local
report were retained.

Windows Python 3.13.5 passed 156 tests in 553.98 seconds. The committed Linux
image passed 42 focused tests and skipped the rendering test because the image
has no kubectl. Windows performed Kustomize rendering and verified all four
dashboards and the service and mount contracts. Both Python runs emitted one
Starlette TestClient deprecation warning. Ruff, dependency integrity, Git
whitespace, the native baseline, both policy fingerprints and pinned promtool
checks passed. The native baseline recorded the implementation commit and
`git_dirty: false`. See the roadmap for the deferred live Kubernetes checks.
