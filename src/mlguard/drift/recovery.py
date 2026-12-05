"""Local incident planning and authorized, single-attempt governed recovery."""

import json
import math
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
import pandas as pd
import yaml

from mlguard.config import _ConfigLoader
from mlguard.data.cohort import fingerprint
from mlguard.data.ingestion import FEATURE_NAMES
from mlguard.models.evaluation import evaluate_model

RECOMMENDATIONS = {
    "FEATURE_DRIFT": (
        "COLLECT_LABELS",
        "Statistical feature drift warrants labelled evaluation",
    ),
    "PREDICTION_DRIFT": (
        "INVESTIGATE",
        "Class balance shifts alone cannot establish degradation",
    ),
    "PERFORMANCE_DEGRADATION": (
        "EVALUATE_CANDIDATE",
        "A verified same-cohort comparison is required",
    ),
    "MODEL_INTEGRITY_FAILURE": (
        "RECONCILE_GOVERNANCE",
        "Preserve fail-closed serving and verify previous approvals",
    ),
    "UNAUTHORIZED_ALIAS": (
        "RECONCILE_GOVERNANCE",
        "Restore authorized registry state through governance",
    ),
    "GOVERNANCE_EVIDENCE_FAILURE": (
        "RECONCILE_GOVERNANCE",
        "Restore authoritative governance evidence",
    ),
    "MLFLOW_UNAVAILABLE": (
        "RESTORE_DEPENDENCY",
        "Restore MLflow before attempting registry changes",
    ),
    "RECOVERY_FAILURE": (
        "NO_SAFE_ACTION",
        "Inspect the lifecycle audit before any retry",
    ),
}


def load_policy(path: Path) -> dict:
    policy = yaml.load(path.read_text(encoding="utf-8-sig"), Loader=_ConfigLoader)
    integer_fields = {
        "validity_seconds": (1, 3600),
        "minimum_labels": (2, 1024),
        "minimum_critical_windows": (2, 20),
    }
    fractions = ("minimum_f1_improvement", "minimum_reference_f1_loss")
    if not isinstance(policy, dict) or set(policy) != {
        "id",
        "version",
        *integer_fields,
        *fractions,
    }:
        raise ValueError("Missing or unexpected recovery policy fields")
    if any(
        type(policy[key]) is not str or not policy[key].strip()
        for key in ("id", "version")
    ):
        raise ValueError("Recovery policy requires an ID and version")
    for key, (lower, upper) in integer_fields.items():
        if type(policy[key]) is not int or not lower <= policy[key] <= upper:
            raise ValueError(f"Invalid {key}")
    for key in fractions:
        if (
            type(policy[key]) not in (int, float)
            or not math.isfinite(policy[key])
            or not 0 < policy[key] <= 1
        ):
            raise ValueError(f"Invalid {key}")
    return policy


def labelled_rows(path: Path) -> tuple[pd.DataFrame, pd.Series, str]:
    if path.stat().st_size > 2_000_000:
        raise ValueError("Labelled cohort file exceeds the local limit")
    with path.open(encoding="utf-8-sig") as stream:
        table = pd.read_csv(stream)
    if tuple(table.columns) != (*FEATURE_NAMES, "label") or not 1 <= len(table) <= 1024:
        raise ValueError("Expected the canonical feature columns followed by label")
    frame, labels = table.loc[:, list(FEATURE_NAMES)], table["label"]
    if (
        not all(
            pd.api.types.is_numeric_dtype(dtype)
            and not pd.api.types.is_bool_dtype(dtype)
            for dtype in frame.dtypes
        )
        or not np.isfinite(frame.to_numpy(dtype=float)).all()
        or not pd.api.types.is_integer_dtype(labels.dtype)
        or not labels.isin([0, 1]).all()
    ):
        raise ValueError("Expected finite numeric features and integer class labels")
    frame = frame.astype(float)
    return (
        frame,
        labels,
        fingerprint({"rows": frame.to_numpy().tolist(), "labels": labels.tolist()}),
    )


def compare(client, audit, governance, versions, cohort, *, minimum, source) -> dict:
    from mlguard.governance.gates import inspect_model
    from mlguard.tracking.client import read_json
    from mlguard.tracking.registry import registered_candidate, verified_bundle

    frame, labels, digest = cohort
    result = {
        "status": "UNAVAILABLE",
        "cohort": digest,
        "source": source,
        "count": len(labels),
    }
    if labels.nunique() != 2 or len(labels) < minimum:
        return {
            **result,
            "reason": "Both classes and enough labelled observations are required",
        }
    models = {}
    for version in versions:
        candidate, run, seal = registered_candidate(client, audit, version)
        with verified_bundle(client, run, seal["sha256"], candidate) as (
            root,
            bundle_digest,
        ):
            metadata = read_json(root / "model_metadata.json")
            model, _ = inspect_model(root, metadata)
            metrics = evaluate_model(model, frame, labels, positive_label=0)
            models[version] = {
                "run_id": run.info.run_id,
                "sha256": bundle_digest,
                "metrics": metrics,
            }
    return {**result, "status": "EVALUATED", "positive_label": 0, "models": models}


class Store:
    """Keep incident and authorization evidence separate from governance audit."""

    def __init__(self, path: Path):
        self.path = path

    def connection(self):
        return closing(sqlite3.connect(self.path, timeout=10))

    def prepare(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY, "
                "incident TEXT NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL)"
            )
            db.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS one_execution ON events (incident, kind) WHERE kind IN ('authorized', 'resolved')"
            )

    def append(self, incident, kind, value):
        with self.connection() as db, db:
            db.execute(
                "INSERT INTO events (incident, kind, payload) VALUES (?, ?, ?)",
                (
                    incident,
                    kind,
                    json.dumps(
                        {
                            **value,
                            "kind": kind,
                            "timestamp": datetime.now(UTC).isoformat(),
                        },
                        allow_nan=False,
                    ),
                ),
            )

    def history(self, incident=None):
        if not self.path.is_file():
            return []
        with self.connection() as db:
            if incident is None:
                rows = db.execute("SELECT payload FROM events ORDER BY seq").fetchall()
            else:
                rows = db.execute(
                    "SELECT payload FROM events WHERE incident = ? ORDER BY seq",
                    (incident,),
                ).fetchall()
        return [json.loads(row[0]) for row in rows]


def plan(
    category,
    current,
    policy,
    governance,
    *,
    evidence,
    target=None,
    measured=None,
    paired_reference=None,
):
    action, rationale = RECOMMENDATIONS[category]
    if (
        category in ("FEATURE_DRIFT", "PREDICTION_DRIFT")
        and evidence.get("distinct_critical_windows", 0)
        < policy["minimum_critical_windows"]
    ):
        action, rationale = (
            "OBSERVE",
            "Critical drift has not been sustained across distinct windows",
        )
    if (
        category == "PERFORMANCE_DEGRADATION"
        and measured
        and paired_reference
        and target
    ):
        incumbent, alternative = measured["models"][current], measured["models"][target]
        prior = paired_reference["models"][current]
        if (
            incumbent["sha256"] == prior["sha256"]
            and measured["source"] == paired_reference["source"]
            and measured["cohort"] != paired_reference["cohort"]
            and prior["metrics"]["f1"] - incumbent["metrics"]["f1"]
            >= policy["minimum_reference_f1_loss"]
            and alternative["metrics"]["f1"] - incumbent["metrics"]["f1"]
            >= policy["minimum_f1_improvement"]
            and alternative["metrics"]["recall"] >= incumbent["metrics"]["recall"]
        ):
            action = "RECOMMEND_ROLLBACK"
            rationale = "Measured malignant-class F1 loss and a verified alternative improvement on the same affected cohort"
    return {
        "incident_id": uuid4().hex,
        "plan_id": uuid4().hex,
        "category": category,
        "severity": "CRITICAL" if action == "RECOMMEND_ROLLBACK" else "WARNING",
        "status": "ACTION_RECOMMENDED",
        "expected_champion": current,
        "target": target if action == "RECOMMEND_ROLLBACK" else None,
        "governance_fingerprint": governance.fingerprint,
        "recovery_fingerprint": fingerprint(policy),
        "expires_at": (
            datetime.now(UTC) + timedelta(seconds=policy["validity_seconds"])
        ).isoformat(),
        "evidence": evidence,
        "comparison": measured,
        "performance_reference": paired_reference,
        "action": action,
        "rationale": rationale,
    }


def execute(
    client, audit, governance, policy, store, *, incident, plan_id, actor, reason
):
    if (
        not actor.strip()
        or not reason.strip()
        or UUID(incident).hex != incident
        or UUID(plan_id).hex != plan_id
    ):
        raise ValueError("Explicit incident, plan, actor and reason are required")
    from mlguard.governance.evaluator import inspect_candidate
    from mlguard.governance.lifecycle import (
        RecoveryGuard,
        change_champion,
        managed_champion,
    )

    events = store.history(incident)
    if len(events) != 1 or events[0]["kind"] != "plan":
        raise ValueError(
            "Missing plan or an execution was already attempted; inspect history and governance audit"
        )
    proposal = events[0]
    if (
        proposal["action"] != "RECOMMEND_ROLLBACK"
        or proposal["plan_id"] != plan_id
        or proposal["governance_fingerprint"] != governance.fingerprint
        or proposal["recovery_fingerprint"] != fingerprint(policy)
        or datetime.now(UTC) >= datetime.fromisoformat(proposal["expires_at"])
        or audit.pending()
    ):
        raise ValueError(
            "Plan is unavailable, stale, or barred by pending governance work"
        )
    target = proposal["target"]
    expected = proposal["expected_champion"]
    if managed_champion(client, audit) != expected or audit.approval(target) is None:
        raise ValueError("Champion changed or target lacks previous approval")
    for version in (expected, target):
        verified = inspect_candidate(client, version, governance, audit)
        measured = proposal["comparison"]["models"][version]
        if (
            verified["artifact"]["sha256"] != measured["sha256"]
            or verified["artifact"]["run_id"] != measured["run_id"]
            or any(gate.status != "PASS" for gate in verified["gates"].values())
        ):
            raise ValueError("Model evidence changed or governance checks failed")
    store.append(
        incident,
        "authorized",
        {"incident_id": incident, "plan_id": plan_id, "actor": actor, "reason": reason},
    )
    try:
        result = change_champion(
            client,
            audit,
            governance,
            operation="rollback",
            version=target,
            actor=actor,
            reason=f"{reason} [recovery {incident} / {plan_id}]",
            recovery_guard=RecoveryGuard(
                expected,
                proposal["comparison"]["models"][expected]["sha256"],
                proposal["comparison"]["models"][target]["sha256"],
                datetime.fromisoformat(proposal["expires_at"]),
            ),
        )
    except Exception:
        store.append(
            incident,
            "reconcile_required",
            {"incident_id": incident, "status": "RECOVERY_FAILED", "plan_id": plan_id},
        )
        raise
    result = {
        "incident_id": incident,
        "status": "AWAITING_SERVING_VERIFICATION",
        "governance_event": result,
    }
    store.append(incident, "governance_outcome", result)
    return result


def verify_outcome(audit, store, incident, model_info: dict, prediction: dict) -> dict:
    """Reconcile one authorization with its audit event and serving smoke evidence."""
    events = store.history(incident)
    if not events or events[0]["kind"] != "plan":
        raise ValueError("Recovery incident does not exist")
    existing = next((event for event in events if event["kind"] == "resolved"), None)
    if existing:
        return existing
    proposal = events[0]
    if not any(event["kind"] == "authorized" for event in events) or audit.pending():
        raise ValueError(
            "Recovery authorization or completed governance evidence is unavailable"
        )
    marker = f"[recovery {incident} / {proposal['plan_id']}]"
    target = proposal["target"]
    outcomes = [
        event
        for event in audit.history(target)
        if event["type"] == "rollback"
        and event["outcome"] == "SUCCESS"
        and event.get("reason", "").endswith(marker)
    ]
    if len(outcomes) != 1:
        raise ValueError(
            "No unique successful governance rollback matches this authorization"
        )
    event = outcomes[0]
    expected = proposal["comparison"]["models"][target]
    if (
        event.get("previous_champion") != proposal["expected_champion"]
        or event.get("resulting_champion") != target
        or event.get("policy_fingerprint") != proposal["governance_fingerprint"]
        or event.get("artifact", {}).get("sha256") != expected["sha256"]
        or model_info.get("state") != "READY"
        or model_info.get("version") != target
        or model_info.get("artifact_digest") != expected["sha256"]
        or model_info.get("mlflow_run_id") != expected["run_id"]
        or prediction.get("model_version") != target
        or prediction.get("predicted_class") not in (0, 1)
    ):
        raise ValueError(
            "Serving smoke evidence differs from the governed rollback identity"
        )
    resolved = {
        "incident_id": incident,
        "status": "RESOLVED",
        "governance_event": event,
    }
    store.append(incident, "resolved", resolved)
    return resolved


def report_evidence(reports: list[dict], approval, category) -> dict:
    """Accept a contiguous sequence of trusted local completed online reports."""
    if not approval or category not in ("FEATURE_DRIFT", "PREDICTION_DRIFT"):
        raise ValueError(
            "Window evidence requires an approved champion and drift category"
        )
    kind = "feature" if category == "FEATURE_DRIFT" else "prediction"
    ordered = sorted(reports, key=lambda report: report["window"]["start"])
    identifiers = {report["window"]["id"] for report in ordered}
    if len(identifiers) != len(ordered) or len(ordered) > 20:
        raise ValueError("Drift window evidence must be distinct and bounded")
    previous_end = None
    for index, report in enumerate(ordered):
        model = report["model"]
        window = report["window"]
        start, end = (datetime.fromisoformat(window[key]) for key in ("start", "end"))
        severity = (
            report.get("feature_status")
            if kind == "feature"
            else report.get("prediction", {}).get("severity")
        )
        if (
            model["version"] != approval["version"]
            or model["run_id"] != approval["artifact"]["run_id"]
            or model["artifact_digest"] != approval["artifact"]["sha256"]
            or window.get("source") != "online"
            or window["session"] != ordered[0]["window"]["session"]
            or window["sequence"] != ordered[0]["window"]["sequence"] + index
            or report["reference_digest"] != ordered[0]["reference_digest"]
            or report["policy_fingerprint"] != ordered[0]["policy_fingerprint"]
            or severity != "CRITICAL"
            or report["consecutive_critical_windows"][kind] != index + 1
            or end < start
            or (previous_end is not None and start < previous_end)
        ):
            raise ValueError(
                "Window evidence is incompatible, overlapping or not consecutively critical"
            )
        previous_end = end
    return {
        "distinct_critical_windows": len(ordered),
        "reports": [
            {"id": report["report_id"], "sha256": fingerprint(report)}
            for report in ordered
        ],
    }
