"""Operator CLI for sealed drift evidence and incident workflows."""

import json
import os
from datetime import UTC, datetime
from http.client import HTTPConnection, HTTPSConnection
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import numpy as np
import pandas as pd

from mlguard.data.ingestion import FEATURE_NAMES
from mlguard.drift import recovery
from mlguard.drift.detector import evaluate, load_policy, save_report
from mlguard.drift.reference import REFERENCE_FILE, verify_reference
from mlguard.governance.audit import EvidenceReader
from mlguard.governance.commands import _version

COMMANDS = (
    "drift-reference",
    "drift-evaluate",
    "drift-report",
    "performance-evaluate",
    "incident-list",
    "incident-show",
    "recovery-plan",
    "recovery-execute",
    "recovery-verify",
)


def add_commands(parsers):
    for name in COMMANDS:
        cmd = parsers.add_parser(name)
        if name in ("drift-reference", "drift-evaluate", "performance-evaluate"):
            cmd.add_argument("--version", required=True, type=_version)
        if name in ("drift-evaluate", "performance-evaluate"):
            cmd.add_argument("--observations", required=True, type=Path)
        if name == "drift-evaluate":
            cmd.add_argument(
                "--drift-policy", type=Path, default=Path("configs/drift.yaml")
            )
            cmd.add_argument(
                "--reports",
                type=Path,
                default=Path(
                    os.getenv("MLGUARD_DRIFT_REPORTS", ".mlguard/drift/reports")
                ),
            )
        if name == "drift-report":
            cmd.add_argument("report", type=Path)
        if name in (
            "incident-list",
            "incident-show",
            "recovery-plan",
            "recovery-execute",
            "recovery-verify",
        ):
            cmd.add_argument(
                "--incidents",
                type=Path,
                default=Path(
                    os.getenv("MLGUARD_INCIDENTS", ".mlguard/drift/incidents.sqlite")
                ),
            )
        if name in ("incident-show", "recovery-execute", "recovery-verify"):
            cmd.add_argument("--incident", required=True)
        if name in ("recovery-plan", "recovery-execute", "performance-evaluate"):
            cmd.add_argument(
                "--recovery-policy", type=Path, default=Path("configs/recovery.yaml")
            )
            cmd.add_argument(
                "--policy", type=Path, default=Path("configs/governance.yaml")
            )
        if name in ("recovery-plan", "performance-evaluate"):
            cmd.add_argument(
                "--cohort-kind",
                choices=("simulation", "operator-labelled"),
                default="simulation",
            )
        if name == "recovery-plan":
            cmd.add_argument(
                "--category", choices=tuple(recovery.RECOMMENDATIONS), required=True
            )
            cmd.add_argument("--evidence", action="append", default=[])
            cmd.add_argument("--window-report", type=Path, action="append", default=[])
            cmd.add_argument("--target", type=_version)
            cmd.add_argument("--observations", type=Path)
            cmd.add_argument("--reference-cohort", type=Path)
        if name == "recovery-verify":
            cmd.add_argument("--serving-url", default="http://127.0.0.1:8000")
        if name == "recovery-execute":
            for field in ("plan-id", "actor", "reason"):
                cmd.add_argument("--" + field, required=True)
        if name not in ("incident-list", "incident-show", "drift-report"):
            cmd.add_argument(
                "--tracking-uri",
                default=os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"),
            )
            cmd.add_argument(
                "--audit-db",
                type=Path,
                default=Path(os.getenv("MLGUARD_AUDIT_DB", ".mlguard/audit.sqlite")),
            )


KUBERNETES_SERVING_URI = "http://api.mlguard.svc.cluster.local:8000"


def serving_endpoint(uri):
    from mlguard.tracking.client import validate_tracking_uri

    if uri == KUBERNETES_SERVING_URI and os.getenv("MLGUARD_TRUST_KUBERNETES") == "1":
        return uri
    return validate_tracking_uri(uri)


def serving_smoke(uri):
    parsed = urlsplit(serving_endpoint(uri))
    connection = (HTTPConnection if parsed.scheme == "http" else HTTPSConnection)(
        parsed.hostname, parsed.port, timeout=5
    )
    try:

        def call(method, path, body=None):
            headers = {"Content-Type": "application/json"} if body else {}
            connection.request(method, path, body, headers)
            response = connection.getresponse()
            data = response.read(65_537)
            if response.status != 200 or len(data) > 65_536:
                raise ValueError(
                    "Serving endpoint did not return bounded smoke evidence"
                )
            return json.loads(data)

        first = call("GET", "/model/info")
        prediction = call(
            "POST", "/predict", json.dumps(dict.fromkeys(FEATURE_NAMES, 0.0))
        )
        last = call("GET", "/model/info")
        fields = ("version", "artifact_digest", "mlflow_run_id", "loaded_at")
        if any(first[key] != last[key] for key in fields):
            raise ValueError("Serving model changed during the recovery smoke check")
        return last, prediction
    finally:
        connection.close()


def execute(args):
    from mlguard.governance.audit import Audit
    from mlguard.governance.gates import inspect_model
    from mlguard.governance.lifecycle import approved_champion
    from mlguard.governance.policy import load_policy as load_governance
    from mlguard.tracking.client import local_client, read_json
    from mlguard.tracking.registry import registered_candidate, verified_bundle

    name = args.command
    if name == "drift-report":
        return read_json(args.report)
    if name.startswith(("recovery", "incident")):
        store = recovery.Store(args.incidents)
        if name.startswith("incident"):
            return store.history(getattr(args, "incident", None))
    outage_categories = {
        "MLFLOW_UNAVAILABLE",
        "UNAUTHORIZED_ALIAS",
        "GOVERNANCE_EVIDENCE_FAILURE",
        "MODEL_INTEGRITY_FAILURE",
        "RECOVERY_FAILURE",
    }
    if name == "recovery-plan" and args.category in outage_categories:
        if any(
            (args.target, args.observations, args.reference_cohort, args.window_report)
        ):
            raise ValueError(
                "Operational incident recommendations do not authorize a comparison or rollback"
            )
        policy = recovery.load_policy(args.recovery_policy)
        governance = load_governance(args.policy)
        proposal = recovery.plan(
            args.category,
            None,
            policy,
            governance,
            evidence={"references": args.evidence},
        )
        store.prepare()
        store.append(proposal["incident_id"], "plan", proposal)
        return proposal
    client = local_client(args.tracking_uri)
    if not args.audit_db.is_file():
        raise ValueError("Governance evidence is unavailable")
    audit = EvidenceReader(args.audit_db).snapshot()
    if name == "recovery-verify":
        model, prediction = serving_smoke(args.serving_url)
        return recovery.verify_outcome(
            EvidenceReader(args.audit_db).snapshot(),
            store,
            args.incident,
            model,
            prediction,
        )
    if name in ("drift-reference", "drift-evaluate"):
        candidate, run, seal = registered_candidate(client, audit, args.version)
        with verified_bundle(client, run, seal["sha256"], candidate) as (root, digest):
            metadata = read_json(root / "model_metadata.json")
            reference = None
            if (root / REFERENCE_FILE).is_file():
                reference = read_json(root / REFERENCE_FILE)
                verify_reference(reference, metadata)
            identity = {
                "version": args.version,
                "run_id": run.info.run_id,
                "artifact_digest": digest,
            }
            if name == "drift-reference":
                if reference is not None:
                    reference = {
                        **reference,
                        "features": {
                            key: {k: v for k, v in values.items() if k != "sample"}
                            for key, values in reference["features"].items()
                        },
                    }
                return {
                    "model": identity,
                    "status": "AVAILABLE" if reference else "UNAVAILABLE",
                    "reference": reference,
                }
            policy = load_policy(args.drift_policy)
            if args.observations.stat().st_size > 2_000_000:
                raise ValueError("Observation file exceeds the local limit")
            table = pd.read_csv(args.observations)
            if (
                tuple(table.columns) != tuple(FEATURE_NAMES)
                or not 1 <= len(table) <= policy.max_retained
            ):
                raise ValueError(
                    "Observation table must have the canonical schema and bounded size"
                )
            if not all(
                pd.api.types.is_numeric_dtype(dtype)
                and not pd.api.types.is_bool_dtype(dtype)
                for dtype in table.dtypes
            ):
                raise ValueError("Observation features must be numeric")
            table = table.astype(float)
            if not np.isfinite(table.to_numpy()).all():
                raise ValueError("Observation features must be finite")
            model, _ = inspect_model(root, metadata)
            now = datetime.now(UTC).isoformat()
            report = evaluate(
                reference,
                table.to_numpy(),
                model.predict(table),
                policy,
                identity,
                {"id": uuid4().hex, "start": now, "end": now, "source": "offline"},
            )
            save_report(args.reports, report)
            return report
    policy = recovery.load_policy(args.recovery_policy)
    governance = load_governance(args.policy)
    if name == "recovery-execute":
        return recovery.execute(
            client,
            Audit(args.audit_db),
            governance,
            policy,
            store,
            incident=args.incident,
            plan_id=args.plan_id,
            actor=args.actor,
            reason=args.reason,
        )
    if name == "performance-evaluate":
        return recovery.compare(
            client,
            audit,
            governance,
            [args.version],
            recovery.labelled_rows(args.observations),
            minimum=policy["minimum_labels"],
            source=args.cohort_kind,
        )
    approval = approved_champion(client, audit)
    current = approval["version"] if approval else None
    evidence = {"references": args.evidence}
    if args.window_report:
        from mlguard.drift.recovery import report_evidence

        evidence.update(
            report_evidence(
                [read_json(path) for path in args.window_report],
                approval,
                args.category,
            )
        )
    measured, prior = None, None
    if any((args.target, args.observations, args.reference_cohort)):
        if (
            args.category != "PERFORMANCE_DEGRADATION"
            or current is None
            or args.target == current
            or not all((args.target, args.observations, args.reference_cohort))
            or audit.approval(args.target) is None
            or audit.pending()
        ):
            raise ValueError(
                "Comparison requires a champion, a different approved target and both labelled cohorts"
            )
        options = {"minimum": policy["minimum_labels"], "source": args.cohort_kind}
        measured = recovery.compare(
            client,
            audit,
            governance,
            [current, args.target],
            recovery.labelled_rows(args.observations),
            **options,
        )
        prior = recovery.compare(
            client,
            audit,
            governance,
            [current],
            recovery.labelled_rows(args.reference_cohort),
            **options,
        )
        if measured["status"] != "EVALUATED" or prior["status"] != "EVALUATED":
            measured, prior = None, None
    proposal = recovery.plan(
        args.category,
        current,
        policy,
        governance,
        evidence=evidence,
        target=args.target,
        measured=measured,
        paired_reference=prior,
    )
    store.prepare()
    store.append(proposal["incident_id"], "plan", proposal)
    return proposal


def run(args):
    try:
        print(json.dumps(execute(args), allow_nan=False, indent=2))
        return 0
    except Exception as error:
        print(json.dumps({"status": "ERROR", "error": str(error)}))
        return 1
