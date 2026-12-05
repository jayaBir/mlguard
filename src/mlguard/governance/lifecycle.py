"""Explicit registration, evaluation, promotion, and rollback operations."""

from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import uuid4

from mlflow.tracking import MlflowClient

from mlguard.governance.audit import Audit, Evidence
from mlguard.governance.evaluator import REQUIRED_GATES, evaluate, inspect_candidate
from mlguard.governance.policy import Policy
from mlguard.tracking.client import DIGEST_TAG
from mlguard.tracking.registry import ALIAS, MODEL, champion, register_model


class GovernanceError(RuntimeError):
    """A governance operation is denied or needs reconciliation."""

    def __init__(self, message: str, code: str = "governance_invalid") -> None:
        super().__init__(message)
        self.code = code


def register(client: MlflowClient, audit: Audit, run_id: str, policy: Policy) -> dict:
    try:
        version = register_model(client, run_id, policy, audit)
    except Exception as exc:
        audit.append(
            {
                "type": "registration",
                "outcome": "FAILED",
                "run_id": run_id,
                "policy_fingerprint": policy.fingerprint,
                "error": str(exc),
            }
        )
        raise
    record = {
        "version": str(version.version),
        "run_id": run_id,
        "source": version.source,
        "sha256": version.tags[DIGEST_TAG],
    }
    audit.append(
        {
            "type": "registration",
            "outcome": "SUCCESS",
            **record,
            "policy_fingerprint": policy.fingerprint,
        }
    )
    return record


def evaluate_version(
    client: MlflowClient, audit: Audit, version: str, policy: Policy
) -> dict:
    decision = evaluate(client, version, managed_champion(client, audit), policy, audit)
    event = {
        "version": version,
        "decision_id": decision["decision_id"],
        "policy_fingerprint": policy.fingerprint,
        "outcome": decision["status"],
    }
    events = [{"type": "evaluation", **event, "decision": decision}]
    if decision["status"] == "REJECTED":
        events.append(
            {
                "type": "rejection",
                **event,
                "reason": "; ".join(decision["failure_reasons"]),
            }
        )
    audit.append(*events)
    run_id = decision.get("artifact", {}).get("run_id")
    if run_id is not None:
        client.log_dict(run_id, decision, f"governance/{decision['decision_id']}.json")
        client.set_model_version_tag(
            MODEL,
            version,
            "mlguard.evaluation_policy_sha256",
            policy.fingerprint,
        )
        if audit.approval(version) is None:
            status = {"ELIGIBLE": "VALIDATED", "REJECTED": "REJECTED", "ERROR": "ERROR"}
            client.set_model_version_tag(
                MODEL, version, "mlguard.status", status[decision["status"]]
            )
    return decision


def _set_champion(client: MlflowClient, target: str | None) -> None:
    if target is None:
        client.delete_registered_model_alias(MODEL, ALIAS)
    else:
        client.set_registered_model_alias(MODEL, ALIAS, target)
    if champion(client) != target:
        raise GovernanceError("Registry did not confirm the expected champion alias")


def _reconcile(
    client: MlflowClient,
    audit: Audit,
    attempt: dict,
    *,
    error: str | None = None,
) -> None:
    current = champion(client)
    previous = attempt["previous_champion"]
    if current == attempt["version"] and current != previous:
        _set_champion(client, previous)
    elif current != previous:
        raise GovernanceError(
            "Champion changed externally; manual reconciliation is required"
        )
    if (
        attempt["operation"] == "promotion"
        and audit.approval(attempt["version"]) is None
    ):
        client.set_model_version_tag(
            MODEL,
            attempt["version"],
            "mlguard.status",
            "VALIDATED",
        )
    audit.append(
        {
            **_details(attempt),
            "type": f"{attempt['operation']}_failed",
            "outcome": "FAILED",
            "resulting_champion": previous,
            "error": error or "Recovered incomplete registry mutation",
        }
    )


def _details(event: dict) -> dict:
    return {
        name: event.get(name)
        for name in (
            "action_id",
            "operation",
            "actor",
            "reason",
            "version",
            "previous_champion",
            "policy_fingerprint",
            "decision_id",
        )
    }


def _applicable_decision(
    audit: Audit, version: str, incumbent: str | None, policy: Policy
) -> dict:
    decision = audit.decision(version)
    if not _eligible(decision, version):
        raise GovernanceError("No eligible governance evidence for this version")
    if decision["policy_fingerprint"] != policy.fingerprint:
        raise GovernanceError("Policy changed; evaluate the candidate again")
    if decision["champion_version"] != incumbent:
        raise GovernanceError(
            "Champion comparison is stale; evaluate the candidate again"
        )
    age = (
        datetime.now(UTC) - datetime.fromisoformat(decision["timestamp"])
    ).total_seconds()
    if not 0 <= age <= policy.settings["decision_max_age_seconds"]:
        raise GovernanceError("Governance decision has expired")
    return decision


def _eligible(decision: dict | None, version: str) -> bool:
    return bool(
        decision
        and decision.get("decision_id")
        and decision.get("model") == MODEL
        and decision.get("version") == version
        and decision.get("status") == "ELIGIBLE"
        and set(decision["gates"]) == set(REQUIRED_GATES)
        and all(gate["status"] == "PASS" for gate in decision["gates"].values())
    )


def _approval(audit: Evidence, version: str) -> dict:
    approval = audit.approval(version)
    if approval is None or not approval.get("decision_id"):
        raise GovernanceError("Target lacks prior approval", "approval_missing")
    decision = audit.decision(version, approval["decision_id"])
    if (
        not _eligible(decision, version)
        or any(
            approval.get(key) != decision.get(key)
            for key in ("artifact", "context", "policy_fingerprint")
        )
        or approval["previous_champion"] != decision["champion_version"]
        or approval["resulting_champion"] != version
    ):
        raise GovernanceError("Prior approval does not match its eligible decision")
    return approval


def managed_champion(client: MlflowClient, audit: Audit) -> str | None:
    """Surface unresolved intents and aliases without local approval evidence."""
    with audit.write_lock():
        approved = approved_champion(client, audit)
        return None if approved is None else approved["version"]


def approved_champion(client: MlflowClient, evidence: Evidence) -> dict | None:
    """Resolve the audited approval from a read snapshot or writer-locked audit."""
    if evidence.pending():
        raise GovernanceError(
            "Champion has an unresolved intent; inspect the audit history",
            "pending_intent",
        )
    version = _expected_champion(client, evidence)
    return None if version is None else _approval(evidence, version)


def _expected_champion(client: MlflowClient, audit: Evidence) -> str | None:
    recorded = next(
        (
            event["resulting_champion"]
            for event in reversed(audit.history())
            if event["type"] in ("promotion", "rollback")
            and event["outcome"] == "SUCCESS"
        ),
        None,
    )
    incumbent = champion(client)
    if incumbent != recorded:
        raise GovernanceError(
            "Champion changed outside MLGuard; manual reconciliation is required",
            "unauthorized_alias",
        )
    if incumbent is not None:
        _approval(audit, incumbent)
    return incumbent


@dataclass(frozen=True)
class RecoveryGuard:
    incumbent: str
    incumbent_digest: str
    target_digest: str
    expires_at: datetime


def change_champion(
    client: MlflowClient,
    audit: Audit,
    policy: Policy,
    *,
    operation: str,
    version: str,
    actor: str,
    reason: str,
    recovery_guard: RecoveryGuard | None = None,
) -> dict:
    """Make and confirm an explicitly approved registry change under a writer lock."""
    if (
        operation not in ("promotion", "rollback")
        or not actor.strip()
        or not reason.strip()
    ):
        raise GovernanceError(
            "A valid operation, nonempty actor, and nonempty reason are required"
        )
    with audit.write_lock():
        pending = audit.pending()
        if len(pending) > 1:
            raise GovernanceError(
                "Multiple unresolved intents require manual reconciliation"
            )
        if recovery_guard is not None and (pending or operation != "rollback"):
            raise GovernanceError(
                "Recovery requires rollback with no pending governance intents"
            )
        if pending:
            _reconcile(client, audit, pending[0])
        event = {
            "action_id": uuid4().hex,
            "operation": operation,
            "actor": actor,
            "reason": reason,
            "version": version,
            "previous_champion": None,
            "policy_fingerprint": policy.fingerprint,
            "decision_id": None,
        }
        attempted_write = False
        try:
            incumbent = _expected_champion(client, audit)
            if recovery_guard is not None and (
                incumbent != recovery_guard.incumbent or audit.approval(version) is None
            ):
                raise GovernanceError("Recovery champion or approval changed")
            event["previous_champion"] = incumbent
            audit.append(
                {**event, "type": f"{operation}_attempt", "outcome": "REQUESTED"}
            )
            if operation == "rollback" and (incumbent is None or incumbent == version):
                raise GovernanceError("Rollback requires a different current champion")
            if operation == "rollback" or incumbent == version:
                prior_approval = _approval(audit, version)
                event["decision_id"] = prior_approval["decision_id"]
                if (
                    operation == "promotion"
                    or policy.settings["rollback"]["require_same_policy"]
                ) and prior_approval["policy_fingerprint"] != policy.fingerprint:
                    raise GovernanceError(
                        "Previous approval was issued under another policy"
                    )
                verified = inspect_candidate(client, version, policy, audit)
                if (
                    prior_approval["artifact"] != verified["artifact"]
                    or prior_approval["context"] != verified["context"]
                ) or any(
                    check.status != "PASS" for check in verified["gates"].values()
                ):
                    raise GovernanceError(
                        "Previously approved target no longer passes integrity or policy checks"
                    )
                if incumbent == version:
                    result = {
                        **event,
                        "type": "promotion_noop",
                        "outcome": "SUCCESS",
                        "resulting_champion": incumbent,
                    }
                    audit.append(result)
                    return result
                current = inspect_candidate(client, incumbent, policy, audit)
                if (
                    recovery_guard is not None
                    and current["artifact"]["sha256"] != recovery_guard.incumbent_digest
                ):
                    raise GovernanceError("Recovery incumbent identity changed")
                if verified["context"] != current["context"]:
                    raise GovernanceError(
                        "Rollback target is incompatible with the current champion cohort"
                    )
                artifact = verified["artifact"]
                context = verified["context"]
            else:
                decision = _applicable_decision(audit, version, incumbent, policy)
                event["decision_id"] = decision["decision_id"]
                fresh = evaluate(client, version, incumbent, policy, audit)
                if (
                    fresh["status"] != "ELIGIBLE"
                    or fresh["artifact"] != decision["artifact"]
                    or fresh["context"] != decision["context"]
                ):
                    raise GovernanceError(
                        "Candidate no longer matches eligible governance evidence"
                    )
                artifact = fresh["artifact"]
                context = fresh["context"]
            if recovery_guard is not None and (
                artifact["sha256"] != recovery_guard.target_digest
                or datetime.now(UTC) >= recovery_guard.expires_at
            ):
                raise GovernanceError(
                    "Recovery target identity changed or authorization expired"
                )
            if champion(client) != incumbent:
                raise GovernanceError("Champion changed during verification")
            audit.append({**event, "type": f"{operation}_intent", "outcome": "PENDING"})
            attempted_write = True
            if champion(client) != incumbent:
                raise GovernanceError("Champion changed after intent was recorded")
            if (
                recovery_guard is not None
                and datetime.now(UTC) >= recovery_guard.expires_at
            ):
                raise GovernanceError(
                    "Recovery authorization expired before alias mutation"
                )
            _set_champion(client, version)
            result = {
                **event,
                "type": operation,
                "outcome": "SUCCESS",
                "resulting_champion": version,
                "artifact": artifact,
                "context": context,
            }
            if operation == "promotion":
                client.set_model_version_tag(
                    MODEL, version, "mlguard.status", "APPROVED"
                )
                audit.append({**result, "type": "approval"}, result)
            else:
                audit.append(result)
            return result
        except Exception as exc:
            if attempted_write:
                try:
                    if any(
                        item["action_id"] == event["action_id"]
                        for item in audit.pending()
                    ):
                        _reconcile(client, audit, event, error=str(exc))
                except Exception as recovery:
                    raise GovernanceError(
                        f"{operation} failed and reconciliation is pending: {exc}; {recovery}"
                    ) from recovery
            else:
                try:
                    audit.append(
                        {
                            **event,
                            "type": f"{operation}_failed",
                            "outcome": "FAILED",
                            "error": str(exc),
                        }
                    )
                except Exception as audit_error:
                    raise GovernanceError(
                        f"{operation} failed and audit is unavailable: {audit_error}"
                    ) from exc
            raise GovernanceError(f"{operation} failed: {exc}") from exc


def describe_version(client: MlflowClient, audit: Audit, version) -> dict:
    version_id = str(version.version)
    approved = audit.approval(version_id) is not None
    decision = audit.decision(version_id)
    status = {"ELIGIBLE": "VALIDATED", "REJECTED": "REJECTED", "ERROR": "ERROR"}
    return {
        "version": version_id,
        "run_id": version.run_id,
        "source": version.source,
        "status": "APPROVED"
        if approved
        else status[decision["status"]]
        if decision
        else "REGISTERED"
        if audit.registration(version_id)
        else "UNVERIFIED",
        "approved": approved,
    }
