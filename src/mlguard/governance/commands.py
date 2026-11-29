"""Command-line dispatch for the optional local governance workflow."""

import argparse
import json
import logging
import os
from dataclasses import replace
from pathlib import Path

LOGGER = logging.getLogger("mlguard.governance")


def _version(value: str) -> str:
    if not value.isascii() or not value.isdigit() or not int(value):
        raise argparse.ArgumentTypeError("Model version must be a positive integer")
    return str(int(value))


def add_commands(commands) -> None:
    """Add Phase 2 command parsers without importing MLflow."""
    for name in (
        "train-candidate",
        "register",
        "evaluate",
        "promote",
        "rollback",
        "champion",
        "models",
        "decision",
        "audit",
    ):
        cmd = commands.add_parser(name)
        cmd.add_argument(
            "--tracking-uri",
            default=os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"),
        )
        cmd.add_argument(
            "--audit-db",
            type=Path,
            default=os.getenv("MLGUARD_AUDIT_DB", ".mlguard/audit.sqlite"),
        )
        if name == "train-candidate":
            cmd.add_argument("--config", required=True, type=Path)
        if name == "register":
            cmd.add_argument("--run-id", required=True)
        if name in ("register", "evaluate", "promote", "rollback"):
            cmd.add_argument(
                "--policy", type=Path, default=Path("configs/governance.yaml")
            )
        if name in ("evaluate", "promote", "rollback", "decision", "audit"):
            cmd.add_argument("--version", type=_version, required=name != "audit")
        if name in ("promote", "rollback"):
            cmd.add_argument("--actor", required=True)
            cmd.add_argument("--reason", required=True)


def execute(args: argparse.Namespace) -> int:
    """Emit machine-readable command results and nonzero status on denial or error."""
    from mlguard.config import load_config

    os.environ["MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT"] = "true"
    try:
        from mlguard.governance import lifecycle
        from mlguard.governance.audit import Audit
        from mlguard.governance.policy import load_policy
        from mlguard.tracking.client import local_client, train_candidate
        from mlguard.tracking.registry import MODEL

        client = local_client(args.tracking_uri)
        name = args.command
        audit = Audit(args.audit_db)
        if name == "train-candidate":
            config = load_config(args.config)
            if artifact_dir := os.getenv("MLGUARD_TRAIN_ARTIFACTS"):
                config = replace(config, artifact_dir=artifact_dir)
            result = train_candidate(client, config, audit)
        else:
            if name == "audit":
                result = audit.history(args.version)
            elif name == "decision":
                result = audit.decision(args.version)
                if result is None:
                    raise ValueError("No recorded decision for this version")
            elif name == "champion":
                current = lifecycle.managed_champion(client, audit)
                result = {"model": MODEL, "alias": "champion", "version": current}
            elif name == "models":
                current = lifecycle.managed_champion(client, audit)
                result = {
                    "champion_version": current,
                    "versions": [
                        lifecycle.describe_version(client, audit, version)
                        for version in client.search_model_versions(f"name = '{MODEL}'")
                    ],
                }
            else:
                policy = load_policy(args.policy)
                if name == "register":
                    result = lifecycle.register(client, audit, args.run_id, policy)
                elif name == "evaluate":
                    result = lifecycle.evaluate_version(
                        client, audit, args.version, policy
                    )
                else:
                    result = lifecycle.change_champion(
                        client,
                        audit,
                        policy,
                        operation={"promote": "promotion", "rollback": "rollback"}[
                            name
                        ],
                        version=args.version,
                        actor=args.actor,
                        reason=args.reason,
                    )
        print(json.dumps(result, allow_nan=False, indent=2))
        if name == "evaluate":
            return {"ELIGIBLE": 0, "REJECTED": 2, "ERROR": 1}[result["status"]]
        return 0
    except ModuleNotFoundError as exc:
        if exc.name in {"mlflow", "skops"}:
            LOGGER.error("Install the governance extra before using Phase 2 commands")
            return 1
        raise
    except Exception as exc:
        LOGGER.error("%s failed: %s", args.command, exc, extra={"stage": args.command})
        return 1
