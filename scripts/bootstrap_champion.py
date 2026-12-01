"""Explicitly initialize an empty MLGuard registry through its governance API."""

import argparse
import json
import os
import sqlite3
import time
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from urllib.request import urlopen

from mlguard.config import load_config
from mlguard.governance.audit import Audit, EvidenceReader
from mlguard.governance.lifecycle import (
    change_champion,
    evaluate_version,
    managed_champion,
    register,
)
from mlguard.governance.policy import load_policy
from mlguard.serving.config import Settings, load_settings
from mlguard.serving.loader import ChampionLoader
from mlguard.tracking.client import EXPERIMENT, local_client, train_candidate
from mlguard.tracking.registry import MODEL


def bootstrap(settings: Settings, artifact_dir: str, actor: str, reason: str) -> str:
    if not actor.strip() or not reason.strip():
        raise ValueError("Bootstrap requires a nonempty actor and reason")
    client = local_client(
        settings.tracking_uri,
        allow_compose=settings.allow_compose,
        allow_kubernetes=settings.allow_kubernetes,
    )
    audit = Audit(Path(settings.audit_path))
    policy = load_policy(Path(settings.policy_path))
    loader = ChampionLoader(client, EvidenceReader(audit.path), policy)
    with closing(
        sqlite3.connect(audit.path.with_suffix(".bootstrap.lock"), timeout=30)
    ) as lock:
        lock.execute("BEGIN IMMEDIATE")
        existing = managed_champion(client, audit)
        if existing is not None:
            return loader.load(None).version
        experiment = client.get_experiment_by_name(EXPERIMENT)
        if (
            client.search_model_versions(f"name = '{MODEL}'")
            or audit.history()
            or (
                experiment
                and client.search_runs([experiment.experiment_id], max_results=1)
            )
        ):
            raise RuntimeError(
                "Initialization refused: existing unaudited or incomplete registry history"
            )
        config = replace(
            load_config(Path("configs/candidates/logistic.yaml")),
            artifact_dir=artifact_dir,
        )
        run = train_candidate(client, config, audit)
        version = register(client, audit, run["mlflow_run_id"], policy)["version"]
        if evaluate_version(client, audit, version, policy)["status"] != "ELIGIBLE":
            raise RuntimeError("Bootstrap candidate did not pass governance")
        change_champion(
            client,
            audit,
            policy,
            operation="promotion",
            version=version,
            actor=actor,
            reason=reason,
        )
        if loader.load(None).version != version:
            raise RuntimeError("Bootstrap verification failed")
        return version


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initialize", action="store_true", required=True)
    parser.add_argument("--actor", required=True)
    parser.add_argument("--reason", required=True)
    parser.add_argument(
        "--artifact-dir", default=os.getenv("MLGUARD_TRAIN_ARTIFACTS", "artifacts")
    )
    args = parser.parse_args()
    settings = load_settings()
    os.environ["MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT"] = "true"
    deadline = time.monotonic() + 60
    while True:
        try:
            with urlopen(
                settings.tracking_uri.rstrip("/") + "/health",
                timeout=settings.connection_timeout,
            ) as response:
                if response.status == 200:
                    break
        except OSError:
            pass
        if time.monotonic() >= deadline:
            raise SystemExit("MLflow health check did not succeed")
        time.sleep(1)
    print(
        json.dumps(
            {
                "champion": bootstrap(
                    settings, args.artifact_dir, args.actor, args.reason
                )
            }
        )
    )


if __name__ == "__main__":
    main()
