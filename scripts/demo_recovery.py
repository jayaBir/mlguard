"""Exercise governed recovery using simulated labels in an isolated local deployment."""

import argparse
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from mlguard.config import DATASET_NAME, load_config
from mlguard.data.ingestion import load_dataset
from mlguard.drift.recovery import (
    Store,
    compare,
    execute,
    labelled_rows,
    plan,
    verify_outcome,
)
from mlguard.drift.recovery import (
    load_policy as load_recovery,
)
from mlguard.governance.audit import Audit, EvidenceReader
from mlguard.governance.lifecycle import change_champion, evaluate_version, register
from mlguard.governance.policy import load_policy
from mlguard.serving.loader import ChampionLoader
from mlguard.tracking.client import local_client, train_candidate
from mlguard.tracking.registry import MODEL


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def wait_status(http, route, status, *, version):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        try:
            response = http.get(route)
            if (
                response.status_code == status
                and response.json().get("version") == version
            ):
                return response.json()
        except OSError:
            pass
        time.sleep(0.25)
    raise RuntimeError(f"Serving did not verify model version {version}")


class ComposeApi:
    """Send only demonstration traffic to the fixed local Compose API service."""

    class Response:
        def __init__(self, status, data):
            self.status_code = status
            self.data = data

        def json(self):
            return json.loads(self.data)

    def get(self, path):
        return self._request(path)

    def post(self, path, *, json):
        return self._request(path, json)

    def _request(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        with_error = Request(
            "http://api:8000" + path,
            data=data,
            headers={"Content-Type": "application/json"} if data else {},
        )
        try:
            with urlopen(with_error, timeout=5) as response:
                return self.Response(response.status, response.read(65536))
        except HTTPError as response:
            with response:
                return self.Response(response.code, response.read(65536))
        except URLError:
            return self.Response(503, b"{}")


def write_simulated_cohorts(state, training, target_model, incumbent_model):
    rng = np.random.default_rng(811)
    # Interpolate demonstration feature rows to deliberately exercise discriminating
    # model behavior. Labels are simulated from the target model, not clinical truth.
    values = training.to_numpy()
    fractions = rng.uniform(size=(8192, 1))
    left, right = rng.integers(len(values), size=(2, len(fractions)))
    synthetic = pd.DataFrame(
        values[left] * fractions + values[right] * (1 - fractions),
        columns=training.columns,
    )
    target_labels = target_model.predict(synthetic)
    current_labels = incumbent_model.predict(synthetic)
    different = np.flatnonzero(target_labels != current_labels)
    require(
        len(different) >= 10,
        "Approved configurations do not differ enough for a legitimate simulation",
    )
    stable = np.concatenate(
        [
            np.flatnonzero(
                (target_labels == current_labels) & (target_labels == label)
            )[:20]
            for label in (0, 1)
        ]
    )
    selection = np.concatenate((different[:88], stable))
    # Repeat only within this explicitly simulated cohort to reach the demonstration minimum.
    selection = np.resize(selection, 128)
    affected_path = state / "simulated-affected.csv"
    stable_path = state / "simulated-reference.csv"
    synthetic.iloc[selection].assign(label=target_labels[selection]).to_csv(
        affected_path, index=False
    )
    synthetic.iloc[-256:].assign(label=current_labels[-256:]).to_csv(
        stable_path, index=False
    )
    return affected_path, stable_path


def recover_model(
    state, http, registry, audit, governance, policy, config, training, target
):
    alternate = replace(
        config,
        model=replace(
            config.model,
            hyperparameters={
                **config.model.hyperparameters,
                "C": 0.5,
            },
        ),
    )
    tracked = train_candidate(registry, alternate, audit)
    version = register(registry, audit, tracked["mlflow_run_id"], governance)["version"]
    decision = evaluate_version(registry, audit, version, governance)
    require(
        decision["status"] == "ELIGIBLE",
        "Recovery alternate is not eligible under the fixed policy",
    )
    change_champion(
        registry,
        audit,
        governance,
        operation="promotion",
        version=version,
        actor="drift-demo",
        reason="Approve alternate for controlled recovery simulation",
    )
    wait_status(http, "/model/info", 200, version=version)
    incumbent = ChampionLoader(registry, EvidenceReader(audit.path), governance).load(
        None
    )
    affected_path, stable_path = write_simulated_cohorts(
        state, training, target.model, incumbent.model
    )
    opts = {"minimum": policy["minimum_labels"], "source": "simulation"}
    affected = compare(
        registry,
        audit,
        governance,
        [version, target.version],
        labelled_rows(affected_path),
        **opts,
    )
    reference = compare(
        registry,
        audit,
        governance,
        [version],
        labelled_rows(stable_path),
        **opts,
    )
    require(
        affected["status"] == reference["status"] == "EVALUATED",
        "Labelled comparison unavailable",
    )
    proposal = plan(
        "PERFORMANCE_DEGRADATION",
        version,
        policy,
        governance,
        evidence={
            "simulation": "target-assigned labels on deliberately discriminating interpolation"
        },
        target=target.version,
        measured=affected,
        paired_reference=reference,
    )
    require(
        proposal["action"] == "RECOMMEND_ROLLBACK",
        "Policy did not support a rollback recommendation",
    )
    store = Store(state / "incidents.sqlite")
    store.prepare()
    store.append(proposal["incident_id"], "plan", proposal)
    from mlguard.governance.lifecycle import managed_champion

    require(
        managed_champion(registry, audit) == version, "Planning mutated the registry"
    )
    outcome = execute(
        registry,
        audit,
        governance,
        policy,
        store,
        incident=proposal["incident_id"],
        plan_id=proposal["plan_id"],
        actor="drift-demo",
        reason="Explicitly authorized isolated simulation",
    )
    model = wait_status(http, "/model/info", 200, version=target.version)
    candidate_row = training.iloc[0].to_dict()
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        response = http.post("/predict", json=candidate_row)
        if response.status_code == 200:
            break
        require(response.status_code == 503, "Unexpected recovery inference response")
        time.sleep(0.2)
    else:
        raise RuntimeError("Restored model did not serve a smoke prediction")
    resolved = verify_outcome(
        audit, store, proposal["incident_id"], model, response.json()
    )
    return {
        "alternate_governance": decision,
        "plan": proposal,
        "outcome": outcome,
        "resolution": resolved,
        "history": Store(store.path).history(proposal["incident_id"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-isolated", action="store_true", required=True)
    parser.parse_args()
    if (
        os.environ.get("MLGUARD_TRUST_COMPOSE") != "1"
        or os.environ.get("MLFLOW_TRACKING_URI") != "http://mlflow:5000"
    ):
        raise RuntimeError("Use a dedicated Compose operator service")
    os.environ["MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT"] = "true"
    audit_path = Path(os.environ["MLGUARD_AUDIT_DB"])
    training_path = Path(os.environ["MLGUARD_TRAIN_ARTIFACTS"])
    if not audit_path.is_file():
        raise RuntimeError("Existing isolated bootstrap required")
    governance = load_policy(Path("configs/governance.yaml"))
    recovery = load_recovery(Path("configs/recovery.yaml"))
    client = local_client(os.environ["MLFLOW_TRACKING_URI"])
    audit = Audit(audit_path)
    snapshot = ChampionLoader(client, EvidenceReader(audit_path), governance).load(None)
    versions = client.search_model_versions(f"name = '{MODEL}'")
    if len(versions) != 1 or snapshot.version != "1":
        raise RuntimeError(
            "Use a fresh demonstration registry with only its bootstrap champion"
        )
    manifest = json.loads(next(training_path.glob("*/split_manifest.json")).read_text())
    features = load_dataset(DATASET_NAME).features.loc[manifest["training_rows"]]
    state = Path(os.environ["MLGUARD_INCIDENTS"]).parent / "recovery-demo"
    state.mkdir(parents=True)
    config = replace(
        load_config(Path("configs/candidates/logistic.yaml")),
        artifact_dir=str(training_path),
    )
    result = recover_model(
        state,
        ComposeApi(),
        client,
        audit,
        governance,
        recovery,
        config,
        features,
        snapshot,
    )
    report = state / "report.json"
    report.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
