"""Generate bounded synthetic recovery cohorts inside the disposable operator Job."""

import json
import os
import sys
from pathlib import Path

from demo_recovery import write_simulated_cohorts

from mlguard.config import DATASET_NAME
from mlguard.data.ingestion import load_dataset
from mlguard.governance.audit import EvidenceReader
from mlguard.governance.gates import inspect_model
from mlguard.tracking.client import local_client, read_json
from mlguard.tracking.registry import registered_candidate, verified_bundle


def main(target: str, incumbent: str) -> None:
    client = local_client(os.environ["MLFLOW_TRACKING_URI"])
    audit = EvidenceReader(Path(os.environ["MLGUARD_AUDIT_DB"])).snapshot()

    def load(version):
        candidate, run, seal = registered_candidate(client, audit, version)
        with verified_bundle(client, run, seal["sha256"], candidate) as (root, _):
            model, _ = inspect_model(root, read_json(root / "model_metadata.json"))
            return model, read_json(root / "split_manifest.json")["training_rows"]

    target_model, rows = load(target)
    incumbent_model, other = load(incumbent)
    if rows != other:
        raise ValueError("Approved models use different training splits")
    state = Path(os.environ["MLGUARD_TRAIN_ARTIFACTS"]) / "integrated-simulation"
    state.mkdir()
    paths = write_simulated_cohorts(
        state,
        load_dataset(DATASET_NAME).features.loc[rows],
        target_model,
        incumbent_model,
    )
    print(json.dumps({"paths": list(map(str, paths)), "source": "simulation"}))


if __name__ == "__main__":
    main(*sys.argv[1:])
