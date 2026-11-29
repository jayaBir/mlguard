"""Champion verification against an isolated real registry and read-only evidence."""

import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from urllib.request import url2pathname

import pytest

pytest.importorskip("mlflow")

from mlflow.tracking import MlflowClient  # noqa: E402

from mlguard.config import load_config  # noqa: E402
from mlguard.governance.audit import (  # noqa: E402
    Audit,
    EvidenceReader,
    EvidenceSnapshot,
)
from mlguard.governance.lifecycle import (  # noqa: E402
    change_champion,
    evaluate_version,
    register,
)
from mlguard.governance.policy import load_policy  # noqa: E402
from mlguard.serving.errors import ServingError  # noqa: E402
from mlguard.serving.loader import ChampionLoader  # noqa: E402
from mlguard.tracking.client import EXPERIMENT, train_candidate  # noqa: E402
from mlguard.tracking.registry import ALIAS, MODEL  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_evidence_reader_neither_creates_nor_writes(tmp_path):
    path = tmp_path / "audit.sqlite"
    reader = EvidenceReader(path)
    with pytest.raises(sqlite3.OperationalError):
        reader.snapshot()
    assert not path.exists()
    audit = Audit(path)
    before = path.read_bytes()
    assert reader.snapshot().revision is None
    with closing(sqlite3.connect(reader.uri, uri=True)) as db:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            db.execute("DELETE FROM events")
    assert path.read_bytes() == before
    assert not audit.path.with_suffix(".sqlite.lock").exists()


def test_real_loader_proof_and_fail_closed_checks(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(scratch))
    sqlite_uri = "sqlite:///" + (tmp_path / "tracking.sqlite").as_posix()
    client = MlflowClient(tracking_uri=sqlite_uri, registry_uri=sqlite_uri)
    client.create_experiment(
        EXPERIMENT, artifact_location=(tmp_path / "logged").as_uri()
    )
    audit = Audit(tmp_path / "audit.sqlite")
    reader = EvidenceReader(audit.path)
    policy = load_policy(ROOT / "configs/governance.yaml")
    loader = ChampionLoader(client, reader, policy)

    with pytest.raises(ServingError, match="no_champion"):
        loader.load(None)

    config = replace(
        load_config(ROOT / "configs/candidates/logistic.yaml"),
        artifact_dir=str(tmp_path / "models"),
    )
    run = train_candidate(client, config, audit)
    version = register(client, audit, run["mlflow_run_id"], policy)["version"]
    assert evaluate_version(client, audit, version, policy)["status"] == "ELIGIBLE"
    client.set_model_version_tag(MODEL, version, "mlguard.status", "APPROVED")
    client.set_registered_model_alias(MODEL, ALIAS, version)
    with pytest.raises(ServingError, match="unauthorized_alias"):
        loader.load(None)
    client.delete_registered_model_alias(MODEL, ALIAS)
    change_champion(
        client,
        audit,
        policy,
        operation="promotion",
        version=version,
        actor="test",
        reason="Verify loader",
    )
    snapshot = loader.load(None)
    assert snapshot.version == version
    assert snapshot.run_id == run["mlflow_run_id"]
    assert loader.load(snapshot).model is snapshot.model

    with monkeypatch.context() as patch:
        from mlguard.serving import loader as loader_module

        inspect = loader_module.inspect_model

        def change_alias_while_loading(root, metadata):
            model = inspect(root, metadata)
            client.delete_registered_model_alias(MODEL, ALIAS)
            return model

        patch.setattr(loader_module, "inspect_model", change_alias_while_loading)
        try:
            with pytest.raises(ServingError, match="unauthorized_alias"):
                loader.load(None)
        finally:
            client.set_registered_model_alias(MODEL, ALIAS, version)

    with pytest.raises(ServingError, match="policy_mismatch"):
        ChampionLoader(client, reader, replace(policy, fingerprint="different")).load(
            None
        )

    events = reader.snapshot().history()
    for kind, error in (
        ("training", "artifact_verification_failed"),
        ("approval", "approval_missing"),
    ):

        class FilteredReader(EvidenceReader):
            def snapshot(self):
                return EvidenceSnapshot(
                    [event for event in events if event["type"] != kind]
                )

        with pytest.raises(ServingError, match=error):
            ChampionLoader(client, FilteredReader(audit.path), policy).load(None)

    with monkeypatch.context() as patch:
        from mlguard.serving import loader as loader_module

        inspect = loader_module.inspect_model

        def mismatched(root, metadata):
            model, checks = inspect(root, metadata)
            return model, {**checks, "signature": False}

        patch.setattr(loader_module, "inspect_model", mismatched)
        with pytest.raises(ServingError, match="model_schema_invalid"):
            loader.load(None)

    source = client.get_model_version(MODEL, version).source
    payload = Path(url2pathname(source.removeprefix("file://"))) / "model.skops"
    original = payload.read_bytes()
    payload.write_bytes(original + b"modified")
    try:
        with pytest.raises(ServingError, match="artifact_verification_failed"):
            loader.load(snapshot)
    finally:
        payload.write_bytes(original)
    assert loader.load(snapshot).model is snapshot.model

    audit.append(
        {
            "type": "rollback_intent",
            "outcome": "PENDING",
            "action_id": "test",
            "version": version,
        }
    )
    with pytest.raises(ServingError, match="pending_intent"):
        loader.load(snapshot)


def test_registry_connectivity_error(tmp_path, monkeypatch):
    from mlflow.exceptions import MlflowException

    audit = Audit(tmp_path / "audit.sqlite")
    client = MlflowClient(tracking_uri="http://127.0.0.1:1")
    policy = load_policy(ROOT / "configs/governance.yaml")

    def disconnected(*args):
        raise MlflowException("Private internal network details")

    monkeypatch.setattr(client, "get_registered_model", disconnected)
    with pytest.raises(ServingError, match="^registry_unavailable$"):
        ChampionLoader(client, EvidenceReader(audit.path), policy).load(None)
