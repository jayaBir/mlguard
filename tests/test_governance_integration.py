"""Real SQLite-backed MLflow registry operations and isolated local server persistence."""
# ruff: noqa: E402

import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

import pytest

pytest.importorskip("mlflow")

from mlflow.exceptions import MlflowException
from mlflow.models import Model
from mlflow.tracking import MlflowClient
from skops.io import dump

from mlguard.config import load_config
from mlguard.governance.audit import Audit
from mlguard.governance.gates import inspect_model
from mlguard.governance.lifecycle import (
    GovernanceError,
    change_champion,
    evaluate_version,
    managed_champion,
    register,
)
from mlguard.governance.policy import load_policy
from mlguard.tracking.client import EXPERIMENT, local_client, train_candidate
from mlguard.tracking.registry import ALIAS, MODEL, champion

ROOT = Path(__file__).resolve().parents[1]


class UnexpectedSerializedType:
    pass


@pytest.mark.parametrize(
    "payload", ["../outside.skops", "C:relative.skops", "model.skops:stream"]
)
def test_model_payload_requires_exact_safe_filename(tmp_path, payload):
    model = tmp_path / "model"
    model.mkdir()
    Model().add_flavor(
        "sklearn", serialization_format="skops", pickled_model=payload
    ).save(str(model / "MLmodel"))
    with pytest.raises(ValueError, match="local Skops model payload"):
        inspect_model(tmp_path, {"model_type": "logistic_regression"})


def test_unexpected_skops_type_is_not_trusted(tmp_path):
    from skops.io.exceptions import UntrustedTypesFoundException

    model = tmp_path / "model"
    model.mkdir()
    Model().add_flavor(
        "sklearn", serialization_format="skops", pickled_model="model.skops"
    ).save(str(model / "MLmodel"))
    dump(UnexpectedSerializedType(), model / "model.skops")
    with pytest.raises(UntrustedTypesFoundException, match="UnexpectedSerializedType"):
        inspect_model(tmp_path, {"model_type": "logistic_regression"})


@pytest.fixture(autouse=True)
def isolated_temporary_files(tmp_path, monkeypatch):
    scratch = tmp_path / "temporary"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    monkeypatch.setenv("TMP", str(scratch))
    monkeypatch.setenv("TEMP", str(scratch))


def test_real_registry_and_fail_closed_controls(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tracking = tmp_path / "tracking.sqlite"
    # This test uses local client stores with file artifacts. The server restart test
    # separately covers HTTP transport and proxied artifact storage.
    client = MlflowClient(tracking_uri=f"sqlite:///{tracking.as_posix()}")
    client.create_experiment(
        EXPERIMENT, artifact_location=(tmp_path / "tracked").as_uri()
    )
    audit = Audit(tmp_path / "audit.sqlite")
    config = replace(
        load_config(ROOT / "configs/candidates/logistic.yaml"),
        artifact_dir=str(tmp_path / "runs"),
    )
    policy = load_policy(ROOT / "configs/governance.yaml")
    with pytest.raises(
        Exception, match="Development evaluation requires positive label"
    ):
        train_candidate(
            client,
            replace(config, evaluation=replace(config.evaluation, positive_label=1)),
            audit,
        )
    experiment = client.get_experiment_by_name(EXPERIMENT)
    assert [
        run.info.status for run in client.search_runs([experiment.experiment_id])
    ] == ["FAILED"]

    def trained_version() -> tuple[str, str]:
        run_id = train_candidate(client, config, audit)["mlflow_run_id"]
        version = register(client, audit, run_id, policy)["version"]
        return version, run_id

    def promote(version, active_policy=policy):
        return change_champion(
            client,
            audit,
            active_policy,
            operation="promotion",
            version=version,
            actor="test",
            reason="approve eligible candidate",
        )

    with pytest.raises(MlflowException):
        register(client, audit, "missing", policy)
    first, run_id = trained_version()
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert {
        "model_type",
        "model.C",
        "split_protocol",
        "preprocessing",
        "mlflow_version",
    } <= run.data.params.keys()
    assert {
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
    } <= run.data.metrics.keys()
    assert {
        "model",
        "metrics.json",
        "model_metadata.json",
        "split_manifest.json",
        "integrity.json",
    } <= {item.path.split("/")[-1] for item in client.list_artifacts(run_id, "bundle")}
    assert client.get_model_version(MODEL, first).run_id == run_id
    assert champion(client) is None
    client.set_model_version_tag(MODEL, first, "mlguard.status", "APPROVED")
    with pytest.raises(GovernanceError, match="No eligible"):
        promote(first)
    assert evaluate_version(client, audit, first, policy)["status"] == "ELIGIBLE"
    with pytest.raises(GovernanceError, match="Policy changed"):
        promote(first, replace(policy, fingerprint="other"))

    second, _ = trained_version()
    assert evaluate_version(client, audit, second, policy)["status"] == "ELIGIBLE"
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(promote, (first, first)))
    assert {result["type"] for result in outcomes} == {"promotion", "promotion_noop"}
    assert champion(client) == first
    with pytest.raises(GovernanceError, match="stale"):
        promote(second)
    assert evaluate_version(client, audit, second, policy)["status"] == "ELIGIBLE"

    with monkeypatch.context() as patch:

        def failed_alias(*args, **kwargs):
            raise OSError("registry unavailable")

        patch.setattr(client, "set_registered_model_alias", failed_alias)
        with pytest.raises(GovernanceError, match="registry unavailable"):
            promote(second)
    assert champion(client) == first

    with monkeypatch.context() as patch:
        append = audit.append

        def failed_success(*events):
            if any(event["type"] == "promotion" for event in events):
                raise OSError("audit write unavailable")
            append(*events)

        patch.setattr(audit, "append", failed_success)
        with pytest.raises(GovernanceError, match="audit write unavailable"):
            promote(second)
    assert champion(client) == first
    assert audit.approval(second) is None
    assert not audit.pending()

    class Crash(BaseException):
        pass

    set_alias = client.set_registered_model_alias
    for mutate in (False, True):
        with monkeypatch.context() as patch:

            def crash(name, alias, version):
                if mutate:
                    set_alias(name, alias, version)
                raise Crash

            patch.setattr(client, "set_registered_model_alias", crash)
            with pytest.raises(Crash):
                promote(second)
        assert champion(client) == (second if mutate else first)
        assert len(audit.pending()) == 1
        with pytest.raises(GovernanceError, match="unresolved intent"):
            managed_champion(client, audit)
        if mutate:
            with monkeypatch.context() as patch:

                def no_restore(*args):
                    raise OSError("restore unavailable")

                patch.setattr(client, "set_registered_model_alias", no_restore)
                with pytest.raises(OSError, match="restore unavailable"):
                    promote(first)
            assert len(audit.pending()) == 1
            client.delete_registered_model_alias(MODEL, ALIAS)
            with pytest.raises(GovernanceError, match="changed externally"):
                promote(first)
            assert len(audit.pending()) == 1
            set_alias(MODEL, ALIAS, second)
        assert promote(first)["type"] == "promotion_noop"
        assert not audit.pending()
        assert audit.approval(second) is None

    set_alias(MODEL, ALIAS, second)
    with pytest.raises(GovernanceError, match="outside MLGuard"):
        promote(first)
    set_alias(MODEL, ALIAS, first)

    version = client.get_model_version(MODEL, second)
    digest_tag = "mlguard.bundle_sha256"
    original_digest = version.tags[digest_tag]
    client.set_tag(version.run_id, digest_tag, "0" * 64)
    client.set_model_version_tag(MODEL, second, digest_tag, "0" * 64)
    with monkeypatch.context() as patch:

        def unexpected_deserialization(*args):
            pytest.fail("A bundle with a forged seal reached the model loader")

        patch.setattr(
            "mlguard.governance.gates.inspect_model", unexpected_deserialization
        )
        decision = evaluate_version(client, audit, second, policy)
    assert decision["status"] == "ERROR"
    assert "locally sealed" in decision["failure_reasons"][0]
    client.set_tag(version.run_id, digest_tag, original_digest)
    client.set_model_version_tag(MODEL, second, digest_tag, original_digest)
    assert evaluate_version(client, audit, second, policy)["status"] == "ELIGIBLE"
    promote(second)

    def rollback():
        return change_champion(
            client,
            audit,
            policy,
            operation="rollback",
            version=first,
            actor="test",
            reason="restore previous approved model",
        )

    with monkeypatch.context() as patch:
        append = audit.append

        def crash_before_rollback_completion(*events):
            if any(event["type"] == "rollback" for event in events):
                raise Crash
            append(*events)

        patch.setattr(audit, "append", crash_before_rollback_completion)
        with pytest.raises(Crash):
            rollback()
    assert champion(client) == first
    assert len(audit.pending()) == 1
    assert promote(second)["type"] == "promotion_noop"
    assert champion(client) == second
    assert rollback()["resulting_champion"] == first
    assert evaluate_version(client, audit, second, policy)["status"] == "ELIGIBLE"
    package = Path(url2pathname(unquote(urlparse(version.source).path)))
    descriptor = package / "MLmodel"
    original = descriptor.read_bytes()
    descriptor.write_bytes(original + b"tampered")
    with pytest.raises(GovernanceError, match="no longer matches"):
        promote(second)
    assert champion(client) == first
    assert (
        evaluate_version(client, audit, second, policy)["gates"]["C_integrity"][
            "status"
        ]
        == "ERROR"
    )
    descriptor.write_bytes(original)
    descriptor.unlink()
    assert evaluate_version(client, audit, second, policy)["status"] == "ERROR"
    assert any(event["type"] == "promotion_failed" for event in audit.history(second))
    assert str(client.get_model_version_by_alias(MODEL, ALIAS).version) == first


def test_unavailable_tracking_service(monkeypatch, config, tmp_path):
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "1")
    with pytest.raises(MlflowException):
        train_candidate(
            local_client("http://127.0.0.1:1"), config, Audit(tmp_path / "audit.sqlite")
        )


def test_standalone_server_demo_and_restart(tmp_path):
    process = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/demo_governance.py"),
            "--output",
            str(tmp_path),
        ],
        cwd=ROOT,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=500,
        env={**os.environ, "MLFLOW_ENABLE_TELEMETRY": "false"},
    )
    assert process.returncode == 0, process.stdout + process.stderr
    result = json.loads(process.stdout.splitlines()[-1])
    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert report["candidates"]["dummy"]["decision"]["status"] == "REJECTED"
    assert report["after_restart"]["champion"] == report["initial_promotion"]["version"]
    assert len(report["after_restart"]["run_ids"]) >= 3
    assert len(report["after_restart"]["versions"]) >= 3
    assert report["denied_rollback"]
    assert report["provenance_diagnostic"]["gates"]["F_provenance"]["status"] == "FAIL"
