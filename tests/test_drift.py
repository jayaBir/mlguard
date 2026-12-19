"""Focused drift and recovery invariants."""

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from prometheus_client import CollectorRegistry

from mlguard.data.ingestion import FEATURE_NAMES
from mlguard.drift.detector import evaluate, load_policy
from mlguard.drift.recovery import load_policy as load_recovery
from mlguard.drift.recovery import plan
from mlguard.drift.reference import build_reference, counts, holm, psi, verify_reference
from mlguard.drift.windows import Windows


@pytest.fixture
def evidence():
    columns = list(FEATURE_NAMES)
    features = pd.DataFrame(
        np.tile(np.linspace(-2, 2, 128)[:, None], (1, len(columns))), columns=columns
    )
    manifest = {
        "dataset_fingerprint": "dataset",
        "split_fingerprint": "split",
        "training_rows": features.index.tolist(),
    }
    model = SimpleNamespace(predict=lambda frame: (frame.iloc[:, -1] > 0).astype(int))
    metadata = {
        "dataset_fingerprint": "dataset",
        "split_fingerprint": "split",
        "run_id": "local",
        "feature_schema": [{"name": name, "dtype": "float64"} for name in columns],
    }
    reference = build_reference(features, model, manifest, "local")
    return features, manifest, model, metadata, reference


def test_reference_bound_to_ordered_training_rows(evidence):
    features, manifest, model, metadata, reference = evidence
    assert build_reference(features, model, manifest, "local") == reference
    verify_reference(reference, metadata)
    with pytest.raises(ValueError):
        build_reference(features.iloc[::-1], model, manifest, "local")
    with pytest.raises(ValueError):
        verify_reference(reference, {**metadata, "split_fingerprint": "changed"})
    reference["features"][FEATURE_NAMES[0]]["histogram"][0] += 1
    with pytest.raises(ValueError):
        verify_reference(reference, metadata)


def test_histogram_tails_and_smoothing():
    assert counts([-100.0, 0.0, 100.0], [0.0, np.nextafter(0.0, 1)]) == [1, 1, 1]
    assert psi([0, 100, 0], [0, 100, 0]) == 0
    assert psi([0, 100, 0], [50, 0, 50]) > 0.25
    assert holm([0.04, 0.001, 0.03]) == pytest.approx([0.06, 0.003, 0.06])
    for invalid in (float("inf"), float("nan")):
        with pytest.raises(ValueError):
            counts([invalid], [])


def test_drift_scenarios(evidence):
    features, _, model, _, reference = evidence
    policy = load_policy(Path("configs/drift.yaml"))
    labels = model.predict(features)

    def run(frame, predicted):
        return evaluate(reference, frame, predicted, policy, {}, {})

    normal = run(features, labels)
    assert normal["status"] == "NORMAL"
    shifted = features.copy()
    shifted.iloc[:, 0] += 3
    shifted.iloc[:, 1] *= 5
    report = run(shifted, labels)
    assert report["feature_status"] == "CRITICAL"
    assert report["prediction"]["severity"] == "NORMAL"
    assert report["features"][FEATURE_NAMES[1]]["ks_statistic"] >= policy.ks_effect
    assert (
        run(features, np.zeros(len(features)))["prediction"]["severity"] == "CRITICAL"
    )
    assert run(features[:99], labels[:99])["status"] == "INSUFFICIENT_DATA"
    assert evaluate(None, features, labels, policy, {}, {})["status"] == "UNAVAILABLE"
    assert report["performance_status"] == "UNAVAILABLE"


def test_policy_rejects_duplicates_and_nonfinite(tmp_path):
    source = Path("configs/drift.yaml").read_text(encoding="utf-8-sig")
    path = tmp_path / "drift.yaml"
    for contents in (source + "\npsi_warning: 0.19", source.replace("0.10", ".nan")):
        path.write_text(contents)
        with pytest.raises(ValueError):
            load_policy(path)


def test_windows_drop_partial_work_on_model_change(evidence, tmp_path):
    features, _, model, _, reference = evidence
    policy = load_policy(Path("configs/drift.yaml"))
    snapshot = SimpleNamespace(
        version="1",
        run_id="run",
        artifact_digest="digest",
        loaded_at=datetime.now(UTC),
        drift_reference=reference,
    )
    registry = CollectorRegistry()
    windows = Windows(policy, tmp_path, registry)
    rows = [
        SimpleNamespace(model_dump=lambda values=row, **_: values)
        for row in features.to_dict("records")
    ]
    labels = model.predict(features).tolist()
    try:
        windows.activate(snapshot)
        windows.collect(snapshot, rows[:8], labels[:8])
        assert registry.get_sample_value("mlguard_drift_window_observations") == 8
        successor = SimpleNamespace(**{**vars(snapshot), "version": "2"})
        windows.activate(successor)
        windows.collect(snapshot, rows, labels)
        assert registry.get_sample_value("mlguard_drift_window_observations") == 0
        windows.collect(successor, rows, labels)
    finally:
        windows.close()
    assert len(list(tmp_path.glob("*.json"))) == 1
    assert '"version": "2"' in next(tmp_path.glob("*.json")).read_text()


def test_recovery_never_rolls_back_on_drift_alone():
    policy = load_recovery(Path("configs/recovery.yaml"))
    governance = SimpleNamespace(fingerprint="current")
    for category, action in (
        ("FEATURE_DRIFT", "COLLECT_LABELS"),
        ("PREDICTION_DRIFT", "INVESTIGATE"),
        ("MLFLOW_UNAVAILABLE", "RESTORE_DEPENDENCY"),
        ("UNAUTHORIZED_ALIAS", "RECONCILE_GOVERNANCE"),
    ):
        proposal = plan(
            category,
            "2",
            policy,
            governance,
            target="1",
            evidence={"distinct_critical_windows": 2},
        )
        assert proposal["action"] == action
        assert proposal["target"] is None


def test_labelled_missing_class_and_store_authorization(tmp_path, evidence):
    from sqlite3 import IntegrityError

    from mlguard.drift.recovery import Store, compare, labelled_rows

    frame, _, _, _, _ = evidence
    cohort = tmp_path / "observations.csv"
    frame.assign(label=0).to_csv(cohort, index=False)
    rows = labelled_rows(cohort)
    assert (
        compare(None, None, None, ["1"], rows, minimum=100, source="simulation")[
            "status"
        ]
        == "UNAVAILABLE"
    )
    frame.assign(label=2).to_csv(cohort, index=False)
    with pytest.raises(ValueError):
        labelled_rows(cohort)
    store = Store(tmp_path / "incident.sqlite")
    store.prepare()
    store.append("example", "plan", {"status": "ACTION_RECOMMENDED"})
    store.append("example", "authorized", {"status": "ACTION_AUTHORIZED"})
    with pytest.raises(IntegrityError):
        store.append("example", "authorized", {"status": "ACTION_AUTHORIZED"})
    assert [event["kind"] for event in Store(store.path).history("example")] == [
        "plan",
        "authorized",
    ]


def test_expired_authorization_is_rejected_before_registry_access(tmp_path):
    from uuid import uuid4

    from mlguard.drift.recovery import Store, execute

    policy = load_recovery(Path("configs/recovery.yaml"))
    governance = SimpleNamespace(fingerprint="current")
    store = Store(tmp_path / "incident.sqlite")
    store.prepare()
    incident, plan_id = uuid4().hex, uuid4().hex
    proposal = plan("PERFORMANCE_DEGRADATION", "2", policy, governance, evidence={})
    store.append(
        incident,
        "plan",
        {
            **proposal,
            "action": "RECOMMEND_ROLLBACK",
            "plan_id": plan_id,
            "expires_at": "2000-01-01T00:00:00+00:00",
        },
    )
    with pytest.raises(ValueError, match="stale"):
        execute(
            None,
            None,
            governance,
            policy,
            store,
            incident=incident,
            plan_id=plan_id,
            actor="operator",
            reason="test",
        )
    assert len(store.history(incident)) == 1


def test_unknown_operational_incident_has_a_safe_recommendation(tmp_path, capsys):
    import json

    from mlguard.cli import main

    assert (
        main(
            [
                "recovery-plan",
                "--category",
                "MLFLOW_UNAVAILABLE",
                "--audit-db",
                str(tmp_path / "missing.sqlite"),
                "--incidents",
                str(tmp_path / "incident.sqlite"),
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["action"] == "RESTORE_DEPENDENCY"
    assert report["target"] is None


def test_detector_publication_failure_does_not_report_normal(tmp_path, evidence):
    import time

    features, _, model, _, reference = evidence
    path = tmp_path / "unwritable-destination"
    path.write_text("Not a report directory", encoding="utf-8")
    registry = CollectorRegistry()
    windows = Windows(load_policy(Path("configs/drift.yaml")), path, registry)
    snapshot = SimpleNamespace(
        version="1",
        run_id="run",
        artifact_digest="digest",
        loaded_at=datetime.now(UTC),
        drift_reference=reference,
    )
    rows = [
        SimpleNamespace(model_dump=lambda values=row, **_: values)
        for row in features.to_dict("records")
    ]
    try:
        windows.activate(snapshot)
        windows.collect(snapshot, rows, model.predict(features).tolist())
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if (
                registry.get_sample_value(
                    "mlguard_drift_evaluations_total", {"outcome": "failure"}
                )
                == 1
                and registry.get_sample_value("mlguard_drift_status") == 0
            ):
                break
            time.sleep(0.02)
        else:
            pytest.fail("Detector did not publish an unavailable failure state")
        assert not list(tmp_path.glob("*.json"))
    finally:
        windows.close()


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://api.other.svc.cluster.local:8000",
        "http://api.mlguard.svc.cluster.local:8001",
        "http://api.mlguard.svc.cluster.local:8000/",
        "http://user@api.mlguard.svc.cluster.local:8000",
        "http://api.mlguard.svc.cluster.local:8000?target=other",
    ],
)
def test_kubernetes_recovery_endpoint_is_exact(monkeypatch, endpoint):
    pytest.importorskip("mlflow")
    from mlguard.drift.commands import KUBERNETES_SERVING_URI, serving_endpoint

    monkeypatch.delenv("MLGUARD_TRUST_KUBERNETES", raising=False)
    with pytest.raises(ValueError):
        serving_endpoint(KUBERNETES_SERVING_URI)
    monkeypatch.setenv("MLGUARD_TRUST_KUBERNETES", "1")
    assert serving_endpoint(KUBERNETES_SERVING_URI) == KUBERNETES_SERVING_URI
    assert serving_endpoint("http://127.0.0.1:8000") == "http://127.0.0.1:8000"
    with pytest.raises(ValueError):
        serving_endpoint(endpoint)
