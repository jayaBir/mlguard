"""Public API validation and snapshot-consistent predictions."""

from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("httpx")
pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from mlguard.data.ingestion import FEATURE_NAMES  # noqa: E402
from mlguard.serving.app import create_app  # noqa: E402
from mlguard.serving.config import Settings  # noqa: E402
from mlguard.serving.errors import ServingError  # noqa: E402
from mlguard.serving.loader import ModelSnapshot  # noqa: E402
from mlguard.serving.manager import ModelManager, State  # noqa: E402


class Estimator:
    classes_ = np.array([1, 0])
    calls = 0

    def predict(self, features):
        assert tuple(features.columns) == FEATURE_NAMES
        self.calls += 1
        return (features.iloc[:, 0] > 0).to_numpy(dtype=int)

    def predict_proba(self, features):
        first = np.where(features.iloc[:, 0] > 0, 0.75, 0.25)
        return np.column_stack([first, 1 - first])


class Loader:
    def __init__(self):
        self.model = Estimator()
        self.rev = "a"
        self.error = None
        self.version = "1"

    def revision(self):
        return self.rev

    def load(self, previous):
        if self.error:
            raise ServingError(self.error)
        now = datetime.now(UTC)
        return ModelSnapshot(
            self.model,
            "mlguard-classifier",
            self.version,
            "logistic_regression",
            "run1",
            "digest1",
            "decision1",
            "policy1",
            "dataset1",
            "split1",
            tuple((name, "float64") for name in FEATURE_NAMES),
            now,
            now,
            self.rev,
        )


@pytest.fixture
def serving():
    loader = Loader()
    manager = ModelManager(loader, 30)
    app = create_app(
        Settings(refresh_interval=0, max_batch_size=2, max_body_bytes=2048),
        manager_factory=lambda _: manager,
    )
    with TestClient(app) as client:
        yield SimpleNamespace(client=client, loader=loader, manager=manager)
    assert manager.readiness()["state"] == State.STOPPING


def observation(value=0):
    return dict.fromkeys(reversed(FEATURE_NAMES), value)


def test_evidence_loss_blocks_inference_and_leaves_liveness_up(serving, monkeypatch):
    def unavailable():
        raise OSError("private/audit.sqlite")

    monkeypatch.setattr(serving.loader, "revision", unavailable)
    assert serving.client.get("/health").status_code == 200
    assert serving.client.get("/ready").json()["reason"] == "evidence_unavailable"
    response = serving.client.post("/predict", json=observation())
    assert response.status_code == 503
    assert "private" not in response.text
    assert serving.loader.model.calls == 0


def test_single_and_batch_preserve_contract_and_version(serving):
    client = serving.client
    response = client.post("/predict", json=observation())
    assert response.status_code == 200
    assert response.json() == {
        "predicted_class": 0,
        "label": "malignant",
        "probabilities": {"benign": 0.25, "malignant": 0.75},
        "model_version": "1",
        "request_id": response.headers["x-request-id"],
    }
    batch = client.post(
        "/predict/batch", json={"observations": [observation(1), observation()]}
    )
    assert batch.status_code == 200
    assert [row["predicted_class"] for row in batch.json()["predictions"]] == [1, 0]
    assert {row["model_version"] for row in batch.json()["predictions"]} == {"1"}
    assert {row["request_id"] for row in batch.json()["predictions"]} == {
        batch.headers["x-request-id"]
    }
    assert client.get("/model/info").json()["artifact_digest"] == "digest1"
    assert [
        item["name"] for item in client.get("/model/schema").json()["features"]
    ] == list(FEATURE_NAMES)
    assert "/predict/batch" in client.get("/openapi.json").json()["paths"]


@pytest.mark.parametrize("value", [True, False, None, "1.0", [], {}, "NaN"])
def test_invalid_values_do_not_reach_estimator(serving, value):
    response = serving.client.post(
        "/predict", json={**observation(), FEATURE_NAMES[0]: value}
    )
    assert response.status_code == 422
    assert serving.loader.model.calls == 0


@pytest.mark.parametrize("raw", ["NaN", "Infinity", "-Infinity", "1e400"])
def test_nonfinite_json_rejected(serving, raw):
    import json

    body = json.dumps(observation()).replace(
        '"mean radius": 0', f'"mean radius": {raw}'
    )
    assert (
        serving.client.post(
            "/predict", content=body, headers={"content-type": "application/json"}
        ).status_code
        == 422
    )
    assert serving.loader.model.calls == 0


def test_missing_extra_duplicates_bounds_and_batch_atomicity(serving):
    import json

    client = serving.client
    missing = observation()
    missing.pop(FEATURE_NAMES[0])
    for row in (missing, {**observation(), "unexpected": 1}):
        assert client.post("/predict", json=row).status_code == 422
    for rows in ([], [observation()] * 3, [observation(), missing]):
        assert (
            client.post("/predict/batch", json={"observations": rows}).status_code
            == 422
        )
    repeated = json.dumps(observation())[:-1] + ', "mean radius": 2}'
    assert client.post("/predict", content=repeated).status_code == 422
    assert client.post("/predict", content=b"x" * 2049).status_code == 413
    assert serving.loader.model.calls == 0


def test_liveness_and_sanitized_errors(serving, monkeypatch):
    def broken(_):
        raise RuntimeError("secret C:/internal/model.skops")

    monkeypatch.setattr(serving.loader.model, "predict", broken)
    response = serving.client.post("/predict", json=observation())
    assert response.status_code == 500
    assert response.json()["error"] == "inference_failed"
    assert "secret" not in response.text
    serving.loader.error = "registry_unavailable"
    assert not serving.manager.refresh()
    assert serving.client.get("/health").status_code == 200
    assert serving.client.get("/ready").status_code == 503
    assert serving.client.get("/model/info").status_code == 503
    assert serving.client.post("/predict", json=observation()).status_code == 503


@pytest.mark.parametrize(
    "uri",
    [
        "http://example.com:5000",
        "http://user@localhost:5000",
        "file://localhost",
        "http://127.0.0.1:5000/path",
        "http://localhost:5000?foo=bar",
        "http://mlflow:5000",
    ],
)
def test_reject_untrusted_endpoint(uri):
    with pytest.raises(ValueError):
        Settings(tracking_uri=uri)
    assert Settings(tracking_uri="http://mlflow:5000", allow_compose=True).allow_compose
