"""Public API validation and snapshot-consistent predictions."""

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from threading import Event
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


def test_metrics_separate_requests_observations_and_rejections(serving):
    client = serving.client
    row = observation()
    assert client.post("/predict", json=row).status_code == 200
    batch = {"observations": [row, row]}
    assert client.post("/predict/batch", json=batch).status_code == 200
    assert client.post("/predict", content="{").status_code == 422
    assert client.post("/predict", content="x" * 2050).status_code == 413
    assert client.get("/unknown/private-identifier").status_code == 404
    serving.loader.rev = "changed"
    assert client.post("/predict", json=row).status_code == 503
    response = client.get("/metrics")
    assert response.headers["content-type"].startswith("text/plain; version=")
    for series in (
        'mlguard_inference_requests_total{operation="single",status="200"} 1.0',
        'mlguard_inference_requests_total{operation="batch",status="200"} 1.0',
        'mlguard_inference_observations_total{operation="batch"} 2.0',
        'mlguard_inference_observations_total{operation="single"} 1.0',
        'mlguard_inference_rejections_total{operation="single",reason="invalid_json"} 1.0',
        'mlguard_inference_rejections_total{operation="single",reason="request_too_large"} 1.0',
        'mlguard_inference_rejections_total{operation="single",reason="governance_changed"} 1.0',
        'mlguard_http_requests_total{method="GET",route="unmatched",status="404"} 1.0',
        "mlguard_admission_state 0.0",
        "mlguard_cached_model 1.0",
    ):
        assert series in response.text
    assert "private-identifier" not in response.text
    assert "digest1" not in response.text


@pytest.mark.parametrize(
    ("route", "operation"), [("/predict", "single"), ("/predict/batch", "batch")]
)
@pytest.mark.parametrize(
    ("body", "status", "reason"),
    [("{", 422, "invalid_json"), ("x" * 2050, 413, "request_too_large")],
)
def test_metrics_normalize_early_rejections_with_trailing_slash(
    serving, route, operation, body, status, reason
):
    for path in (route, route + "/"):
        assert (
            serving.client.post(path, content=body, follow_redirects=False).status_code
            == status
        )
    metrics = serving.client.get("/metrics").text
    assert (
        f'mlguard_http_requests_total{{method="POST",route="{route}",status="{status}"}} 2.0'
        in metrics
    )
    assert (
        f'mlguard_inference_requests_total{{operation="{operation}",status="{status}"}} 2.0'
        in metrics
    )
    assert (
        f'mlguard_inference_rejections_total{{operation="{operation}",reason="{reason}"}} 2.0'
        in metrics
    )
    assert f'route="{route}/"' not in metrics


def test_metrics_isolate_apps_and_replace_model_identity(serving):
    assert serving.client.post("/predict", json=observation()).status_code == 200
    separate = create_app(
        Settings(refresh_interval=0), lambda _: ModelManager(Loader(), 30)
    )
    with TestClient(separate) as client:
        assert 'operation="single",status="200"} 0.0' in client.get("/metrics").text
    serving.loader.version = "2"
    assert serving.manager.refresh()
    metrics = serving.client.get("/metrics").text
    assert 'mlguard_loaded_model_info{version="2"} 1.0' in metrics
    assert 'mlguard_loaded_model_info{version="1"}' not in metrics
    assert "mlguard_refresh_interruptions_total 1.0" in metrics


def test_metrics_count_concurrent_traffic_and_failed_execution(serving, monkeypatch):
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(
                lambda _: (
                    serving.client.post("/predict", json=observation()).status_code
                ),
                range(12),
            )
        )
    assert results == [200] * 12

    def failed(_):
        raise RuntimeError("private inference details")

    monkeypatch.setattr(serving.loader.model, "predict", failed)
    assert (
        serving.client.post(
            "/predict/batch", json={"observations": [observation()]}
        ).status_code
        == 500
    )
    metrics = serving.client.get("/metrics").text
    assert 'mlguard_inference_observations_total{operation="single"} 12.0' in metrics
    assert 'mlguard_inference_observations_total{operation="batch"} 0.0' in metrics
    assert (
        'mlguard_inference_execution_failures_total{operation="batch"} 1.0' in metrics
    )
    assert 'mlguard_inference_duration_seconds_count{operation="batch"} 1.0' in metrics
    assert "private inference details" not in metrics


def test_scrape_observes_expiry_without_reading_evidence(serving, monkeypatch):
    def unexpected_read():
        pytest.fail("A metrics scrape read governance evidence")

    monkeypatch.setattr(serving.loader, "revision", unexpected_read)
    monkeypatch.setattr(
        "mlguard.serving.manager.monotonic", lambda: serving.manager._deadline + 1
    )
    result = serving.client.get("/metrics").text
    assert 'mlguard_serving_state{state="READY"} 1.0' in result
    assert "mlguard_verification_fresh 0.0" in result
    assert "mlguard_admission_state 0.0" in result
    assert 'mlguard_admission_duration_seconds_total{status="blocked"}' in result


def test_in_flight_seen_during_model_execution(serving, monkeypatch):
    entered, released = Event(), Event()
    predict = serving.loader.model.predict

    def blocked(rows):
        entered.set()
        assert released.wait(5)
        return predict(rows)

    monkeypatch.setattr(serving.loader.model, "predict", blocked)
    with ThreadPoolExecutor(max_workers=1) as pool:
        prediction = pool.submit(serving.client.post, "/predict", json=observation())
        try:
            assert entered.wait(5)
            assert (
                "mlguard_http_requests_in_flight 2.0"
                in serving.client.get("/metrics").text
            )
        finally:
            released.set()
        assert prediction.result().status_code == 200
    assert "mlguard_http_requests_in_flight 1.0" in serving.client.get("/metrics").text


def test_unexpected_http_500_is_counted_once():
    app = create_app(Settings(refresh_interval=0), lambda _: ModelManager(Loader(), 30))

    @app.get("/failure-route-private")
    def fail():
        raise ValueError("private exception")

    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.get("/failure-route-private").status_code == 500
        metrics = client.get("/metrics").text
    assert (
        'mlguard_http_requests_total{method="GET",route="unmatched",status="500"} 1.0'
        in metrics
    )
    assert "failure-route-private" not in metrics
    assert "private exception" not in metrics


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
