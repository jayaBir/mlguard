"""Refresh failures, expiration and concurrent snapshot acquisition."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

pytest.importorskip("httpx")

from test_serving import Loader, observation  # noqa: E402

from mlguard.serving.errors import ServingError  # noqa: E402
from mlguard.serving.inference import predict  # noqa: E402
from mlguard.serving.manager import ModelManager, State  # noqa: E402
from mlguard.serving.schemas import Observation  # noqa: E402


def test_refresh_rollback_governance_and_stopping():
    loader = Loader()
    manager = ModelManager(loader, 30)
    assert manager.readiness()["state"] == State.STARTING
    assert manager.refresh()
    first = manager.acquire()
    loader.rev = "pending"
    with pytest.raises(ServingError, match="governance_changed"):
        manager.acquire()
    loader.error = "pending_intent"
    assert not manager.refresh()
    assert manager.readiness()["reason"] == "pending_intent"
    loader.error, loader.rev, loader.version = None, "promoted", "2"
    assert manager.refresh()
    assert manager.acquire().version == "2"
    loader.rev, loader.version = "rollback", "1"
    assert manager.refresh()
    assert manager.acquire().version == first.version
    manager.stop()
    assert not manager.refresh()
    assert manager.readiness()["state"] == State.STOPPING


def test_verification_expires(monkeypatch):
    timer = [10.0]
    monkeypatch.setattr("mlguard.serving.manager.monotonic", lambda: timer[0])
    manager = ModelManager(Loader(), 2)
    assert manager.refresh()
    timer[0] = 12.0
    assert manager.readiness()["reason"] == "verification_expired"


def test_inflight_inference_retains_its_snapshot_across_switch():
    loader = Loader()
    manager = ModelManager(loader, 30)
    assert manager.refresh()
    acquired, proceed = Event(), Event()
    row = Observation.model_validate(observation())

    def inflight():
        snapshot = manager.acquire()
        acquired.set()
        assert proceed.wait(timeout=5)
        return predict(snapshot, [row, row], "old")

    with ThreadPoolExecutor(max_workers=2) as pool:
        old = pool.submit(inflight)
        assert acquired.wait(timeout=5)
        try:
            loader.rev, loader.version = "second", "2"
            assert manager.refresh()
            new = predict(manager.acquire(), [row], "new")
        finally:
            proceed.set()
        assert new[0].model_version == "2"
        assert {item.model_version for item in old.result()} == {"1"}


@pytest.mark.parametrize("interruption", ["revision", "shutdown"])
def test_refresh_cannot_publish_after_interruption(monkeypatch, interruption):
    loader = Loader()
    manager = ModelManager(loader, 30)
    assert manager.refresh()
    admitted = manager.acquire()
    started, release = Event(), Event()
    original = loader.load

    def blocked(previous):
        candidate = original(previous)
        started.set()
        assert release.wait(5)
        return candidate

    monkeypatch.setattr(loader, "load", blocked)
    loader.version = "2"
    with ThreadPoolExecutor(max_workers=1) as pool:
        attempt = pool.submit(manager.refresh)
        try:
            assert started.wait(5)
            assert not manager.refresh()
            assert manager.readiness()["state"] == State.REFRESHING
            if interruption == "revision":
                loader.rev = "new-intent"
            else:
                manager.stop()
        finally:
            release.set()
        assert not attempt.result(timeout=5)
    expected = "governance_changed" if interruption == "revision" else "stopping"
    assert manager.readiness()["reason"] == expected
    row = Observation.model_validate(observation())
    assert predict(admitted, [row, row], "admitted")[1].model_version == "1"


def test_slow_final_revision_check_cannot_reset_freshness(monkeypatch):
    timer = [10.0]
    monkeypatch.setattr("mlguard.serving.manager.monotonic", lambda: timer[0])
    loader = Loader()
    manager = ModelManager(loader, 2)

    def slow_revision():
        timer[0] += 3
        return loader.rev

    monkeypatch.setattr(loader, "revision", slow_revision)
    assert not manager.refresh()
    assert manager.readiness()["reason"] == "verification_expired"
