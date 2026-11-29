"""Candidate boundaries and independent governance checks."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mlguard.config import ConfigError, load_config
from mlguard.data.cohort import development_split
from mlguard.governance import gates
from mlguard.governance.policy import load_policy
from mlguard.models.training import train_model

POLICY_PATH = Path(__file__).resolve().parents[1] / "configs" / "governance.yaml"


def test_policy_is_strict_and_fingerprinted(tmp_path):
    policy = load_policy(POLICY_PATH)
    assert policy.fingerprint == load_policy(POLICY_PATH).fingerprint
    original = POLICY_PATH.read_text(encoding="utf-8")
    edited = tmp_path / "policy.yaml"
    for invalid in (
        original.replace("accuracy: 0.90", "accuracy: .nan"),
        original.replace("accuracy: 0.90", "accuracy: true"),
        original.replace("accuracy: 0.90", "accuracy: 1.9"),
        original.replace("split_fingerprint, protocol", "protocol"),
        original.replace("  allow_bootstrap: true", "  allow_bootstrap: 1"),
    ):
        edited.write_text(invalid, encoding="utf-8")
        with pytest.raises(ConfigError):
            load_policy(edited)
    edited.write_text(
        original.replace('version: "1.0"', 'version: "1.1"'), encoding="utf-8"
    )
    assert load_policy(edited).fingerprint != policy.fingerprint


def test_deterministic_development_split_and_no_preprocessing_leakage(dataset, config):
    kwargs = {
        "ratio": config.test_size,
        "seed": config.random_seed,
        "dataset_fingerprint": dataset.metadata["fingerprint"],
    }
    split, manifest = development_split(dataset.features, dataset.target, **kwargs)
    _, same = development_split(dataset.features, dataset.target, **kwargs)
    assert same == manifest
    assert set(manifest["training_rows"]).isdisjoint(manifest["validation_rows"])
    assert manifest["independent_test"] == "pending"
    model = train_model(
        split.train_features,
        split.train_target,
        config=config.model,
        seed=config.random_seed,
    )
    np.testing.assert_allclose(
        model.named_steps["scaler"].mean_, split.train_features.mean()
    )
    assert not np.allclose(model.named_steps["scaler"].mean_, dataset.features.mean())
    duplicated = dataset.features.copy()
    duplicated.iloc[1] = duplicated.iloc[0]
    with pytest.raises(ValueError, match="unique row IDs and feature vectors"):
        development_split(duplicated, dataset.target, **kwargs)


@pytest.mark.parametrize("filename", ["random-forest", "dummy"])
def test_candidate_determinism(filename, dataset):
    config = load_config(POLICY_PATH.parent / "candidates" / f"{filename}.yaml")
    split, _ = development_split(
        dataset.features,
        dataset.target,
        ratio=config.test_size,
        seed=config.random_seed,
        dataset_fingerprint=dataset.metadata["fingerprint"],
    )
    models = [
        train_model(
            split.train_features,
            split.train_target,
            config=config.model,
            seed=config.random_seed,
        )
        for _ in range(2)
    ]
    transform = models[0].named_steps["scaler"]
    np.testing.assert_array_equal(
        transform.transform(split.test_features), split.test_features
    )
    assert list(models[0].feature_names_in_) == split.train_features.columns.tolist()
    np.testing.assert_array_equal(
        models[0].predict_proba(split.test_features),
        models[1].predict_proba(split.test_features),
    )


@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), -0.1, 1.1, 0.1])
def test_absolute_performance_rejects_bad_metrics(value):
    policy = load_policy(POLICY_PATH)
    minimum = policy.settings["minimum"]
    assert gates.absolute(minimum, policy).status == "PASS"
    observed = {**minimum, "recall": value}
    assert gates.absolute(observed, policy).status == "FAIL"


def test_comparison_and_provenance_policy():
    policy = load_policy(POLICY_PATH)
    minimum = policy.settings["minimum"]
    context = {
        "protocol": "development-v1",
        "positive_label": 0,
        "dataset_fingerprint": "data",
        "split_fingerprint": "split",
    }
    assert gates.comparison(minimum, None, context, None, policy).status == "PASS"
    assert gates.comparison(minimum, minimum, context, context, policy).status == "PASS"
    assert (
        gates.comparison(
            {**minimum, "recall": 0.90},
            {**minimum, "recall": 0.92},
            context,
            context,
            policy,
        ).status
        == "PASS"
    )
    assert (
        gates.comparison(
            {**minimum, "recall": 0.899999},
            {**minimum, "recall": 0.92},
            context,
            context,
            policy,
        ).status
        == "FAIL"
    )
    assert (
        gates.comparison(
            {**minimum, "recall": float("nan")}, minimum, context, context, policy
        ).status
        == "FAIL"
    )
    ahead = {**minimum, "recall": 0.99}
    assert gates.comparison(minimum, ahead, context, context, policy).status == "FAIL"
    for name in ("dataset_fingerprint", "split_fingerprint"):
        assert (
            gates.comparison(
                minimum, minimum, context, {**context, name: "other"}, policy
            ).status
            == "FAIL"
        )
    no_bootstrap = replace(
        policy,
        settings={**policy.settings, "initial_champion": {"allow_bootstrap": False}},
    )
    assert gates.comparison(minimum, None, context, None, no_bootstrap).status == "FAIL"
    assert gates.provenance({}, {}, policy).status == "FAIL"
    strict = replace(
        policy,
        settings={
            **policy.settings,
            "provenance": {**policy.settings["provenance"], "allow_dirty": False},
        },
    )
    observed = {
        name: "example" for name in policy.settings["provenance"]["required_fields"]
    }
    observed.update(
        git_commit_sha="a" * 40,
        git_dirty=True,
        training_timestamp_utc="2026-01-01T00:00:00+00:00",
    )
    assert gates.provenance(observed, {}, policy).status == "PASS"
    assert gates.provenance(observed, {}, strict).status == "FAIL"
    assert (
        gates.provenance({**observed, "git_dirty": None}, {}, policy).status == "FAIL"
    )
    assert (
        gates.provenance(
            {**observed, "git_dirty": False, "image_build": {"dirty": "false"}},
            {},
            policy,
        ).status
        == "FAIL"
    )
    clean = {
        **observed,
        "git_dirty": False,
        "source_provenance": "verified_committed_source",
    }
    assert gates.provenance(clean, {}, policy).status == "FAIL"
    clean["image_build"] = {
        "method": "git_archive_verified_v1",
        "commit": "a" * 40,
        "branch": "example",
        "tree": "b" * 40,
        "archive_sha256": "c" * 64,
        "context_sha256": "d" * 64,
        "file_count": 42,
    }
    assert gates.provenance(clean, {}, strict).status == "PASS"


def test_schema_mismatch_fails():
    policy = load_policy(POLICY_PATH)
    observed = dict.fromkeys(policy.settings["schema"]["required_checks"], True)
    dataset = {"target_labels": {"0": "malignant", "1": "benign"}}
    assert gates.schema_check(observed, dataset, policy).status == "PASS"
    assert (
        gates.schema_check({**observed, "signature": False}, dataset, policy).status
        == "FAIL"
    )
