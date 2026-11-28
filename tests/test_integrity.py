"""Streaming digests detect changes without interpreting serialized bytes."""

import hashlib
from pathlib import Path

from mlguard.integrity import model_sha256, verify_model_integrity


def test_model_integrity_detects_corruption(tmp_path: Path) -> None:
    path = tmp_path / "model.joblib"
    original = b"example bytes"
    expected = hashlib.sha256(original).hexdigest()
    path.write_bytes(original)
    assert model_sha256(path) == expected
    assert verify_model_integrity(path, expected)
    assert not verify_model_integrity(path, "invalid")
    path.write_bytes(original + b"corruption")
    assert not verify_model_integrity(path, expected)
