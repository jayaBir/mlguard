"""SHA-256 checks for serialized model bytes without deserializing them."""

from hashlib import file_digest
from hmac import compare_digest
from pathlib import Path


def model_sha256(path: Path) -> str:
    """Return the lowercase SHA-256 hex digest of a readable model file."""
    with path.open("rb") as model_file:
        return file_digest(model_file, "sha256").hexdigest()


def verify_model_integrity(path: Path, expected_sha256: str) -> bool:
    """Compare against a trusted digest without loading the Joblib model."""
    if len(expected_sha256) != 64 or any(
        c not in "0123456789abcdef" for c in expected_sha256
    ):
        return False
    return compare_digest(model_sha256(path), expected_sha256)
