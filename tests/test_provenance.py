"""Git provenance is tied to the source checkout and can be partially unavailable."""

import json
import subprocess
from pathlib import Path

import pytest

from mlguard.provenance import collect_build_provenance, collect_git_provenance


@pytest.mark.parametrize(
    "case", ["valid", "missing", "bad_digest", "bad_json", "operator"]
)
def test_committed_image_evidence(tmp_path, monkeypatch, case):
    from mlguard.provenance import COMMITTED_SOURCE

    path = tmp_path / "committed-source.json"
    monkeypatch.setattr("mlguard.provenance.COMMITTED_EVIDENCE", path)
    monkeypatch.delenv("MLGUARD_BUILD_PROVENANCE", raising=False)
    evidence = {
        "method": "git_archive_verified_v1",
        "commit": "a" * 40,
        "branch": "review",
        "tree": "b" * 40,
        "file_count": 1,
        "archive_sha256": "c" * 64,
        "context_sha256": "d" * 64,
    }
    if case == "missing":
        assert collect_build_provenance() == {}
    elif case == "operator":
        operator = tmp_path / "operator.json"
        operator.write_text(
            json.dumps({**evidence, "dirty": "false"}), encoding="utf-8"
        )
        monkeypatch.setenv("MLGUARD_BUILD_PROVENANCE", str(operator))
        assert collect_build_provenance()["git_dirty"] is None
    elif case == "valid":
        path.write_text(json.dumps(evidence), encoding="utf-8")
        result = collect_build_provenance()
        assert result["git_commit_sha"] == evidence["commit"]
        assert result["git_dirty"] is False
        assert result["source_provenance"] == COMMITTED_SOURCE
    else:
        path.write_text(
            "{"
            if case == "bad_json"
            else json.dumps({**evidence, "context_sha256": "bad"}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            collect_build_provenance()


def test_development_image_is_dirty(tmp_path, monkeypatch):
    path = tmp_path / "build.json"
    path.write_text(
        json.dumps(
            {
                "commit": "a" * 40,
                "branch": "review",
                "dirty": "true",
                "method": "live_checkout",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("MLGUARD_BUILD_PROVENANCE", str(path))
    result = collect_build_provenance()
    assert result["source_provenance"] == "dirty_development_build"
    assert result["git_dirty"] is True


@pytest.mark.parametrize(
    "dirty, expected", [("unknown", None), ("false", None), ("true", True)]
)
def test_build_provenance_cannot_attest_clean_status(
    tmp_path, monkeypatch, dirty, expected
):
    source = tmp_path / "build.json"
    source.write_text(
        json.dumps(
            {
                "commit": "a" * 40,
                "branch": "demo",
                "dirty": dirty,
                "version": "0.1.0",
                "created": "2026-01-01T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("MLGUARD_BUILD_PROVENANCE", str(source))
    result = collect_build_provenance()
    assert result["git_commit_sha"] == "a" * 40
    assert result["git_dirty"] is expected
    assert result["source_provenance"] == "operator_supplied_image_build"


@pytest.mark.parametrize(
    ("branch", "status", "dirty"),
    [
        ("feature/foundation", "", False),
        ("feature/foundation", "?? new.py", True),
        ("feature/foundation", " M edited.py", True),
        (None, "", False),
        ("feature/foundation", None, None),
    ],
)
def test_checkout_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    branch: str | None,
    status: str | None,
    dirty: bool | None,
) -> None:
    (tmp_path / ".git").touch()
    sha = "c" * 40
    values = {"rev-parse": sha, "symbolic-ref": branch, "status": status}

    def git(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        assert args[:4] == ["git", "--no-optional-locks", "-C", str(tmp_path)]
        assert kwargs["check"] is True
        value = values[args[4]]
        if value is None:
            raise subprocess.CalledProcessError(1, args)
        return subprocess.CompletedProcess(args, 0, value + "\n")

    monkeypatch.setattr("mlguard.provenance.subprocess.run", git)
    assert collect_git_provenance(tmp_path / "src/mlguard/pipeline.py") == {
        "git_commit_sha": sha,
        "git_branch": branch,
        "git_dirty": dirty,
    }


@pytest.mark.parametrize(
    "error", [FileNotFoundError, PermissionError, subprocess.TimeoutExpired]
)
def test_git_lookup_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: type[Exception],
) -> None:
    (tmp_path / ".git").mkdir()

    def git(args: list[str], **kwargs: object) -> None:
        if error is subprocess.TimeoutExpired:
            raise subprocess.TimeoutExpired(args, 5)
        raise error()

    monkeypatch.setattr("mlguard.provenance.subprocess.run", git)
    assert collect_git_provenance(tmp_path / "src/mlguard/pipeline.py") == {
        "git_commit_sha": None,
        "git_branch": None,
        "git_dirty": None,
    }


def test_non_checkout_install_ignores_current_repository(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / ".git").mkdir()
    monkeypatch.chdir(tmp_path)
    source = tmp_path / ".venv/site-packages/mlguard/pipeline.py"
    assert collect_git_provenance(source) == {
        "git_commit_sha": None,
        "git_branch": None,
        "git_dirty": None,
    }
