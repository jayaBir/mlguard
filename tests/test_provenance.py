"""Git provenance is tied to the source checkout and can be partially unavailable."""

import subprocess
from pathlib import Path

import pytest

from mlguard.provenance import collect_git_provenance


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
