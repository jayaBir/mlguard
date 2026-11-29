"""Exercise real Git export and the independent Docker context verifier."""

import shutil
import subprocess
from pathlib import Path

import pytest


def test_commit_export_uses_git_blobs_and_excludes_local_state(tmp_path, monkeypatch):
    if not shutil.which("git"):
        pytest.skip("Git is required for the committed export test")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from build_images import export_commit
    from verify_build_context import verify_context

    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    git("init")
    (repo / "scripts").mkdir()
    source = repo / "scripts" / "app.py"
    source.write_bytes(b"original = True\n")
    (repo / ".gitignore").write_text("*.sqlite\n", encoding="utf-8")
    (repo / ".env").write_text("EXAMPLE=exclude\n", encoding="utf-8")
    git("add", "scripts/app.py", ".gitignore", ".env")
    git(
        "-c",
        "user.email=fixture@example.invalid",
        "-c",
        "user.name=Fixture",
        "commit",
        "-m",
        "fixture",
    )
    revision = git("rev-parse", "HEAD")
    source.write_bytes(b"original = False\n")
    git("add", "scripts/app.py")
    (repo / "untracked.py").touch()
    (repo / "state.sqlite").touch()
    target = tmp_path / "export"
    target.mkdir()
    evidence = export_commit(repo, target, revision, "feature/test")
    repeat = tmp_path / "repeat-export"
    repeat.mkdir()
    assert export_commit(repo, repeat, revision, "feature/test") == evidence
    assert (target / "scripts" / "app.py").read_bytes() == b"original = True\n"
    assert not any(
        (target / name).exists()
        for name in (".git", ".env", "untracked.py", "state.sqlite")
    )
    assert evidence == verify_context(target, revision, "feature/test")
    with pytest.raises(ValueError, match="does not match"):
        verify_context(target, "0" * 40, "feature/test")
    (target / "scripts" / "app.py").write_bytes(b"changed = True\n")
    with pytest.raises(ValueError, match="does not match"):
        verify_context(target, revision, "feature/test")
