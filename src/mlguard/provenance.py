"""Collect best-effort Git provenance from a source checkout."""

import json
import os
import re
import subprocess
from pathlib import Path
from typing import TypedDict


class GitProvenance(TypedDict):
    git_commit_sha: str | None
    git_branch: str | None
    git_dirty: bool | None


COMMITTED_SOURCE = "verified_committed_source"
COMMITTED_EVIDENCE = Path("/app/committed-source.json")


def valid_committed_evidence(source: object, commit: object, branch: object) -> bool:
    if not isinstance(source, dict):
        return False
    return (
        source.get("method") == "git_archive_verified_v1"
        and isinstance(branch, str)
        and bool(branch.strip())
        and source.get("branch") == branch
        and source.get("commit") == commit
        and type(source.get("file_count")) is int
        and source["file_count"] > 0
        and all(
            isinstance(source.get(key), str)
            and re.fullmatch(rf"[0-9a-f]{{{size}}}", source[key]) is not None
            for key, size in (
                ("commit", 40),
                ("tree", 40),
                ("archive_sha256", 64),
                ("context_sha256", 64),
            )
        )
    )


def collect_build_provenance() -> dict[str, object]:
    """Only the committed image's fixed evidence path can establish clean source."""
    try:
        verified = json.loads(COMMITTED_EVIDENCE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        verified = None
    else:
        if not isinstance(verified, dict) or not valid_committed_evidence(
            verified, verified.get("commit"), verified.get("branch")
        ):
            raise ValueError("Malformed committed-source build evidence")
        return {
            "git_commit_sha": verified["commit"],
            "git_branch": verified["branch"],
            "git_dirty": False,
            "source_provenance": COMMITTED_SOURCE,
            "image_build": verified,
        }
    path = os.getenv("MLGUARD_BUILD_PROVENANCE")
    if not path:
        return {}
    source = json.loads(Path(path).read_text(encoding="utf-8"))
    commit, branch, dirty = (source[name] for name in ("commit", "branch", "dirty"))
    if commit and not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Invalid source commit in build metadata")
    if not isinstance(branch, str) or dirty not in ("true", "false", "unknown"):
        raise ValueError("Invalid branch or dirty status in build metadata")
    return {
        "git_commit_sha": commit or None,
        "git_branch": branch or None,
        "git_dirty": True if dirty == "true" else None,
        "source_provenance": (
            "dirty_development_build"
            if dirty == "true" and source.get("method") == "live_checkout"
            else "operator_supplied_image_build"
        ),
        "image_build": source,
    }


def _git_output(checkout: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(checkout), *args],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.rstrip("\r\n")


def collect_git_provenance(source_file: Path) -> GitProvenance:
    """Identify the editable source checkout, with unknown fields represented by null."""
    source_dir = source_file.resolve().parent.parent
    checkout = source_dir.parent
    if source_dir.name != "src" or not (checkout / ".git").exists():
        return {"git_commit_sha": None, "git_branch": None, "git_dirty": None}

    commit = _git_output(checkout, "rev-parse", "--verify", "HEAD")
    branch = _git_output(checkout, "symbolic-ref", "--quiet", "--short", "HEAD")
    status = _git_output(
        checkout,
        "status",
        "--porcelain=v1",
        "--untracked-files=normal",
        "--ignore-submodules=none",
    )
    return {
        "git_commit_sha": commit or None,
        "git_branch": branch or None,
        "git_dirty": None if status is None else bool(status),
    }
