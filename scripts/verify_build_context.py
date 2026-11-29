"""Verify the Docker-visible files against the committed-source export manifest."""

import hashlib
import json
import sys
from pathlib import Path

MANIFEST = ".mlguard-source.json"
METHOD = "git_archive_verified_v1"


def context_digest(files: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def verify_context(root: Path, commit: str, branch: str) -> dict:
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    evidence = manifest["evidence"]
    files = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
        and path.relative_to(root).as_posix()
        not in {MANIFEST, "Dockerfile", ".dockerignore"}
    }
    if (
        files != manifest["files"]
        or evidence["method"] != METHOD
        or evidence["commit"] != commit
        or evidence["branch"] != branch
        or evidence["file_count"] != len(files)
        or evidence["context_sha256"] != context_digest(files)
    ):
        raise ValueError("Docker context does not match the committed-source manifest")
    return evidence


if __name__ == "__main__":
    root, output, commit, branch = sys.argv[1:]
    Path(output).write_text(
        json.dumps(verify_context(Path(root), commit, branch), sort_keys=True),
        encoding="utf-8",
    )
