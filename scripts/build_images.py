"""Build an image from an exact Git commit or an explicitly live checkout."""

import argparse
import hashlib
import io
import json
import os
import subprocess
import tarfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from verify_build_context import MANIFEST, METHOD, context_digest


def git(*args: str, root: Path | None = None) -> str:
    return subprocess.check_output(["git", *args], cwd=root, encoding="utf-8").strip()


def source_state() -> tuple[str, str, str]:
    return (
        git("rev-parse", "--verify", "HEAD"),
        git("branch", "--show-current"),
        git(
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
            "--ignore-submodules=none",
        ),
    )


def image_dirty(status: str) -> str:
    # Git status cannot prove the contents of a live Docker context (ignored
    # files, index flags, and edits during the context transfer).
    return "true" if status else "unknown"


def export_commit(root: Path, destination: Path, commit: str, branch: str) -> dict:
    """Verify the archive against Git blobs and materialize only Docker inputs."""
    tree = git("rev-parse", f"{commit}^{{tree}}", root=root)
    entries = {}
    for record in git("ls-tree", "-rz", commit, root=root).split("\0"):
        if record:
            entry, path = record.split("\t", 1)
            entries[path] = entry.split()
    archive = subprocess.check_output(
        [
            "git",
            "-c",
            "core.autocrlf=false",
            "-c",
            "core.eol=lf",
            "archive",
            "--format=tar",
            commit,
        ],
        cwd=root,
    )
    expected = {}
    for name, entry in entries.items():
        path = PurePosixPath(name)
        if path.is_absolute() or any(
            not part or part.startswith(".") or "\\" in part or ":" in part
            for part in path.parts
        ):
            if name != ".dockerignore":
                continue
        if (
            name
            in {"Dockerfile", ".dockerignore", "README.md", "LICENSE", "pyproject.toml"}
            or (
                len(path.parts) == 1
                and name.startswith("constraints")
                and path.suffix == ".txt"
            )
            or (
                len(path.parts) > 1
                and path.parts[0] in {"src", "scripts", "tests", "configs"}
                and path.suffix == (".yaml" if path.parts[0] == "configs" else ".py")
            )
        ):
            if entry[:2] not in (["100644", "blob"], ["100755", "blob"]):
                raise ValueError(f"Unsupported Docker input: {name}")
            expected[name] = entry[2]
    hashes = {}
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as exported:
        if exported.pax_headers.get("comment") != commit:
            raise ValueError("Archive commit does not match the requested revision")
        for name, blob in expected.items():
            item = exported.getmember(name)
            if not item.isfile():
                raise ValueError(f"Non-regular archive input: {name}")
            with exported.extractfile(item) as stream:
                data = stream.read()
            if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != blob:
                raise ValueError(
                    f"Archive bytes differ from committed Git blob: {name}"
                )
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            if name not in {"Dockerfile", ".dockerignore"}:
                hashes[name] = hashlib.sha256(data).hexdigest()
    evidence = {
        "method": METHOD,
        "commit": commit,
        "branch": branch,
        "tree": tree,
        "archive_sha256": hashlib.sha256(archive).hexdigest(),
        "context_sha256": context_digest(hashes),
        "file_count": len(hashes),
    }
    (destination / MANIFEST).write_text(
        json.dumps({"evidence": evidence, "files": hashes}, sort_keys=True),
        encoding="utf-8",
    )
    return evidence


def build_image(
    image: str, *, revision: str = "HEAD", development: bool = False
) -> None:
    sha, branch, status = source_state()
    if not development:
        sha = git("rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}")
        if sha != git("rev-parse", "HEAD"):
            branch = f"commit/{sha[:12]}"
        branch = branch or f"commit/{sha[:12]}"
    args = {
        "SOURCE_COMMIT": sha,
        "SOURCE_BRANCH": branch,
        "SOURCE_DIRTY": image_dirty(status) if development else "unknown",
        "IMAGE_CREATED": datetime.now(UTC).isoformat(),
    }
    if development:
        args["SOURCE_METHOD"] = "live_checkout"
    command = [
        "docker",
        "build",
        "--target",
        "final" if development else "committed",
        "--tag",
        image,
    ]
    for key, value in args.items():
        command.extend(["--build-arg", f"{key}={value}"])
    if development:
        subprocess.run([*command, "."], check=True)
        return
    with TemporaryDirectory(prefix="mlguard-source-") as directory:
        destination = Path(directory)
        export_commit(Path.cwd(), destination, sha, branch)
        subprocess.run([*command, str(destination)], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image", default=os.getenv("MLGUARD_IMAGE", "mlguard-local:phase3")
    )
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    if args.development and args.revision != "HEAD":
        parser.error("--development uses the live checkout")
    build_image(args.image, revision=args.revision, development=args.development)


if __name__ == "__main__":
    main()
