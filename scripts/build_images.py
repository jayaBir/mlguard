"""Build Compose images with source metadata from the local checkout."""

import os
import subprocess
from datetime import UTC, datetime


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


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


def main() -> None:
    sha, branch, status = source_state()
    env = {
        **os.environ,
        "SOURCE_COMMIT": sha,
        "SOURCE_BRANCH": branch,
        "SOURCE_DIRTY": image_dirty(status),
        "IMAGE_CREATED": datetime.now(UTC).isoformat(),
    }
    subprocess.run(["docker", "compose", "build", "mlflow"], env=env, check=True)
    if (sha, branch, status) != source_state():
        raise SystemExit(
            "The source checkout changed during the build; rebuild before use."
        )


if __name__ == "__main__":
    main()
