"""Code provenance for run artifacts: which git commit produced a result (issue 04)."""

import subprocess
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]


def code_version() -> dict:
    """{"git_commit": <sha>, "git_dirty": <bool>} of the checkout running this code.

    Values are None when git or the repository is unavailable (e.g. a source tarball);
    a dirty tree means the result is not reproducible from the commit alone.
    """
    def git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", "-C", str(_REPO), *args], capture_output=True,
                                  text=True, check=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no") if commit else None
    return {"git_commit": commit, "git_dirty": None if status is None else bool(status)}
