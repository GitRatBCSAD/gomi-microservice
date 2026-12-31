import os
import shutil
import subprocess
from datetime import datetime, timedelta

from .constants import DEFAULT_WINDOW_DAYS


def git_date(value: datetime) -> str:
    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], check=True, capture_output=True, text=True, errors="replace"
    ).stdout.strip()


def clone_window(
    clone_url: str, dest: str, window_end: datetime, branch: str | None = None
) -> None:
    """Clones the history needed to analyze the window ending at window_end."""
    since = git_date(window_end - timedelta(days=DEFAULT_WINDOW_DAYS))
    target = ["--single-branch", *(["--branch", branch] if branch else []), clone_url, dest]
    try:
        _git("clone", f"--shallow-since={since}", *target)
    except subprocess.CalledProcessError as e:
        # Raised when no commit is newer than the cutoff; the wording depends on the host.
        if "shallow info" not in e.stderr and "shallow requests" not in e.stderr:
            raise
        for entry in os.scandir(dest):
            if entry.is_dir(follow_symlinks=False):
                shutil.rmtree(entry.path)
            else:
                os.remove(entry.path)
        _git("clone", *target)

    # The oldest commits of a shallow clone have no parents, so git log reports every file
    # in the repository as added by them. Fetching their parents restores the real diffs.
    if _git("-C", dest, "rev-parse", "--is-shallow-repository") == "true":
        _git("-C", dest, "fetch", "--deepen=1", "origin")


def current_branch(repo_path: str) -> str:
    return _git("-C", repo_path, "rev-parse", "--abbrev-ref", "HEAD")


def head_sha(repo_path: str) -> str:
    return _git("-C", repo_path, "rev-parse", "HEAD")
