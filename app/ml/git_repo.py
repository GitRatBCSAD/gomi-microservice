import subprocess
import tempfile
from datetime import datetime, timedelta

from .constants import DEFAULT_WINDOW_DAYS


def git_date(value: datetime) -> str:
    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], check=True, capture_output=True, text=True, errors="replace"
    ).stdout.strip()


def _window_depth(repo_path: str, since: datetime, window_end: datetime) -> int:
    """The clone depth that holds every commit in the window along with its parents."""
    as_of = _git("-C", repo_path, "rev-list", "-1", "--first-parent",
                 f"--before={git_date(window_end)}", "HEAD")
    log = _git("-C", repo_path, "log", "--format=%H %ct %P", "HEAD")
    commits = {sha: (int(date), parents) for sha, date, *parents in map(str.split, log.splitlines())}

    deepest = 0
    level = {_git("-C", repo_path, "rev-parse", "HEAD")}
    seen = set(level)
    distance = 0
    while level:
        if any(sha == as_of or commits[sha][0] >= since.timestamp() for sha in level):
            deepest = distance
        level = {parent for sha in level for parent in commits[sha][1]} - seen
        seen |= level
        distance += 1
    # Depth counts from 1, and one more level keeps the parents. Without them git log
    # reports every file in the repository as added by the oldest commits.
    return deepest + 2


def clone_window(
    clone_url: str, dest: str, window_end: datetime, branch: str | None = None
) -> None:
    """Clones the history needed to analyze the window ending at window_end."""
    source = ["--single-branch", *(["--branch", branch] if branch else []), clone_url]
    since = window_end - timedelta(days=DEFAULT_WINDOW_DAYS)
    # --shallow-since would be simpler, but it cuts at any merge with a parent older than
    # the cutoff and so drops recent work from the merged branch.
    with tempfile.TemporaryDirectory() as graph:
        _git("clone", "--bare", "--filter=tree:0", *source, graph)
        depth = _window_depth(graph, since, window_end)
    _git("clone", f"--depth={depth}", *source, dest)


def current_branch(repo_path: str) -> str:
    return _git("-C", repo_path, "rev-parse", "--abbrev-ref", "HEAD")


def head_sha(repo_path: str) -> str:
    return _git("-C", repo_path, "rev-parse", "HEAD")


def checkout_as_of(repo_path: str, window_end: datetime) -> None:
    """Checks out the branch as it was at window_end."""
    sha = _git(
        "-C", repo_path, "rev-list", "-1", "--first-parent",
        f"--before={git_date(window_end)}", "HEAD",
    )
    if not sha:
        raise ValueError(
            f"This repository has no commits on or before {window_end:%Y-%m-%d}."
        )
    _git("-C", repo_path, "checkout", "--quiet", "--detach", sha)
