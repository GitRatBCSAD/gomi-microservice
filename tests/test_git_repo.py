"""Tests for app/ml/git_repo.py against real temporary repositories."""
import os
import subprocess
from datetime import datetime, timedelta, timezone

import pytest

from app.ml.git_extractor import get_git_stats
from app.ml.git_repo import checkout_as_of, clone_window, current_branch, head_sha

NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)


def _run(repo, *args, when=None):
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull}
    if when:
        env |= {"GIT_AUTHOR_DATE": when.isoformat(), "GIT_COMMITTER_DATE": when.isoformat()}
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        check=True, capture_output=True, text=True, env=env,
    ).stdout.strip()


@pytest.fixture
def make_repo(tmp_path):
    def make(commits):
        repo = tmp_path / "origin"
        repo.mkdir()
        _run(repo, "init", "-q", "-b", "main")
        shas = []
        for days_ago, files in commits:
            for name in files:
                with open(repo / name, "a") as f:
                    f.write(f"line {days_ago}\n")
            _run(repo, "add", ".")
            _run(repo, "commit", "-q", "-m", f"change {days_ago}", when=NOW - timedelta(days=days_ago))
            shas.append(_run(repo, "rev-parse", "HEAD"))
        dest = tmp_path / "clone"
        dest.mkdir()
        return f"file://{repo}", str(dest), shas

    return make


def _counts(stats):
    return {path: entry["nf"] for path, entry in stats.items()}


def test_oldest_commit_in_window_only_counts_files_it_changed(make_repo):
    url, dest, _ = make_repo([(300, ["a.py", "b.py", "c.py"]), (100, ["a.py"]), (10, ["b.py"])])
    clone_window(url, dest, NOW)
    assert _counts(get_git_stats(dest, window_end=NOW)) == {"a.py": 1, "b.py": 1}


def test_first_commit_of_a_young_repository_still_counts(make_repo):
    url, dest, _ = make_repo([(50, ["a.py", "b.py"]), (10, ["a.py"])])
    clone_window(url, dest, NOW)
    assert _counts(get_git_stats(dest, window_end=NOW)) == {"a.py": 2, "b.py": 1}


def test_recent_work_merged_into_an_old_branch_is_kept(make_repo, tmp_path):
    url, dest, _ = make_repo([(400, ["a.py", "b.py"]), (300, ["a.py"])])
    origin = tmp_path / "origin"
    _run(origin, "checkout", "-q", "-b", "feature")
    for days_ago in (100, 50):
        (origin / "b.py").write_text(f"line {days_ago}\n")
        _run(origin, "commit", "-qam", "work", when=NOW - timedelta(days=days_ago))
    _run(origin, "checkout", "-q", "main")
    _run(origin, "merge", "-q", "--no-ff", "-m", "merge", "feature", when=NOW - timedelta(days=20))
    clone_window(url, dest, NOW)
    assert _counts(get_git_stats(dest, window_end=NOW)) == {"b.py": 2}


def test_as_of_a_quiet_period_before_recent_work(make_repo):
    url, dest, shas = make_repo([(900, ["a.py"]), (800, ["a.py"]), (10, ["a.py"])])
    window_end = NOW - timedelta(days=300)
    clone_window(url, dest, window_end)
    checkout_as_of(dest, window_end)
    assert head_sha(dest) == shas[1]


def test_quiet_repository_clones_with_no_window_commits(make_repo):
    url, dest, shas = make_repo([(400, ["a.py"])])
    clone_window(url, dest, NOW)
    assert head_sha(dest) == shas[0]
    assert get_git_stats(dest, window_end=NOW) == {}


def test_as_of_uses_the_past_commit_and_window(make_repo):
    url, dest, shas = make_repo(
        [(500, ["a.py", "b.py"]), (300, ["a.py"]), (190, ["b.py"]), (10, ["a.py", "new.py"])]
    )
    end = NOW - timedelta(days=180)
    clone_window(url, dest, end)
    assert current_branch(dest) == "main"
    checkout_as_of(dest, end)
    assert head_sha(dest) == shas[2]
    assert not os.path.exists(os.path.join(dest, "new.py"))
    assert _counts(get_git_stats(dest, window_end=end)) == {"a.py": 1, "b.py": 1}


def test_as_of_with_an_empty_past_window_uses_the_last_older_commit(make_repo):
    url, dest, shas = make_repo([(500, ["a.py"]), (10, ["a.py"])])
    end = NOW - timedelta(days=180)
    clone_window(url, dest, end)
    checkout_as_of(dest, end)
    assert head_sha(dest) == shas[0]
    assert get_git_stats(dest, window_end=end) == {}


def test_as_of_before_the_first_commit_is_a_clear_error(make_repo):
    url, dest, _ = make_repo([(10, ["a.py"])])
    end = NOW - timedelta(days=180)
    clone_window(url, dest, end)
    with pytest.raises(ValueError, match="no commits on or before 2026-06-04"):
        checkout_as_of(dest, end)
