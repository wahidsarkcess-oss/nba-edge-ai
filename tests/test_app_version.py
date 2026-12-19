"""The deployed-commit caption on System Status, read from synthetic .git directories (no network, no real repo)."""

import subprocess
from datetime import UTC, datetime

import pytest

from nba_edge import app_version as V

SHA = "0123456789abcdef0123456789abcdef01234567"
OTHER = "fedcba9876543210fedcba9876543210fedcba98"


def _git(tmp_path, head, refs=None, packed=None):
    g = tmp_path / ".git"
    g.mkdir()
    (g / "HEAD").write_text(head + "\n")
    for ref, sha in (refs or {}).items():
        (g / ref).parent.mkdir(parents=True, exist_ok=True)
        (g / ref).write_text(sha + "\n")
    if packed:
        (g / "packed-refs").write_text("# pack-refs with: peeled fully-peeled sorted\n" +
                                       "".join(f"{sha} {ref}\n" for ref, sha in packed.items()))
    return tmp_path


@pytest.fixture(autouse=True)
def _no_git_binary(monkeypatch):
    # the commit date normally comes from a local `git log`; synthetic repos have no objects, so it is stubbed
    monkeypatch.setattr(V, "_commit_time", lambda root, sha: datetime(2026, 12, 19, 15, 5, tzinfo=UTC))


def test_a_branch_checkout_shows_the_short_sha_branch_and_date(tmp_path):
    d = V.deployed(_git(tmp_path, "ref: refs/heads/main", refs={"refs/heads/main": SHA}))
    assert (d.sha, d.short, d.branch) == (SHA, "0123456", "main")
    assert d.caption() == "Deployed commit: 0123456 on main · committed 19 Dec 2026 15:05 UTC"


def test_a_packed_ref_is_read_when_there_is_no_loose_ref(tmp_path):
    d = V.deployed(_git(tmp_path, "ref: refs/heads/main", packed={"refs/heads/other": OTHER, "refs/heads/main": SHA}))
    assert d.sha == SHA and d.branch == "main"


def test_a_loose_ref_wins_over_a_stale_packed_ref(tmp_path):
    d = V.deployed(_git(tmp_path, "ref: refs/heads/main", refs={"refs/heads/main": SHA},
                        packed={"refs/heads/main": OTHER}))
    assert d.sha == SHA


def test_a_detached_head_shows_the_commit_without_a_branch(tmp_path):
    d = V.deployed(_git(tmp_path, SHA))
    assert d.sha == SHA and d.branch is None and " on " not in d.caption()


def test_a_gitdir_file_is_followed(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    _git(real, "ref: refs/heads/main", refs={"refs/heads/main": SHA})
    app = tmp_path / "app"
    app.mkdir()
    (app / ".git").write_text(f"gitdir: {real / '.git'}\n")
    assert V.deployed(app).sha == SHA


@pytest.mark.parametrize("make", [
    lambda p: p,                                                            # no .git at all
    lambda p: _git(p, "ref: refs/heads/main"),                              # branch with no commit yet
    lambda p: _git(p, "not a sha"),                                         # corrupt HEAD
    lambda p: _git(p, "ref: refs/heads/main", refs={"refs/heads/main": "garbage"}),
])
def test_missing_or_unreadable_git_information_is_reported_as_unknown(tmp_path, make):
    d = V.deployed(make(tmp_path))
    assert d.sha is None and d.short is None
    assert d.caption() == "Deployed commit: unknown (no git information in this deployment)"


def test_an_unreadable_commit_date_is_reported_as_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "_commit_time", lambda root, sha: None)
    d = V.deployed(_git(tmp_path, "ref: refs/heads/main", refs={"refs/heads/main": SHA}))
    assert d.caption() == "Deployed commit: 0123456 on main · committed date unavailable"


def test_the_commit_date_lookup_never_raises(tmp_path, monkeypatch):
    monkeypatch.undo()

    def boom(*a, **k):
        raise subprocess.TimeoutExpired("git", 5)
    monkeypatch.setattr(V.subprocess, "run", boom)
    assert V._commit_time(tmp_path, SHA) is None


def test_the_system_status_page_shows_the_deployed_commit():
    src = (V.ROOT / "app_pages" / "workspace.py").read_text()
    assert "app_version" in src and ".deployed().caption()" in src
