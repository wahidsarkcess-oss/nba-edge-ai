"""The git commit the running app was deployed from, read from the checkout's ``.git`` files.

Streamlit Community Cloud updates the app's files when a commit lands on the deployed branch but keeps the
running process, so the System Status page reads this on every run to show which commit is actually live.
Read-only: it opens a few files under ``.git`` (and at most runs ``git log`` locally for the date), never the
network, secrets or the database. Anything it cannot read is reported as unknown instead of raising.
"""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_SHA = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True)
class Deployed:
    sha: str | None = None
    branch: str | None = None
    committed_at: datetime | None = None

    @property
    def short(self) -> str | None:
        return self.sha[:7] if self.sha else None

    def caption(self) -> str:
        if not self.sha:
            return "Deployed commit: unknown (no git information in this deployment)"
        where = f" on {self.branch}" if self.branch else ""
        when = self.committed_at.strftime("%d %b %Y %H:%M UTC") if self.committed_at else "date unavailable"
        return f"Deployed commit: {self.short}{where} · committed {when}"


def _git_dir(root: Path) -> Path | None:
    g = root / ".git"
    if g.is_dir():
        return g
    if g.is_file():   # worktree or submodule: "gitdir: <path>"
        m = re.match(r"gitdir:\s*(.+)", g.read_text(encoding="utf-8").strip())
        if m:
            p = Path(m.group(1))
            return p if p.is_absolute() else (root / p).resolve()
    return None


def _ref_sha(git: Path, ref: str) -> str | None:
    loose = git / ref
    if loose.is_file():
        s = loose.read_text(encoding="utf-8").strip()
        return s if _SHA.fullmatch(s) else None
    packed = git / "packed-refs"
    if packed.is_file():
        for line in packed.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1] == ref and _SHA.fullmatch(parts[0]):
                return parts[0]
    return None


def _commit_time(root: Path, sha: str) -> datetime | None:
    try:
        out = subprocess.run(["git", "-C", str(root), "log", "-1", "--format=%ct", sha], capture_output=True,
                             text=True, timeout=5, check=False, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
    except (OSError, subprocess.SubprocessError):
        return None
    s = out.stdout.strip()
    return datetime.fromtimestamp(int(s), UTC) if out.returncode == 0 and s.isdigit() else None


def deployed(root: Path | None = None) -> Deployed:
    """The checked-out commit: its full SHA, branch (None when detached) and commit time (None if unreadable)."""
    root = Path(root) if root is not None else ROOT
    try:
        git = _git_dir(root)
        if git is None or not (git / "HEAD").is_file():
            return Deployed()
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref:"):
            ref = head[4:].strip()
            sha, branch = _ref_sha(git, ref), ref.removeprefix("refs/heads/")
        else:
            sha, branch = (head if _SHA.fullmatch(head) else None), None
    except (OSError, UnicodeDecodeError):
        return Deployed()
    if not sha:
        return Deployed(branch=branch)
    return Deployed(sha, branch, _commit_time(root, sha))
