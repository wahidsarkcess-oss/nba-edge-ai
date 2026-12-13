"""scripts/pipeline_loop.py: settings check, fresh local state before each run, one-shot mode."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("pipeline_loop", ROOT / "scripts" / "pipeline_loop.py")
loop = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loop)


def test_refuses_without_storage_settings(monkeypatch, capsys):
    monkeypatch.delenv("NBA_EDGE_STORAGE_REPO", raising=False)
    monkeypatch.setenv("NBA_EDGE_STORAGE_TOKEN", " ")
    assert loop.main(["--once"]) == 2
    err = capsys.readouterr().err
    assert "NBA_EDGE_STORAGE_REPO" in err and "NBA_EDGE_STORAGE_TOKEN" in err


def test_once_clears_local_state_and_runs_auto(monkeypatch, tmp_path):
    for name in loop.FRESH_DIRS:
        (tmp_path / name).mkdir()
        (tmp_path / name / "stale.txt").write_text("old")
    (tmp_path / "keep.txt").write_text("code")
    calls = []
    monkeypatch.setattr(loop, "ROOT", tmp_path)
    monkeypatch.setattr(loop.subprocess, "call", lambda cmd, cwd: calls.append((cmd, cwd)) or 4)
    monkeypatch.setenv("NBA_EDGE_STORAGE_REPO", "owner/repo")
    monkeypatch.setenv("NBA_EDGE_STORAGE_TOKEN", "x")
    assert loop.main(["--once"]) == 4
    assert calls == [([sys.executable, "-m", "nba_edge.cloud.job", "auto"], tmp_path)]
    assert all(not (tmp_path / name).exists() for name in loop.FRESH_DIRS)
    assert (tmp_path / "keep.txt").exists()


def test_loop_minutes(monkeypatch):
    monkeypatch.delenv("NBA_EDGE_LOOP_MINUTES", raising=False)
    assert loop.loop_minutes() == 30
    monkeypatch.setenv("NBA_EDGE_LOOP_MINUTES", "2")
    assert loop.loop_minutes() == 5
    monkeypatch.setenv("NBA_EDGE_LOOP_MINUTES", "abc")
    assert loop.loop_minutes() == 30
