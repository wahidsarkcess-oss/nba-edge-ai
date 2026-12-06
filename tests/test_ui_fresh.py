"""Presentation modules are re-imported when their file changes."""

import importlib
import os
import sys
import time


def test_reloaded_picks_up_a_changed_file(tmp_path, monkeypatch):
    from nba_edge.ui import fresh
    mod_file = tmp_path / "edge_fresh_probe.py"
    mod_file.write_text("VALUE = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop("edge_fresh_probe", None)
    importlib.invalidate_caches()
    import edge_fresh_probe as m
    mod_file.write_text("VALUE = 3\n")                     # changed before the first call (a stale copy)
    os.utime(mod_file, (time.time() + 2, time.time() + 2))  # as a deploy would (also invalidates the .pyc)
    assert fresh.reloaded(m).VALUE == 3                   # unstamped: re-imported once
    m.MARK = "kept"
    assert fresh.reloaded(m).MARK == "kept"               # stamped and unchanged: not re-imported
    mod_file.write_text("VALUE = 2\n")
    later = time.time() + 5
    os.utime(mod_file, (later, later))
    assert fresh.reloaded(m).VALUE == 2                   # file changed: re-imported
    sys.modules.pop("edge_fresh_probe", None)
