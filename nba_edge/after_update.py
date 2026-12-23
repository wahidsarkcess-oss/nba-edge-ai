"""After an update, read the app's own modules again, so that it needs no reboot.

Streamlit Community Cloud replaces the app's files when a commit lands on main, but the process keeps running. Page files
and ``streamlit_app.py`` are read again as soon as nobody has the app open; modules that were already imported stay as they
were. New pages then meet old modules, and if ``streamlit_app.py`` itself needs the new part, no page opens ("cannot import
name ...").

``renew()`` is the first thing ``streamlit_app.py`` does. When a file of this package has changed since the last look, it
forgets every module of the package once, so that the imports after it read the new files, each after the ones it needs. It
also clears what Streamlit kept: results worked out by the old modules, and the page files of anyone who has the app open.
That is what a reboot does, but everyone stays signed in. Between updates it only compares the files' times. No data,
setting or saved slip is touched.
"""

from __future__ import annotations

import logging
import sys
import threading
from pathlib import Path

import streamlit as st
from streamlit import runtime

import nba_edge

KEPT = ("nba_edge.utils", "nba_edge.utils.logging")      # the log's handlers are added once per process
_FILES, _LOCK = "_edge_files", "_edge_update_lock"       # kept on the package itself, which is never forgotten


def _files() -> dict[str, int]:
    """{file: when it last changed, in nanoseconds since 1970} of every module in the package."""
    return {str(p): p.stat().st_mtime_ns for p in Path(nba_edge.__file__).parent.rglob("*.py")}


def _process_start() -> float:
    """When this process loaded Python's logging, at its very start, in nanoseconds since 1970."""
    r = logging.makeLogRecord({})
    return (r.created - r.relativeCreated / 1000) * 1e9


def renew() -> bool:
    """Forget the package's modules if an update has changed any of its files; True if it did. The first look in a
    process compares with the start of the process: a file that is newer came with an update."""
    kept = vars(nba_edge)
    with kept.setdefault(_LOCK, threading.Lock()):
        try:
            now = _files()
        except OSError:                          # a file went away while the update is being copied: look again next time
            return False
        before, kept[_FILES] = kept.get(_FILES), now
        if now == before or (before is None and max(now.values()) <= _process_start()):
            return False
        for name in [n for n in list(sys.modules) if n.startswith("nba_edge.") and n not in KEPT]:
            module = sys.modules.pop(name, None)
            package, _, child = name.rpartition(".")
            rest = vars(sys.modules[package]) if package in sys.modules else {}
            if rest.get(child) is module:        # "from package import module" would find the old one here
                rest.pop(child, None)
        st.cache_data.clear()
        st.cache_resource.clear()
        pages = getattr(runtime.get_instance(), "_script_cache", None) if runtime.exists() else None
        if pages is not None:                    # Streamlit has no public way to do this
            pages.clear()
        return True
