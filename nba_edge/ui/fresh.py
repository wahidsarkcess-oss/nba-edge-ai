"""Reload pure presentation modules when their source file changed (no process restart on Streamlit Cloud).

Streamlit Community Cloud updates the app's files when a commit lands but keeps the running Python process,
so a module imported before the update would keep serving its old code until the app is rebooted. Only
stateless modules (CSS and HTML builders, and the accumulator's rules) are reloaded this way; anything holding data or
caches is not. ``nba_edge/after_update.py`` now renews the whole package after an update; this stays as a second net.
"""

from __future__ import annotations

import importlib
import os
from types import ModuleType


def reloaded(module: ModuleType) -> ModuleType:
    """The module, re-imported unless it is stamped with its file's current modification time.

    A module without a stamp (first call in this process, or code loaded before this helper existed) is
    re-imported once, so a process that kept an old copy across a deploy picks up the new file. A module can stamp
    itself when it is imported (``_edge_source_mtime = os.path.getmtime(__file__)``): it is then re-imported only
    after its file changed."""
    path = getattr(module, "__file__", None)
    if not path:
        return module
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return module
    if getattr(module, "_edge_source_mtime", None) != mtime:
        module = importlib.reload(module)
        module._edge_source_mtime = mtime
    return module
