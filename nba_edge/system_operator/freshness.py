"""Keep the operator's modules in step with each other after a code update.

Streamlit runs a page file afresh on every run, but modules it has already imported stay in memory until the app
restarts. After an update the page can therefore run new code against old operator modules (on Streamlit Community
Cloud this showed up as ``AttributeError: 'Result' object has no attribute 'saved_filter'``). ``streamlit_app.py``
handles the same problem for ``nba_edge.cloud.app_sync``.

This module is new, so it is always read from disk. ``current_modules`` checks that the loaded operator modules are
the current ones and, only if one is stale, reloads all of them once, in dependency order. Nothing is read from or
written to storage; only Python modules are reloaded.
"""

from __future__ import annotations

import importlib
import os
import sys

# bump together with ``API`` in every module listed in API_MODULES whenever the modules' shared interface changes
EXPECTED_API = 3
API_MODULES = ("constraints", "saved", "parser", "engine")
# dependency order: each module comes after every operator module it imports
RELOAD_ORDER = ("constraints", "retrieval", "proposal", "saved", "parser", "engine")
PACKAGE = "nba_edge.system_operator"


def _mtime(path: str) -> float | None:
    try:
        return os.path.getmtime(path)
    except OSError:
        return None


SOURCE_MTIME = _mtime(__file__)   # this file as it was when imported


def outdated() -> bool:
    """True when this file changed on disk after it was imported (a later update changed EXPECTED_API): the page
    then reloads this module before using it."""
    return _mtime(__file__) != SOURCE_MTIME


def _loaded(name: str):
    return sys.modules.get(f"{PACKAGE}.{name}")


def stale_reasons(modules: dict | None = None) -> list[str]:
    """Why the loaded operator modules are out of date (empty when they are current). ``modules`` maps the short
    module names to module objects; by default the ones already imported (a module not imported yet is current: it
    will be read from disk)."""
    mods = modules if modules is not None else {n: _loaded(n) for n in RELOAD_ORDER}
    out = []
    for name in API_MODULES:
        m = mods.get(name)
        if m is not None and getattr(m, "API", None) != EXPECTED_API:
            out.append(f"{name} is version {getattr(m, 'API', 'unknown')}, expected {EXPECTED_API}")
    engine, saved = mods.get("engine"), mods.get("saved")
    if engine is not None and "saved_filter" not in getattr(getattr(engine, "Result", None), "__dataclass_fields__",
                                                            {}):
        out.append("engine.Result has no saved_filter field")
    if saved is not None and not hasattr(saved, "select"):
        out.append("saved has no select()")
    return out


def current_modules():
    """(engine, parser), reloading every operator module once, in dependency order, if any loaded one is stale."""
    reasons = stale_reasons()
    if reasons:
        for name in RELOAD_ORDER:
            m = _loaded(name)
            if m is None:
                importlib.import_module(f"{PACKAGE}.{name}")
            else:
                importlib.reload(m)
    from nba_edge.system_operator import engine, parser
    return engine, parser
