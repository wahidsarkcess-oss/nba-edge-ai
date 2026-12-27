"""Keep the operator's modules in step with each other after a code update.

Streamlit runs a page file afresh on every run, but modules it has already imported stay in memory until the app
restarts. After an update the page can therefore run new code against old operator modules (on Streamlit Community
Cloud this showed up as ``AttributeError: 'Result' object has no attribute 'saved_filter'``). ``streamlit_app.py``
handles the same problem for ``nba_edge.cloud.app_sync``.

This module is new, so it is always read from disk. ``current_modules`` checks that the loaded operator modules are
the current ones and, only if one is stale, reloads all of them once, in dependency order. Nothing is read from or
written to storage; only Python modules are reloaded.

A module is stale when its interface version (``API``) is not the expected one, or when its source file on disk is
no longer the source it was imported from: every operator module records ``SOURCE_DIGEST``, the SHA-256 of its own
file when it was imported, and a module without one predates this check. The digest catches updates that change
behaviour but not the interface (the API marker alone missed those). After a reload each module's digest matches
its file again, so the next run reloads nothing: there is no reload loop. The operator modules never import this
module, so there is no circular import.

Each file's digest is cached under its stat signature (modification time, change time, size and inode, all in
nanoseconds where available): a page run re-reads a file only when that signature changed. Any write to a file
changes its change time (which, unlike the modification time, cannot be set back), so an edited file is never
mistaken for an unchanged one.
"""

from __future__ import annotations

import hashlib
import importlib
import os
import sys

# bump together with ``API`` in every module listed in API_MODULES whenever the modules' shared interface changes
EXPECTED_API = 7
API_MODULES = ("constraints", "saved", "parser", "engine")
# dependency order: each module comes after every operator module it imports
RELOAD_ORDER = ("names", "hours", "constraints", "retrieval", "proposal", "saved", "parser", "knowledge", "ready", "changes",
                "engine")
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


def file_digest(path: str | None) -> str | None:
    """SHA-256 of a file's bytes, or None when it cannot be read."""
    try:
        with open(path, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()
    except (OSError, TypeError):
        return None


_DIGESTS: dict[str, tuple[tuple, str | None]] = {}   # path -> (stat signature, digest) from the last check


def _signature(path: str | None) -> tuple | None:
    try:
        st = os.stat(path)
    except (OSError, TypeError):
        return None
    return st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino


def current_digest(path: str | None) -> str | None:
    """``file_digest`` of ``path``, read again only when the file's stat signature changed since the last check."""
    sig = _signature(path)
    if sig is None:
        return file_digest(path)
    cached = _DIGESTS.get(path)
    if cached is not None and cached[0] == sig:
        return cached[1]
    digest = file_digest(path)
    if _signature(path) == sig:                      # unchanged while it was read: safe to remember
        _DIGESTS[path] = (sig, digest)
    return digest


def _loaded(name: str):
    return sys.modules.get(f"{PACKAGE}.{name}")


def stale_reasons(modules: dict | None = None) -> list[str]:
    """Why the loaded operator modules are out of date (empty when they are current). ``modules`` maps the short
    module names to module objects; by default the ones already imported (a module not imported yet is current: it
    will be read from disk)."""
    mods = modules if modules is not None else {n: _loaded(n) for n in RELOAD_ORDER}
    out = []
    for name in RELOAD_ORDER:
        m = mods.get(name)
        path = getattr(m, "__file__", None)
        if m is None or path is None:
            continue
        on_disk = current_digest(path)
        recorded = getattr(m, "SOURCE_DIGEST", None)
        if recorded is None:
            out.append(f"{name} was imported before source checks existed")
        elif on_disk is not None and recorded != on_disk:
            out.append(f"{name} changed on disk after it was imported")
    for name in API_MODULES:
        m = mods.get(name)
        if m is not None and getattr(m, "API", None) != EXPECTED_API:
            out.append(f"{name} is version {getattr(m, 'API', 'unknown')}, expected {EXPECTED_API}")
    engine, saved = mods.get("engine"), mods.get("saved")
    fields = getattr(getattr(engine, "Result", None), "__dataclass_fields__", {})
    for f in ("saved_filter", "answer"):
        if engine is not None and f not in fields:
            out.append(f"engine.Result has no {f} field")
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
