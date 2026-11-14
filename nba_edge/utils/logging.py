"""Project-wide logger that writes to the console and ``logs/nba_edge.log``."""

from __future__ import annotations

import logging

from nba_edge.config import LOG_DIR

_CONFIGURED = False


def get_logger(name: str) -> logging.Logger:
    global _CONFIGURED
    if not _CONFIGURED:
        root = logging.getLogger("nba_edge")
        root.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        console = logging.StreamHandler()
        console.setFormatter(fmt)
        root.addHandler(console)
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(LOG_DIR / "nba_edge.log", encoding="utf-8")
            fh.setFormatter(fmt)
            root.addHandler(fh)
        except OSError:
            pass  # read-only FS: console logging only
        root.propagate = False
        _CONFIGURED = True
    return logging.getLogger(f"nba_edge.{name}")
