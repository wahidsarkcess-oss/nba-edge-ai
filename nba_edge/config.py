"""Central configuration: filesystem paths and tunable constants.

The database location can be overridden with the ``NBA_EDGE_DB_PATH``
environment variable (used by the test-suite to isolate state).
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DB_DIR = DATA_DIR / "db"
LOG_DIR = PROJECT_ROOT / "logs"

DEFAULT_DB_PATH = DB_DIR / "nba_edge.db"


def get_db_path() -> Path:
    """Return the active SQLite database path (env override wins)."""
    override = os.environ.get("NBA_EDGE_DB_PATH")
    return Path(override) if override else DEFAULT_DB_PATH


VIEW_ONLY_ENV = "NBA_EDGE_VIEW_ONLY"


def view_only() -> bool:
    """View-only mode (``NBA_EDGE_VIEW_ONLY`` = 1 / true / yes / on), e.g. for a phone or a shared screen: every
    database connection opens READ-ONLY, ``init_db`` writes nothing and every action button / upload is disabled."""
    return os.environ.get(VIEW_ONLY_ENV, "").strip().lower() in ("1", "true", "yes", "on")


# Rolling windows (in games) used by feature engineering.
ROLLING_WINDOWS: tuple[int, ...] = (5, 10)

# Max upload size we are willing to parse in one go (bytes).
MAX_IMPORT_BYTES = 200 * 1024 * 1024
