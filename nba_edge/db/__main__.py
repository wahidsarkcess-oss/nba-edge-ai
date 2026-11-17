"""Database setup command (the app itself no longer creates or migrates the database at start-up).

    python -m nba_edge.db status    read-only: does the database exist, is it initialised, is the schema current?
    python -m nba_edge.db init      create missing tables and apply migrations (explicit, one writer at a time)

``NBA_EDGE_DB_PATH`` selects the database. ``init`` is refused in view-only mode (``NBA_EDGE_VIEW_ONLY``).
Exit codes: 0 ok, 1 not initialised / not current (status), 2 usage, 3 refused.
"""

from __future__ import annotations

import json
import sys

from nba_edge.config import view_only
from nba_edge.db.connection import init_db, schema_status


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args not in (["status"], ["init"]):
        print(__doc__)
        return 2
    if args == ["init"]:
        if view_only():
            print("refused: view-only mode (NBA_EDGE_VIEW_ONLY) never writes to the database")
            return 3
        init_db()
    st = schema_status()
    print(json.dumps(st, indent=2))
    return 0 if st["current"] else 1


if __name__ == "__main__":
    sys.exit(main())
