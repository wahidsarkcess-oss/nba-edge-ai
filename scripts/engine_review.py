"""Write the part-2 engine review of the live NBA model (calibration methods, each model, scores) to files.

Read-only on the database: it changes no model, setting or prediction, and never writes to the app's data store.

Usage: python scripts/engine_review.py --db nba_edge.db --models artifacts/models --out engine_review
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", required=True, type=Path)
    ap.add_argument("--models", type=Path, help="model folder holding registry.json (to find the live version)")
    ap.add_argument("--version", help="model version to review (default: the deployed one)")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.models:
        os.environ["NBA_EDGE_MODELS_DIR"] = str(a.models)
    from nba_edge.ml.engine_review import review, to_markdown
    r = review(a.db, a.version)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "engine_review.json").write_text(json.dumps(r, indent=2, default=str))
    (a.out / "engine_review.md").write_text(to_markdown(r))
    print(to_markdown(r))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
