"""The football update of the live version on a copy of the database, with real answers from ESPN. Nothing is written back."""
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_edge.db import read_sql
from nba_edge.leagues import SOCCER, daily

db = Path(sys.argv[1])
for name in ("epl", "laliga", "championship", "ucl", *list(SOCCER)[:6]):
    if name not in SOCCER:
        continue
    for _ in range(2):
        t = time.time()
        try:
            out = daily.cycle(name, db, force=True)
        except Exception:
            traceback.print_exc(limit=6)
            continue
        n = read_sql("SELECT COUNT(*) n, SUM(LENGTH(facts)) size, SUM(counts LIKE '%null%') part FROM match_facts WHERE league=?", (name,), path=db).iloc[0]
        p = read_sql("SELECT COUNT(*) n FROM match_stats_predictions WHERE league=?", (name,), path=db)["n"].iloc[0]
        print(name, f"{time.time() - t:.0f}s", {k: v for k, v in out.items() if "error" in k or k in ("halftime", "stats_predicted", "predicted")},
              "stored", dict(n), "matches with numbers", p, flush=True)
