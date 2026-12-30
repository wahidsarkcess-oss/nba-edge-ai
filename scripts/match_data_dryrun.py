"""How the stored match numbers of the live version fill in, update by update, on a copy of the database. Nothing is written back."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_edge.db import get_connection, read_sql
from nba_edge.leagues import SOCCER, daily, match_stats

db = Path(sys.argv[1])
have = read_sql("SELECT p.league, COUNT(DISTINCT p.game_id) n FROM league_predictions p JOIN league_games g ON g.league=p.league AND g.game_id=p.game_id WHERE g.status='scheduled' AND g.tipoff_utc > strftime('%Y-%m-%dT%H:%M','now') GROUP BY 1 ORDER BY n DESC", path=db)
have = have[have["league"].isin(list(SOCCER))]
print("upcoming", dict(zip(have["league"], have["n"])))
with get_connection(db) as c:   # this copy only: the live table refuses changes
    for (t,) in [tuple(r) for r in c.execute("SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name='match_stats_predictions'")]:
        c.execute(f"DROP TRIGGER {t}")
for name in list(have["league"])[:3]:
    for i in range(1, 11):
        out = daily.fetch_halftime(name, db)
        with get_connection(db) as c:
            c.executescript("".join(f"DROP TRIGGER IF EXISTS {r[0]};" for r in c.execute("SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name='match_stats_predictions'").fetchall()))
            c.execute("DELETE FROM match_stats_predictions WHERE league=?", (name,))
        n = match_stats.predict(name, db)
        if i in (1, 2, 3, 4, 6, 10):
            r = read_sql("SELECT numbers FROM match_stats_predictions WHERE league=? ORDER BY game_id", (name,), path=db)
            x = [json.loads(v) for v in r["numbers"]]
            stored = read_sql("SELECT COUNT(*) n FROM match_facts WHERE league=?", (name,), path=db)["n"].iloc[0]
            print(name, "update", i, "stored", stored, "matches", n, "keys", {k: sum(bool(y.get(k)) for y in x) for k in sorted({k for y in x for k in y})})
            for y in x[:2]:
                print("   ", json.dumps({k: v for k, v in y.items() if k not in ("players", "home_players", "away_players")})[:330])
