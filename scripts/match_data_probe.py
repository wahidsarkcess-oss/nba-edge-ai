"""What does ESPN's match summary hold for past football matches? A few finished matches of every competition the app follows, from two
seasons, and which fields each has. Usage: python scripts/match_data_probe.py out"""

import gzip
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_edge.leagues import LEAGUES, SOCCER

SITE = "https://site.api.espn.com/apis/site/v2/sports/{}/{}"
AGENT = {"User-Agent": "nba-edge-ai/0.4"}


def get(path: str, what: str, **params) -> dict:
    for _ in range(3):
        try:
            r = requests.get(SITE.format(path, what), params=params, headers=AGENT, timeout=40)
            r.raise_for_status()
            return r.json()
        except requests.RequestException as exc:
            last = exc
    return {"failed": str(last)}


def one(job) -> dict:
    league, month, gid = job
    d = get(LEAGUES[league]["espn_path"], "summary", event=gid)
    box = d.get("boxscore") or {}
    teams = {x.get("name"): x.get("displayValue") for x in ((box.get("teams") or [{}])[0].get("statistics") or [])}
    rosters = d.get("rosters") or []
    players = [p for r in rosters for p in r.get("roster") or []]
    said = [c.get("text") or "" for c in d.get("commentary") or []]
    return {"league": league, "month": month, "id": gid, "top": sorted(d), "teams": teams, "players": len(players),
            "player_stats": sorted({s.get("name") for p in players for s in p.get("stats") or []}),
            "events": Counter((e.get("type") or {}).get("text") for e in d.get("keyEvents") or []), "commentary": len(said),
            "corner_lines": sum(x.startswith("Corner,") for x in said),
            "kinds": Counter(re.split(r"[.,]", x)[0][:30] for x in said if x), "raw": d}


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    jobs = []

    def ids(job):
        league, month = job
        ev = get(LEAGUES[league]["espn_path"], "scoreboard", dates=month, limit="500").get("events") or []
        done = [e["id"] for e in ev if ((e.get("status") or {}).get("type") or {}).get("completed")]
        return [(league, month, g) for g in done[:: max(1, len(done) // 3)][:3]]
    with ThreadPoolExecutor(8) as ex:
        for x in ex.map(ids, [(lg, m) for lg in SOCCER for m in ("202410", "202510", "202605", "202611")]):
            jobs += x
        rows = list(ex.map(one, jobs))
    for r in rows[::25]:
        with gzip.open(out / f"{r['league']}_{r['id']}.json.gz", "wt") as f:
            json.dump(r["raw"], f)
    for r in rows:
        del r["raw"]
    (out / "rows.json").write_text(json.dumps(rows))
    for lg in SOCCER:
        x = [r for r in rows if r["league"] == lg]
        print(f"{lg:16} {len(x):3} matches | corners {sum('wonCorners' in r['teams'] for r in x):3} | commentary "
              f"{sum(r['commentary'] > 20 for r in x):3} | corner lines {sum(r['corner_lines'] > 0 for r in x):3} | player stats "
              f"{sum(len(r['player_stats']) > 3 for r in x):3} | events {sum(bool(r['events']) for r in x):3}")
    print("team stats:", Counter(k for r in rows for k in r["teams"]).most_common())
    print("player stats:", Counter(k for r in rows for k in r["player_stats"]).most_common())
    print("events:", sum((Counter(r["events"]) for r in rows), Counter()).most_common(40))
    print("commentary:", sum((Counter(r["kinds"]) for r in rows), Counter()).most_common(60))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
