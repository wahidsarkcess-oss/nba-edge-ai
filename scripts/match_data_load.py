"""Load past football matches from ESPN's free match summaries in a small form, for tests of new markets. Only finished matches that the
app's public database copy lists. What is there already is not asked for again. Usage: python scripts/match_data_load.py nba_edge.db out.jsonl.gz"""

import gzip
import json
import re
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_edge.leagues import LEAGUES, SOCCER

URL = "https://site.api.espn.com/apis/site/v2/sports/{}/summary"
TEAM = ("wonCorners", "yellowCards", "redCards", "totalShots", "shotsOnTarget", "foulsCommitted", "offsides", "saves", "penaltyKickShots", "penaltyKickGoals")
PLAYER = ("totalGoals", "goalAssists", "totalShots", "shotsOnTarget", "foulsCommitted", "offsides", "saves", "yellowCards", "redCards", "ownGoals")
KINDS = {"Goal": "G", "Goal - Header": "GH", "Goal - Free-kick": "GF", "Goal - Volley": "GV", "Penalty - Scored": "GP", "Own Goal": "GO", "Yellow Card": "Y",
         "Red Card": "R", "Penalty - Saved": "PM", "Penalty - Missed": "PM", "Penalty - Hit Woodwork": "PM"}
_FOOT = re.compile(r"(right footed|left footed|header|converts)")
_local = threading.local()


def num(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


def small(d: dict) -> dict | None:
    comp = ((d.get("header") or {}).get("competitions") or [{}])[0].get("competitors") or []
    side = {str((c.get("team") or {}).get("id")): c.get("homeAway") for c in comp}
    name = {(c.get("team") or {}).get("displayName"): c.get("homeAway") for c in comp}
    if set(side.values()) != {"home", "away"}:
        return None
    out = {"ht": {}, "team": {}, "ev": [], "corner": [], "shot": [], "pl": [], "com": len(d.get("commentary") or [])}
    for c in comp:
        out["ht"][c["homeAway"]] = [num(x.get("displayValue")) for x in c.get("linescores") or []]
    for t in (d.get("boxscore") or {}).get("teams") or []:
        s = {x.get("name"): x.get("displayValue") for x in t.get("statistics") or []}
        if s:
            out["team"][side.get(str(t["team"]["id"]))] = [num(s.get(k)) for k in TEAM]
    for e in d.get("keyEvents") or []:
        kind = KINDS.get((e.get("type") or {}).get("text"))
        if kind and not e.get("shootout"):
            foot = _FOOT.search(e.get("text") or "")
            who = [str((p.get("athlete") or {}).get("id")) for p in e.get("participants") or []][:2]
            out["ev"].append([num((e.get("clock") or {}).get("value")), num((e.get("period") or {}).get("number")), kind,
                              side.get(str((e.get("team") or {}).get("id"))), who, foot[1][0] if foot else ""])
    for c in d.get("commentary") or []:
        text, p = c.get("text") or "", c.get("play") or {}
        at = [num((p.get("clock") or c.get("time") or {}).get("value")), num((p.get("period") or {}).get("number"))]
        if text.startswith("Corner,"):
            out["corner"].append([*at, name.get((p.get("team") or {}).get("displayName"))])
        elif text.startswith(("Attempt", "Goal!", "Penalty saved", "Penalty missed")):
            who = ((p.get("participants") or [{}])[0].get("athlete") or {}).get("displayName")
            out["shot"].append([*at, name.get((p.get("team") or {}).get("displayName")), who, (p.get("type") or {}).get("text")])
    for r in d.get("rosters") or []:
        for p in r.get("roster") or []:
            s = {x.get("name"): x.get("value") for x in p.get("stats") or []}
            a = p.get("athlete") or {}
            if p.get("starter") or p.get("subbedIn"):
                out["pl"].append([str(a.get("id")), a.get("displayName"), r.get("homeAway"), int(bool(p.get("starter"))),
                                  (p.get("position") or {}).get("abbreviation"), *[num(s.get(k)) for k in PLAYER]])
    return out


def main(db: Path, out: Path) -> None:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute("SELECT league, game_id, game_date, home_id, away_id, home_score, away_score, neutral FROM league_games WHERE status = 'final' "
                       f"AND game_date >= '2024-07-01' AND league IN ({','.join('?' * len(SOCCER))}) ORDER BY game_date DESC", SOCCER).fetchall()
    have = set()
    if out.exists():
        with gzip.open(out, "rt") as f:
            have = {(x["lg"], x["id"]) for x in map(json.loads, f)}
    todo = [r for r in rows if (r[0], r[1]) not in have]
    print(f"{len(rows)} matches, {len(have)} there already", flush=True)
    end, failed, n = time.time() + 95 * 60, 0, 0

    def one(r):
        if time.time() > end:
            return r, None
        _local.s = getattr(_local, "s", None) or requests.Session()
        for wait in (1, 4, None):
            try:
                x = _local.s.get(URL.format(LEAGUES[r[0]]["espn_path"]), params={"event": r[1]}, headers={"User-Agent": "nba-edge-ai/0.4"}, timeout=40)
                x.raise_for_status()
                return r, small(x.json())
            except (requests.RequestException, ValueError, KeyError, TypeError):
                if wait:
                    time.sleep(wait)
        return r, None
    start = time.time()
    with gzip.open(out, "at") as f, ThreadPoolExecutor(12) as ex:
        for r, d in ex.map(one, todo):
            n += 1
            if d is None:
                failed += 1
                continue
            f.write(json.dumps({"lg": r[0], "id": r[1], "day": r[2], "h": r[3], "a": r[4], "hs": r[5], "as": r[6], "neutral": r[7], **d}, separators=(",", ":")) + "\n")
            if n % 2000 == 0:
                print(f"{n} of {len(todo)}, {failed} failed, {time.time() - start:.0f} s", flush=True)
    print(f"done: {n - failed} loaded, {failed} failed, {time.time() - start:.0f} s, {out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    print("=====BEGIN")
    main(Path(sys.argv[1]), Path(sys.argv[2]))
    print("=====END")
