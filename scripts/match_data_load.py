"""Load past football matches from ESPN's free match summaries in a small form, for tests of new markets. Only finished matches that the
app's public database copy lists. What is there already is not asked for again. Usage: python scripts/match_data_load.py nba_edge.db out.jsonl.gz"""

import gzip
import json
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_edge.leagues import LEAGUES, SOCCER
from nba_edge.match_facts import KINDS, small

URL = "https://site.api.espn.com/apis/site/v2/sports/{}/summary"
_local = threading.local()
KNOWN = {*KINDS, "Kickoff", "Halftime", "Start 2nd Half", "End Regular Time", "Substitution", "Start Delay", "End Delay"}


def facts(d):
    out = small(d)
    if out:
        comp = d["header"]["competitions"][0]["competitors"]
        out["ht"] = {c["homeAway"]: [x.get("displayValue") for x in c.get("linescores") or []] for c in comp}
        out["com"] = len(d.get("commentary") or [])
        out["kinds"] = sorted({(e.get("type") or {}).get("text") or "" for e in d.get("keyEvents") or []} - KNOWN)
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
                return r, facts(x.json())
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
