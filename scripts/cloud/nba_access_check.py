"""Can this machine reach the data sources NBA EDGE AI needs? (Cloud feasibility check; read-only.)

Calls each free source once with a short timeout and prints only the outcome (OK / FAIL, HTTP status or error type,
seconds, row count). No credentials are used or printed, nothing is written anywhere, and no database is touched.
The Odds API is NOT called (it needs a key and costs credits).

    python scripts/cloud/nba_access_check.py

Exit code 0 always (it is a report); the summary line says which sources are reachable.
"""

from __future__ import annotations

import json
import time
import urllib.request

TIMEOUT = 30


def _check(name, fn):
    t0 = time.monotonic()
    try:
        detail = fn()
        ok = True
    except Exception as exc:                                   # report the failure type only, never payloads
        detail = f"{type(exc).__name__}: {str(exc)[:160]}"
        ok = False
    print(f"{'OK  ' if ok else 'FAIL'} {name:<44} {time.monotonic() - t0:6.1f}s  {detail}", flush=True)
    return ok


def stats_leaguegamefinder():
    from nba_api.stats.endpoints import leaguegamefinder
    df = leaguegamefinder.LeagueGameFinder(season_nullable="2025-26", league_id_nullable="00",
                                           season_type_nullable="Regular Season", timeout=TIMEOUT).get_data_frames()[0]
    return f"{len(df)} team-game rows"


def stats_schedule():
    from nba_api.stats.endpoints import scheduleleaguev2
    df = scheduleleaguev2.ScheduleLeagueV2(season="2025-26", timeout=TIMEOUT).get_data_frames()[0]
    return f"{len(df)} schedule rows"


def cdn_scoreboard():
    from nba_api.live.nba.endpoints import scoreboard
    games = scoreboard.ScoreBoard(timeout=TIMEOUT).get_dict()["scoreboard"]["games"]
    return f"{len(games)} games today"


def cdn_odds():
    from nba_api.live.nba.endpoints import odds
    games = odds.Odds(timeout=TIMEOUT).get_dict().get("games", [])
    return f"{len(games)} games with odds"


def espn_injuries():
    req = urllib.request.Request("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries",
                                 headers={"User-Agent": "nba-edge-ai-access-check"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        body = json.loads(r.read().decode("utf-8"))
        return f"HTTP {r.status}, {len(body.get('injuries', []))} team entries"


def main() -> int:
    checks = [("stats.nba.com  leaguegamefinder (history)", stats_leaguegamefinder),
              ("stats.nba.com  scheduleleaguev2 (fixtures)", stats_schedule),
              ("cdn.nba.com    live scoreboard (results)", cdn_scoreboard),
              ("cdn.nba.com    odds feed (moneyline/spread)", cdn_odds),
              ("site.api.espn  injury report", espn_injuries)]
    results = {name: _check(name, fn) for name, fn in checks}
    ok = sum(results.values())
    print(f"\nSUMMARY: {ok}/{len(results)} sources reachable"
          + ("" if ok == len(results) else " - unreachable: " + "; ".join(n.split()[0] + " " + n.split()[1]
                                                                          for n, v in results.items() if not v)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
