"""NBA.com CDN data source (cdn.nba.com) - used where stats.nba.com is unreachable.

stats.nba.com refuses or times out requests from cloud data centres (verified from GitHub Actions
runners), while the public CDN files answer normally. This module rebuilds the same frames the
stats.nba.com endpoints return, so the existing import pipeline (validation, duplicate detection,
raw-file traceability) is used unchanged:

* season schedule   staticData/scheduleLeagueV2.json -> ScheduleLeagueV2-shaped frame
* team game logs    liveData/boxscore/boxscore_<id>.json -> LeagueGameFinder (T) rows
* player game logs  the same box scores -> LeagueGameFinder (P) rows (players who played only)

The CDN only serves the current season, so it is an incremental source: only finished games
not already stored are downloaded. Field mapping was checked against stored stats.nba.com rows
(TOV = player turnovers without team turnovers, REB = personal rebounds, PF = personal fouls).

Source selection: ``NBA_EDGE_DATA_SOURCE`` = ``stats`` (default) | ``cdn`` | ``auto``
(``auto`` tries stats.nba.com first and falls back to the CDN on failure).
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

import pandas as pd
import requests

from nba_edge.config import RAW_DIR

SCHEDULE_URL = "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2.json"
BOXSCORE_URL = "https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{game_id}.json"
BOXSCORE_CACHE = RAW_DIR / "cdn_boxscores"
# the CDN answers 403 without browser-like headers (same set nba_api's live endpoints send)
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:158.0) Gecko/20100101 Firefox/158.0",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nba.com/",
    "Origin": "https://www.nba.com",
}
SEASON_TYPE_PREFIX = {"Regular Season": "002", "Playoffs": "004", "PlayIn": "005", "Pre Season": "001"}

TEAM_COLUMNS = ["SEASON_ID", "TEAM_ID", "TEAM_ABBREVIATION", "TEAM_NAME", "GAME_ID", "GAME_DATE", "MATCHUP", "WL",
                "MIN", "PTS", "FGM", "FGA", "FG_PCT", "FG3M", "FG3A", "FG3_PCT", "FTM", "FTA", "FT_PCT", "OREB",
                "DREB", "REB", "AST", "STL", "BLK", "TOV", "PF", "PLUS_MINUS"]
PLAYER_COLUMNS = ["SEASON_ID", "PLAYER_ID", "PLAYER_NAME", *TEAM_COLUMNS[1:]]


def data_source() -> str:
    v = os.environ.get("NBA_EDGE_DATA_SOURCE", "stats").strip().lower()
    return v if v in ("stats", "cdn", "auto") else "stats"


def _get_json(url: str, timeout: int) -> dict:
    r = requests.get(url, headers=HEADERS, timeout=timeout)
    r.raise_for_status()
    return r.json()


# ---------------------------------------------------------------- schedule

def schedule_payload(timeout: int = 60) -> dict:
    return _get_json(SCHEDULE_URL, timeout)["leagueSchedule"]


def schedule_frame(season: str, timeout: int = 60, payload: dict | None = None) -> pd.DataFrame:
    """Flattened games with ScheduleLeagueV2 column names (homeTeam_teamId, ...)."""
    sched = payload or schedule_payload(timeout)
    if sched.get("seasonYear") != season:
        raise RuntimeError(f"NBA CDN schedule serves season {sched.get('seasonYear')}, not {season}")
    games = [g for day in sched.get("gameDates", []) for g in day.get("games", [])]
    if not games:
        return pd.DataFrame()
    return pd.json_normalize(games, sep="_", max_level=1)


def finished_game_ids(season: str, season_type: str = "Regular Season", timeout: int = 60,
                      payload: dict | None = None) -> list[str]:
    df = schedule_frame(season, timeout, payload)
    if df.empty:
        return []
    ids = df["gameId"].astype(str).str.zfill(10)
    prefix = SEASON_TYPE_PREFIX[season_type]
    keep = (pd.to_numeric(df["gameStatus"], errors="coerce") == 3) & ids.str.startswith(prefix)
    return sorted(ids[keep].unique())


# ---------------------------------------------------------------- box scores

def boxscore(game_id: str, timeout: int = 30, cache_dir: Path | None = None) -> dict:
    """Final box score; cached on disk so team and player imports share one download."""
    cache_dir = cache_dir or BOXSCORE_CACHE
    path = cache_dir / f"boxscore_{game_id}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    game = _get_json(BOXSCORE_URL.format(game_id=game_id), timeout)["game"]
    if int(game.get("gameStatus") or 0) == 3:  # only finished games are immutable enough to cache
        cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(game), encoding="utf-8")
    return game


_ISO_MIN = re.compile(r"PT(?:(\d+)M)?(?:([\d.]+)S)?")


def _minutes(v) -> float:
    """'PT21M43.00S' -> 21.72 (decimal minutes)."""
    m = _ISO_MIN.fullmatch(str(v or ""))
    if not m:
        return float("nan")
    return int(m.group(1) or 0) + float(m.group(2) or 0) / 60


def _whole_minutes(v) -> int:
    """stats.nba.com rounds player minutes half-up ('PT21M30.00S' -> 22; it is inconsistent on exact :30 ties)."""
    m = _minutes(v)
    return 0 if m != m else math.floor(m + 0.5)


def _pct(made, att):
    return round(made / att, 3) if att else None


def _season_id(game_id: str) -> str:
    return f"{game_id[2]}20{game_id[3:5]}"


def _game_date(game: dict) -> str:
    return str(game.get("gameEt") or game.get("gameTimeUTC"))[:10]


def _stat_block(s: dict) -> dict:
    fgm, fga = s.get("fieldGoalsMade", 0), s.get("fieldGoalsAttempted", 0)
    f3m, f3a = s.get("threePointersMade", 0), s.get("threePointersAttempted", 0)
    ftm, fta = s.get("freeThrowsMade", 0), s.get("freeThrowsAttempted", 0)
    return {"PTS": s.get("points"), "FGM": fgm, "FGA": fga, "FG_PCT": _pct(fgm, fga), "FG3M": f3m, "FG3A": f3a,
            "FG3_PCT": _pct(f3m, f3a), "FTM": ftm, "FTA": fta, "FT_PCT": _pct(ftm, fta),
            "OREB": s.get("reboundsOffensive"), "DREB": s.get("reboundsDefensive"),
            "REB": s.get("reboundsPersonal", s.get("reboundsTotal")), "AST": s.get("assists"),
            "STL": s.get("steals"), "BLK": s.get("blocks"), "TOV": s.get("turnovers"),
            "PF": s.get("foulsPersonal")}


def _sides(game: dict):
    home, away = game["homeTeam"], game["awayTeam"]
    yield home, away, True
    yield away, home, False


def team_rows(game: dict) -> list[dict]:
    gid, date = str(game["gameId"]).zfill(10), _game_date(game)
    rows = []
    for team, opp, is_home in _sides(game):
        s = team["statistics"]
        pts, opp_pts = s.get("points"), s.get("pointsAgainst", opp.get("score"))
        sep = " vs. " if is_home else " @ "
        rows.append({
            "SEASON_ID": _season_id(gid), "TEAM_ID": team["teamId"], "TEAM_ABBREVIATION": team["teamTricode"],
            "TEAM_NAME": f"{team.get('teamCity', '')} {team.get('teamName', '')}".strip(), "GAME_ID": gid,
            "GAME_DATE": date, "MATCHUP": f"{team['teamTricode']}{sep}{opp['teamTricode']}",
            "WL": "W" if pts > opp_pts else "L",
            # team MIN on stats.nba.com is the sum of the rounded player minutes (239/241 are normal)
            "MIN": sum(_whole_minutes(p["statistics"].get("minutes")) for p in team.get("players", [])
                       if str(p.get("played")) == "1"),
            **_stat_block(s), "PLUS_MINUS": float(pts - opp_pts),
        })
    return rows


def player_rows(game: dict) -> list[dict]:
    gid, date = str(game["gameId"]).zfill(10), _game_date(game)
    home_pts, away_pts = game["homeTeam"].get("score"), game["awayTeam"].get("score")
    rows = []
    for team, opp, is_home in _sides(game):
        won = (home_pts > away_pts) == is_home
        sep = " vs. " if is_home else " @ "
        for p in team.get("players", []):
            if str(p.get("played")) != "1":  # LeagueGameFinder lists only players who appeared
                continue
            s = p["statistics"]
            rows.append({
                "SEASON_ID": _season_id(gid), "PLAYER_ID": p["personId"], "PLAYER_NAME": p.get("name"),
                "TEAM_ID": team["teamId"], "TEAM_ABBREVIATION": team["teamTricode"],
                "TEAM_NAME": f"{team.get('teamCity', '')} {team.get('teamName', '')}".strip(), "GAME_ID": gid,
                "GAME_DATE": date, "MATCHUP": f"{team['teamTricode']}{sep}{opp['teamTricode']}",
                "WL": "W" if won else "L", "MIN": _whole_minutes(s.get("minutes")),
                **_stat_block(s), "PLUS_MINUS": s.get("plusMinusPoints"),
            })
    return rows


def collect(season: str, season_type: str, kind: str, skip_ids: set[str], timeout: int = 30,
            payload: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Rows of ``kind`` ('team' | 'player') for finished games not in ``skip_ids``.

    Returns (frame, info). Raises RuntimeError only when the schedule fails or every box score fails.
    """
    builder, cols = (team_rows, TEAM_COLUMNS) if kind == "team" else (player_rows, PLAYER_COLUMNS)
    wanted = [g for g in finished_game_ids(season, season_type, timeout, payload) if g not in skip_ids]
    rows, failed = [], []
    for gid in wanted:
        try:
            rows.extend(builder(boxscore(gid, timeout)))
        except Exception as exc:  # one bad game must not block the others
            failed.append(f"{gid}: {type(exc).__name__}")
    if wanted and len(failed) == len(wanted):
        raise RuntimeError(f"NBA CDN box scores failed for all {len(wanted)} game(s): {failed[:3]}")
    return pd.DataFrame(rows, columns=cols), {"games_requested": len(wanted), "failed": failed}
