"""Phase 3 Module 5 - automatic NBA fixture engine.

Sources (free, no key):
  * NBA Stats ScheduleLeagueV2: full season schedule with tipoff times and status.
  * NBA live scoreboard: today's games with live status and scores.

Fixtures are upserted by game_id (primary key), so repeated refreshes never duplicate
games; status / score / tipoff fields are updated in place. Predictions are only allowed
for fixtures that are 'scheduled' and whose tipoff is still in the future.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from nba_edge.db import get_connection, init_db, read_sql

STATUS_MAP = {1: "scheduled", 2: "live", 3: "final"}
GAME_TYPES = {"001": "preseason", "002": "regular", "003": "all-star", "004": "playoffs", "005": "play-in",
              "006": "cup"}
COLUMNS = ["game_id", "season", "game_date", "tipoff_utc", "home_team_id", "away_team_id", "home_team",
           "away_team", "status", "status_text", "home_score", "away_score", "arena", "is_neutral", "game_type",
           "source", "updated_at"]


def _now() -> datetime:
    return datetime.now(UTC)


def _status(code, postponed=None, text: str | None = None) -> str:
    t = str(text or "").upper()
    if "CANCEL" in t or "CNCL" in t or (postponed and str(postponed).upper().startswith("C")):
        return "cancelled"
    if (postponed and str(postponed).upper().startswith("P")) or (text and "PPD" in str(text).upper()):
        return "postponed"
    try:
        return STATUS_MAP.get(int(code), "scheduled")
    except (TypeError, ValueError):
        return "scheduled"


def normalize_schedule(df: pd.DataFrame, season: str, source: str = "nba_stats_schedule") -> pd.DataFrame:
    """ScheduleLeagueV2 frame -> fixtures rows (one per game_id)."""
    if df.empty:
        return pd.DataFrame(columns=COLUMNS)
    out = pd.DataFrame({
        "game_id": df["gameId"].astype(str).str.zfill(10),
        "season": season,
        "game_date": pd.to_datetime(df["gameDateEst"], errors="coerce").dt.strftime("%Y-%m-%d"),
        "tipoff_utc": pd.to_datetime(df["gameDateTimeUTC"], errors="coerce", utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "home_team_id": pd.to_numeric(df["homeTeam_teamId"], errors="coerce"),
        "away_team_id": pd.to_numeric(df["awayTeam_teamId"], errors="coerce"),
        "home_team": df["homeTeam_teamTricode"],
        "away_team": df["awayTeam_teamTricode"],
        "status": [_status(c, p, t) for c, p, t in zip(df["gameStatus"], df.get("postponedStatus", [None] * len(df)),
                                                       df["gameStatusText"])],
        "status_text": df["gameStatusText"].astype(str).str.strip(),
        "home_score": pd.to_numeric(df.get("homeTeam_score"), errors="coerce"),
        "away_score": pd.to_numeric(df.get("awayTeam_score"), errors="coerce"),
        "arena": df.get("arenaName"),
        "is_neutral": pd.to_numeric(df.get("isNeutral"), errors="coerce").fillna(0).astype(int),
        "source": source,
        "updated_at": _now().isoformat(timespec="seconds"),
    })
    out["game_type"] = out["game_id"].str[:3].map(GAME_TYPES).fillna("other")
    out.loc[out["status"] == "scheduled", ["home_score", "away_score"]] = None
    # placeholder/TBD games (e.g. undecided Cup knockouts) have no team ids yet
    out = out.dropna(subset=["home_team_id", "away_team_id", "game_date"])
    out = out[(out["home_team_id"] > 0) & (out["away_team_id"] > 0)]
    return out.drop_duplicates("game_id", keep="last")[COLUMNS]


def normalize_scoreboard(sb: dict) -> pd.DataFrame:
    games = sb.get("scoreboard", {}).get("games", [])
    rows = []
    for g in games:
        rows.append({
            "game_id": str(g["gameId"]).zfill(10), "season": None,
            "game_date": pd.to_datetime(g.get("gameEt") or g.get("gameTimeUTC")).strftime("%Y-%m-%d"),
            "tipoff_utc": pd.to_datetime(g.get("gameTimeUTC"), utc=True).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "home_team_id": g["homeTeam"]["teamId"], "away_team_id": g["awayTeam"]["teamId"],
            "home_team": g["homeTeam"]["teamTricode"], "away_team": g["awayTeam"]["teamTricode"],
            "status": _status(g.get("gameStatus"), text=g.get("gameStatusText")),
            "status_text": str(g.get("gameStatusText", "")).strip(),
            "home_score": g["homeTeam"].get("score"), "away_score": g["awayTeam"].get("score"),
            "arena": None, "is_neutral": None, "source": "nba_live_scoreboard",
            "updated_at": _now().isoformat(timespec="seconds"),
        })
    out = pd.DataFrame(rows, columns=[c for c in COLUMNS if c != "game_type"])
    out["game_type"] = out["game_id"].str[:3].map(GAME_TYPES).fillna("other")
    out.loc[out["status"] == "scheduled", ["home_score", "away_score"]] = None
    return out[COLUMNS]


def upsert_fixtures(rows: pd.DataFrame, db_path: Path | None = None) -> dict:
    """Insert new fixtures, update existing ones in place. Returns counts."""
    init_db(db_path)
    if rows.empty:
        return {"inserted": 0, "updated": 0}
    with get_connection(db_path) as conn:
        existing = {r[0] for r in conn.execute("SELECT game_id FROM fixtures")}
        payload = [tuple(None if pd.isna(v) else (v.item() if hasattr(v, "item") else v) for v in r)
                   for r in rows[COLUMNS].itertuples(index=False, name=None)]
        conn.executemany(
            f"""INSERT INTO fixtures({','.join(COLUMNS)}) VALUES ({','.join('?' * len(COLUMNS))})
                ON CONFLICT(game_id) DO UPDATE SET
                    status=excluded.status, status_text=excluded.status_text,
                    home_score=excluded.home_score, away_score=excluded.away_score,
                    tipoff_utc=COALESCE(excluded.tipoff_utc, fixtures.tipoff_utc),
                    game_date=COALESCE(excluded.game_date, fixtures.game_date),
                    season=COALESCE(excluded.season, fixtures.season),
                    arena=COALESCE(excluded.arena, fixtures.arena),
                    is_neutral=COALESCE(excluded.is_neutral, fixtures.is_neutral),
                    source=excluded.source, updated_at=excluded.updated_at""",
            payload)
    ids = set(rows["game_id"])
    return {"inserted": len(ids - existing), "updated": len(ids & existing)}


def refresh_schedule(season: str, db_path: Path | None = None, timeout: int = 60) -> dict:
    """Season schedule from stats.nba.com or the NBA CDN (``NBA_EDGE_DATA_SOURCE``: stats | cdn | auto)."""
    from nba_edge.ingestion.cdn_source import data_source
    src, source = data_source(), "nba_stats_schedule"
    df = None
    if src != "cdn":
        try:
            from nba_api.stats.endpoints import scheduleleaguev2
            df = scheduleleaguev2.ScheduleLeagueV2(season=season, league_id="00", timeout=timeout).get_data_frames()[0]
        except Exception as exc:
            if src != "auto":
                raise RuntimeError(f"NBA schedule request failed: {type(exc).__name__}: {exc}") from exc
    if df is None:
        try:
            from nba_edge.ingestion.cdn_source import schedule_frame
            df, source = schedule_frame(season, timeout), "nba_cdn_schedule"
        except Exception as exc:
            raise RuntimeError(f"NBA CDN schedule request failed: {type(exc).__name__}: {exc}") from exc
    rows = normalize_schedule(df, season, source=source)
    return {**upsert_fixtures(rows, db_path), "games": len(rows), "season": season}


def refresh_live(db_path: Path | None = None, timeout: int = 30) -> dict:
    try:
        from nba_api.live.nba.endpoints import scoreboard
        sb = scoreboard.ScoreBoard(timeout=timeout).get_dict()
    except Exception as exc:
        raise RuntimeError(f"NBA live scoreboard request failed: {type(exc).__name__}: {exc}") from exc
    rows = normalize_scoreboard(sb)
    return {**upsert_fixtures(rows, db_path), "games": len(rows),
            "scoreboard_date": sb.get("scoreboard", {}).get("gameDate")}


def load_fixtures(db_path: Path | None = None, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    q, params = "SELECT * FROM fixtures", []
    if start and end:
        q += " WHERE game_date BETWEEN ? AND ?"
        params = [start, end]
    return read_sql(q + " ORDER BY tipoff_utc, game_id", tuple(params), path=db_path)


def is_predictable(fx: dict | pd.Series, now: datetime | None = None) -> tuple[bool, str]:
    """Only scheduled games whose tipoff has not passed may be predicted."""
    now = now or _now()
    if fx["status"] != "scheduled":
        return False, f"Game is {fx['status']}; predictions are only made before tipoff."
    tip = pd.to_datetime(fx.get("tipoff_utc"), utc=True, errors="coerce")
    if pd.isna(tip):
        return False, "Tipoff time unknown."
    if tip <= pd.Timestamp(now):
        return False, "Tipoff time has passed; the game may be in progress."
    return True, "ok"


def current_season_label(today=None) -> str:
    today = today or _now().date()
    start = today.year if today.month >= 8 else today.year - 1
    return f"{start}-{(start + 1) % 100:02d}"
