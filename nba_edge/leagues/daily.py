"""Daily cycle for other leagues: refresh games and odds, predict upcoming games once, settle finished ones.

Every pipeline run calls ``cycle(league)``; each step is idempotent:
    refresh   ESPN scoreboard for yesterday .. tomorrow (US Eastern): results, fixtures and pre-tipoff odds
    predict   every scheduled game tipping off within ``NBA_EDGE_LEAGUE_HORIZON_HOURS`` (default 36) that has no
              prediction from the current model version yet; the odds stored at that moment are saved with it
    settle    fill the final score and whether the pick was right
On the first run for a league (fewer than ``MIN_HISTORY`` final games stored) the previous and current season
are backfilled first, because the rating model needs them.
"""

from __future__ import annotations

import math
import os
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from nba_edge.db import get_connection, init_db, read_sql
from nba_edge.leagues import LEAGUES, espn, model, store

ET = ZoneInfo("America/New_York")
MODEL_VERSION = {"ncaab": "ncaab-ratings-v1", "nhl": "nhl-ratings-v1"}
MIN_HISTORY = 2000
PRED_COLS = ["league", "game_id", "created_at", "model_version", "game_date", "tipoff_utc", "home_id", "home_name",
             "home_abbr", "away_id", "away_name", "away_abbr", "neutral", "home_win_prob", "pred_home_pts",
             "pred_away_pts", "pred_margin", "pred_total", "home_games", "away_games", "spread_home", "total_line",
             "ml_home", "ml_away", "odds_provider"]


def enabled_leagues() -> list[str]:
    raw = os.environ.get("NBA_EDGE_LEAGUES")
    names = list(LEAGUES) if raw is None else [x.strip() for x in raw.split(",") if x.strip()]  # 'none' -> []
    return [x for x in names if x in LEAGUES]


def horizon_hours() -> float:
    try:
        return float(os.environ.get("NBA_EDGE_LEAGUE_HORIZON_HOURS", "") or 36)
    except ValueError:
        return 36.0


def _et_today(now: datetime) -> date:
    return now.astimezone(ET).date()


def season_start(league: str, season: int) -> date:
    return date(season - 1, LEAGUES[league]["season_start_month"], 1)


def ensure_history(league: str, db_path: Path | None = None, now: datetime | None = None, fetch=espn.fetch_range) -> int:
    """Backfill the previous and current season when the league has (almost) no stored results."""
    init_db(db_path)
    n = read_sql("SELECT COUNT(*) n FROM league_games WHERE league=? AND status='final'", (league,),
                 path=db_path)["n"].iloc[0]
    if n >= LEAGUES[league].get("min_history", MIN_HISTORY):
        return 0
    today = _et_today(now or datetime.now(UTC))
    season = espn.season_of(league, today)
    rows = fetch(league, season_start(league, season - 1), today)
    return store.upsert_games(rows, db_path)


def refresh(league: str, db_path: Path | None = None, now: datetime | None = None, fetch=espn.fetch_range) -> int:
    today = _et_today(now or datetime.now(UTC))
    return store.upsert_games(fetch(league, today - timedelta(days=1), today + timedelta(days=1)), db_path)


def predict(league: str, db_path: Path | None = None, now: datetime | None = None,
            params: model.Params | None = None) -> int:
    """Predict upcoming games that have no prediction from the current model version."""
    init_db(db_path)
    now = now or datetime.now(UTC)
    params = params or model.params_for(league)
    version = MODEL_VERSION[league]
    games = model.prepare(store.load_games(league, db_path))
    if games.empty:
        return 0
    tip = pd.to_datetime(games["tipoff_utc"], utc=True, errors="coerce")
    done = set(read_sql("SELECT game_id FROM league_predictions WHERE league=? AND model_version=?",
                        (league, version), path=db_path)["game_id"])
    todo = games[(games["status"] == "scheduled") & (tip > now) & (tip <= now + timedelta(hours=horizon_hours()))
                 & ~games["game_id"].isin(done)]
    if todo.empty:
        return 0
    stamp = now.isoformat(timespec="seconds")
    rows = []
    for day, day_games in todo.groupby("date"):
        f = model.fit(games, day, int(day_games["season"].iloc[0]), params)
        if f is None:
            continue
        for r in day_games.to_dict(orient="records"):
            pr = f.predict(r["home_id"], r["away_id"], int(r["neutral"]), params)
            rows.append({**{k: r.get(k) for k in PRED_COLS if k in r}, "league": league, "created_at": stamp,
                         "model_version": version, "home_win_prob": pr["home_win_prob"],
                         "pred_home_pts": pr["pred_home_pts"], "pred_away_pts": pr["pred_away_pts"],
                         "pred_margin": pr["pred_margin"], "pred_total": pr["pred_total"],
                         "home_games": int(f.n_games.get(r["home_id"], 0)),
                         "away_games": int(f.n_games.get(r["away_id"], 0))})
    if not rows:
        return 0
    with get_connection(db_path) as conn:
        cur = conn.executemany(
            f"INSERT OR IGNORE INTO league_predictions({','.join(PRED_COLS)}) VALUES ({','.join('?' * len(PRED_COLS))})",
            [tuple(_clean(r.get(c)) for c in PRED_COLS) for r in rows])
        return cur.rowcount


def _clean(v):
    if v is None:
        return None
    if hasattr(v, "item"):
        v = v.item()
    return None if isinstance(v, float) and math.isnan(v) else v


def settle(league: str, db_path: Path | None = None, now: datetime | None = None) -> int:
    init_db(db_path)
    stamp = (now or datetime.now(UTC)).isoformat(timespec="seconds")
    final = ("(SELECT g.{c} FROM league_games g WHERE g.league = p.league AND g.game_id = p.game_id "
             "AND g.status = 'final')")
    hs, as_ = final.format(c="home_score"), final.format(c="away_score")
    with get_connection(db_path) as conn:   # one statement: the settle-once trigger blocks a second update
        cur = conn.execute(
            f"""UPDATE league_predictions AS p SET home_score = {hs}, away_score = {as_}, settled_at = ?,
                       correct = CASE WHEN (p.home_win_prob >= 0.5) = ({hs} > {as_}) THEN 1 ELSE 0 END
                WHERE p.league = ? AND p.settled_at IS NULL AND {hs} IS NOT NULL AND {as_} IS NOT NULL
                  AND {hs} <> {as_}""", (stamp, league))
        return cur.rowcount


def cycle(league: str, db_path: Path | None = None, now: datetime | None = None, fetch=espn.fetch_range) -> dict:
    """One pipeline pass for a league. Returns counts per step."""
    out = {"backfilled": ensure_history(league, db_path, now, fetch)}
    out["refreshed"] = refresh(league, db_path, now, fetch)
    out["settled"] = settle(league, db_path, now)
    out["predicted"] = predict(league, db_path, now)
    return out


def load_predictions(league: str, db_path: Path | None = None) -> pd.DataFrame:
    init_db(db_path)
    return read_sql("SELECT * FROM league_predictions WHERE league = ? ORDER BY tipoff_utc, prediction_id",
                    (league,), path=db_path)
