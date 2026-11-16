"""Read-only data access and game eligibility for the totals module.

The application database is opened with a read-only SQLite URI (``mode=ro``), so nothing in this module can
write to it. A game is eligible for training / evaluation only if:

* it has exactly one home and one away row with both point totals;
* both rows carry a final result (WL = W / L, opposite) consistent with the score;
* both rows show at least ``MIN_COMPLETE_TEAM_MINUTES`` team minutes (no in-progress snapshots);
* if an official final fixture exists, its score agrees with the stored score.

Every excluded game is returned with its reason.
"""

from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path

import pandas as pd

from nba_edge.config import get_db_path
from nba_edge.totals.config import MIN_COMPLETE_TEAM_MINUTES, TotalsConfig


def connect_readonly(db_path: Path | None = None) -> sqlite3.Connection:
    path = Path(db_path or get_db_path()).resolve()
    if not path.exists():
        raise FileNotFoundError(f"database not found: {path}")
    return sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=30)


def read_sql_ro(query: str, params: tuple = (), db_path: Path | None = None) -> pd.DataFrame:
    with connect_readonly(db_path) as conn:
        return pd.read_sql_query(query, conn, params=params)


def load_team_games(db_path: Path | None = None) -> pd.DataFrame:
    return read_sql_ro("SELECT * FROM team_games ORDER BY game_date, game_id, team_id", db_path=db_path)


def load_final_fixtures(db_path: Path | None = None) -> pd.DataFrame:
    try:
        return read_sql_ro("SELECT game_id, home_team_id, away_team_id, home_score, away_score FROM fixtures "
                           "WHERE status='final' AND home_score IS NOT NULL AND away_score IS NOT NULL",
                           db_path=db_path)
    except Exception:  # databases without a fixtures table (old imports / tests)
        return pd.DataFrame(columns=["game_id", "home_team_id", "away_team_id", "home_score", "away_score"])


def eligible_games(tg: pd.DataFrame, fixtures: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (team_games of eligible games only, exclusions[game_id, season, game_date, reason])."""
    if tg.empty:
        return tg, pd.DataFrame(columns=["game_id", "season", "game_date", "reason"])
    g = tg.groupby("game_id")
    info = g.agg(season=("season", "first"), game_date=("game_date", "first"), rows=("team_id", "size"),
                 homes=("is_home", lambda s: int((s == 1).sum())), aways=("is_home", lambda s: int((s == 0).sum())),
                 pts_missing=("pts", lambda s: int(s.isna().sum())),
                 wl_set=("wl", lambda s: "".join(sorted(s.dropna().astype(str)))),
                 min_min=("min", "min"))
    reason = pd.Series(None, index=info.index, dtype=object)

    def flag(mask, why):
        reason[mask & reason.isna()] = why

    flag((info["rows"] != 2) | (info["homes"] != 1) | (info["aways"] != 1), "not exactly one home and one away row")
    flag(info["pts_missing"] > 0, "points missing")
    flag(info["wl_set"] != "LW", "no final result (WL missing or inconsistent)")
    flag(info["min_min"].notna() & (info["min_min"] < MIN_COMPLETE_TEAM_MINUTES), "incomplete game (team minutes)")

    # winner by WL must agree with the score
    pts = tg.pivot_table(index="game_id", columns="is_home", values="pts", aggfunc="first")
    wl_home = tg[tg["is_home"] == 1].set_index("game_id")["wl"]
    if {0, 1} <= set(pts.columns):
        home_won = (pts[1] > pts[0]).reindex(info.index)
        wl_says = (wl_home.reindex(info.index) == "W")
        flag((reason.isna()) & home_won.notna() & (home_won != wl_says), "WL disagrees with score")

    if fixtures is not None and len(fixtures):
        f = fixtures.set_index("game_id")
        common = info.index.intersection(f.index)
        if len(common) and {0, 1} <= set(pts.columns):
            p = pts.loc[common]
            home_ids = tg[tg["is_home"] == 1].set_index("game_id")["team_id"].reindex(common)
            fx = f.loc[common]
            same_orient = home_ids.astype("Int64") == fx["home_team_id"].astype("Int64")
            mism = same_orient & ((p[1] != fx["home_score"]) | (p[0] != fx["away_score"]))
            mism |= ~same_orient & ((p[1] != fx["away_score"]) | (p[0] != fx["home_score"]))
            flag(pd.Series(mism, index=common).reindex(info.index, fill_value=False),
                 "score disagrees with official final fixture")

    excl = info.loc[reason.notna(), ["season", "game_date"]].assign(reason=reason[reason.notna()]).reset_index()
    ok_ids = info.index[reason.isna()]
    return tg[tg["game_id"].isin(ok_ids)].reset_index(drop=True), excl


def season_end_date(season: str) -> date:
    """Regular season + playoffs are over by 1 July of the season's end year (same rule as the ML audit)."""
    return date(int(season[:4]) + 1, 7, 1)


def complete_seasons(tg: pd.DataFrame, cfg: TotalsConfig, today: date | None = None) -> list[str]:
    today = today or date.today()
    n = tg.groupby("season")["game_id"].nunique()
    return sorted(s for s, k in n.items() if today >= season_end_date(s) and k >= cfg.min_games_per_season)
