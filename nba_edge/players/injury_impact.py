"""Injury impact: how much of each team's usual playing time is missing, from the official NBA injury report.

For each player on the latest report published before a game (``injury_reports.known_before``, so nothing from
after the cut-off is used), take his average minutes over his team's last 10 games (a missed game counts as 0, so a
player out for weeks adds little: the team's recent results already show his absence) and weight it by status:

    out 1.0 · doubtful 0.8 · questionable 0.4 · probable 0.1

Missing share = weighted minutes / 240 (a full game of five players). The game's injury edge is the away team's
missing share minus the home team's: positive helps the home team.

``evaluate`` tests whether the edge says anything Pinnacle's closing price does not already say (a logistic
regression of the home result on Pinnacle's log-odds and the edge). It needs a few hundred games with reports, so
``backfill`` collects older reports a few days per run.

Settings (environment):
  NBA_EDGE_INJURY_BACKFILL_SINCE   earliest day to backfill (default 2025-10-21)
  NBA_EDGE_INJURY_BACKFILL_DAYS    days per run (default 15; 0 turns the backfill off)
"""

from __future__ import annotations

import math
import os
import re
import unicodedata
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from nba_edge.db import get_connection, init_db, read_sql
from nba_edge.teams import tricode_for

ET = ZoneInfo("America/New_York")
WEIGHTS = {"out": 1.0, "doubtful": 0.8, "questionable": 0.4, "probable": 0.1}
TEAM_MINUTES = 240.0
RECENT_GAMES = 10
LEAD = timedelta(minutes=30)
MIN_EVAL_GAMES = 200
_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}
_CURSOR = "injury_backfill_cursor"


# ---------------------------------------------------------------- names

def norm_name(name: str | None) -> str:
    """'Doncic, Luka' / 'Luka Dončić' -> 'luka doncic'; 'Jackson Jr., Jaren' -> 'jaren jackson jr'."""
    if not name:
        return ""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    if "," in s:
        last, first = s.split(",", 1)
        last_parts = last.split()
        suffix = [p for p in last_parts if p.lower().strip(".") in _SUFFIXES]
        last = " ".join(p for p in last_parts if p not in suffix)
        s = f"{first} {last} {' '.join(suffix)}"
    s = re.sub(r"[^a-z0-9 ]", "", s.lower().replace("-", " ").replace(".", ""))
    return " ".join(s.split())


def _loose(n: str) -> str:
    return " ".join(p for p in n.split() if p not in _SUFFIXES)


# ---------------------------------------------------------------- minutes

def team_minutes(team: str, before: str, db_path: Path | None = None, n: int = RECENT_GAMES) -> dict[str, float]:
    """Average minutes per player over ``team``'s last ``n`` games before ``before`` (YYYY-MM-DD); missed games
    count as 0. Keys are normalised names (and the same without a suffix)."""
    g = read_sql("""SELECT DISTINCT game_id, game_date FROM player_games
                    WHERE team_abbreviation = ? AND game_date < ? ORDER BY game_date DESC LIMIT ?""",
                 (team, before, n), path=db_path)
    if g.empty:
        return {}
    ids = list(g["game_id"])
    pg = read_sql(f"""SELECT player_name, min FROM player_games WHERE team_abbreviation = ?
                      AND game_id IN ({','.join('?' * len(ids))})""", (team, *ids), path=db_path)
    pg["min"] = pd.to_numeric(pg["min"], errors="coerce").fillna(0.0)
    avg = pg.groupby("player_name")["min"].sum() / len(ids)
    out: dict[str, float] = {}
    for name, m in avg.items():
        k = norm_name(name)
        out[k] = float(m)
        out.setdefault(_loose(k), float(m))
    return out


def team_missing(game_date: str, team: str, cutoff_et: datetime, db_path: Path | None = None) -> dict:
    """Missing share of ``team``'s minutes for that game from the latest report at or before the cut-off."""
    from nba_edge.players.injury_reports import known_before
    rep = known_before(game_date, team, cutoff_et, db_path)
    if rep.empty:
        return {"team": team, "reported": False, "share": None, "players": []}
    if (rep["status"] == "not_submitted").all():
        return {"team": team, "reported": False, "share": None, "players": [], "report": rep["report_ts_et"].iloc[0]}
    mins = team_minutes(team, game_date, db_path)
    players, total = [], 0.0
    for r in rep.itertuples():
        w = WEIGHTS.get(r.status)
        if not w or not r.player_name:
            continue
        k = norm_name(r.player_name)
        m = mins.get(k, mins.get(_loose(k), 0.0))
        total += w * m
        players.append({"player": k.title(), "status": r.status, "minutes": round(m, 1), "reason": r.reason})
    players.sort(key=lambda p: -p["minutes"] * WEIGHTS[p["status"]])
    return {"team": team, "reported": True, "share": total / TEAM_MINUTES, "players": players,
            "report": rep["report_ts_et"].iloc[0]}


def game_impact(game_date: str, home: str, away: str, cutoff_et: datetime, db_path: Path | None = None) -> dict:
    h = team_missing(game_date, home, cutoff_et, db_path)
    a = team_missing(game_date, away, cutoff_et, db_path)
    edge = None if h["share"] is None or a["share"] is None else a["share"] - h["share"]
    return {"home": h, "away": a, "edge": edge}


def _tip_et(tip) -> datetime | None:
    t = pd.to_datetime(tip, utc=True, errors="coerce")
    return None if pd.isna(t) else t.tz_convert(ET).to_pydatetime()


def todays_impact(day: date, db_path: Path | None = None, now: datetime | None = None) -> pd.DataFrame:
    """One row per game that day: each team's missing share, the edge and the main absences."""
    now = (now or datetime.now(UTC)).astimezone(ET)
    fx = read_sql("""SELECT game_id, tipoff_utc, home_team, away_team FROM fixtures WHERE game_date = ?
                     AND status != 'cancelled' ORDER BY tipoff_utc""", (day.isoformat(),), path=db_path)
    rows = []
    for f in fx.itertuples():
        tip = _tip_et(f.tipoff_utc)
        cutoff = now if tip is None else min(now, tip - LEAD)
        home, away = tricode_for(abbr=f.home_team) or f.home_team, tricode_for(abbr=f.away_team) or f.away_team
        g = game_impact(day.isoformat(), home, away, cutoff, db_path)
        rows.append({"game_id": f.game_id, "tipoff_utc": f.tipoff_utc, "home_team": home, "away_team": away,
                     "home_missing": g["home"]["share"], "away_missing": g["away"]["share"], "edge": g["edge"],
                     "home_out": _short(g["home"]["players"]), "away_out": _short(g["away"]["players"])})
    return pd.DataFrame(rows, columns=["game_id", "tipoff_utc", "home_team", "away_team", "home_missing",
                                       "away_missing", "edge", "home_out", "away_out"])


def _short(players: list[dict], n: int = 3) -> str:
    keep = [p for p in players if p["minutes"] >= 10][:n]
    return ", ".join(f"{p['player']} ({p['status']}, {p['minutes']:.0f} min)" for p in keep)


# ---------------------------------------------------------------- does it add anything?

def history(db_path: Path | None = None) -> pd.DataFrame:
    """Finished games that have a stored report: home result, injury edge and Pinnacle's closing home chance."""
    days = read_sql("SELECT DISTINCT game_date FROM injury_report_entries", path=db_path)["game_date"]
    if days.empty:
        return pd.DataFrame(columns=["game_id", "home_win", "edge", "pinnacle"])
    d = list(days)
    tg = read_sql(f"""SELECT game_id, game_date, team_abbreviation, wl FROM team_games
                      WHERE is_home = 1 AND wl IN ('W','L') AND game_date IN ({','.join('?' * len(d))})""",
                  tuple(d), path=db_path)
    opp = read_sql(f"""SELECT game_id, team_abbreviation AS away FROM team_games
                       WHERE is_home = 0 AND game_date IN ({','.join('?' * len(d))})""", tuple(d), path=db_path)
    tg = tg.merge(opp, on="game_id", how="inner")
    fx = read_sql("SELECT game_id, tipoff_utc FROM fixtures", path=db_path)
    tg = tg.merge(fx, on="game_id", how="left")
    sc = read_sql("""SELECT game_id, bookmaker, first_odds, second_odds FROM sharp_closes WHERE market = 'moneyline'
                     ORDER BY bookmaker""", path=db_path).drop_duplicates("game_id")
    pin = {r.game_id: (1 / r.first_odds) / (1 / r.first_odds + 1 / r.second_odds) for r in sc.itertuples()}
    rows = []
    for r in tg.itertuples():
        tip = _tip_et(r.tipoff_utc) or datetime.fromisoformat(r.game_date).replace(hour=19, tzinfo=ET)
        home = tricode_for(abbr=r.team_abbreviation) or r.team_abbreviation
        away = tricode_for(abbr=r.away) or r.away
        g = game_impact(r.game_date, home, away, tip - LEAD, db_path)
        if g["edge"] is None:
            continue
        rows.append({"game_id": r.game_id, "home_win": 1 if r.wl == "W" else 0, "edge": g["edge"],
                     "pinnacle": pin.get(r.game_id)})
    return pd.DataFrame(rows, columns=["game_id", "home_win", "edge", "pinnacle"])


def _logit_fit(X: np.ndarray, y: np.ndarray, iters: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Logistic regression by Newton steps; returns coefficients and standard errors."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + 1e-9 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.max(np.abs(step)) < 1e-8:
            break
    p = 1 / (1 + np.exp(-X @ b))
    cov = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]) + 1e-9 * np.eye(X.shape[1]))
    return b, np.sqrt(np.diag(cov))


def evaluate(db_path: Path | None = None, hist: pd.DataFrame | None = None) -> dict:
    """Does the injury edge predict results beyond Pinnacle's price? Plain verdict plus the numbers."""
    h = history(db_path) if hist is None else hist
    n = len(h)
    if n < MIN_EVAL_GAMES:
        return {"state": "too early", "games": n,
                "text": f"{n} games with an injury report so far; the test needs {MIN_EVAL_GAMES}."}
    with_pin = h.dropna(subset=["pinnacle"])
    y = None
    if len(with_pin) >= MIN_EVAL_GAMES:
        y = with_pin["home_win"].to_numpy(float)
        lp = np.array([math.log(p / (1 - p)) for p in with_pin["pinnacle"].clip(1e-6, 1 - 1e-6)])
        X = np.column_stack([np.ones(len(y)), lp, with_pin["edge"].to_numpy(float)])
        against = "Pinnacle's closing price"
    else:
        y = h["home_win"].to_numpy(float)
        X = np.column_stack([np.ones(len(y)), h["edge"].to_numpy(float)])
        against = "nothing (too few Pinnacle closing prices yet)"
    b, se = _logit_fit(X, y)
    coef, err = float(b[-1]), float(se[-1])
    z = coef / err if err > 0 else 0.0
    if z >= 2:
        state, text = "adds", f"Injury impact adds information beyond {against} (z = {z:.1f}, {len(y)} games)."
    elif z <= -2:
        state, text = "backwards", f"Injury impact points the wrong way against {against} (z = {z:.1f})."
    else:
        state, text = "nothing", (f"No sign yet that injury impact adds anything beyond {against} "
                                  f"(z = {z:.1f}, {len(y)} games).")
    return {"state": state, "games": len(y), "coef": coef, "se": err, "z": z, "against": against, "text": text}


# ---------------------------------------------------------------- collecting older reports

def backfill(db_path: Path | None = None, days: int | None = None, since: date | None = None,
             today: date | None = None, fetch=None) -> dict:
    """Collect older injury reports, ``days`` calendar days per run, walking back from the day before yesterday to
    ``since``. The position is kept in schema_meta so each run continues where the last one stopped."""
    try:
        days = int(os.environ.get("NBA_EDGE_INJURY_BACKFILL_DAYS", "15")) if days is None else days
    except ValueError:
        days = 15
    if days <= 0:
        return {"skipped": "NBA_EDGE_INJURY_BACKFILL_DAYS=0"}
    since = since or date.fromisoformat(os.environ.get("NBA_EDGE_INJURY_BACKFILL_SINCE", "2025-10-21"))
    from nba_edge.players import injury_reports
    init_db(db_path)
    today = today or datetime.now(UTC).astimezone(ET).date()
    cur = read_sql("SELECT value FROM schema_meta WHERE key = ?", (_CURSOR,), path=db_path)
    start = date.fromisoformat(cur["value"].iloc[0]) if not cur.empty else today - timedelta(days=2)
    if start < since:
        return {"done": True, "since": since.isoformat()}
    end = max(since, start - timedelta(days=days - 1))
    kw = {} if fetch is None else {"fetch": fetch}
    out = injury_reports.backfill(end, start, db_path, **kw)
    with get_connection(db_path) as conn:
        conn.execute("INSERT OR REPLACE INTO schema_meta(key, value) VALUES (?, ?)",
                     (_CURSOR, (end - timedelta(days=1)).isoformat()))
    return {**out, "from": end.isoformat(), "to": start.isoformat()}
