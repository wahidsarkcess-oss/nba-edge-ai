"""Best Markets: the strongest over/under lines for upcoming football and NBA games. Read-only.

A list ranked by chance alone is useless: Over 0.5 goals tops nearly every match and pays almost nothing. So the
reader sets a minimum chance (the bar) and each game shows the *tightest* line that still clears it, at most one Over
and one Under: the highest Over line and the lowest Under line. Of the lines above the bar, that is the one a
bookmaker pays most for. A game with no line above the bar is left out.

Chances come from what the app already produces; there is no new model here:

* football goals: the goals screener (``leagues.goals``). Under 1.5 and Under 2.5 are the other side of Over 1.5 and
  Over 2.5. Where a bookmaker posts the 2.5 or 3.5 line, the screener's market-adjusted estimate is used;
* NBA game totals: the active totals model (``active_models``) and its own interval, read as whole points
  (``market_intel.distributions``) at half-point lines, so nothing can push.

``record`` applies the same rule to finished games, using only chances that existed before each game.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.db import read_sql

BARS = (0.60, 0.70, 0.75, 0.80, 0.85, 0.90)
DEFAULT_BAR = 0.80
# market -> (label, side, line, screener column, take the other side); overs from tight to loose, then unders
GOALS = {
    "o25": ("Over 2.5", "over", 2.5, "p_o25", False),
    "o15": ("Over 1.5", "over", 1.5, "p_o15", False),
    "o05": ("Over 0.5", "over", 0.5, "p_o05", False),
    "u15": ("Under 1.5", "under", 1.5, "p_o15", True),
    "u25": ("Under 2.5", "under", 2.5, "p_o25", True),
    "u35": ("Under 3.5", "under", 3.5, "p_u35", False),
    "u45": ("Under 4.5", "under", 4.5, "p_u45", False),
    "u55": ("Under 5.5", "under", 5.5, "p_u55", False),
}
NBA_LINES = np.arange(130.5, 300.0, 5.0)   # 130.5, 135.5, ... 295.5 points
COLUMNS = ["sport", "league", "game_id", "t", "match", "side", "line", "label", "prob", "price"]


def fair_odds(prob: float) -> float:
    """Decimal odds at which a bet breaks even if the chance is right."""
    return 1.0 / prob


def _goal_chance(df: pd.DataFrame, market: str) -> pd.Series:
    """Chance of one goals market; at a priced 2.5 / 3.5 line the screener's market-adjusted estimate."""
    _, side, line, col, flip = GOALS[market]
    p = pd.to_numeric(df[col], errors="coerce")
    p = 1 - p if flip else p
    if line in (2.5, 3.5) and "est_over" in df:
        est = pd.to_numeric(df["est_over" if side == "over" else "est_under"], errors="coerce")
        p = est.where((pd.to_numeric(df["total_line"], errors="coerce") == line) & est.notna(), p)
    return p


def football_picks(df: pd.DataFrame, bar: float = DEFAULT_BAR, markets=None) -> pd.DataFrame:
    """The tightest Over and Under per match of a ``goals.screen`` frame whose chance is at least ``bar``.
    ``markets`` limits the lines considered. Finished matches also get ``won``."""
    if df.empty:
        return pd.DataFrame(columns=[*COLUMNS, "won"])
    parts = []
    for side in ("over", "under"):
        taken = pd.Series(False, index=df.index)
        for m, (label, s, line, _, _) in GOALS.items():
            if s != side or (markets is not None and m not in markets):
                continue
            p = _goal_chance(df, m)
            ok = (p >= bar) & ~taken
            taken |= ok
            d = df[ok]
            price = d["total_over" if side == "over" else "total_under"].where(d["total_line"] == line)
            goals = pd.to_numeric(d["home_score"], errors="coerce") + pd.to_numeric(d["away_score"], errors="coerce")
            won = (goals > line) if side == "over" else (goals < line)
            parts.append(pd.DataFrame({
                "sport": "Football", "league": d["league"], "game_id": d["game_id"].astype(str), "t": d["t"],
                "match": d["home_name"].astype(str) + " vs " + d["away_name"].astype(str), "side": side, "line": line,
                "label": label + " goals", "prob": p[ok], "price": pd.to_numeric(price, errors="coerce"),
                "won": won.astype(float).where((d["status"] == "final") & goals.notna())}))
    parts = [p for p in parts if len(p)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[*COLUMNS, "won"])


def nba_games(db_path: Path | None = None) -> pd.DataFrame:
    """The latest saved prediction per NBA game with the total the app shows (active totals model)."""
    from nba_edge.active_models import active_totals
    p = read_sql("SELECT game_id, tipoff_utc, home_team, away_team, model_version, created_at, pred_total, total_lo, "
                 "total_hi, interval_level, actual_home_pts, actual_away_pts, settled_at FROM predictions "
                 "WHERE game_id IS NOT NULL ORDER BY prediction_id", path=db_path)
    if p.empty:
        return p
    p = p.drop_duplicates("game_id", keep="last").reset_index(drop=True)
    p = p.join(active_totals(p, db_path)[["active_total", "active_total_lo", "active_total_hi"]])
    p["t"] = pd.to_datetime(p["tipoff_utc"], utc=True, errors="coerce")
    return p.dropna(subset=["t"])


def nba_picks(games: pd.DataFrame, bar: float = DEFAULT_BAR) -> pd.DataFrame:
    """The highest Over and the lowest Under total per game whose chance is at least ``bar``."""
    from nba_edge.market_intel.distributions import (
        DEFAULT_LEVEL,
        discrete_normal,
        sigma_from_interval,
    )
    from nba_edge.teams import full_name
    rows = []
    for g in games.to_dict(orient="records"):
        level = g.get("interval_level")
        sigma = sigma_from_interval(g["active_total_lo"], g["active_total_hi"],
                                    DEFAULT_LEVEL if level is None or pd.isna(level) else level)
        if sigma is None or pd.isna(g["active_total"]):
            continue
        pts, prob = discrete_normal(float(g["active_total"]), sigma)
        over = np.array([prob[pts > ln].sum() for ln in NBA_LINES])
        final = g.get("actual_home_pts"), g.get("actual_away_pts")
        total = None if any(v is None or pd.isna(v) for v in final) else sum(final)
        for side, chance in (("over", over), ("under", 1 - over)):
            hit = np.flatnonzero(chance >= bar)
            if not len(hit):
                continue
            i = hit[-1] if side == "over" else hit[0]
            line = float(NBA_LINES[i])
            won = np.nan if total is None else float(total > line if side == "over" else total < line)
            rows.append({"sport": "NBA", "league": "nba", "game_id": str(g["game_id"]), "t": g["t"],
                         "match": f"{full_name(g['away_team'])} at {full_name(g['home_team'])}", "side": side,
                         "line": line, "label": f"{side.title()} {line:g} points", "prob": float(chance[i]),
                         "price": np.nan, "won": won})
    return pd.DataFrame(rows, columns=[*COLUMNS, "won"])


def upcoming(picks: pd.DataFrame, now, hours: float) -> pd.DataFrame:
    """Picks of games starting within ``hours``, soonest first and the likelier side first."""
    if picks.empty:
        return picks
    now = pd.Timestamp(now)
    p = picks[(picks["t"] > now) & (picks["t"] <= now + pd.Timedelta(hours=hours)) & picks["won"].isna()]
    return p.sort_values(["t", "match", "prob"], ascending=[True, True, False]).reset_index(drop=True)


def record(picks: pd.DataFrame, since=None) -> pd.DataFrame:
    """How often the same rule landed on finished games, per line type, against the average stated chance."""
    cols = ["market", "picks", "landed", "avg_chance"]
    d = picks.dropna(subset=["won"])
    if since is not None and len(d):
        d = d[d["t"] >= pd.Timestamp(since)]
    if d.empty:
        return pd.DataFrame(columns=cols)
    # NBA lines differ per game, so they are grouped by side
    name = np.where(d["sport"] == "NBA", "NBA " + d["side"].str.title() + " (points)", d["label"])
    out = d.groupby(name).agg(picks=("won", "size"), landed=("won", "mean"), avg_chance=("prob", "mean"))
    return out.rename_axis("market").reset_index().sort_values("picks", ascending=False)[cols].reset_index(drop=True)
