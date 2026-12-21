"""The headline NBA home-win chance: mostly the bookmakers' odds, partly the app's model. Read-only.

Why (178 settled games with odds at prediction time, Nov 15 - Dec 20 2026): the bookmakers' margin-free chance was
more accurate than the model's own. With the weight fixed beforehand at the goals screener's 80 % odds / 20 % model
(``leagues.goals.MODEL_WEIGHT_DEFAULT``), the combined chance scored Brier 0.228 against 0.233 for the model and
picked 62 % of winners against 60 %. It was better in both halves of the period and also with the last odds before
tip-off (222 games). The bootstrap chance that it is really better is about 0.87-0.92, short of the 0.95 the app asks
of a new model, so this changes only what is *shown*; ``record`` keeps scoring it.

The stored prediction is never changed. Model-vs-market evidence, expected value, the accumulator and phone alerts
keep using the model's own chance: with the odds mixed in, those checks would compare the odds with themselves.

``NBA_EDGE_NBA_MODEL_WEIGHT`` sets the model's share (default 0.2; 1 = model only, as before).
"""

from __future__ import annotations

import os
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd

from nba_edge.db import read_sql
from nba_edge.markets.moneyline_rule import no_vig_home
from nba_edge.markets.value import blend

MODEL_WEIGHT_DEFAULT = 0.2
LEVELS = ("toss-up", "lean", "moderate", "strong")   # the confidence labels of ml.predict, by the same thresholds


def model_weight() -> float:
    try:
        return min(max(float(os.environ.get("NBA_EDGE_NBA_MODEL_WEIGHT", "") or MODEL_WEIGHT_DEFAULT), 0.0), 1.0)
    except ValueError:
        return MODEL_WEIGHT_DEFAULT


def market_home(game_ids, db_path: Path | None = None) -> dict[str, float]:
    """{game_id: margin-free home-win chance}: the median over bookmakers of each one's last price before tip-off."""
    ids = sorted({str(g) for g in game_ids if g is not None})
    out: dict[str, float] = {}
    for i in range(0, len(ids), 500):   # stay under SQLite's variable limit
        part = ids[i:i + 500]
        q = read_sql("SELECT q.game_id, q.bookmaker, q.snapshot_id, q.selection, q.decimal_odds FROM market_quotes q "
                     "JOIN odds_snapshots s ON s.snapshot_id = q.snapshot_id WHERE q.market_key = 'moneyline' "
                     f"AND s.pre_tipoff = 1 AND q.game_id IN ({','.join('?' * len(part))}) "
                     "ORDER BY q.captured_at_utc, q.snapshot_id", tuple(part), path=db_path)
        if q.empty:
            continue
        # both sides must come from the same snapshot; the last complete one per bookmaker counts
        w = q.pivot_table(index=["game_id", "bookmaker", "snapshot_id"], columns="selection", values="decimal_odds",
                          aggfunc="last", sort=False)
        if not {"home", "away"} <= set(w.columns):
            continue
        w = w.dropna(subset=["home", "away"]).reset_index().drop_duplicates(["game_id", "bookmaker"], keep="last")
        fair: dict[str, list[float]] = {}
        for g, h, a in zip(w["game_id"], w["home"], w["away"]):
            p = no_vig_home(h, a)
            if p is not None:
                fair.setdefault(str(g), []).append(p)
        out.update({g: float(median(v)) for g, v in fair.items()})
    return out


def combine(p_model: float, p_market: float | None) -> float | None:
    """The combined home-win chance, or None when no bookmaker price is stored (then the model's chance stands)."""
    if p_market is None or pd.isna(p_market) or p_model is None or pd.isna(p_model):
        return None
    w = model_weight()
    return None if w >= 1 else float(blend(float(p_model), float(p_market), w))


def _level(p_home: float) -> int:
    c = max(p_home, 1 - p_home)
    return 0 if c < 0.55 else 1 if c < 0.65 else 2 if c < 0.75 else 3


def label(p_home: float, stored: str | None, p_model: float) -> str:
    """Confidence label for the combined chance, lowered by as many steps as the stored label was lowered for
    missing lineups or disagreeing models."""
    steps = max(0, _level(p_model) - LEVELS.index(stored)) if stored in LEVELS else 0
    return LEVELS[max(0, _level(p_home) - steps)]


def record(db_path: Path | None = None) -> dict:
    """Combined chance against the model alone on the same settled games: {games, and per side won / brier}.

    The model's chance is the one the app would show today (older records adjusted for its live record with earlier
    games only), so the comparison does not flatter the combination."""
    from nba_edge.accumulator import _nba_shown_prob
    p = read_sql("SELECT prediction_id, game_id, game_date, model_version, home_win_prob, details_json, "
                 "actual_home_pts, actual_away_pts FROM predictions WHERE settled_at IS NOT NULL AND game_id IS NOT NULL "
                 "AND actual_home_pts <> actual_away_pts ORDER BY prediction_id", path=db_path)
    if p.empty:
        return {"games": 0}
    p = p.drop_duplicates("game_id", keep="last")
    market = market_home(p["game_id"], db_path)
    rows = []
    for r in p.to_dict(orient="records"):
        if str(r["game_id"]) not in market:
            continue
        m = _nba_shown_prob(r, db_path)
        c = combine(m, market[str(r["game_id"])])
        if c is not None:
            rows.append((m, c, float(r["actual_home_pts"] > r["actual_away_pts"])))
    if not rows:
        return {"games": 0}
    m, c, y = (np.array(x) for x in zip(*rows))
    score = lambda q: {"won": float(np.mean((q >= 0.5) == (y == 1))), "brier": float(np.mean((q - y) ** 2))}  # noqa: E731
    return {"games": len(rows), "model": score(m), "combined": score(c)}
