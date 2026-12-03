"""Accumulator (combined selection) builder: legs from every sport over the next days, combined probability and price.

Pool of legs (upcoming only):
* soccer goals markets - every Goals Screener market for fixtures in the window (estimates as on the screener);
  Over 2.5 / Under 3.5 carry the bookmaker price when that is the posted total line;
* soccer match result - home / draw / away and double chance from the soccer model (predicted ~36 h ahead), with
  DraftKings prices for home / draw / away;
* NBA, NFL, NHL and college basketball - the model's pick with the price saved at prediction (~24-36 h ahead).

Combining assumes the legs are independent (one leg per match is enforced): combined probability = product of the
legs' probabilities; combined price = product of the legs' prices when every leg has one. Real accumulators also
carry the bookmaker's margin on every leg, so a long one is rarely good value even when each leg is likely.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from nba_edge.db import read_sql
from nba_edge.leagues import LEAGUES

ET = ZoneInfo("America/New_York")
COLS = ["key", "match_key", "sport", "competition", "match", "t", "market", "prob", "price", "source"]


def _soccer_goals(now, end, db_path) -> pd.DataFrame:
    from nba_edge.leagues.goals import EXTRA, MARKETS, screen
    df = screen(db_path=db_path)
    if df.empty:
        return pd.DataFrame(columns=COLS)
    up = df[(df["status"] == "scheduled") & (df["t"] > now) & (df["t"] <= end)]
    rows = []
    for r in up.to_dict(orient="records"):
        for m, label in {**MARKETS, **EXTRA}.items():
            p = r.get(f"p_{m}")
            if p is None or pd.isna(p) or m.startswith("dc"):   # double chance comes from the model pool below
                continue
            price = np.nan
            if m == "o25" and r.get("total_line") == 2.5:
                price = r.get("total_over")
            elif m == "u35" and r.get("total_line") == 3.5:
                price = r.get("total_under")
            rows.append({"key": f"{r['league']}:{r['game_id']}:{m}", "match_key": f"{r['league']}:{r['game_id']}",
                         "sport": "Soccer", "competition": LEAGUES[r["league"]]["label"],
                         "match": f"{r['home_name']} vs {r['away_name']}", "t": r["t"], "market": label,
                         "prob": float(p), "price": price, "source": "goals screener"})
    return pd.DataFrame(rows, columns=COLS)


def _league_picks(now, end, db_path) -> pd.DataFrame:
    p = read_sql("SELECT * FROM league_predictions ORDER BY prediction_id", path=db_path)
    if p.empty:
        return pd.DataFrame(columns=COLS)
    p = p.drop_duplicates(["league", "game_id"], keep="last")
    p["t"] = pd.to_datetime(p["tipoff_utc"], utc=True, errors="coerce")
    p = p[(p["t"] > now) & (p["t"] <= end) & p["settled_at"].isna()]
    rows = []
    for r in p.to_dict(orient="records"):
        cfg = LEAGUES.get(r["league"], {})
        base = {"match_key": f"{r['league']}:{r['game_id']}", "competition": cfg.get("label", r["league"]), "t": r["t"],
                "source": "model"}
        h, a = r.get("home_name") or r["home_abbr"], r.get("away_name") or r["away_abbr"]
        ph = float(r["home_win_prob"])
        d = r.get("draw_prob")
        if d is not None and not pd.isna(d):   # soccer: result and double chance
            d = float(d)
            pa = 1 - ph - d
            legs = [("home", f"{h} to win", ph, r.get("ml_home")), ("draw", "Draw", d, r.get("ml_draw")),
                    ("away", f"{a} to win", pa, r.get("ml_away")),
                    ("dc1x", f"{h} or draw (1X)", ph + d, np.nan), ("dc12", "No draw (12)", ph + pa, np.nan),
                    ("dcx2", f"{a} or draw (X2)", d + pa, np.nan)]
            for k, label, prob, price in legs:
                rows.append({**base, "key": f"{base['match_key']}:{k}", "sport": "Soccer", "match": f"{h} vs {a}",
                             "market": label, "prob": prob, "price": price})
        else:   # two-way leagues: the model's pick
            home = ph >= 0.5
            rows.append({**base, "key": f"{base['match_key']}:pick", "sport": cfg.get("short", r["league"]),
                         "match": f"{a} @ {h}", "market": f"{h if home else a} to win",
                         "prob": ph if home else 1 - ph, "price": r.get("ml_home") if home else r.get("ml_away")})
    return pd.DataFrame(rows, columns=COLS)


def _nba_picks(now, end, db_path) -> pd.DataFrame:
    from nba_edge.teams import full_name
    p = read_sql("SELECT * FROM predictions WHERE game_id IS NOT NULL ORDER BY prediction_id", path=db_path)
    if p.empty:
        return pd.DataFrame(columns=COLS)
    p = p.drop_duplicates("game_id", keep="last")
    p["t"] = pd.to_datetime(p["tipoff_utc"], utc=True, errors="coerce")
    p = p[(p["t"] > now) & (p["t"] <= end) & p["settled_at"].isna()]
    prices = _nba_prices(p, db_path)
    rows = []
    for r in p.to_dict(orient="records"):
        home = r["home_win_prob"] >= 0.5
        team = r["home_team"] if home else r["away_team"]
        rows.append({"key": f"nba:{r['game_id']}:pick", "match_key": f"nba:{r['game_id']}", "sport": "NBA",
                     "competition": "NBA", "match": f"{full_name(r['away_team'])} @ {full_name(r['home_team'])}",
                     "t": r["t"], "market": f"{full_name(team)} to win",
                     "prob": float(r["home_win_prob"] if home else 1 - r["home_win_prob"]),
                     "price": prices.get((r["game_id"], "home" if home else "away"), np.nan), "source": "model"})
    return pd.DataFrame(rows, columns=COLS)


def _nba_prices(p: pd.DataFrame, db_path) -> dict:
    """Best current pre-tipoff moneyline per side from the stored NBA odds."""
    if p.empty:
        return {}
    try:
        from nba_edge.markets.ingest import load_quotes
        q = load_quotes(db_path)
    except Exception:  # noqa: BLE001 - prices are optional
        return {}
    if q.empty:
        return {}
    q = q[(q["market_key"] == "moneyline") & (q["pre_tipoff"] == 1) & q["effective_game_id"].isin(p["game_id"])]
    q = q.sort_values("captured_at_utc").drop_duplicates(["effective_game_id", "bookmaker", "selection"], keep="last")
    best = q.groupby(["effective_game_id", "selection"])["decimal_odds"].max()
    return {k: float(v) for k, v in best.items()}


def pool(days: int = 5, now: datetime | None = None, db_path: Path | None = None) -> pd.DataFrame:
    """Every selectable leg tipping off in the next ``days`` days, most likely first."""
    now = now or datetime.now(UTC)
    end = now + timedelta(days=days)
    parts = [f(now, end, db_path) for f in (_nba_picks, _league_picks, _soccer_goals)]
    parts = [x for x in parts if not x.empty]
    if not parts:
        return pd.DataFrame(columns=COLS)
    out = pd.concat(parts, ignore_index=True)
    out["price"] = pd.to_numeric(out["price"], errors="coerce")
    return out.sort_values(["prob", "t"], ascending=[False, True]).reset_index(drop=True)


def label(r: dict) -> str:
    when = pd.Timestamp(r["t"]).tz_convert(ET).strftime("%a %b %d %I:%M %p").replace(" 0", " ")
    price = f" @ {r['price']:.2f}" if pd.notna(r.get("price")) else ""
    return f"{when} · {r['match']} · {r['market']} ({r['prob']:.0%}){price}"


def combine(legs: pd.DataFrame) -> dict:
    """Combined probability, fair price, combined bookmaker price (if every leg is priced) and EV."""
    if legs.empty:
        return {"legs": 0}
    if legs["match_key"].duplicated().any():
        raise ValueError("only one leg per match - legs from the same match are not independent")
    prob = float(np.prod(legs["prob"]))
    priced = legs["price"].notna().all()
    price = float(np.prod(legs["price"])) if priced else None
    return {"legs": len(legs), "prob": prob, "fair_price": 1 / prob if prob > 0 else None, "price": price,
            "ev": prob * price - 1 if price else None, "priced_legs": int(legs["price"].notna().sum())}


def history_check(goals_df: pd.DataFrame, legs: int, since=None) -> dict | None:
    """How often a ``legs``-leg soccer goals accumulator would have won: each past day, the ``legs`` strongest
    best selections (Top 10 rules) as they looked before kick-off. Returns days, wins, win rate and the average
    combined estimate."""
    from nba_edge.leagues.goals import TOP_MIN_PASSES
    if goals_df.empty or legs < 1:
        return None
    s = goals_df[(goals_df["status"] == "final") & (goals_df["passes"].fillna(-1) >= TOP_MIN_PASSES)
                 & goals_df["best_hit"].notna()].copy()
    if since is not None:
        s = s[s["t"] >= pd.Timestamp(since, tz="UTC")]
    if s.empty:
        return None
    s["day"] = s["t"].dt.tz_convert(ET).dt.date
    s = s.sort_values(["best_prob", "passes", "league_goals"], ascending=False).groupby("day").head(legs)
    g = s.groupby("day").agg(n=("best_hit", "size"), won=("best_hit", "min"), est=("best_prob", "prod"))
    g = g[g["n"] == legs]
    if g.empty:
        return None
    return {"days": len(g), "wins": int(g["won"].sum()), "win_rate": float(g["won"].mean()),
            "avg_estimate": float(g["est"].mean())}
