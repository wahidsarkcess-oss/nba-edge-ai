"""Football selections for the market intelligence layer (soccer leagues only).

Prices (free, ESPN, one bookmaker per league):
  decision  the 1X2 price stored with the prediction when it was made (league_predictions)
  closing   the last pre-kickoff price stored for the game (league_games keeps the final pregame ESPN price;
            the exact time it was last refreshed before kickoff is not recorded, so it is an approximate close)
  latest    for upcoming games: the current ESPN price in league_games (age = time since that row was refreshed)
  goals     the over/under price at ESPN's main line: current / last pre-kickoff in league_games; at decision time
            only for the sides the goals screener flagged (goals_flags)

With a single bookmaker, the "market probability" is that bookmaker's own price with its margin removed. Double
chance and draw no bet have no price in the feed; their market fair odds are derived from the bookmaker's 1X2.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from nba_edge import sportybet_names as N
from nba_edge.db import read_sql
from nba_edge.leagues import LEAGUES
from nba_edge.market_intel.distributions import football_grid, grid_stats
from nba_edge.market_intel.evaluate import model_shares
from nba_edge.market_intel.fair import market_fair
from nba_edge.market_intel.settlement import settle

SINGLE = "ESPN's bookmaker only (margin removed)"


def soccer_leagues() -> list[str]:
    return [k for k, v in LEAGUES.items() if v.get("three_way")]


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def load(db_path: Path | None = None) -> pd.DataFrame:
    """Soccer predictions joined with the stored game row (current / last pre-kickoff prices and the result)."""
    lg = soccer_leagues()
    q = (f"SELECT p.*, g.status AS game_status, g.home_score AS g_home, g.away_score AS g_away, "
         f"g.ml_home AS g_ml_home, g.ml_draw AS g_ml_draw, g.ml_away AS g_ml_away, g.total_line AS g_total_line, "
         f"g.total_over AS g_total_over, g.total_under AS g_total_under, g.updated_at AS g_updated_at, "
         f"g.odds_provider AS g_provider "
         f"FROM league_predictions p JOIN league_games g ON g.league = p.league AND g.game_id = p.game_id "
         f"WHERE p.league IN ({','.join('?' * len(lg))}) ORDER BY p.prediction_id")
    try:
        return read_sql(q, tuple(lg), path=db_path)
    except Exception:  # noqa: BLE001 - database without league tables
        return pd.DataFrame()


def load_flags(db_path: Path | None = None) -> pd.DataFrame:
    try:
        return read_sql("SELECT * FROM goals_flags", path=db_path)
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


def model_inputs(pred: dict) -> dict | None:
    hx, ax, ph, pd_ = (_num(pred.get(k)) for k in ("pred_home_pts", "pred_away_pts", "home_win_prob", "draw_prob"))
    if hx is None or ax is None:
        return None
    if ph is None or pd_ is None:
        grid = football_grid(hx, ax)
    else:
        grid = football_grid(hx, ax, ph, pd_, max(0.0, 1 - ph - pd_))
    return {"stats": grid_stats(grid)}


def _ts(x):
    if x is None:
        return None
    t = pd.Timestamp(x)
    if pd.isna(t):
        return None
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _base(pred: dict, market: str, selection: str, line, odds, when, age, provider) -> dict:
    return {"sport": "football", "league": pred["league"], "game_id": pred["game_id"],
            "prediction_id": int(pred["prediction_id"]), "model_version": pred.get("model_version"),
            "game_date": str(pred.get("game_date"))[:10], "tipoff_utc": pred.get("tipoff_utc"),
            "matchup": " @ ".join(str(N.team(pred["league"], pred.get(f"{s}_name")) or pred.get(f"{s}_abbr"))
                                  for s in ("away", "home")),          # names as on SportyBet
            "market": market, "selection": selection, "line": line, "bookmaker": provider and f"{provider} (ESPN)",
            "provider": "espn" if odds else None, "odds": odds, "odds_time_utc": when, "odds_age_minutes": age,
            "fair_book": None, "overround": None, "market_complete": False, "mapping_ok": True, "shares": None,
            "market_prob": None, "market_prob_source": None, "model_spread": None, "closing_odds": None,
            "closing_note": None, "clv_price": None, "clv_fair_pp": None, "sharp_close_prob": None,
            "sharp_clv": None, "result": None, "profit": None}


def candidates(pred: dict, model: dict | None, mode: str = "decision", now=None) -> list[dict]:
    """1X2, double chance, draw no bet, goals totals at ESPN's line, both teams to score and Asian handicap
    candidates for one soccer prediction."""
    now = _ts(now or datetime.now(UTC))
    model = model or {}
    settled = pred.get("settled_at") is not None and _num(pred.get("home_score")) is not None
    hs, as_ = (_num(pred.get("home_score")), _num(pred.get("away_score"))) if settled else (None, None)
    provider = pred.get("odds_provider") or pred.get("g_provider")
    if mode == "decision":
        h2h = {"home": _num(pred.get("ml_home")), "draw": _num(pred.get("ml_draw")), "away": _num(pred.get("ml_away"))}
        when, age = pred.get("created_at"), 0.0   # stored in the same pipeline pass that made the prediction
        tot_line, tot = _num(pred.get("total_line")), {}
    else:
        h2h = {"home": _num(pred.get("g_ml_home")), "draw": _num(pred.get("g_ml_draw")),
               "away": _num(pred.get("g_ml_away"))}
        when = pred.get("g_updated_at")
        t = _ts(when)
        age = (now - t).total_seconds() / 60 if t is not None else None
        tot_line = _num(pred.get("g_total_line"))
        tot = {"over": _num(pred.get("g_total_over")), "under": _num(pred.get("g_total_under"))}
    close = {"home": _num(pred.get("g_ml_home")), "draw": _num(pred.get("g_ml_draw")),
             "away": _num(pred.get("g_ml_away"))}
    priced = {k: v for k, v in h2h.items() if v is not None and v > 1}
    mf = market_fair(priced, ("home", "draw", "away")) if priced else {"fair": None, "overround": None}
    cf = None
    if mode == "decision" and all(v is not None and v > 1 for v in close.values()):
        cf = market_fair(close, ("home", "draw", "away"))["fair"]
    out = []
    for sel in ("home", "draw", "away"):
        o = priced.get(sel)
        r = _base(pred, "h2h3", sel, None, o, when if o else None, age if o else None, provider)
        r["shares"] = model_shares("football", "h2h3", sel, None, model)
        if mf["fair"]:
            r.update(fair_book=mf["fair"][sel], market_prob=mf["fair"][sel], market_prob_source=SINGLE,
                     overround=mf["overround"], market_complete=True)
        if mode == "decision" and o:
            if cf is None:
                r["closing_note"] = "no last pre-kickoff price stored"
            else:
                r["closing_odds"] = close[sel]
                r["clv_price"] = o / close[sel] - 1
                r["clv_fair_pp"] = (cf[sel] - mf["fair"][sel]) * 100 if mf["fair"] else None
                r["closing_note"] = "approximate close (last pre-kickoff refresh)"
        if settled:
            st = settle("h2h3", sel, None, o or 2.0, hs, as_)
            r["result"], r["profit"] = st["result"], (st["profit"] if o else None)
        out.append(r)
    # derived markets: no price in the feed
    fair = mf["fair"]
    derived = {"double_chance": {"1X": ("home", "draw"), "X2": ("draw", "away"), "12": ("home", "away")},
               "dnb": {"home": ("home",), "away": ("away",)}}
    for market, sels in derived.items():
        for sel, parts in sels.items():
            r = _base(pred, market, sel, None, None, None, None, provider)
            r["shares"] = model_shares("football", market, sel, None, model)
            if fair:
                if market == "double_chance":
                    r["market_prob"] = sum(fair[p] for p in parts)
                else:
                    other = "away" if sel == "home" else "home"
                    r["market_prob"] = fair[sel] / (fair[sel] + fair[other])
                r["market_prob_source"] = "derived from ESPN's 1X2 (margin removed)"
            out.append(r)
    if tot_line is not None:
        for sel in ("over", "under"):
            o = tot.get(sel)
            r = _base(pred, "goals_total", sel, tot_line, o, when if o else None, age if o else None, provider)
            r["shares"] = model_shares("football", "goals_total", sel, tot_line, model)
            if tot.get("over") and tot.get("under"):
                f = market_fair(tot, ("over", "under"))
                r.update(fair_book=f["fair"][sel], market_prob=f["fair"][sel], market_prob_source=SINGLE,
                         overround=f["overround"], market_complete=True)
            gl, gover, gunder = (_num(pred.get(k)) for k in ("g_total_line", "g_total_over", "g_total_under"))
            if mode == "decision" and gl is not None and abs(gl - tot_line) < 1e-9 and gover and gunder:
                # no decision-time goals price is stored, so the model is compared with the approximate close
                # at the same line (a harder benchmark than the decision-time price); used only for the
                # "out-predicts the market" check, never as a price
                r["benchmark_prob"] = market_fair({"over": gover, "under": gunder}, ("over", "under"))["fair"][sel]
            if settled:
                st = settle("goals_total", sel, tot_line, o or 2.0, hs, as_)
                r["result"], r["profit"] = st["result"], (st["profit"] if o else None)
            out.append(r)
    for sel in ("yes", "no"):
        r = _base(pred, "btts", sel, None, None, None, None, provider)
        r["shares"] = model_shares("football", "btts", sel, None, model)
        out.append(r)
    for line in (-1.5, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
        r = _base(pred, "asian_handicap", "home", line, None, None, None, provider)
        r["shares"] = model_shares("football", "asian_handicap", "home", line, model)
        out.append(r)
    return out


def flag_candidates(flags: pd.DataFrame, preds: pd.DataFrame, models: dict) -> list[dict]:
    """The goals screener's flagged over/under sides at their flagged price (decision time), graded against the
    final score, with the last pre-kickoff price at the same line as the close."""
    if flags is None or flags.empty or preds.empty:
        return []
    latest = preds.sort_values("prediction_id").groupby(["league", "game_id"]).tail(1).set_index(["league", "game_id"])
    out = []
    for f in flags.to_dict(orient="records"):
        key = (f["league"], f["game_id"])
        if key not in latest.index:
            continue
        p = latest.loc[key].to_dict() | {"league": f["league"], "game_id": f["game_id"]}
        line, sel, o = float(f["line"]), f["side"], _num(f["price"])
        r = _base(p, "goals_total", sel, line, o, f["flagged_at"], 0.0, p.get("odds_provider") or p.get("g_provider"))
        r["shares"] = model_shares("football", "goals_total", sel, line, models.get(int(p["prediction_id"])) or {})
        r["market_prob"] = _num(f.get("novig"))
        r["fair_book"] = r["market_prob"]
        r["market_prob_source"] = SINGLE
        gl, gover, gunder = _num(p.get("g_total_line")), _num(p.get("g_total_over")), _num(p.get("g_total_under"))
        if gl is not None and abs(gl - line) < 1e-9 and gover and gunder:
            co = gover if sel == "over" else gunder
            cfair = market_fair({"over": gover, "under": gunder}, ("over", "under"))["fair"][sel]
            r.update(closing_odds=co, clv_price=o / co - 1,
                     clv_fair_pp=(cfair - r["market_prob"]) * 100 if r["market_prob"] is not None else None,
                     closing_note="approximate close (last pre-kickoff refresh)")
        else:
            r["closing_note"] = "closing line differs or missing"
        hs, as_ = _num(p.get("home_score")), _num(p.get("away_score"))
        if p.get("settled_at") is not None and hs is not None and as_ is not None:
            st = settle("goals_total", sel, line, o, hs, as_)
            r["result"], r["profit"] = st["result"], st["profit"]
        r["strategy_source"] = "goals_flags"
        out.append(r)
    return out
