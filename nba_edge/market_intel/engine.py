"""Shared plumbing: load saved predictions, build candidates, judge calibration, and assess every candidate."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.db import read_sql
from nba_edge.market_intel import calibration as calib
from nba_edge.market_intel import football, nba
from nba_edge.market_intel.evaluate import assess, conditional_win
from nba_edge.markets.ingest import load_quotes
from nba_edge.markets.intelligence import load_observations
from nba_edge.ml.live_calibration import _raw_prob, adjust, live_calibration, load_live_record

REPORT_COLS = ["sport", "league", "game_date", "tipoff_utc", "matchup", "market", "selection", "line", "bookmaker",
               "odds", "raw_implied", "fair_book", "overround", "market_prob", "market_prob_source", "model_prob",
               "model_push", "model_fair_odds", "market_fair_odds", "edge_pp", "ev", "ev_cautious", "uncertainty",
               "ev_vs_market", "calibration_status", "odds_time_utc", "odds_age_minutes", "provider", "status",
               "reason_text", "reasons", "closing_odds", "closing_note", "clv_price", "clv_fair_pp",
               "sharp_close_prob", "sharp_clv", "result", "profit", "game_id", "prediction_id", "model_version"]


def load_nba_predictions(db_path: Path | None = None) -> pd.DataFrame:
    """Saved NBA predictions with the fixture's tipoff (read-only)."""
    return read_sql("""SELECT p.*, COALESCE(f.tipoff_utc, p.tipoff_utc) AS tipoff_fx, f.status AS fixture_status
                       FROM predictions p LEFT JOIN fixtures f ON f.game_id = p.game_id
                       WHERE p.game_id IS NOT NULL ORDER BY p.prediction_id""", path=db_path).assign(
        tipoff_utc=lambda d: d["tipoff_fx"]).drop(columns="tipoff_fx")


def nba_adjusted_probs(preds: pd.DataFrame, db_path: Path | None = None) -> dict[int, float]:
    """The live-adjusted home-win chance each prediction would get from games settled BEFORE its game date
    (upgrade part 1's adjustment, re-fitted walk-forward, so the backtest never uses later results)."""
    out, recs, cache = {}, {}, {}
    for r in preds.to_dict(orient="records"):
        v = r["model_version"]
        if v not in recs:
            recs[v] = load_live_record(v, None, db_path)
        key = (v, str(r["game_date"])[:10])
        if key not in cache:
            cache[key] = live_calibration(v, before=key[1], record=recs[v])
        out[int(r["prediction_id"])] = adjust(_raw_prob(r), cache[key])
    return out


def finalize(cands: list[dict], cal_for) -> pd.DataFrame:
    """Assess candidates. ``cal_for(row)`` returns the calibration status dict to use for that row."""
    rows = []
    for c in cands:
        a = assess(odds=c.get("odds"), model=c.get("shares"), market_prob=c.get("market_prob"),
                   calibration=cal_for(c), odds_age_minutes=c.get("odds_age_minutes"),
                   mapping_ok=c.get("mapping_ok", True), model_spread=c.get("model_spread"),
                   market_prob_source=c.get("market_prob_source"))
        rows.append({k: v for k, v in c.items() if k != "shares"} | a)
    df = pd.DataFrame(rows)
    for col in REPORT_COLS:
        if col not in df.columns:
            df[col] = None
    return df


def calibration_rows(cands: list[dict], nba_ml: pd.DataFrame | None = None) -> pd.DataFrame:
    """One settled row per game x market (first side at the most common line; 1X2: each outcome) with the model's
    chance of winning given no push and the outcome. NBA moneyline rows come from ``nba_ml`` (every settled game,
    priced or not)."""
    rows = []
    if nba_ml is not None and len(nba_ml):
        ml_q: dict = {}
        for c in cands:
            if (c["sport"] == "nba" and c["market"] == "moneyline" and c["selection"] == "home"
                    and c.get("market_prob") is not None):
                ml_q.setdefault(c["game_id"], []).append(c["market_prob"])
        rows += [{"sport": "nba", "market": "moneyline", "game_id": r.game_id, "game_date": str(r.game_date)[:10],
                  "p": r.p, "y": r.y, "q": float(np.median(ml_q[r.game_id])) if r.game_id in ml_q else np.nan}
                 for r in nba_ml.itertuples()]
    by: dict = {}
    for c in cands:
        if c.get("result") in (None, "push") or c.get("shares") is None:
            continue
        if c["sport"] == "nba" and c["market"] == "moneyline":
            continue
        first = c["market"] == "h2h3" or c["selection"] in ("home", "over", "yes", "1X")
        if not first or c["market"] in ("asian_handicap", "double_chance", "dnb"):
            continue
        by.setdefault((c["sport"], c["market"], c["game_id"]), []).append(c)
    for (sport, market, gid), cs in by.items():
        if market == "h2h3":
            seen = {}
            for c in cs:
                seen[c["selection"]] = c
            pick = list(seen.values())
        else:
            lines = pd.Series([c["line"] for c in cs])
            mode = lines.mode().iloc[0] if len(lines.dropna()) else None
            pick = [next(c for c in cs if c["line"] == mode)] if mode is not None else []
        for c in pick:
            p = conditional_win(c["shares"])
            if p is None:
                continue
            q = c.get("market_prob") if c.get("market_prob") is not None else c.get("benchmark_prob")
            rows.append({"sport": sport, "market": market, "game_id": gid, "game_date": c["game_date"], "p": p,
                         "y": 1.0 if c["result"] in ("won", "half won") else 0.0,
                         "q": float(q) if q is not None else np.nan})
    return pd.DataFrame(rows, columns=["sport", "market", "game_id", "game_date", "p", "y", "q"])


def nba_candidates(preds: pd.DataFrame, db_path: Path | None, mode: str, now=None,
                   p_adj: dict | None = None) -> list[dict]:
    if preds.empty:
        return []
    quotes = load_quotes(db_path)
    obs = load_observations(quotes["sid"], db_path) if len(quotes) else {}
    if len(quotes):
        quotes = quotes.assign(game_key=quotes["effective_game_id"])
    sq, sc = nba.load_sharp_quotes(db_path), (nba.load_sharp_closes(db_path) if mode == "decision" else None)
    groups = dict(tuple(quotes.groupby("game_key"))) if len(quotes) else {}
    out = []
    for r in preds.to_dict(orient="records"):
        q = groups.get(r["game_id"], pd.DataFrame(columns=quotes.columns))
        model = nba.model_inputs(r, (p_adj or {}).get(int(r["prediction_id"])))
        out += nba.candidates(r, q, obs, model, mode=mode, now=now, sharp_q=sq, sharp_c=sc)
        if mode == "latest":
            out += nba.team_total_rows(r, model)
    return out


def football_candidates(preds: pd.DataFrame, mode: str, now=None) -> tuple[list[dict], dict]:
    out, models = [], {}
    for r in preds.to_dict(orient="records"):
        m = football.model_inputs(r)
        models[int(r["prediction_id"])] = m
        out += football.candidates(r, m, mode=mode, now=now)
    return out, models


def first_per_game(preds: pd.DataFrame) -> pd.DataFrame:
    if preds.empty:
        return preds
    return preds.sort_values(["created_at", "prediction_id"]).groupby("game_id", as_index=False).head(1)


def settled_nba_ml(preds: pd.DataFrame, p_adj: dict) -> pd.DataFrame:
    s = preds[preds["actual_home_pts"].notna() & preds["actual_away_pts"].notna()
              & (preds["actual_home_pts"] != preds["actual_away_pts"])]
    return pd.DataFrame({"game_id": s["game_id"], "game_date": s["game_date"],
                         "p": [p_adj.get(int(i), np.nan) for i in s["prediction_id"]],
                         "y": (s["actual_home_pts"] > s["actual_away_pts"]).astype(float)}).dropna()


def settled_history(db_path: Path | None = None, now=None) -> dict:
    """Every settled NBA and football prediction with the prices it could have used, plus the calibration rows
    built from them. Shared by the backtest and the live board (the board judges today's calibration on it)."""
    nba_preds = first_per_game(load_nba_predictions(db_path))
    nba_settled = (nba_preds[nba_preds["settled_at"].notna() & nba_preds["actual_home_pts"].notna()]
                   if len(nba_preds) else nba_preds)
    p_adj = nba_adjusted_probs(nba_settled, db_path) if len(nba_settled) else {}
    cands = nba_candidates(nba_settled, db_path, "decision", now=now, p_adj=p_adj)
    fb = football.load(db_path)
    fb_settled = fb[fb["settled_at"].notna() & fb["home_score"].notna()] if len(fb) else fb
    fcands, fmodels = football_candidates(fb_settled, "decision", now=now)
    nba_ml = settled_nba_ml(nba_settled, p_adj) if len(nba_settled) else pd.DataFrame(columns=["game_id", "game_date", "p", "y"])
    return {"nba_settled": nba_settled, "p_adj": p_adj, "nba_cands": cands, "fb_settled": fb_settled,
            "fb_cands": fcands, "fb_models": fmodels, "nba_ml": nba_ml,
            "cal_rows": calibration_rows(cands + fcands, nba_ml)}
