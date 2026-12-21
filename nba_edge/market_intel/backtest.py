"""Backtest of the market intelligence layer on stored, genuinely time-aligned odds. Read-only.

Only prices that were stored before the game and that the prediction could have used are taken (NBA: the app's
decision-time rule; football: the 1X2 price saved with the prediction, and the goals screener's flagged price).
No historical odds are invented or back-filled. Calibration and the live probability adjustment are re-fitted
walk-forward: each game is judged only with games settled before its date.

Strategies (fixed before looking at results; one bet per game and market, the best price for the chosen side):
  model_ev_raw        the model's EV > 0 at any decision price, no quality gates (how the old picks worked)
  model_value_gated   the layer's "value" status: every gate passed and EV > 0 at the cautious end
  value_without_market_check  the same, but ignoring the "model out-predicts the market" gate (shows what that
                      gate removed)
  beats_market_price  a price 2%..10% above the market's fair price (Pinnacle, or the median of >= 3 books);
                      NBA only - football has one free bookmaker, so no independent market price exists
  goals_flags         football: the goals screener's flagged over/under sides at their flagged price

Per strategy: bets, wins / pushes / losses, units at 1 unit flat stakes after real settlement (pushes and half
results included), ROI with a 95% bootstrap range, closing-line value against the same bookmaker's close at the
same line (and Pinnacle's close where stored) with its own sample size. A positive ROI on a small sample is not
evidence of an edge; the report says so.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.market_intel import calibration as calib
from nba_edge.market_intel import engine, football
from nba_edge.market_intel.config import max_price_edge, min_price_edge

STRATEGIES = ("model_ev_raw", "model_value_gated", "value_without_market_check", "beats_market_price", "goals_flags")
BOOT = 2000
SEED = 7


def _ci_mean(x, n_boot: int = BOOT, seed: int = SEED) -> tuple[float | None, float | None]:
    x = np.asarray([v for v in x if v is not None and not pd.isna(v)], float)
    if len(x) < 2:
        return None, None
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _pick(df: pd.DataFrame, score: str) -> pd.DataFrame:
    """One bet per game x market: the highest ``score``; ties broken by the higher price."""
    if df.empty:
        return df
    return df.sort_values([score, "odds"], ascending=False).groupby(["sport", "game_id", "market"]).head(1)


def select(rows: pd.DataFrame, strategy: str) -> pd.DataFrame:
    r = rows[rows["odds"].notna()]
    if strategy == "model_ev_raw":
        return _pick(r[r["ev"].notna() & (r["ev"] > 0)
                       & ~r["market"].isin(["double_chance", "dnb", "btts", "asian_handicap"])
                       & (r.get("strategy_source", pd.Series(None, index=r.index)).isna())], "ev")
    if strategy == "model_value_gated":
        return _pick(r[(r["status"] == "value")
                       & (r.get("strategy_source", pd.Series(None, index=r.index)).isna())], "ev_cautious")
    if strategy == "value_without_market_check":
        only_market = r["reasons"].apply(lambda x: [c for c in x if c != "uncertainty"] == ["market"])
        ok = (r["status"] == "value") | (only_market & (r["ev_cautious"] > 0))
        return _pick(r[ok & (r.get("strategy_source", pd.Series(None, index=r.index)).isna())], "ev_cautious")
    if strategy == "beats_market_price":
        indep = r["market_prob_source"].fillna("").str.startswith(("Pinnacle", "median"))
        e = r["ev_vs_market"]
        return _pick(r[indep & e.notna() & (e >= min_price_edge()) & (e <= max_price_edge())], "ev_vs_market")
    if strategy == "goals_flags":
        if "strategy_source" not in r.columns:
            return r.iloc[0:0]
        return r[r["strategy_source"] == "goals_flags"]
    raise ValueError(strategy)


def summarize(bets: pd.DataFrame) -> dict:
    settled = bets[bets["profit"].notna()]
    n = len(settled)
    prof = settled["profit"].astype(float)
    lo, hi = _ci_mean(prof)
    clv = settled["clv_price"].dropna().astype(float)
    clo, chi = _ci_mean(clv)
    sharp = settled["sharp_clv"].dropna().astype(float) if "sharp_clv" in settled else pd.Series(dtype=float)
    res = settled["result"].fillna("")
    return {"bets": int(len(bets)), "settled": n,
            "won": int(res.isin(["won"]).sum()), "half_won": int((res == "half won").sum()),
            "push": int((res == "push").sum()), "half_lost": int((res == "half lost").sum()),
            "lost": int((res == "lost").sum()),
            "units": float(prof.sum()) if n else 0.0, "roi": float(prof.mean()) if n else None,
            "roi_lo": lo, "roi_hi": hi, "avg_odds": float(settled["odds"].mean()) if n else None,
            "clv_n": int(len(clv)), "clv_mean": float(clv.mean()) if len(clv) else None, "clv_lo": clo,
            "clv_hi": chi, "beat_close": float((clv > 0).mean()) if len(clv) else None,
            "sharp_clv_n": int(len(sharp)), "sharp_clv_mean": float(sharp.mean()) if len(sharp) else None}


def probability_quality(rows: pd.DataFrame, nba_ml: pd.DataFrame) -> list[dict]:
    """Model versus the market's fair price on identical settled games: NBA moneyline (market = Pinnacle or the
    median of >= 3 books at decision time, else the single book) and football 1X2 (ESPN, margin removed)."""
    out = []
    ml = rows[(rows["sport"] == "nba") & (rows["market"] == "moneyline") & (rows["selection"] == "home")
              & rows["market_prob"].notna()]
    if len(ml) and len(nba_ml):
        m = (ml.groupby("game_id")["market_prob"].median().rename("q").to_frame()
             .join(nba_ml.set_index("game_id")[["p", "y"]], how="inner"))
        if len(m):
            out.append(_score("NBA moneyline", m["p"].to_numpy(), m["q"].to_numpy(), m["y"].to_numpy()))
    f = rows[(rows["sport"] == "football") & (rows["market"] == "h2h3") & rows["market_prob"].notna()
             & rows["result"].notna()]
    if len(f):
        g = f.pivot_table(index="game_id", columns="selection", values=["model_prob", "market_prob"], aggfunc="first")
        won = f[f["result"] == "won"].set_index("game_id")["selection"]
        g = g.dropna()
        keep = [i for i in g.index if i in won.index]
        if keep:
            g = g.loc[keep]
            sels = ["home", "draw", "away"]
            y = np.array([[1.0 if won.loc[i] == s else 0.0 for s in sels] for i in g.index])
            p = g["model_prob"][sels].to_numpy()
            q = g["market_prob"][sels].to_numpy()
            out.append(_score("Football 1X2", p, q, y, multi=True))
    return out


def _score(name: str, p, q, y, multi: bool = False) -> dict:
    eps = 1e-12
    if multi:
        bp, bq = ((p - y) ** 2).sum(1), ((q - y) ** 2).sum(1)
        lp, lq = -np.log(np.clip((p * y).sum(1), eps, 1)), -np.log(np.clip((q * y).sum(1), eps, 1))
    else:
        bp, bq = (p - y) ** 2, (q - y) ** 2
        lp = -(y * np.log(np.clip(p, eps, 1)) + (1 - y) * np.log(np.clip(1 - p, eps, 1)))
        lq = -(y * np.log(np.clip(q, eps, 1)) + (1 - y) * np.log(np.clip(1 - q, eps, 1)))
    lo, hi = _ci_mean(bp - bq)
    llo, lhi = _ci_mean(lp - lq)
    return {"comparison": name, "games": int(len(y)), "brier_model": float(bp.mean()), "brier_market": float(bq.mean()),
            "brier_diff_lo": lo, "brier_diff_hi": hi, "logloss_model": float(lp.mean()),
            "logloss_market": float(lq.mean()), "logloss_diff_lo": llo, "logloss_diff_hi": lhi}


def run(db_path: Path | None = None, now=None, history: dict | None = None) -> dict:
    """``history``: an ``engine.settled_history`` result to reuse (the board builds the same one); read only."""
    now = now or datetime.now(UTC)
    h = history or engine.settled_history(db_path, now=now)
    nba_settled, fb_settled, nba_ml, cal_rows = h["nba_settled"], h["fb_settled"], h["nba_ml"], h["cal_rows"]
    cands, fcands, fmodels = h["nba_cands"], h["fb_cands"], h["fb_models"]
    flags = football.flag_candidates(football.load_flags(db_path), fb_settled, fmodels) if len(fb_settled) else []
    cache: dict = {}

    def cal_for(c):
        d = c["game_date"]
        if d not in cache:
            cache[d] = calib.table(cal_rows, before=d)
        return calib.for_market(cache[d], c["sport"], c["market"])
    rows = engine.finalize(cands + fcands + flags, cal_for)
    if "strategy_source" not in rows.columns:
        rows["strategy_source"] = None
    results = []
    for strat in STRATEGIES:
        bets = select(rows, strat)
        if bets.empty:
            results.append({"strategy": strat, "sport": "all", "market": "all"} | summarize(bets))
            continue
        for (sport, market), b in bets.groupby(["sport", "market"]):
            results.append({"strategy": strat, "sport": sport, "market": market} | summarize(b))
    priced = rows[rows["odds"].notna() & rows["strategy_source"].isna()]
    gates = (priced.explode("reasons")["reasons"].value_counts().rename_axis("reason").reset_index(name="selections")
             if len(priced) else pd.DataFrame(columns=["reason", "selections"]))
    final_cal = calib.table(cal_rows)
    coverage = {
        "nba_settled_games": int(len(nba_settled)),
        "nba_games_with_decision_prices": {m: int(rows[(rows["sport"] == "nba") & (rows["market"] == m)
                                                       & rows["odds"].notna()]["game_id"].nunique())
                                           for m in ("moneyline", "spread", "total")},
        "nba_priced_selections": int(len(priced[priced["sport"] == "nba"])),
        "nba_with_same_book_close": int(priced[(priced["sport"] == "nba")]["clv_price"].notna().sum()),
        "nba_with_pinnacle_close": int(priced[(priced["sport"] == "nba")]["sharp_clv"].notna().sum()),
        "football_settled_games": int(len(fb_settled)),
        "football_games_with_1x2_price": int(rows[(rows["sport"] == "football") & (rows["market"] == "h2h3")
                                                  & rows["odds"].notna()]["game_id"].nunique()),
        "football_with_close": int(priced[(priced["sport"] == "football")]["clv_price"].notna().sum()),
        "goals_flags": int(len(flags)),
        "dates": (str(min(rows["game_date"])) if len(rows) else None, str(max(rows["game_date"])) if len(rows) else None),
    }
    return {"generated_at": now.isoformat() if hasattr(now, "isoformat") else str(now), "coverage": coverage,
            "calibration": [{"sport": k[0], "market": k[1]} | v for k, v in final_cal.items()],
            "probability_quality": probability_quality(rows, nba_ml), "strategies": results,
            "gate_counts": gates.to_dict(orient="records"), "rows": rows}
