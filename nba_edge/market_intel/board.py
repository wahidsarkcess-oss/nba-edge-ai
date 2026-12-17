"""The live value board: every upcoming NBA and football selection the app can price, judged with today's
calibration (built only from settled games). Research labels only; it never places bets and feeds nothing else
(no alerts, picks, ledger or accumulator legs read it)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from nba_edge.market_intel import calibration as calib
from nba_edge.market_intel import engine, football
from nba_edge.market_intel.config import max_price_edge, min_price_edge

LOOKBACK_HOURS = 3   # a game that started less than this long ago is still listed (live prices are not used)

STATUS_ORDER = {"value": 0, "edge within noise": 1, "no edge": 2, "blocked": 3}


def _upcoming(df: pd.DataFrame, now, settled_col: str, score_col: str) -> pd.DataFrame:
    if df.empty:
        return df
    tip = pd.to_datetime(df["tipoff_utc"], utc=True, errors="coerce")
    open_ = df[settled_col].isna() & df[score_col].isna()
    keep = open_ & (tip.isna() | (tip >= now - timedelta(hours=LOOKBACK_HOURS)))
    if tip.isna().any():
        keep &= ~(tip.isna() & (df["game_date"].astype(str).str[:10] < now.strftime("%Y-%m-%d")))
    return df[keep]


def build(db_path: Path | None = None, now=None, history: dict | None = None) -> dict:
    now = pd.Timestamp(now or datetime.now(UTC))
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    hist = history or engine.settled_history(db_path, now=now)
    cal = calib.table(hist["cal_rows"])
    preds = engine.load_nba_predictions(db_path)
    if len(preds):
        preds = preds.sort_values(["created_at", "prediction_id"]).groupby("game_id", as_index=False).tail(1)
    up = _upcoming(preds, now, "settled_at", "actual_home_pts")
    p_adj = engine.nba_adjusted_probs(up, db_path) if len(up) else {}
    cands = engine.nba_candidates(up, db_path, "latest", now=now, p_adj=p_adj)
    fb = football.load(db_path)
    fup = _upcoming(fb, now, "settled_at", "home_score") if len(fb) else fb
    fcands, _ = engine.football_candidates(fup, "latest", now=now) if len(fup) else ([], {})
    rows = engine.finalize(cands + fcands, lambda c: calib.for_market(cal, c["sport"], c["market"]))
    if len(rows):
        indep = rows["market_prob_source"].fillna("").str.startswith(("Pinnacle", "median"))
        e = pd.to_numeric(rows["ev_vs_market"], errors="coerce")
        # the app's existing moneyline price rule (2%..10% over an independent fair price), shown for reference
        rows["beats_market_price"] = indep & (e >= min_price_edge()) & (e <= max_price_edge())
        rows["_o"] = rows["status"].map(STATUS_ORDER).fillna(9)
        rows = rows.sort_values(["_o", "tipoff_utc", "matchup", "market", "selection"]).drop(columns="_o")
    return {"generated_at": now.isoformat(), "rows": rows,
            "calibration": [{"sport": k[0], "market": k[1]} | v for k, v in cal.items()],
            "nba_games": int(up["game_id"].nunique()) if len(up) else 0,
            "football_games": int(fup["game_id"].nunique()) if len(fup) else 0}
