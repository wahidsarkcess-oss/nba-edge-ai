"""Model vs market for game totals (over/under) and point spreads. Read-only and informational.

The saved prediction already carries the model's projected total and margin (home - away) with an interval
(``interval_level``, 80% by default) built from out-of-sample residuals. A normal distribution is fitted to
that interval (sigma = interval width / (2 * z)), which gives:

    P(over)       = 1 - Phi((line - pred_total) / sigma_total)
    P(home cover) = 1 - Phi((-home_line - pred_margin) / sigma_margin)     (home_line e.g. -6.5)

Odds per bookmaker are time-aligned like the moneyline engine: the latest pre-tipoff quote captured at or
before the prediction and no older than NBA_EDGE_DECISION_MAX_AGE_MINUTES ("decision-time"); otherwise the
latest pre-tipoff quote, flagged "after prediction" (the model did not see it). Settled games are graded
against the stored final score; a result equal to the line is a push.

Totals follow the active TOTALS champion (``active_models``), so the displayed total and the over/under pick
always come from the same model and prediction:
  * the champion's recorded ``market_predictions`` total (and its sigma) when it has one for the game - one pick
    per game, timed from the champion's own prediction;
  * otherwise the legacy prediction's total, but only for predictions made BEFORE the champion took over
    (historical records keep their model); later legacy totals give no total pick at all.
Every row carries the ``model_version`` of the projection it was built from. Spreads always use the legacy row.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from nba_edge.teams import matchup
from nba_edge.db import read_sql
from nba_edge.markets import config

SIDES = {"total": ("over", "under"), "spread": ("home", "away")}


def _sigma(lo, hi, level) -> float:
    z = norm.ppf(0.5 + float(level or 0.8) / 2)
    return float(hi - lo) / (2 * z) if pd.notna(lo) and pd.notna(hi) and hi > lo else np.nan


def _pick_quotes(q: pd.DataFrame, created: pd.Timestamp, tip: pd.Timestamp | None) -> tuple[pd.DataFrame, str]:
    q = q[q["pre_tipoff"] == 1] if "pre_tipoff" in q else q
    if tip is not None:
        q = q[q["captured"] < tip]
    max_age = pd.Timedelta(minutes=config.decision_max_age_minutes())
    dec = q[(q["captured"] <= created) & (q["captured"] >= created - max_age)]
    if len(dec):
        return dec, "decision-time"
    return q, "after prediction"


def _complete_latest(q: pd.DataFrame, market: str) -> list[tuple[str, pd.DataFrame]]:
    """Per bookmaker: the latest snapshot holding both sides of ``market``."""
    out = []
    for book, b in q.groupby("bookmaker"):
        for _, snap in b.sort_values("captured", ascending=False).groupby("snapshot_id", sort=False):
            if set(SIDES[market]) <= set(snap["selection"]):
                out.append((book, snap.drop_duplicates("selection", keep="last").set_index("selection")))
                break
    return out


def lines_vs_model(db_path: Path | None = None) -> pd.DataFrame:
    """One row per prediction x market (total / spread) x bookmaker."""
    from nba_edge.markets.ingest import load_quotes

    preds = read_sql("SELECT * FROM predictions WHERE game_id IS NOT NULL", path=db_path)
    quotes = load_quotes(db_path)
    if preds.empty or quotes.empty:
        return pd.DataFrame()
    quotes = quotes[quotes["market_key"].isin(SIDES) & quotes["effective_game_id"].notna()].copy()
    quotes["captured"] = pd.to_datetime(quotes["captured_at_utc"], utc=True)
    preds = preds[preds["game_id"].isin(quotes["effective_game_id"])]
    act, since = None, None
    from nba_edge.active_models import active_totals, totals_champion_since
    from nba_edge.ml.promotion import market_champion
    if market_champion("total") and len(preds):
        act = active_totals(preds, db_path)
        since = totals_champion_since()
        since = pd.Timestamp(since).tz_convert("UTC") if since else None
    latest_pid = preds.groupby("game_id")["prediction_id"].max().to_dict() if len(preds) else {}
    rows = []
    for p in preds.itertuples():
        gq = quotes[quotes["effective_game_id"] == p.game_id]
        if gq.empty:
            continue
        created = pd.Timestamp(p.created_at).tz_convert("UTC") if pd.Timestamp(p.created_at).tzinfo else \
            pd.Timestamp(p.created_at, tz="UTC")
        tip = pd.Timestamp(p.tipoff_utc) if p.tipoff_utc else None
        settled = pd.notna(p.actual_home_pts) and pd.notna(p.actual_away_pts)
        for market in SIDES:
            version, decided = p.model_version, created
            if market == "total":
                proj, sigma = p.pred_total, _sigma(p.total_lo, p.total_hi, p.interval_level)
                if act is not None:
                    a = act.loc[p.Index]
                    if a["active_total_source"] == "market_predictions":
                        if p.prediction_id != latest_pid.get(p.game_id):
                            continue                       # one champion total pick per game
                        proj, sigma, version = a["active_total"], a["active_total_sigma"], a["active_total_model"]
                        decided = pd.Timestamp(a["active_total_created_at"])
                        decided = decided.tz_convert("UTC") if decided.tzinfo else decided.tz_localize("UTC")
                    elif since is not None and created >= since:
                        continue                           # the champion's job: never a legacy total pick
                if sigma is None or pd.isna(sigma):
                    continue
            else:
                proj, sigma = p.pred_margin, _sigma(p.margin_lo, p.margin_hi, p.interval_level)
            mq, basis = _pick_quotes(gq[gq["market_key"] == market], decided, tip)
            if pd.isna(proj) or not sigma == sigma:
                continue
            for book, snap in _complete_latest(mq, market):
                a, b = SIDES[market]
                line = float(snap.loc[a, "line"])  # over line / home spread line
                if market == "total":
                    p_a = 1 - norm.cdf((line - proj) / sigma)
                    edge_pts = proj - line
                    actual = (p.actual_home_pts + p.actual_away_pts) if settled else np.nan
                    result = None if not settled else ("push" if actual == line else (a if actual > line else b))
                else:
                    p_a = 1 - norm.cdf((-line - proj) / sigma)
                    edge_pts = proj + line
                    actual = (p.actual_home_pts - p.actual_away_pts) if settled else np.nan
                    adj = actual + line if settled else np.nan
                    result = None if not settled else ("push" if adj == 0 else (a if adj > 0 else b))
                odds_a, odds_b = float(snap.loc[a, "decimal_odds"]), float(snap.loc[b, "decimal_odds"])
                over = 1 / odds_a + 1 / odds_b
                novig_a = (1 / odds_a) / over
                lean = a if p_a >= 0.5 else b
                rows.append({
                    "prediction_id": p.prediction_id, "game_id": p.game_id, "game_date": p.game_date,
                    "game": f"{p.away_team} @ {p.home_team}", "game_full": matchup(p.away_team, p.home_team),
                    "tipoff_utc": p.tipoff_utc,
                    "model_version": version, "market": market, "bookmaker": book,
                    "odds_basis": basis, "captured_at_utc": snap.loc[a, "captured_at_utc"],
                    "line": line, "model_projection": round(float(proj), 1), "model_edge_pts": round(edge_pts, 1),
                    "projection_exact": float(proj),   # unrounded: messages format it exactly like the total
                    f"p_model_{a}": p_a, f"p_novig_{a}": novig_a,
                    "odds_" + a: odds_a, "odds_" + b: odds_b,
                    "ev_" + a: p_a * odds_a - 1, "ev_" + b: (1 - p_a) * odds_b - 1,
                    "model_lean": lean, "lean_prob": max(p_a, 1 - p_a),
                    "actual": actual, "result": result,
                    "lean_correct": None if result in (None, "push") else int(result == lean),
                })
    return pd.DataFrame(rows)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Settled record of the model's lean per market and odds basis (pushes excluded)."""
    if df.empty:
        return pd.DataFrame(columns=["market", "odds_basis", "graded", "lean_correct", "hit_rate"])
    g = df.dropna(subset=["lean_correct"])
    g = g.drop_duplicates(["prediction_id", "market"])  # one grade per game and market
    if g.empty:
        return pd.DataFrame(columns=["market", "odds_basis", "graded", "lean_correct", "hit_rate"])
    out = g.groupby(["market", "odds_basis"]).agg(graded=("lean_correct", "size"),
                                                  lean_correct=("lean_correct", "sum")).reset_index()
    out["hit_rate"] = out["lean_correct"] / out["graded"]
    return out


def market_picks(df: pd.DataFrame) -> dict:
    """{prediction_id: {"spread": pick, "total": pick}} from ``lines_vs_model`` rows.

    A pick is the side whose model probability beats that bookmaker's no-vig probability, taken from the
    bookmaker with the largest edge (line shopping, like the moneyline best price):
        {"market", "side", "label", "line", "prob", "edge_pp", "odds", "ev", "bookmaker", "result"}
    ``label`` reads like "BOS -6.5" or "Under 229.5"; ``result`` is the side that covered once settled.
    """
    out: dict = {}
    if df.empty:
        return out
    for (pid, market), g in df.groupby(["prediction_id", "market"]):
        a, b = SIDES[market]
        best = None
        for r in g.to_dict(orient="records"):
            pa, na = r[f"p_model_{a}"], r[f"p_novig_{a}"]
            side, prob, edge = (a, pa, pa - na) if pa >= na else (b, 1 - pa, na - pa)
            odds = r[f"odds_{side}"]
            if market == "total":
                label = f"{'Over' if side == 'over' else 'Under'} {r['line']:g}"
            else:
                away, home = r["game"].split(" @ ")
                label = f"{home} {r['line']:+g}" if side == "home" else f"{away} {-r['line']:+g}"
            cand = {"market": market, "side": side, "label": label, "line": r["line"], "prob": float(prob),
                    "edge_pp": float(edge * 100), "odds": float(odds), "ev": float(prob * odds - 1),
                    "bookmaker": r["bookmaker"], "result": r["result"],
                    "model_version": r.get("model_version"),
                    "projection": r.get("projection_exact", r.get("model_projection"))}
            if best is None or cand["edge_pp"] > best["edge_pp"]:
                best = cand
        out.setdefault(int(pid), {})[market] = best
    return out
