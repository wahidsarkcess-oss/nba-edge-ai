"""Match Centre data: what the stored predictions and verified prices say about each game (read-only).

Nothing here makes a prediction. Every number is read from a stored record or derived from one:
  * moneyline / spread  the latest stored prediction of the active champion for the game (``predictions``)
  * total               ``active_models.active_total``: the totals champion's ``market_predictions`` row,
                        else the legacy record (always labelled with its model version)
  * over/under prob.    the champion's stored probability at its decision line; otherwise derived from the
                        stored projection and its 80% interval against the latest verified line (labelled)
  * prices              the latest pre-tip-off quote per bookmaker from ``market_quotes``; no quote, no price
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.stats import norm

from nba_edge.db import read_sql

ET = ZoneInfo("America/New_York")
GENERAL_LIMITATIONS = (
    "Probabilities are model estimates from historical data, not guarantees; individual games are highly uncertain.",
    "Late injury and lineup news after the prediction time is not reflected.",
    "Prices are the latest captured quotes and may have moved; a real bookmaker's price can differ.",
    "Informational only - not betting advice.",
)


def slate_dates(db_path: Path | None = None) -> list[date]:
    d = read_sql("SELECT DISTINCT game_date FROM predictions WHERE game_id IS NOT NULL ORDER BY game_date",
                 path=db_path)["game_date"]
    return [pd.Timestamp(x).date() for x in d]


def _latest_quotes(q: pd.DataFrame, tip) -> pd.DataFrame:
    """Latest pre-tip-off quote per bookmaker, market and selection."""
    if q.empty:
        return q
    q = q.copy()
    q["captured"] = pd.to_datetime(q["captured_at_utc"], utc=True)
    if tip is not None and pd.notna(tip):
        q = q[q["captured"] <= pd.Timestamp(tip)]
    return q.sort_values("captured").drop_duplicates(["bookmaker", "market_key", "selection"], keep="last")


def _complete(q: pd.DataFrame, market: str, a: str, b: str) -> pd.DataFrame:
    """One row per bookmaker that has both sides of ``market`` (same line for spread/total)."""
    m = q[q["market_key"] == market]
    rows = []
    for book, g in m.groupby("bookmaker"):
        sa, sb = g[g["selection"] == a], g[g["selection"] == b]
        if sa.empty or sb.empty:
            continue
        sa, sb = sa.iloc[0], sb.iloc[0]
        rows.append({"bookmaker": book, "line": sa["line"], f"{a}_odds": float(sa["decimal_odds"]),
                     f"{b}_odds": float(sb["decimal_odds"]), "captured_at_utc": max(sa["captured"], sb["captured"])})
    return pd.DataFrame(rows)


def _novig(odds_a: float, odds_b: float) -> float:
    return (1 / odds_a) / (1 / odds_a + 1 / odds_b)


def game_card(pred: dict, quotes: pd.DataFrame, champions: dict, db_path: Path | None = None) -> dict:
    """Everything the Match Centre shows for one game, from one stored prediction row."""
    from nba_edge.active_models import active_total, short_version
    from nba_edge.markets.lines import _sigma
    tip = pd.Timestamp(pred["tipoff_utc"]) if pred.get("tipoff_utc") else None
    q = _latest_quotes(quotes, tip)
    ml, sp, tot = (_complete(q, "moneyline", "home", "away"), _complete(q, "spread", "home", "away"),
                   _complete(q, "total", "over", "under"))
    p_home = float(pred["home_win_prob"])
    card = {
        "game_id": pred["game_id"], "tipoff_utc": tip, "home_team": pred["home_team"], "away_team": pred["away_team"],
        "status": pred.get("status"), "home_score": pred.get("home_score"), "away_score": pred.get("away_score"),
        "ml_version": pred["model_version"], "p_home": p_home, "p_away": 1 - p_home,
        "winner": pred["home_team"] if p_home >= 0.5 else pred["away_team"], "winner_prob": max(p_home, 1 - p_home),
        "margin": pred.get("pred_margin"), "margin_lo": pred.get("margin_lo"), "margin_hi": pred.get("margin_hi"),
        "confidence": pred.get("uncertainty"), "elo_home_prob": pred.get("elo_home_prob"),
        "predicted_at": pred.get("created_at"), "prices": {"moneyline": ml, "spread": sp, "total": tot},
        "latest_price_at": q["captured"].max() if len(q) else None,
    }
    card["is_ml_champion"] = pred["model_version"] == champions.get("moneyline", {}).get("version")
    # total: the active totals champion's record when it has one
    t = active_total(pred["game_id"], db_path, legacy=pred)
    card.update(total=t["value"], total_lo=t["lo"], total_hi=t["hi"], total_version=t["version"],
                total_note=t.get("note"), total_label=short_version(t["version"]))
    card["legacy_total"] = pred.get("pred_total")
    over = None
    mp = read_sql("""SELECT selection, line, model_prob, push_prob FROM market_predictions WHERE game_id=?
                     AND market='total' AND model_version=? ORDER BY mp_id LIMIT 1""",
                  params=(str(pred["game_id"]), str(t["version"])), path=db_path) if t["source"] == "market_predictions" \
        else pd.DataFrame()
    if len(mp) and pd.notna(mp.iloc[0]["model_prob"]) and pd.notna(mp.iloc[0]["line"]):
        r = mp.iloc[0]
        push = float(r["push_prob"]) if pd.notna(r["push_prob"]) else 0.0
        p_sel = float(r["model_prob"])
        p_over = p_sel if r["selection"] == "over" else 1 - p_sel - push
        over = {"line": float(r["line"]), "p_over": p_over, "p_under": 1 - p_over - push,
                "basis": f"stored by {short_version(t['version'])} at its decision line"}
    elif len(tot) and t["value"] is not None:
        sigma = t.get("sigma") or _sigma(t["lo"], t["hi"], 0.8)
        line = float(tot["line"].median())
        if sigma and sigma == sigma:
            p_over = float(1 - norm.cdf((line - t["value"]) / sigma))
            over = {"line": line, "p_over": p_over, "p_under": 1 - p_over,
                    "basis": "derived from the stored projection and its 80% interval vs the latest line"}
    card["over_under"] = over
    # market view and disagreement (only when verified prices exist)
    card["market_p_home"] = float(np.median([_novig(a, b) for a, b in zip(ml["home_odds"], ml["away_odds"])])) \
        if len(ml) else None
    card["market_total_line"] = float(tot["line"].median()) if len(tot) else None
    card["market_spread_line"] = float(sp["line"].median()) if len(sp) else None
    card["disagreement"] = {
        "model_vs_market_pp": (p_home - card["market_p_home"]) if card["market_p_home"] is not None else None,
        "model_vs_elo_pp": (p_home - float(pred["elo_home_prob"])) if pd.notna(pred.get("elo_home_prob")) else None,
        "total_vs_line_pts": (t["value"] - card["market_total_line"])
        if t["value"] is not None and card["market_total_line"] is not None else None,
        "champion_vs_legacy_total_pts": (t["value"] - float(pred["pred_total"]))
        if t["source"] == "market_predictions" and pd.notna(pred.get("pred_total")) else None,
    }
    lim = []
    if not pred.get("lineup_complete"):
        lim.append("Lineup information was incomplete when this prediction was made.")
    if t.get("note"):
        lim.append(t["note"][0].upper() + t["note"][1:] + ".")
    if q.empty:
        lim.append("No verified bookmaker price is available for this game.")
    card["limitations"] = lim
    return card


def slate(day: date, db_path: Path | None = None) -> list[dict]:
    """Every predicted game on ``day`` (US-Eastern game date), in tip-off order."""
    from nba_edge.active_models import active_champions
    from nba_edge.markets.ingest import load_quotes
    champions = active_champions()
    ml_version = champions["moneyline"]["version"]
    preds = read_sql("""SELECT p.*, f.status, f.home_score, f.away_score, COALESCE(f.tipoff_utc, p.tipoff_utc) AS tip
                        FROM predictions p LEFT JOIN fixtures f ON f.game_id = p.game_id
                        WHERE p.game_id IS NOT NULL AND p.game_date = ? ORDER BY p.prediction_id""",
                     params=(str(day),), path=db_path)
    if preds.empty:
        return []
    preds["tipoff_utc"] = preds["tip"]
    champ = preds[preds["model_version"] == ml_version]
    chosen = pd.concat([champ, preds[~preds["game_id"].isin(champ["game_id"])]]) \
        .drop_duplicates("game_id", keep="last") if len(champ) else preds.drop_duplicates("game_id", keep="last")
    chosen = chosen.sort_values(["tipoff_utc", "game_id"])
    quotes = load_quotes(db_path)
    quotes = quotes[quotes["effective_game_id"].isin(chosen["game_id"])] if len(quotes) else quotes
    out = []
    for r in chosen.to_dict(orient="records"):
        gq = quotes[quotes["effective_game_id"] == r["game_id"]] if len(quotes) else quotes
        out.append(game_card(r, gq, champions, db_path))
    return out
