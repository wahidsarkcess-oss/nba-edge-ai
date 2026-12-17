"""Assess one selection at one price: model probability, market probability, edge, settlement-correct EV, the EV at
the cautious end of the model's uncertainty, and the quality gates that decide whether it may be called value.

Status (one per selection):
  value               every gate passed and EV stays above 0 even at the cautious end of the uncertainty
  edge within noise   EV > 0 at the model's own probability, but not once the uncertainty is allowed for
  no edge             EV <= 0
  blocked             a gate failed (no price, stale price, uncertain market mapping or line pairing, model not
                      shown to be calibrated for this market, the model not shown to out-predict the market's own
                      prices in this market, no model probability, or a price so far above the
                      market's fair price that it is more likely stale or wrong than value)

"Value" is a research label. It places nothing, stakes nothing and sends no alert.
"""

from __future__ import annotations

import math

from nba_edge.market_intel import config
from nba_edge.market_intel.settlement import Shares, binary_shares, dnb_shares, spread_shares, total_shares

BLOCKING = ("no_price", "stale", "mapping", "no_model", "calibration", "market", "implausible")
REASON_TEXT = {
    "no_price": "No bookmaker price for this selection.",
    "stale": "The price is stale.",
    "mapping": "Market mapping or line pairing is not certain.",
    "no_model": "No model probability for this market.",
    "calibration": "The model is not shown to be calibrated for this market.",
    "market": "The model has not out-predicted the market's own prices on past games in this market.",
    "implausible": "The price is far above the market's fair price: more likely stale or wrong than value.",
    "uncertainty": "The edge is inside the model's uncertainty.",
}


def model_shares(sport: str, market: str, selection: str, line, model: dict) -> Shares | None:
    """Model win / push / lose shares for a selection. ``model``: NBA {"p_home", "dists"}; football {"stats"}."""
    try:
        if sport == "nba":
            d = model.get("dists") or {}
            if market == "moneyline":
                p = model.get("p_home")
                return None if p is None else binary_shares(p if selection == "home" else 1 - p)
            if market == "spread" and "margin" in d and line is not None:
                return spread_shares(*d["margin"], selection, float(line))
            if market == "total" and "total" in d and line is not None:
                return total_shares(*d["total"], selection, float(line))
            if market in ("team_total_home", "team_total_away") and line is not None:
                key = "home_pts" if market.endswith("home") else "away_pts"
                return total_shares(*d[key], selection, float(line)) if key in d else None
            return None
        s = model.get("stats")
        if not s:
            return None
        if market == "h2h3":
            return binary_shares(s[selection])
        if market == "double_chance":
            p = {"1X": s["home"] + s["draw"], "X2": s["draw"] + s["away"], "12": s["home"] + s["away"]}[selection]
            return binary_shares(p)
        if market == "dnb":
            return dnb_shares(s["home"], s["draw"], s["away"], selection)
        if market == "asian_handicap" and line is not None:
            return spread_shares(*s["margin"], selection, float(line))
        if market == "goals_total" and line is not None:
            return total_shares(*s["total"], selection, float(line))
        if market == "btts":
            return binary_shares(s["btts_yes"] if selection == "yes" else 1 - s["btts_yes"])
    except (KeyError, TypeError, ValueError):
        return None
    return None


def market_shares(market_prob: float | None, model: Shares | None) -> Shares | None:
    """Market win / push / lose shares. A two-way fair price is the chance of winning given no push, so the model's
    push share (whole lines only) is kept and the rest split by the market's probability."""
    if market_prob is None:
        return None
    push = model.push if model is not None else 0.0
    return Shares(market_prob * (1 - push), push, (1 - market_prob) * (1 - push))


def conditional_win(sh: Shares | None) -> float | None:
    """Chance of winning given the bet does not push (comparable with a two-way fair probability)."""
    if sh is None or sh.win + sh.lose <= 0:
        return None
    return sh.win / (sh.win + sh.lose)


def uncertainty_width(calibration: dict | None, model_spread: float | None = None) -> float:
    """Half-width of the uncertainty on the model's win probability: the largest of a fixed floor, the market's
    measured calibration error (ECE) and half the spread between the ensemble's member models."""
    u = config.uncertainty_floor()
    if calibration and calibration.get("ece") is not None and not math.isnan(calibration["ece"]):
        u = max(u, float(calibration["ece"]))
    if model_spread is not None and not (isinstance(model_spread, float) and math.isnan(model_spread)):
        u = max(u, float(model_spread) / 2)
    return u


def assess(*, odds: float | None, model: Shares | None, market_prob: float | None, calibration: dict | None,
           odds_age_minutes: float | None, mapping_ok: bool = True, model_spread: float | None = None,
           market_prob_source: str | None = None) -> dict:
    """All report numbers and the value status for one selection at one price."""
    reasons: list[str] = []
    out = {"model_prob": conditional_win(model), "model_win": model.win if model else None,
           "model_push": model.push if model else None, "model_fair_odds": model.fair_odds() if model else None,
           "market_prob": market_prob, "market_prob_source": market_prob_source,
           "market_fair_odds": (1 / market_prob) if market_prob and 0 < market_prob < 1 else None,
           "raw_implied": (1 / odds) if odds else None, "edge_pp": None, "ev": None, "ev_cautious": None,
           "ev_vs_market": None, "uncertainty": None, "calibration_status": (calibration or {}).get("status"),
           "status": None, "reasons": reasons}
    if odds is None:
        reasons.append("no_price")
    if model is None:
        reasons.append("no_model")
    if odds is not None and odds_age_minutes is not None and odds_age_minutes > config.stale_minutes():
        reasons.append("stale")
    if not mapping_ok:
        reasons.append("mapping")
    if model is not None and (calibration is None or calibration.get("status") != "ok"):
        reasons.append("calibration")
    if (model is not None and config.require_market_evidence() and calibration is not None
            and calibration.get("status") == "ok" and not calibration.get("beats_market")):
        reasons.append("market")
    if odds is not None and model is not None:
        u = uncertainty_width(calibration, model_spread)
        out["uncertainty"] = u
        out["ev"] = model.ev(odds)
        out["ev_cautious"] = model.shifted(u).ev(odds)
        if out["model_prob"] is not None and market_prob is not None:
            out["edge_pp"] = (out["model_prob"] - market_prob) * 100
    if odds is not None and market_prob is not None:
        ms = market_shares(market_prob, model)
        out["ev_vs_market"] = ms.ev(odds)
        if out["ev_vs_market"] > config.max_price_edge():
            reasons.append("implausible")
    if any(r in BLOCKING for r in reasons):
        out["status"] = "blocked"
    elif out["ev"] is not None and out["ev"] <= 0:
        out["status"] = "no edge"
    elif out["ev_cautious"] is not None and out["ev_cautious"] <= 0:
        reasons.append("uncertainty")
        out["status"] = "edge within noise"
    else:
        out["status"] = "value"
    out["reason_text"] = " ".join(REASON_TEXT[r] for r in reasons)
    return out
