"""Strict selection filter: HIGH / MODERATE / LOW CONFIDENCE / NO BET, per market.

A probability is not a bet. A selection needs a priced, complete two-way market and a positive expected
value after the bookmaker's margin; a 75 % favourite at odds of 1.25 (implied 80 %) is NO BET.

Inputs evaluated (audit 3.7): model probability, model uncertainty, data completeness, player availability,
market price (decision-time, no-vig), probability advantage over the market, and the market's own live track
record. Tiers are only ever *capped* by missing evidence, never raised by it.

  NO BET     no complete decision-time price, stale inputs, or EV <= 0
  LOW        EV > 0 but below the MODERATE thresholds, incomplete data, or an implausibly large disagreement
             with the market (usually news the model does not have)
  MODERATE   EV >= min_ev_moderate and edge >= min_edge_moderate with complete data
  HIGH       EV >= min_ev_high, edge >= min_edge_high, low uncertainty, complete data, AND the market has a
             proven live record: >= min_track_record settled tracked selections with mean CLV >= 0.
             Until then HIGH is capped at MODERATE ("track record not established").
Only HIGH selections are published as picks; MODERATE and LOW are recorded for evaluation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

TIERS = ("HIGH", "MODERATE", "LOW", "NO BET")
PUBLISHED_TIERS = ("HIGH",)


def _env(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class SelectionRules:
    min_ev_moderate: float = field(default_factory=lambda: _env("NBA_EDGE_SEL_MIN_EV_MODERATE", 0.02))
    min_edge_moderate: float = field(default_factory=lambda: _env("NBA_EDGE_SEL_MIN_EDGE_MODERATE", 0.02))
    min_ev_high: float = field(default_factory=lambda: _env("NBA_EDGE_SEL_MIN_EV_HIGH", 0.04))
    min_edge_high: float = field(default_factory=lambda: _env("NBA_EDGE_SEL_MIN_EDGE_HIGH", 0.03))
    max_plausible_edge: float = field(default_factory=lambda: _env("NBA_EDGE_SEL_MAX_EDGE", 0.12))
    max_uncertainty_high: float = field(default_factory=lambda: _env("NBA_EDGE_SEL_MAX_UNCERTAINTY", 0.04))
    min_track_record: int = field(default_factory=lambda: int(_env("NBA_EDGE_SEL_MIN_TRACK_RECORD", 150)))


def expected_value(p_win: float, decimal_odds: float, p_push: float = 0.0) -> float:
    """EV per unit stake; a push returns the stake. p_loss = 1 - p_win - p_push."""
    if decimal_odds <= 1:
        raise ValueError("decimal odds must be > 1")
    p_loss = 1.0 - p_win - p_push
    return p_win * (decimal_odds - 1.0) - p_loss


def no_vig(odds_selection: float, odds_other: float) -> tuple[float, float]:
    """(fair probability of the selection, overround) from a complete two-way market."""
    a, b = 1 / odds_selection, 1 / odds_other
    return a / (a + b), a + b


def classify(model_prob: float, odds_selection: float | None, odds_other: float | None, *, push_prob: float = 0.0,
             uncertainty: float = 0.0, inputs_ready: bool = True, availability_complete: bool = True,
             track_record: dict | None = None, rules: SelectionRules | None = None) -> dict:
    """Classify one candidate selection. ``model_prob`` is P(selection wins) (excluding push).

    ``track_record``: {"n": settled tracked selections in this market, "mean_clv": float | None}.
    Returns tier, reasons and the value arithmetic (all reported, nothing hidden).
    """
    r = rules or SelectionRules()
    out = {"tier": "NO BET", "reasons": [], "ev": None, "edge": None, "fair_prob": None, "overround": None,
           "model_prob": float(model_prob), "push_prob": float(push_prob), "decimal_odds": odds_selection}
    if not inputs_ready:
        out["reasons"].append("inputs not up to date")
        return out
    if odds_selection is None or odds_other is None:
        out["reasons"].append("no complete decision-time price")
        return out
    fair, over = no_vig(odds_selection, odds_other)
    # compare like with like: the market's fair price excludes pushes, so condition the model on no push
    p_cond = model_prob / (1 - push_prob) if push_prob < 1 else 0.0
    ev = expected_value(model_prob, odds_selection, push_prob)
    edge = p_cond - fair
    out.update(ev=ev, edge=edge, fair_prob=fair, overround=over)
    if ev <= 0:
        out["reasons"].append("no value at this price" + (" (likely winner, but priced too short)"
                                                          if p_cond >= 0.6 else ""))
        return out
    tier = "LOW"
    if abs(edge) > r.max_plausible_edge:
        out["reasons"].append(f"disagreement with market {edge:+.1%} is implausibly large (missing news?)")
    elif not availability_complete:
        out["reasons"].append("player availability incomplete")
    elif ev >= r.min_ev_moderate and edge >= r.min_edge_moderate:
        tier = "MODERATE"
        if ev >= r.min_ev_high and edge >= r.min_edge_high:
            tr = track_record or {}
            if uncertainty > r.max_uncertainty_high:
                out["reasons"].append(f"model uncertainty {uncertainty:.3f} too high for HIGH")
            elif tr.get("n", 0) < r.min_track_record:
                out["reasons"].append(f"track record not established ({tr.get('n', 0)}/{r.min_track_record} "
                                      "settled selections in this market)")
            elif tr.get("mean_clv") is None or tr["mean_clv"] < 0:
                out["reasons"].append("market's live closing-line value is negative")
            else:
                tier = "HIGH"
    else:
        out["reasons"].append(f"edge {edge:+.1%} / EV {ev:+.1%} below the MODERATE thresholds")
    out["tier"] = tier
    return out
