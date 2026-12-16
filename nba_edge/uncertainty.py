"""How much to trust one NBA prediction, kept apart from how sure the model sounds (part 2 of the engine review).

Three different things are often mixed up:

* **Stated confidence**: the distance of the win chance from 50%. A 68% pick still loses about one time in three.
* **Model agreement**: whether the four models point the same way (their spread). It describes the models,
  not the result: on the live record, picks where every model agreed were not reliably better calibrated.
* **Reliability**: how picks at this confidence actually did on settled games (the live band, with a range).

This module checks the inputs behind a prediction, lists what is missing or old, sets an information quality
(good / fair / poor) and widens the score ranges when information is incomplete. Each widening says where its
size came from:

* ``early_season`` (total x1.10): 2025-26 held-out games, total residual spread 21.4 points when a team had
  played under 5 games vs about 19.4 later (measured; the margin spread did not widen, so margin x1.0).
* ``lineup_incomplete`` (margin and total x1.04): live record, margin residual spread 14.3 with an incomplete
  lineup (138 games) vs 13.7 complete (50 games) (measured, small sample).
* ``stale_results`` / ``injury_report_stale`` (x1.10 each): **assumption**, not measured; a missing game or an
  old injury report removes information the model normally has, so the range is widened by a modest amount.
Widening is capped at x1.5. Raw ranges are always kept beside the widened ones.
"""

from __future__ import annotations

import pandas as pd

MAX_WIDEN = 1.5
STALE_DATA_DAYS = 3          # newest stored result older than this before the game date
EARLY_SEASON_GAMES = 5

WIDEN = {
    "early_season": ({"total": 1.10}, "measured: 2025-26 held-out games"),
    "lineup_incomplete": ({"margin": 1.04, "total": 1.04}, "measured: live record (small sample)"),
    "stale_results": ({"margin": 1.10, "total": 1.10, "home": 1.10, "away": 1.10}, "assumption (not measured)"),
    "injury_report_stale": ({"margin": 1.10, "total": 1.10, "home": 1.10, "away": 1.10},
                            "assumption (not measured)"),
}

CONFIDENCE_NOTE = ("Confidence is how far the win chance is from 50%, not a promise of a win. Check the record "
                   "of past picks at this confidence before relying on it.")


def _days(a, b) -> int | None:
    try:
        return int((pd.Timestamp(a).normalize() - pd.Timestamp(b).normalize()).days)
    except (TypeError, ValueError):
        return None


def assess(game_date, data_through=None, lineup_complete: bool | None = None, injury_stale: bool | None = None,
           games_played: tuple | None = None, neutral: bool = False, calibration_active: bool | None = None,
           stale_reasons: list | None = None, has_market_price: bool | None = None) -> dict:
    """List what is missing or old and how much to widen the ranges. Every argument is optional: an input
    that is unknown is reported as unknown, never assumed fine."""
    issues, widen_keys = [], []

    age = _days(game_date, data_through) if data_through is not None else None
    if stale_reasons:
        issues.append({"key": "stale_results", "severity": "high", "text": " ".join(map(str, stale_reasons))})
        widen_keys.append("stale_results")
    elif data_through is None:
        issues.append({"key": "results_unknown", "severity": "medium", "text": "Date of newest stored result unknown."})
    elif age is not None and age > STALE_DATA_DAYS:
        issues.append({"key": "stale_results", "severity": "high",
                       "text": f"Newest stored result is {age} days before the game; recent games may be missing."})
        widen_keys.append("stale_results")

    if injury_stale:
        issues.append({"key": "injury_report_stale", "severity": "medium",
                       "text": "Injury report is not fresh; absences may be missing."})
        widen_keys.append("injury_report_stale")
    if lineup_complete is False and not injury_stale:   # a stale report already makes the lineup incomplete
        issues.append({"key": "lineup_incomplete", "severity": "medium",
                       "text": "Some rotation players are questionable, doubtful or unconfirmed."})
        widen_keys.append("lineup_incomplete")
    elif lineup_complete is None:
        issues.append({"key": "lineup_unknown", "severity": "low", "text": "Lineup status unknown."})

    if games_played is not None:
        gp = [g for g in games_played if g is not None and not pd.isna(g)]
        if len(gp) < len(games_played):
            issues.append({"key": "games_played_unknown", "severity": "low", "text": "Games played this season unknown."})
        if gp and min(gp) < EARLY_SEASON_GAMES:
            issues.append({"key": "early_season", "severity": "medium",
                           "text": f"A team has played {int(min(gp))} game(s) this season; form is thin."})
            widen_keys.append("early_season")
    if neutral:
        issues.append({"key": "neutral_site", "severity": "low",
                       "text": "Neutral site: rare in the training data, home edge removed by averaging."})
    if calibration_active is False:
        issues.append({"key": "calibration_inactive", "severity": "low",
                       "text": "Too few settled live games to correct this model's confidence yet."})
    if has_market_price is False:
        issues.append({"key": "no_market_price", "severity": "low",
                       "text": "No market price to compare with; the market has been more accurate than the model."})

    factors = {"home": 1.0, "away": 1.0, "margin": 1.0, "total": 1.0}
    sources = {}
    for k in dict.fromkeys(widen_keys):
        mult, src = WIDEN[k]
        for target, m in mult.items():
            factors[target] *= m
        sources[k] = {"factors": mult, "source": src}
    factors = {t: min(v, MAX_WIDEN) for t, v in factors.items()}

    high = sum(i["severity"] == "high" for i in issues)
    medium = sum(i["severity"] == "medium" for i in issues)
    quality = "poor" if high or medium >= 2 else "fair" if medium else "good"
    return {"info_quality": quality, "issues": issues, "widen": factors, "widen_sources": sources}


def widen_intervals(intervals: dict, factors: dict) -> dict:
    """Stretch each [low, high] range about its centre by its factor."""
    out = {}
    for k, iv in (intervals or {}).items():
        lo, hi = float(iv[0]), float(iv[1])
        c, half = (lo + hi) / 2, (hi - lo) / 2 * float(factors.get(k, 1.0))
        out[k] = (c - half, c + half)
    return out


def adjust_confidence(level: str, levels: tuple, quality: str) -> tuple[str, list[str]]:
    """Poor information takes the label down one step (never up); fair or good leaves it alone."""
    if quality != "poor" or level not in levels or levels.index(level) == 0:
        return level, []
    return levels[levels.index(level) - 1], ["information incomplete or out of date"]


def report(p_home: float, model_probs: dict | None, spread: float | None, reliability: dict | None,
           assessment: dict) -> dict:
    """Separate stated confidence, model agreement and measured reliability for display and audit."""
    conf = max(p_home, 1 - p_home)
    side_home = p_home >= 0.5
    probs = list((model_probs or {}).values())
    agree = sum((p >= 0.5) == side_home for p in probs)
    rel = None
    if reliability:
        rel = {k: reliability.get(k) for k in ("games", "accuracy", "ci_low", "ci_high", "source", "label")}
        if reliability.get("accuracy") is not None:
            rel["gap_vs_stated"] = float(reliability["accuracy"]) - conf
    return {
        "stated_confidence": conf,
        "model_agreement": {"agreeing": int(agree), "total": len(probs),
                            "spread": None if spread is None else float(spread),
                            "note": "Agreement describes the models, not how often picks win."},
        "measured_reliability": rel,
        "info_quality": assessment["info_quality"],
        "issues": [i["text"] for i in assessment["issues"]],
        "note": CONFIDENCE_NOTE,
    }
