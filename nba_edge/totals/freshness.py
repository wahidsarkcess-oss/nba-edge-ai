"""Results-freshness guard for totals predictions (read-only).

Before projections are built for a prediction date D, every regular-season fixture dated BEFORE D must have a stored,
complete final result in ``team_games`` - otherwise team form, ratings, rest and the league scoring environment would
silently be computed from outdated history.

Expected games      fixtures with a regular-season NBA game id (prefix ``002``) and ``game_date < D``.
Not expected        postponed or cancelled fixtures (``status`` in POSTPONED_STATUSES) - a postponed game that is
                    rescheduled appears again on its new date; games ON date D (they are what is being predicted, and
                    same-day games are never used for each other's features).
Complete result     two ``team_games`` rows for the game (one per team), each with a W/L and at least
                    MIN_COMPLETE_TEAM_MINUTES team minutes - the same rule the totals history uses.
Missing             no stored rows ("no stored result"), stored but incomplete ("incomplete stored result"), or the
                    fixture itself is not final yet although its date has passed ("result pending: fixture <status>").

Any missing game blocks prediction (``StaleResults``). Any database problem blocks it too
(``FreshnessCheckError``): the guard fails closed and never guesses.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from nba_edge.totals.config import MIN_COMPLETE_TEAM_MINUTES
from nba_edge.totals.data import read_sql_ro

REGULAR_SEASON_PREFIXES = ("002",)
POSTPONED_STATUSES = ("postponed", "cancelled")


class FreshnessCheckError(RuntimeError):
    """The freshness check could not be completed (prediction must not proceed)."""


class StaleResults(RuntimeError):
    """Results before the prediction date are missing; carries the full report."""

    def __init__(self, report: dict):
        self.report = report
        super().__init__(
            f"{report['missing_count']} regular-season result(s) before {report['prediction_date']} are missing "
            f"(dates: {', '.join(report['missing_dates'])}); latest date with complete results: "
            f"{report['latest_complete_date'] or 'none'}. Import the missing results before predicting.")


def check_results(prediction_date: str, db_path: Path | None = None) -> dict:
    """Read-only report of completed regular-season games before ``prediction_date`` and their stored results."""
    try:
        day = pd.Timestamp(str(prediction_date)).strftime("%Y-%m-%d")
    except (ValueError, TypeError) as exc:
        raise FreshnessCheckError(f"invalid prediction date {prediction_date!r}") from exc
    like = " OR ".join("game_id LIKE ?" for _ in REGULAR_SEASON_PREFIXES)
    try:
        fx = read_sql_ro(f"SELECT game_id, game_date, status, away_team || ' @ ' || home_team AS matchup FROM fixtures "
                         f"WHERE game_date < ? AND ({like}) ORDER BY game_date, game_id",
                         (day, *[f"{p}%" for p in REGULAR_SEASON_PREFIXES]), db_path=db_path)
        tg = read_sql_ro(f"SELECT game_id, COUNT(*) AS team_rows, SUM(CASE WHEN wl IN ('W','L') AND min >= "
                         f"{MIN_COMPLETE_TEAM_MINUTES} THEN 1 ELSE 0 END) AS complete_rows FROM team_games "
                         f"WHERE game_date < ? GROUP BY game_id", (day,), db_path=db_path)
    except (sqlite3.Error, pd.errors.DatabaseError, OSError) as exc:
        raise FreshnessCheckError(f"results freshness could not be checked: {type(exc).__name__}") from None
    stored = tg.set_index("game_id")
    expected = fx[~fx["status"].isin(POSTPONED_STATUSES)]
    missing = []
    for r in expected.itertuples():
        if r.status != "final":
            why = f"result pending: fixture {r.status}"
        elif r.game_id not in stored.index:
            why = "no stored result"
        elif int(stored.loc[r.game_id, "team_rows"]) != 2 or int(stored.loc[r.game_id, "complete_rows"]) != 2:
            why = "incomplete stored result"
        else:
            continue
        missing.append({"game_id": r.game_id, "game_date": r.game_date, "matchup": r.matchup, "status": r.status,
                        "reason": why})
    missing_dates = sorted({m["game_date"] for m in missing})
    dates = sorted(expected["game_date"].unique())
    if missing_dates:
        before = [d for d in dates if d < missing_dates[0]]
        latest = before[-1] if before else None
    else:
        latest = dates[-1] if dates else None
    return {"prediction_date": day, "ok": not missing, "expected_games": int(len(expected)),
            "postponed_or_cancelled": int(len(fx) - len(expected)), "missing_count": len(missing),
            "missing_dates": missing_dates, "missing": missing, "latest_complete_date": latest,
            "rule": "every regular-season fixture before the prediction date (except postponed/cancelled) has a "
                    "complete stored final result"}


def require_fresh_results(prediction_date: str, db_path: Path | None = None) -> dict:
    """``check_results`` that raises ``StaleResults`` when anything is missing."""
    report = check_results(prediction_date, db_path)
    if not report["ok"]:
        raise StaleResults(report)
    return report
