"""Over/under leans for other leagues (nba_edge.leagues.totals)."""

import math

import pandas as pd
import pytest
from scipy.stats import norm, poisson

from nba_edge.leagues.model import params_for
from nba_edge.leagues.totals import add_over_under


def _rows(*rows):
    base = {"home_score": None, "away_score": None}
    return pd.DataFrame([base | r for r in rows])


def test_basketball_lean_probability_and_grading():
    p = add_over_under(_rows(
        {"league": "ncaab", "total_line": 145.5, "pred_total": 153.2, "home_score": 80, "away_score": 70},   # 150
        {"league": "ncaab", "total_line": 160.5, "pred_total": 158.3, "home_score": 85, "away_score": 79},   # 164
        {"league": "ncaab", "total_line": 150.0, "pred_total": 152.0, "home_score": 75, "away_score": 75},   # push
        {"league": "ncaab", "total_line": None, "pred_total": 150.0}))
    over = p.iloc[0]
    assert over["ou_side"] == "over" and over["ou_result"] == "over" and over["ou_correct"] == 1
    assert over["ou_prob"] == pytest.approx(1 - norm.cdf((145.5 - 153.2) / params_for("ncaab").total_sigma))
    under = p.iloc[1]
    assert under["ou_side"] == "under" and under["ou_result"] == "over" and under["ou_correct"] == 0
    assert under["ou_prob"] > 0.5
    assert p.iloc[2]["ou_result"] == "push" and math.isnan(p.iloc[2]["ou_correct"])
    assert p.iloc[3]["ou_side"] is None


def test_hockey_uses_poisson_goals():
    p = add_over_under(_rows({"league": "nhl", "total_line": 6.5, "pred_total": 5.75}))
    r = p.iloc[0]
    assert r["ou_side"] == "under" and r["ou_prob"] == pytest.approx(poisson.cdf(6, 5.75))
    assert pd.isna(r["ou_result"])


def test_no_lean_when_projection_equals_line():
    assert add_over_under(_rows({"league": "nhl", "total_line": 6.5, "pred_total": 6.5})).iloc[0]["ou_side"] is None
