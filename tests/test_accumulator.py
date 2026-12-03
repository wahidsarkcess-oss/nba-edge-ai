"""Accumulator builder maths (nba_edge.accumulator)."""

import pandas as pd
import pytest

from nba_edge import accumulator as A


def _legs(*rows):
    return pd.DataFrame([{"match_key": m, "prob": p, "price": pr} for m, p, pr in rows])


def test_combine_probability_price_and_ev():
    c = A.combine(_legs(("a", 0.8, 1.30), ("b", 0.7, 1.50), ("c", 0.9, 1.10)))
    assert c["prob"] == pytest.approx(0.504) and c["fair_price"] == pytest.approx(1 / 0.504)
    assert c["price"] == pytest.approx(1.30 * 1.50 * 1.10) and c["ev"] == pytest.approx(0.504 * 2.145 - 1)


def test_combine_without_prices_and_same_match():
    c = A.combine(_legs(("a", 0.8, 1.30), ("b", 0.7, float("nan"))))
    assert c["price"] is None and c["ev"] is None and c["priced_legs"] == 1
    with pytest.raises(ValueError, match="one leg per match"):
        A.combine(_legs(("a", 0.8, 1.3), ("a", 0.6, 1.9)))


def test_history_check_counts_days_where_every_leg_hit():
    t = pd.to_datetime(["2026-11-01T15:00Z", "2026-11-01T18:00Z", "2026-11-02T15:00Z", "2026-11-02T18:00Z"], utc=True)
    df = pd.DataFrame({"t": t, "status": "final", "passes": 6, "league_goals": 2.7,
                       "best_prob": [0.8, 0.8, 0.8, 0.8], "best_hit": [1.0, 1.0, 1.0, 0.0]})
    h = A.history_check(df, 2)
    assert h["days"] == 2 and h["wins"] == 1 and h["win_rate"] == 0.5 and h["avg_estimate"] == pytest.approx(0.64)
