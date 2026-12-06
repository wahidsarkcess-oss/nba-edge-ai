"""Totals / spread vs model (nba_edge.markets.lines) on synthetic predictions and quotes."""

import pandas as pd
import pytest
from scipy.stats import norm

from nba_edge.markets import lines


def _pred(**kw):
    base = dict(prediction_id=1, game_id="0022600001", created_at="2026-11-19T15:00:00+00:00",
                tipoff_utc="2026-11-20T01:00:00Z", game_date="2026-11-19", home_team="MEM", away_team="GSW",
                model_version="v1", pred_total=231.0, total_lo=206.0, total_hi=256.0, pred_margin=3.6,
                margin_lo=-13.0, margin_hi=20.2, interval_level=0.8, actual_home_pts=None, actual_away_pts=None)
    base.update(kw)
    return base


def _q(sid, market, sel, line, odds, captured):
    return dict(snapshot_id=sid, effective_game_id="0022600001", bookmaker="DK", market_key=market, selection=sel,
                line=line, decimal_odds=odds, captured_at_utc=captured, pre_tipoff=1)


@pytest.fixture
def patch(monkeypatch):
    def apply(preds, quotes):
        monkeypatch.setattr(lines, "read_sql", lambda *a, **k: pd.DataFrame(preds))
        import nba_edge.markets.ingest as ing
        monkeypatch.setattr(ing, "load_quotes", lambda *a, **k: pd.DataFrame(quotes))
    return apply


def test_total_probability_and_decision_time(patch):
    patch([_pred()], [_q(1, "total", "over", 225.5, 1.87, "2026-11-19T14:30:00Z"),
                      _q(1, "total", "under", 225.5, 1.95, "2026-11-19T14:30:00Z")])
    (r,) = lines.lines_vs_model().to_dict("records")
    sigma = 50 / (2 * norm.ppf(0.9))
    assert r["p_model_over"] == pytest.approx(1 - norm.cdf((225.5 - 231.0) / sigma))
    assert r["odds_basis"] == "decision-time" and r["model_lean"] == "over" and r["result"] is None
    assert r["ev_over"] == pytest.approx(r["p_model_over"] * 1.87 - 1)


def test_spread_sign_and_settlement(patch):
    # model: home by 3.6; line home -6.5 -> lean away; final 110-105 (home by 5) -> away covers
    patch([_pred(actual_home_pts=110, actual_away_pts=105)],
          [_q(2, "spread", "home", -6.5, 1.93, "2026-11-19T16:00:00Z"),
           _q(2, "spread", "away", 6.5, 1.89, "2026-11-19T16:00:00Z")])
    (r,) = lines.lines_vs_model().to_dict("records")
    assert r["p_model_home"] < 0.5 and r["model_lean"] == "away"
    assert r["odds_basis"] == "after prediction" and r["result"] == "away" and r["lean_correct"] == 1
    s = lines.summary(lines.lines_vs_model())
    assert s.iloc[0][["graded", "lean_correct"]].tolist() == [1, 1]


def test_push_and_incomplete_market(patch):
    patch([_pred(actual_home_pts=115, actual_away_pts=110.5)],
          [_q(3, "total", "over", 225.5, 1.9, "2026-11-19T14:50:00Z"),
           _q(3, "total", "under", 225.5, 1.9, "2026-11-19T14:50:00Z"),
           _q(4, "spread", "home", -6.5, 1.9, "2026-11-19T14:50:00Z")])  # one-sided spread: ignored
    d = lines.lines_vs_model()
    assert d["market"].tolist() == ["total"] and d.iloc[0]["result"] == "push"
    assert pd.isna(d.iloc[0]["lean_correct"]) or d.iloc[0]["lean_correct"] is None



def test_market_picks_choose_value_side_and_label(patch):
    # model home by 3.6 vs home -6.5: the value is on the away side (+6.5)
    patch([_pred(actual_home_pts=110, actual_away_pts=105)],
          [_q(2, "spread", "home", -6.5, 1.93, "2026-11-19T16:00:00Z"),
           _q(2, "spread", "away", 6.5, 1.89, "2026-11-19T16:00:00Z"),
           _q(3, "total", "over", 225.5, 1.87, "2026-11-19T14:30:00Z"),
           _q(3, "total", "under", 225.5, 1.95, "2026-11-19T14:30:00Z")])
    picks = lines.market_picks(lines.lines_vs_model())[1]
    sp, tot = picks["spread"], picks["total"]
    assert sp["side"] == "away" and sp["label"] == "GSW +6.5" and sp["edge_pp"] > 0 and sp["result"] == "away"
    assert tot["side"] == "over" and tot["label"] == "Over 225.5" and tot["prob"] > 0.5
    assert tot["ev"] == pytest.approx(tot["prob"] * 1.87 - 1)
