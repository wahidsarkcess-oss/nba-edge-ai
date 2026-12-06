"""Selection filter, performance ledger maths (settlement, units, ROI, CLV, drawdown) and game_table."""

import numpy as np
import pandas as pd
import pytest

from nba_edge.performance import clv, line_move, max_drawdown, settle_selection, summarize, units
from nba_edge.selection import SelectionRules, classify, expected_value, no_vig


# ---------------------------------------------------------------- settlement, each market independently

@pytest.mark.parametrize("sel,home,away,expected", [
    ("home", 110, 100, "win"), ("away", 110, 100, "loss"), ("away", 99, 104, "win"), ("home", 99, 104, "loss")])
def test_moneyline_settlement(sel, home, away, expected):
    assert settle_selection("moneyline", sel, None, home, away) == expected


@pytest.mark.parametrize("sel,line,home,away,expected", [
    ("home", -5.5, 110, 104, "win"),    # won by 6, covers -5.5
    ("home", -5.5, 110, 105, "loss"),   # won by 5
    ("away", -5.5, 110, 105, "win"),
    ("home", -5.0, 110, 105, "push"),   # exactly 5
    ("away", -5.0, 110, 105, "push"),
    ("home", 3.5, 100, 103, "win"),     # home +3.5 loses by 3
    ("away", 3.5, 100, 104, "win"),     # home loses by 4
])
def test_spread_settlement(sel, line, home, away, expected):
    assert settle_selection("spread", sel, line, home, away) == expected


@pytest.mark.parametrize("sel,line,home,away,expected", [
    ("over", 220.5, 111, 110, "win"), ("under", 220.5, 111, 110, "loss"), ("over", 221.0, 111, 110, "push"),
    ("under", 221.5, 111, 110, "win")])
def test_total_settlement(sel, line, home, away, expected):
    assert settle_selection("total", sel, line, home, away) == expected


def test_units_roi_and_drawdown():
    assert units("win", 1.91) == pytest.approx(0.91)
    assert units("loss", 1.91) == -1.0 and units("push", 1.91) == 0.0
    assert max_drawdown(pd.Series([1.0, -1.0, -1.0, 0.5, -1.0])) == pytest.approx(2.5)
    assert max_drawdown(pd.Series([0.5, 0.5])) == 0.0
    assert max_drawdown(pd.Series([-1.0, -1.0])) == 2.0       # falls from the zero starting bankroll


def test_clv_and_line_move():
    # took 2.10; closing 1.90 / 1.90 => fair 0.5 => EV at close = 2.10*0.5-1 = +5 %
    assert clv(2.10, 1.90, 1.90, True) == pytest.approx(0.05)
    assert clv(2.10, 1.90, 1.90, False) is None and clv(2.10, None, 1.9, True) is None
    assert line_move("spread", "home", -3.5, -5.5) == 2.0       # took home -3.5, closed -5.5: beat it by 2
    assert line_move("spread", "away", -3.5, -5.5) == -2.0
    assert line_move("total", "over", 220.5, 223.5) == 3.0
    assert line_move("moneyline", "home", None, None) is None


def test_summary_uses_one_set_of_assumptions():
    """Win % and ROI come from the same rows: a 60 % favourite record at 1.50 still loses money."""
    rows = []
    for i in range(10):
        res = "win" if i < 6 else "loss"
        rows.append({"source": "legacy", "tier": "X", "market": "moneyline", "status": "settled", "result": res,
                     "decimal_odds": 1.5, "units": units(res, 1.5), "staked": 1.0, "model_prob": 0.7,
                     "clv": None, "game_date": pd.Timestamp("2026-11-01") + pd.Timedelta(days=i),
                     "tipoff_utc": None})
    s = summarize(pd.DataFrame(rows)).iloc[0]
    assert s["win_pct"] == 0.6 and s["break_even_pct"] == pytest.approx(2 / 3)
    assert s["units"] == pytest.approx(6 * 0.5 - 4) and s["roi"] == pytest.approx(-0.1)
    assert s["avg_stated_prob"] == pytest.approx(0.7)


# ---------------------------------------------------------------- selection filter

def test_value_arithmetic():
    assert expected_value(0.55, 2.0) == pytest.approx(0.10)
    assert expected_value(0.5, 2.0, p_push=0.1) == pytest.approx(0.5 * 1 - 0.4)
    fair, over = no_vig(1.91, 1.91)
    assert fair == pytest.approx(0.5) and over == pytest.approx(2 / 1.91)


def test_likely_winner_priced_too_short_is_no_bet():
    r = classify(0.75, 1.25, 4.00)
    assert r["tier"] == "NO BET" and "priced too short" in r["reasons"][0]


def test_missing_price_or_stale_inputs_is_no_bet():
    assert classify(0.6, None, None)["tier"] == "NO BET"
    assert classify(0.6, 2.0, 1.8, inputs_ready=False)["tier"] == "NO BET"


def test_high_requires_an_established_track_record():
    rules = SelectionRules(min_track_record=150)
    no_record = classify(0.58, 2.05, 1.80, rules=rules, track_record={"n": 20, "mean_clv": 0.02})
    assert no_record["tier"] == "MODERATE" and "track record" in no_record["reasons"][0]
    bad_clv = classify(0.58, 2.05, 1.80, rules=rules, track_record={"n": 300, "mean_clv": -0.01})
    assert bad_clv["tier"] == "MODERATE"
    proven = classify(0.58, 2.05, 1.80, rules=rules, track_record={"n": 300, "mean_clv": 0.01})
    assert proven["tier"] == "HIGH"


def test_tiers_are_capped_never_raised_by_missing_evidence():
    base = dict(rules=SelectionRules(min_track_record=0), track_record={"n": 0, "mean_clv": 0.0})
    assert classify(0.58, 2.05, 1.80, **base)["tier"] == "HIGH"
    assert classify(0.58, 2.05, 1.80, availability_complete=False, **base)["tier"] == "LOW"
    assert classify(0.58, 2.05, 1.80, uncertainty=0.2, **base)["tier"] == "MODERATE"
    # a huge disagreement with the market is more likely missing news than an edge
    assert classify(0.80, 2.05, 1.80, **base)["tier"] == "LOW"


def test_push_probability_is_handled_consistently():
    # whole-number spread: 5 % push; model P(cover)=0.5 => conditional 0.526 vs fair 0.5
    r = classify(0.50, 2.00, 2.00, push_prob=0.05, rules=SelectionRules(min_track_record=0))
    assert r["edge"] == pytest.approx(0.5 / 0.95 - 0.5)
    assert r["ev"] == pytest.approx(0.5 * 1 - 0.45)


# ---------------------------------------------------------------- vectorised game table

def test_game_table_matches_reference_implementation(sample_csv, db_path):
    from nba_edge.features import load_team_games
    from nba_edge.ingestion.csv_importer import import_csv_file
    from nba_edge.ml.elo import _game_table_loop, game_table
    import_csv_file(sample_csv, db_path=db_path)
    tg = load_team_games(db_path)
    # unknown venue (both rows away) and a malformed one-team game must be handled identically
    first = tg["game_id"].iloc[0]
    tg.loc[tg["game_id"] == first, "is_home"] = 0
    tg = pd.concat([tg, tg.iloc[[5]].assign(game_id="X1")], ignore_index=True)
    a, b = game_table(tg), _game_table_loop(tg)
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True), check_dtype=False)
    assert not a.loc[a["game_id"] == first, "venue_known"].iloc[0]
    assert "X1" not in set(a["game_id"])
    assert np.all(a["home_team_id"] != a["away_team_id"])
