"""Best Markets: the tightest line above the chosen chance, for football goals and NBA totals."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nba_edge import best_markets as B

NOW = datetime(2026, 12, 21, 20, tzinfo=UTC)
P = {"p_o05": .94, "p_o15": .82, "p_o25": .60, "p_u35": .66, "p_u45": .84, "p_u55": .93}


def _screen(**kw):
    r = {"league": "epl", "game_id": "g1", "t": pd.Timestamp(NOW + timedelta(hours=5)), "status": "scheduled",
         "home_name": "A", "away_name": "B", "home_score": np.nan, "away_score": np.nan, "total_line": np.nan,
         "total_over": np.nan, "total_under": np.nan, "est_over": np.nan, "est_under": np.nan, **P, **kw}
    return pd.DataFrame([r])


def _labels(d):
    return dict(zip(d["label"], d["prob"].round(3)))


def test_each_match_shows_its_tightest_over_and_under_above_the_bar():
    assert _labels(B.football_picks(_screen(), .80)) == {"Over 1.5 goals": .82, "Under 4.5 goals": .84}
    assert _labels(B.football_picks(_screen(), .90)) == {"Over 0.5 goals": .94, "Under 5.5 goals": .93}
    assert B.football_picks(_screen(), .95).empty


def test_under_25_is_the_other_side_of_over_25_and_lines_can_be_chosen():
    low = _screen(p_o25=.28)
    assert _labels(B.football_picks(low, .70)) == {"Over 1.5 goals": .82, "Under 2.5 goals": .72}
    assert _labels(B.football_picks(low, .70, ["u25", "o05"])) == {"Over 0.5 goals": .94, "Under 2.5 goals": .72}


def test_a_priced_line_uses_the_market_adjusted_chance_and_shows_its_price():
    d = _screen(p_o25=.28, total_line=2.5, total_over=2.1, total_under=1.7, est_over=.42, est_under=.58)
    assert B.football_picks(d, .70, ["u25"]).empty
    row = B.football_picks(d, .55, ["u25"]).iloc[0]
    assert row["prob"] == pytest.approx(.58) and row["price"] == 1.7
    assert np.isnan(B.football_picks(d, .80, ["o15"]).iloc[0]["price"])   # no price for another line


def _nba(**kw):
    return pd.DataFrame([{"game_id": "1", "t": pd.Timestamp(NOW + timedelta(hours=4)), "home_team": "BOS",
                          "away_team": "NYK", "interval_level": .8, "active_total": 226.0, "active_total_lo": 202.0,
                          "active_total_hi": 250.0, "actual_home_pts": np.nan, "actual_away_pts": np.nan, **kw}])


def test_nba_lines_are_the_tightest_that_clear_the_bar():
    p = B.nba_picks(_nba(), .90).set_index("side")
    assert p.loc["over", "line"] == 200.5 and p.loc["under", "line"] == 250.5
    assert (p["prob"] >= .90).all()
    looser = B.nba_picks(_nba(), .70).set_index("side")
    assert looser.loc["over", "line"] > 200.5 and looser.loc["under", "line"] < 250.5
    assert B.nba_picks(_nba(active_total_lo=None, active_total_hi=None)).empty


def test_upcoming_and_record_split_finished_from_future_games():
    done = _screen(game_id="g0", status="final", home_score=1, away_score=0, t=pd.Timestamp(NOW - timedelta(days=2)))
    late = _screen(game_id="g2", t=pd.Timestamp(NOW + timedelta(hours=60)))
    picks = pd.concat([B.football_picks(pd.concat([done, _screen(), late], ignore_index=True), .80),
                       B.nba_picks(_nba(actual_home_pts=120, actual_away_pts=115,
                                        t=pd.Timestamp(NOW - timedelta(days=1))), .80)], ignore_index=True)
    assert set(B.upcoming(picks, NOW, 24)["game_id"]) == {"g1"}
    assert set(B.upcoming(picks, NOW, 72)["game_id"]) == {"g1", "g2"}
    rec = B.record(picks).set_index("market")
    assert rec.loc["Over 1.5 goals", "landed"] == 0 and rec.loc["Under 4.5 goals", "landed"] == 1
    assert rec.loc["NBA Over (points)", "landed"] == 1 and rec["picks"].sum() == 4
    assert B.record(picks, NOW).empty


def test_page_shows_a_match_and_says_so_when_nothing_clears_the_bar(db_path, monkeypatch):
    pytest.importorskip("streamlit")
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    from nba_edge.leagues import goals
    st.cache_data.clear()
    soon = _screen(t=pd.Timestamp(datetime.now(UTC) + timedelta(hours=5)), home_name="A <b>")
    monkeypatch.setattr(goals, "screen", lambda *a, **k: soon)
    page = str(Path(__file__).resolve().parent.parent / "app_pages" / "best_markets.py")
    at = AppTest.from_file(page, default_timeout=60).run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Over 1.5 goals" in text and "82%" in text and "needs odds above 1.22" in text and "A &lt;b&gt;" in text
    at.multiselect(key="bm_lines").set_value(["u25"]).run()
    assert not at.exception and any("No game in this period" in i.value for i in at.info)
    st.cache_data.clear()
