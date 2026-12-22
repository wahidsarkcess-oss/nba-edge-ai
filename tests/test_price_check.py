"""Price Check: fair chances from stored odds, and good / fair / skip for the price the reader types."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from nba_edge import price_check as C
from nba_edge.db import get_connection, init_db

NOW = datetime.now(UTC).replace(microsecond=0)


def _iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _match(db, gid="m1", hours=5, status="scheduled", age=1, odds=(2.0, 3.5, 4.0), total=(2.5, 1.9, 1.9)):
    init_db(db)
    with get_connection(db) as conn:
        conn.execute("INSERT INTO league_games(league, game_id, season, game_date, tipoff_utc, home_id, home_name, away_id, "
                     "away_name, status, ml_home, ml_draw, ml_away, total_line, total_over, total_under, updated_at) "
                     "VALUES ('epl', ?, '2026', '2026-12-22', ?, 1, 'Alpha', 2, 'Beta', ?, ?, ?, ?, ?, ?, ?, ?)",
                     (gid, _iso(NOW + timedelta(hours=hours)), status, *odds, *total, _iso(NOW - timedelta(hours=age))))


def _nba(db, gid="0022600500", total=(224.5, 1.91, 1.91), spread=(-6.5, 1.91, 1.91), ml=(1.40, 3.00), age=1):
    init_db(db)
    tip = NOW + timedelta(hours=6)
    with get_connection(db) as conn:
        conn.execute("INSERT INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id, away_team_id, home_team, "
                     "away_team, status, source, updated_at) VALUES (?, '2026-27', '2026-12-22', ?, 1610612738, 1610612752, "
                     "'BOS', 'NYK', 'scheduled', 't', 't')", (gid, _iso(tip)))
        for i, book in enumerate(("Book A", "Book B")):
            at = _iso(NOW - timedelta(hours=age))
            sid = conn.execute(
                "INSERT INTO odds_snapshots(provider, bookmaker, external_event_id, game_id, captured_at_utc, "
                "commence_time_utc, pre_tipoff, raw_payload, payload_hash, import_status, created_at_utc) "
                "VALUES ('test', ?, 'e', ?, ?, ?, 1, '{}', ?, 'mapped', ?)", (book, gid, at, _iso(tip), f"h{i}", at)).lastrowid
            for key, sel, line, o in (("moneyline", "home", None, ml[0]), ("moneyline", "away", None, ml[1]),
                                      ("total", "over", total[0], total[1]), ("total", "under", total[0], total[2]),
                                      ("spread", "home", spread[0], spread[1]), ("spread", "away", -spread[0], spread[2])):
                conn.execute("INSERT INTO market_quotes(snapshot_id, game_id, bookmaker, market_key, market_name, selection, "
                             "provider_selection, line, decimal_odds, implied_probability, captured_at_utc, source_event_id) "
                             "VALUES (?,?,?,?,?,?,?,?,?,?,?,'e')",
                             (sid, gid, book, key, key, sel, sel, line, o, 1 / o, at))


def test_verdicts_follow_the_value_of_the_price():
    assert C.check(0.5, 0, 2.10)["verdict"] == "good"           # +5 %
    assert C.check(0.5, 0, 2.00)["verdict"] == "fair"
    assert C.check(0.5, 0, 1.85)["verdict"] == "skip"           # -7.5 %
    assert C.check(0.5, 0, 2.20)["verdict"] == "good"           # exactly +10 % is still good
    assert C.check(0.5, 0, 2.50)["verdict"] == "check"          # +25 % is more likely a wrong line
    r = C.check(0.5, 0.1, 1.80)                                 # a push returns the stake
    assert r["value"] == pytest.approx(0) and r["fair_odds"] == pytest.approx(1.8)
    for bad in (1.0, 0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            C.check(0.5, 0, bad)


def test_football_chances_come_from_the_stored_odds(db_path):
    _match(db_path)
    _match(db_path, "started", hours=-1)
    _match(db_path, "done", status="final")
    _match(db_path, "old", age=60)
    _match(db_path, "no_odds", odds=(None, None, None), total=(None, None, None))
    d = C.football_games(NOW, db_path=db_path)
    assert list(d["game_id"]) == ["m1"]
    g = d.iloc[0].to_dict()
    assert C.chance("Goals over/under", g, "over", 2.5)[0] == pytest.approx(0.5)      # equal prices at 2.5
    s = 1 / 2 + 1 / 3.5 + 1 / 4
    assert C.chance("Match result", g, "home")[0] == pytest.approx(0.5 / s)
    assert C.chance("Double chance", g, "home_draw")[0] == pytest.approx((0.5 + 1 / 3.5) / s)
    overs = [C.chance("Goals over/under", g, "over", ln)[0] for ln in C.GOAL_LINES]
    assert overs == sorted(overs, reverse=True)
    for ln in (2.5, 3.0):                                       # both sides and the push add up
        (o, push), (u, _) = (C.chance("Goals over/under", g, x, ln) for x in ("over", "under"))
        assert o + u + push == pytest.approx(1) and (push > 0) == (ln == 3.0)


def test_goal_average_handles_whole_lines_and_refuses_quarter_lines():
    m = C.goals_mean(3.0, 1.9, 1.9)
    o, push = C._goals(m, 3.0, "over")
    assert o / (1 - push) == pytest.approx(0.5)
    assert C.goals_mean(2.75, 1.9, 1.9) is None and C.goals_mean(2.5, None, 1.9) is None
    assert C.goals_mean(2.5, 1.0, 1.9) is None


def test_missing_odds_hide_only_that_market(db_path):
    _match(db_path, total=(None, None, None))
    g = C.football_games(NOW, db_path=db_path).iloc[0].to_dict()
    assert set(C.markets("Football", g)) == {"Match result", "Double chance"}


def test_nba_lines_are_centred_on_the_bookmakers(db_path):
    _nba(db_path)
    g = C.nba_games(NOW, db_path=db_path).iloc[0].to_dict()
    assert g["home"] == "Boston Celtics" and set(C.markets("NBA", g)) == {"Winner", "Total points", "Handicap"}
    assert C.chance("Winner", g, "home")[0] == pytest.approx((1 / 1.4) / (1 / 1.4 + 1 / 3))
    assert C.chance("Total points", g, "over", 224.5)[0] == pytest.approx(0.5, abs=0.01)
    assert C.chance("Total points", g, "over", 205.5)[0] > 0.8 > C.chance("Total points", g, "under", 235.5)[0]
    home, away = C.chance("Handicap", g, "home", -6.5)[0], C.chance("Handicap", g, "away", 6.5)[0]
    assert home == pytest.approx(0.5, abs=0.02) and home + away == pytest.approx(1)
    assert C.chance("Handicap", g, "home", -10.5)[0] < home < C.chance("Handicap", g, "home", 3.5)[0]
    assert C.chance("Total points", g, "over", 224.0)[1] > 0     # whole line can push
    with pytest.raises(ValueError):
        C.chance("Total points", g, "over", 224.25)
    assert C.default_line("Handicap", g, "home") == -6.5 and C.default_line("Handicap", g, "away") == 6.5


def test_month_old_odds_are_never_used(db_path):
    _nba(db_path, age=24 * 27)
    assert C.nba_games(NOW, db_path=db_path).empty


def test_total_centres_skip_old_lines(db_path):
    _nba(db_path)
    gid, tip = "0022600500", NOW + timedelta(hours=6)
    assert C.total_centres({gid: pd.Timestamp(tip)}, NOW, db_path)[gid] == pytest.approx(224.5)
    assert C.total_centres({gid: pd.Timestamp(tip + timedelta(days=9))}, NOW + timedelta(days=8), db_path) == {}
    assert C.total_centres({}, NOW, db_path) == {}


def test_price_list_marks_the_lowest_good_odds(db_path):
    _nba(db_path)
    d = C.price_list("NBA", C.nba_games(NOW, db_path=db_path).iloc[0].to_dict())
    assert set(d["market"]) == {"Winner", "Total points", "Handicap"}
    assert ((d["good_odds"] * d["chance"] - 1) >= C.GOOD - 1e-9).all() and (d["good_odds"] > d["fair_odds"]).all()


def test_page_gives_a_verdict_for_typed_odds(db_path):
    pytest.importorskip("streamlit")
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    page = str(Path(__file__).resolve().parent.parent / "app_pages" / "price_check.py")
    init_db(db_path)
    st.cache_data.clear()
    at = AppTest.from_file(page, default_timeout=60).run()
    assert not at.exception and any("No upcoming football match" in i.value for i in at.info)
    _match(db_path)
    _nba(db_path)
    st.cache_data.clear()
    at = AppTest.from_file(page, default_timeout=60).run()
    assert not at.exception and any("Break-even odds are **2.00**" in i.value for i in at.info)
    at.number_input(key="pc_odds").set_value(1.70).run()
    assert not at.exception and any("**Skip**" in e.value for e in at.error)
    at.number_input(key="pc_odds").set_value(2.10).run()
    assert any("**Good price**" in e.value for e in at.success)
    at.segmented_control(key="pc_sport").set_value("NBA").run()
    assert not at.exception and at.selectbox[0].options[0].startswith("Boston Celtics vs New York Knicks · ")
    at.selectbox(key="pc_market_NBA_0022600500").set_value("Handicap").run()
    assert not at.exception and at.number_input[0].value == -6.5
    st.cache_data.clear()
