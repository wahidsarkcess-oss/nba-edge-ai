"""Risky Picks: at most ten stored football results a day at longer odds, one per match, never filled up."""

import sqlite3
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from nba_edge import price_check as PC
from nba_edge import risky_picks as R
from nba_edge.db import get_connection, init_db

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")
DAY = date(2026, 12, 19)
NOON = datetime(2026, 12, 19, 12, tzinfo=UTC)


def _iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _match(db, gid, app=(.40, .28), odds=(2.6, 3.4, 2.8), t=NOON, status="scheduled", score=(None, None),
           league="epl", made=24, version="v1", home="Alpha", away="Beta", predicted=True):
    """One synthetic match and, unless ``predicted`` is False, its stored prediction made ``made`` hours before."""
    init_db(db)
    gd = (t - timedelta(hours=5)).date().isoformat()
    with get_connection(db) as conn:
        conn.execute("INSERT OR IGNORE INTO league_games(league, game_id, season, game_date, tipoff_utc, home_id, "
                     "home_name, away_id, away_name, status, home_score, away_score, ml_home, ml_draw, ml_away, "
                     "updated_at) "
                     "VALUES (?, ?, 2027, ?, ?, 1, ?, 2, ?, ?, ?, ?, ?, ?, ?, 't')",
                     (league, gid, gd, _iso(t), home, away, status, *score, *odds))
        if predicted:
            conn.execute("INSERT INTO league_predictions(league, game_id, created_at, model_version, game_date, "
                         "tipoff_utc, home_id, home_name, away_id, away_name, home_win_prob, draw_prob, ml_home, "
                         "ml_draw, ml_away) "
                         "VALUES (?, ?, ?, ?, ?, ?, 1, ?, 2, ?, ?, ?, ?, ?, ?)",
                         (league, gid, _iso(t - timedelta(hours=made)), version, gd, _iso(t), home, away, *app, *odds))


def _picks(db, min_odds=2.5, day=DAY):
    p = R.picks(R.load(DAY, db), min_odds)
    return p[p["day"] == day].reset_index(drop=True)


def _many(db, n, t=NOON, **kw):
    """``n`` matches whose best result at 2.50 or more gets steadily longer odds."""
    for i in range(n):
        _match(db, f"m{i:02d}", app=(.40 - i * .01, .28), odds=(2.55 + i * .05, 3.4, 2.75), t=t, **kw)


def test_each_match_offers_its_best_result_at_the_chosen_odds_or_higher(db_path):
    _match(db_path, "a", app=(.60, .23), odds=(1.6, 4.0, 5.5))
    fair = PC._fair([1.6, 4.0, 5.5])
    r = _picks(db_path).iloc[0]
    assert (r["side"], r["pick"], r["odds"], r["key"]) == ("draw", "Draw", 4.0, "epl:a:draw")
    assert r["chance"] == pytest.approx(fair[1]) and r["app"] == pytest.approx(.23)      # stored chances, unchanged
    with get_connection(db_path) as conn:                                                # traceable to its record
        assert conn.execute("SELECT game_id FROM league_predictions WHERE prediction_id = ?",
                            (int(r["prediction_id"]),)).fetchone()[0] == "a"
    r = _picks(db_path, 5.0).iloc[0]
    assert (r["side"], r["pick"], r["odds"]) == ("away", "Beta to win", 5.5)
    assert r["chance"] == pytest.approx(fair[2]) and r["app"] == pytest.approx(.17)
    assert _picks(db_path, 6.0).empty                                                    # never a shorter price instead


def test_at_most_ten_a_day_one_per_match_best_first(db_path):
    _many(db_path, 14)
    p = _picks(db_path)
    assert len(p) == 10 and list(p["rank"]) == list(range(1, 11)) and p["game_id"].is_unique
    assert p["rating"].is_monotonic_decreasing and (p["odds"] >= 2.5).all()


def test_the_lower_of_the_two_chances_decides_the_order(db_path):
    _match(db_path, "overrated", app=(.62, .22), odds=(3.0, 3.3, 2.4))                  # first if only the app counted
    _match(db_path, "agreed", app=(.35, .30), odds=(2.7, 3.3, 2.65))
    p = _picks(db_path)
    assert list(p["game_id"]) == ["agreed", "overrated"]
    assert (p["rating"] == p[["chance", "app"]].min(axis=1)).all()


def test_only_usable_records_made_before_kick_off_count(db_path):
    _match(db_path, "good")
    _match(db_path, "late", made=-1)                                                     # made after kick-off
    _match(db_path, "moved", made=24 * 9)                                                # made for an earlier date
    _match(db_path, "impossible", app=(.80, .28))                                        # leaves -8 % for the away win
    _match(db_path, "no_draw_price", odds=(2.6, None, 2.8))
    _match(db_path, "broken_price", odds=(2.6, 1.0, 2.8))
    _match(db_path, "no_prediction", predicted=False)
    _match(db_path, "other_sport", league="nfl")
    assert list(_picks(db_path)["game_id"]) == ["good"]
    assert R.counts(R.load(DAY, db_path), DAY) == {"matches": 7, "predicted": 3, "priced": 1}
    assert R.counts(R.load(DAY, db_path), DAY + timedelta(days=1)) == {"matches": 0, "predicted": 0, "priced": 0}


def test_the_latest_prediction_before_kick_off_is_used(db_path):
    _match(db_path, "a", app=(.30, .30), made=30, version="v1")
    _match(db_path, "a", app=(.41, .28), made=6, version="v2")
    _match(db_path, "a", app=(.99, .005), made=-2, version="v3")                          # after kick-off: ignored
    p = _picks(db_path)
    assert len(p) == 1 and p.loc[0, "app"] == pytest.approx({"home": .41, "away": .31}[p.loc[0, "side"]])


def test_a_day_is_the_ghana_day(db_path):
    _match(db_path, "late_evening", t=datetime(2026, 12, 19, 23, 45, tzinfo=UTC))
    _match(db_path, "after_midnight", t=datetime(2026, 12, 20, 0, 15, tzinfo=UTC))        # still the 19th in the US
    assert list(_picks(db_path)["game_id"]) == ["late_evening"]
    assert list(_picks(db_path, day=DAY + timedelta(days=1))["game_id"]) == ["after_midnight"]


def test_the_list_stays_the_same_when_matches_finish(db_path):
    _many(db_path, 14)
    before = _picks(db_path)
    with get_connection(db_path) as conn:                                                # results and new prices arrive
        conn.execute("UPDATE league_games SET status = 'final', home_score = 0, away_score = 3, ml_home = 9, "
                     "ml_draw = 9, ml_away = 1.1")
    after = _picks(db_path)
    same = ["rank", "key", "prediction_id", "odds", "chance", "app"]
    pd.testing.assert_frame_equal(before[same], after[same])
    assert before["won"].isna().all() and after["won"].notna().all()


def test_a_postponed_match_is_marked_and_the_next_in_line_takes_its_place(db_path):
    _many(db_path, 12)
    first = _picks(db_path).loc[0, "game_id"]
    with get_connection(db_path) as conn:
        conn.execute("UPDATE league_games SET status = 'postponed' WHERE game_id = ?", (first,))
    p = _picks(db_path)
    assert len(p) == 11 and list(p["rank"]) == [*range(1, 11), 0] and p["game_id"].iloc[-1] == first
    assert R.state(p.iloc[-1].to_dict(), NOON) == "postponed" and R.outlook(p)["picks"] == 10
    assert R.counts(R.load(DAY, db_path), DAY)["matches"] == 11


def test_results_are_graded_on_the_stored_odds(db_path):
    at = {"app": (.45, .25), "odds": (2.6, 3.6, 2.6)}                                     # the pick is the home win
    _match(db_path, "won", **at, status="final", score=(2, 1))
    _match(db_path, "lost", **at, status="final", score=(1, 1))
    _match(db_path, "extra", **at, status="final_et")
    _match(db_path, "running", **at)
    _match(db_path, "later", **at, t=NOON + timedelta(hours=5))
    p = _picks(db_path).set_index("game_id")
    assert set(p["side"]) == {"home"}
    assert p.loc["won", "profit"] == pytest.approx(1.6) and p.loc["lost", "profit"] == -1
    assert p.loc[["extra", "running", "later"], ["won", "profit"]].isna().all().all()
    now = NOON + timedelta(hours=1)
    assert {g: R.state(r, now) for g, r in p.to_dict(orient="index").items()} == {
        "won": "won", "lost": "lost", "extra": "extra time", "running": "started", "later": "upcoming"}


def test_a_draw_and_an_away_win_are_graded_too(db_path):
    _match(db_path, "draw", app=(.55, .30), odds=(1.7, 3.3, 6.5), status="final", score=(1, 1))
    _match(db_path, "away", app=(.30, .25), odds=(2.4, 3.9, 2.9), status="final", score=(0, 2))
    p = _picks(db_path).set_index("game_id")
    assert dict(p["side"]) == {"draw": "draw", "away": "away"} and (p["won"] == 1).all()
    assert p.loc["draw", "profit"] == pytest.approx(2.3) and p.loc["away", "profit"] == pytest.approx(1.9)


def test_the_record_counts_finished_days_only(db_path):
    at = {"app": (.45, .25), "odds": (2.6, 3.6, 2.6), "status": "final"}
    _match(db_path, "a", **at, score=(1, 0), t=NOON - timedelta(days=1))
    _match(db_path, "b", **at, score=(0, 1), t=NOON - timedelta(days=1))
    _match(db_path, "c", **at, score=(3, 0), t=NOON - timedelta(days=2))
    _match(db_path, "today", **at, score=(1, 0))
    total, days = R.record(R.picks(R.load(DAY, db_path), 2.5), DAY)
    chance = PC._fair([2.6, 3.6, 2.6])[0]
    assert (total["days"], total["picks"], total["landed"]) == (2, 3, 2)
    assert total["profit"] == pytest.approx(1.6 - 1 + 1.6) and total["expected"] == pytest.approx(3 * chance)
    assert total["luck"] == pytest.approx(2 * (3 * chance * (1 - chance) * 2.6 ** 2) ** .5)
    assert list(days["day"]) == [DAY - timedelta(days=1), DAY - timedelta(days=2)] and list(days["picks"]) == [2, 1]


def test_what_to_expect_from_a_list(db_path):
    _match(db_path, "a")
    _match(db_path, "b")
    p = _picks(db_path)
    c, o = p["chance"], p["odds"]
    assert R.outlook(p) == pytest.approx({"picks": 2, "expected": c.sum(), "all": c[0] * c[1], "back": (c * o).mean()})
    assert R.outlook(p)["back"] < 1                                                       # the bookmaker's margin
    assert R.outlook(p.iloc[0:0]) is None
    assert [R.one_in(x) for x in (.5, .031, .0000081)] == [2, 32, 120000]


def test_an_empty_database_gives_an_empty_list(db_path):
    init_db(db_path)
    df = R.load(DAY, db_path)
    p = R.picks(df, 2.5)
    total, days = R.record(p, DAY)
    assert df.empty and p.empty and days.empty and total["picks"] == 0


# ---------------------------------------------------------------- the page

def _open(db, page="risky_picks"):
    pytest.importorskip("streamlit")
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    st.cache_data.clear()
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.switch_page(f"app_pages/{page}.py").run()
    assert not at.exception, at.exception
    return at


def _text(at):
    return " ".join(str(x.value) for x in [*at.markdown, *at.caption, *at.info])


def _dump(db):
    with sqlite3.connect(db) as c:
        return {t: c.execute(f"SELECT * FROM {t}").fetchall()
                for (t,) in c.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()}


def test_page_shows_todays_ten_and_yesterdays_results_and_writes_nothing(db_path):
    noon = datetime.now(UTC).replace(hour=12, minute=0, second=0, microsecond=0)
    _many(db_path, 13, t=noon, home="Alpha <b>", away="Beta")
    at0 = noon - timedelta(days=1)
    _match(db_path, "y1", app=(.45, .25), odds=(2.6, 3.6, 2.6), t=at0, status="final", score=(1, 0), home="Gamma")
    _match(db_path, "t1", t=noon + timedelta(days=1), home="Delta")
    _match(db_path, "t2", t=noon + timedelta(days=1), predicted=False)
    at = _open(db_path)
    before, text = _dump(db_path), _text(at)
    assert at.title[0].value == "Risky Picks" and text.count('class="edge-card"') == 10 and "record 1<" in text
    assert "Alpha &lt;b&gt; to win" in text and "<b> to win" not in text                   # names are escaped
    assert "On SportyBet: 1X2, then" in text and "Most of these lose" in text and "one ticket" in text
    assert "of 10 picks" not in text and at.metric[0].value == "1 of 1"                    # the record: yesterday
    at.segmented_control(key="rp_day").set_value("Yesterday").run()
    assert "1 of 1 finished picks landed" in _text(at) and "+1.60 units" in _text(at) and "final score 1-0" in _text(at)
    at.segmented_control(key="rp_day").set_value("Tomorrow").run()
    text = _text(at)
    assert "Only 1 of 10 picks" in text and "Nothing else is added" in text
    assert "1 of the 2 matches have no prediction yet" in text
    at.segmented_control(key="rp_level").set_value("Long shots").run()
    assert "No pick for" in _text(at) and 'class="edge-card"' not in _text(at)
    assert not at.exception and _dump(db_path) == before


def test_page_says_so_when_there_is_nothing_to_show(db_path):
    init_db(db_path)
    text = _text(_open(db_path))
    assert "No football match is stored for" in text and "No finished day to check" in text and "edge-card" not in text


def test_home_links_to_the_page(db_path):
    init_db(db_path)
    links = [x.proto.page_link if hasattr(x.proto, "page_link") else x.proto
             for x in _open(db_path, "terminal_overview").get("page_link")]
    assert any("risky_picks" in str(x) for x in links)
