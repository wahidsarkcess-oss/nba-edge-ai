"""Every football page and phone message shows SportyBet's team names; what is stored keeps ESPN's. Synthetic data:
two real club names (one that the two sites spell differently) with invented matches, chances and odds."""

from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from nba_edge import acc_quality, linked_legs, live, search, slip_reminders
from nba_edge import accumulator as A
from nba_edge import mixed_slip as M
from nba_edge import mixed_slip_store as S
from nba_edge import price_record as R
from nba_edge import sportybet_names as N
from nba_edge.cloud import notify
from nba_edge.db import get_connection
from nba_edge.leagues import goals, store
from nba_edge.system_operator import engine, knowledge, proposal, saved
from tests.test_accumulator import mem_store  # noqa: F401 - the saved accumulators, in memory
from tests.test_linked_legs import GRID

ROOT = Path(__file__).resolve().parent.parent
ESPN, SPORTY = "Athletic Club", "Athletic Bilbao"          # the same club; its opponent is "Barcelona" on both
KEY = "laliga:up"


@pytest.fixture(autouse=True)
def _own_files(tmp_path, monkeypatch):
    for name in ("NBA_EDGE_STORAGE_REPO", "NBA_EDGE_STORAGE_TOKEN", "NBA_EDGE_STORAGE_WRITE_TOKEN", "GITHUB_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(S, "WAIT_SECONDS", 0)
    monkeypatch.setenv("NBA_EDGE_PRICE_CHECKS_PATH", str(tmp_path / "price_checks.json"))
    monkeypatch.setenv("NBA_EDGE_MIXED_SLIPS_PATH", str(tmp_path / "mixed_slips.json"))
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def _iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _day(t):
    return (t - timedelta(hours=5)).date().isoformat()


def _game(gid, home, away, score, t):
    return {"league": "laliga", "game_id": gid, "season": 2027, "game_date": _day(t), "tipoff_utc": _iso(t),
            "home_id": home, "home_name": home, "home_abbr": home[:3].upper(), "away_id": away, "away_name": away,
            "away_abbr": away[:3].upper(), "neutral": 0, "home_score": score[0], "away_score": score[1],
            "status": "scheduled" if score[0] is None else "final"}


def _fill(db_path, t, created=None):
    """Twelve finished rounds of four clubs, and one match still to come that kicks off at ``t`` (its prediction was
    stored at ``created``, or 20 hours ago)."""
    now = datetime.now(UTC)
    rows = [_game(f"{home[0]}{i}", home, away, score, now - timedelta(days=3 * i)) for i in range(1, 13)
            for home, away, score in ((ESPN, "Barcelona", (3, 2)), ("Getafe", "Levante", (0, 0)))]
    store.upsert_games([*rows, _game("up", ESPN, "Barcelona", (None, None), t)], db_path)
    with get_connection(db_path) as conn:
        conn.execute("UPDATE league_games SET ml_home = 1.5, ml_draw = 4.4, ml_away = 6.5, total_line = 2.5, "
                     "total_over = 1.5, total_under = 2.6, updated_at = ? WHERE game_id = 'up'", (_iso(now),))
        conn.execute("INSERT INTO league_predictions(league, game_id, created_at, model_version, game_date, "
                     "tipoff_utc, home_id, home_name, away_id, away_name, home_win_prob, draw_prob, pred_home_pts, "
                     "pred_away_pts, ml_home, ml_draw, ml_away) VALUES ('laliga', 'up', ?, 'v1', ?, ?, ?, ?, "
                     "'Barcelona', 'Barcelona', .72, .16, 2.1, .8, 1.5, 4.4, 6.5)",
                     (_iso(created or now - timedelta(hours=20)), _day(t), _iso(t), ESPN, ESPN))
    return db_path


@pytest.fixture
def db(db_path):
    """The match still to come is today, both in New York (as most pages count) and in Ghana (as Home counts)."""
    now = datetime.now(UTC)
    midnight = min(datetime.combine(now.astimezone(z).date() + timedelta(days=1), time(0), z).astimezone(UTC)
                   for z in (ZoneInfo("America/New_York"), UTC))
    return _fill(db_path, now + (midnight - now) / 2)


def _open(page, **session) -> AppTest:
    home = page == "terminal_overview"                     # it links to other pages: only the whole app knows them
    at = AppTest.from_file(str(ROOT / "streamlit_app.py" if home else ROOT / "app_pages" / f"{page}.py"),
                           default_timeout=90)
    for k, v in session.items():
        at.session_state[k] = v
    at.run()
    if home:
        at.switch_page(f"app_pages/{page}.py").run()
    assert not at.exception, at.exception
    return at


def _all(at) -> str:
    """Everything the page (or one of its tabs) shows: texts, tables, and the choices of every list."""
    return "\n".join(e.value.to_csv() if type(e).__name__ == "Dataframe" else str(e.proto)
                     for e in getattr(at, "main", at) if getattr(e, "proto", None) is not None)


def _stored(db) -> str:
    with get_connection(db) as conn:
        return repr([tuple(r) for t in ("league_games", "league_predictions")
                     for r in conn.execute(f"SELECT * FROM {t} ORDER BY game_id")])


@pytest.mark.parametrize(("page", "session"), [
    ("today", {}), ("goals_screener", {}), ("best_markets", {}), ("price_check", {}), ("accumulator", {}),
    ("accumulator", {"acc_legs": [f"{KEY}:home"]}), ("mixed_slip", {"acc_legs": [f"{KEY}:home"]}),
    ("leagues", {"lg_league": "laliga"}), ("search", {"search_q": "barcelona"}), ("value_board", {}),
    ("ai_operator", {"op_last": "Show me football predictions for the next 2 days"}),
    ("terminal_overview", {}), ("terminal_predictions", {}), ("terminal_accumulators", {}), ("terminal_markets", {})])
def test_the_page_names_the_match_as_sportybet_does(db, page, session):
    before, shown = _stored(db), _all(_open(page, **session))
    assert SPORTY in shown and ESPN not in shown
    assert page != "leagues" or ("Spain - LaLiga (soccer)" in shown and "La Liga" not in shown)
    assert _stored(db) == before


def _finish(db, home=2, away=0):
    with get_connection(db) as conn:
        conn.execute("UPDATE league_games SET status = 'final', home_score = ?, away_score = ? WHERE game_id = 'up'",
                     (home, away))


def test_a_saved_accumulator_keeps_the_stored_names(db, mem_store):  # noqa: F811 - the imported fixture
    at = _open("accumulator")
    for word in ("bilbao", ESPN):                                                       # found by either name
        at.text_input(key="acc_find").set_value(word).run()
        assert at.button(key=f"acc_add_{KEY}:home").label
    at.text_input(key="acc_find").set_value("Getafe").run()
    assert not [b for b in at.button if (b.key or "").startswith("acc_add_")]
    at.text_input(key="acc_find").set_value("").run()
    at.multiselect(key="acc_markets").select(f"{SPORTY} to win").run()                  # offered as it is shown
    assert [b.key for b in at.button if (b.key or "").startswith("acc_add_")] == [f"acc_add_{KEY}:home"]
    at.button(key=f"acc_add_{KEY}:home").click().run()
    next(b for b in at.button if b.label == "Save accumulator").click().run()
    assert not at.exception and at.success
    leg = A.load_slips()[0]["legs"][0]
    assert (leg["match"], leg["market"]) == (f"{ESPN} vs Barcelona", f"{ESPN} to win")
    st.cache_data.clear()
    saved = _all(_open("accumulator"))                                                  # listed under its shown name
    assert f"{SPORTY} vs Barcelona" in saved and ESPN not in saved
    _finish(db)
    [(_, body, _)] = A.settled_messages(db)
    assert f"{SPORTY} vs Barcelona - {SPORTY} to win" in body and ESPN not in body


def test_two_legs_of_one_match_are_explained_with_the_shown_names(db, monkeypatch):
    legs = {"acc_legs": [f"{KEY}:home", f"{KEY}:o15"]}
    refused = _all(_open("accumulator", **legs))                                        # no rating for these clubs
    assert f"cannot be linked: {SPORTY} vs Barcelona" in refused and ESPN not in refused
    monkeypatch.setattr(linked_legs.GridSource, "__call__", lambda self, mk: GRID)
    st.cache_data.clear()
    joined = _all(_open("accumulator", **legs))
    assert f"{SPORTY} vs Barcelona (2 legs)" in joined and f"Same match ({SPORTY} vs Barcelona)" in joined
    assert ESPN not in joined


def test_the_leg_checks_still_compare_the_stored_names(db):
    leg = A.pool(1, db_path=db).set_index("key", drop=False).loc[[f"{KEY}:home"]]
    checks, _ = acc_quality.check_legs(leg, db_path=db)
    assert leg.iloc[0]["match"] == f"{ESPN} vs Barcelona" and checks.iloc[0]["fixture"] == "pass"
    checks, _ = acc_quality.check_legs(N.rows(leg), db_path=db)
    assert checks.iloc[0]["fixture"] == "fail"             # which is why a shown name must never be stored


def test_a_saved_mixed_slip_keeps_the_stored_names(db):
    slip, _ = M.build([f"{KEY}:home"], A.pool(1, db_path=db))
    r = slip.iloc[0]
    assert (r["match"], r["slip_outcome"]) == (f"{ESPN} vs Barcelona", f"Home: {ESPN}")
    assert (r["sb_match"], r["sb_where"], r["sb_pick"]) == (f"{SPORTY} vs Barcelona", "Football > Spain - LaLiga",
                                                            f"Home ({SPORTY})")
    at = _open("mixed_slip", acc_legs=[f"{KEY}:home"])
    at.text_input(key=f"mix_odds_{KEY}:home").input("1.50").run()
    at.text_input(key="mix_booking_code").input("ABC123")
    at.button(key="mix_save").click().run()
    assert not at.exception, at.exception
    leg = S.load()[0]["legs"][0]
    assert (leg["match"], leg["slip_outcome"]) == (f"{ESPN} vs Barcelona", f"Home: {ESPN}")
    assert slip_reminders.leg_line(leg).startswith(f"{SPORTY} vs Barcelona - Home: {SPORTY}: kicks off")
    saved = _all(_open("mixed_slip"))
    assert f"{SPORTY} vs Barcelona" in saved and ESPN not in saved
    _finish(db)
    [(_, body, _)] = M.settled_messages(S.load(), db)
    assert f"{SPORTY} vs Barcelona - Home: {SPORTY}" in body and ESPN not in body


def test_a_saved_price_check_keeps_the_stored_names(db):
    at = _open("price_check")
    assert 'On SportyBet: search "Barcelona".' in [c.value for c in at.caption]
    at.selectbox(key="pc_market_Football_up").set_value("Match result").run()
    at.radio(key="pc_pick_up_Match result").set_value("home").run()
    at.number_input(key="pc_odds").set_value(1.6).run()
    at.button(key="pc_save").click().run()
    assert not at.exception and any(f"Saved: {SPORTY}" in x.value for x in at.success)
    at.button(key="pc_save").click().run()                                                     # the same check again
    assert [x.value.startswith(f"{SPORTY} is already saved") for x in at.warning] == [True] and ESPN not in _all(at)
    [c] = R.load()
    assert c["match"] == f"{ESPN} vs Barcelona" and ESPN in c["label"] and SPORTY not in str(c)
    at.segmented_control(key="pc_view").set_value("My record").run()
    shown = _all(at)
    assert f"{SPORTY} vs Barcelona" in shown and ESPN not in shown


def test_the_assistant_shows_sportybets_names_and_traces_the_stored_ones(db):
    p = engine.run("Show me 2 football selections for the next 2 days", db_path=db,
                   pool_fn=lambda days: A.pool(days, db_path=db)).proposal
    assert set(p.selected["match"]) == {f"{ESPN} vs Barcelona"} and len(p.excluded)
    assert not [c for c in p.checks if c["status"] == "fail"]
    table = engine.selected_table(p)
    assert set(table["Fixture"]) == {f"{SPORTY} vs Barcelona"} and set(table["Competition"]) == {"Spain - LaLiga"}
    for shown in (table.to_csv(), str(engine.exclusion_summary(p))):
        assert SPORTY in shown and ESPN not in shown


def test_the_assistants_other_answers_use_the_shown_names(db):
    pool, fn = A.pool(5, db_path=db), lambda days: A.pool(days, db_path=db)
    leg = {"key": "laliga:A1:away", "match_key": "laliga:A1", "sport": "Soccer", "side": "away", "prob": .7,
           "competition": "LaLiga", "match": f"{ESPN} vs Barcelona", "market": f"{ESPN} win", "price": 1.5,
           "t": _iso(datetime.now(UTC) - timedelta(days=3))}
    slip = {"id": "s1", "name": "Weekend", "created_at": "2026-12-01T10:00:00Z", "legs": [leg]}
    lost = knowledge.answer("Why did my last accumulator lose?", db_path=db,
                            saved_loaders={"load_accumulators": lambda: [slip], "load_mixed": list})
    assert f"{SPORTY} vs Barcelona - {SPORTY} win" in lost.lines[1] and f"final score {SPORTY} 3-2" in lost.lines[1]
    day = pool["t"].min().normalize().to_pydatetime()                       # the match's own day, whatever the hour
    today = knowledge.briefing(now=day, db_path=db, pool_fn=fn, include_slips=False)
    texts = [str(lost), saved.walkthrough("accumulator", slip)[0], str(today) + today.table.to_csv()]
    p = engine.run("Build a 2-leg football accumulator for the next 2 days", db_path=db, pool_fn=fn).proposal
    two = pool.head(2)                                                      # two legs of one match: a rule is broken
    rules, _ = proposal._checks(two.assign(prediction_id="x"), pool, p.constraints, p.window,
                                pd.Timestamp.now(tz="UTC"), db, {}, [])
    texts.append(next(c["note"] for c in rules if c["check"] == "Mixed-slip rules"))
    for text in texts:
        assert f"{SPORTY} vs Barcelona" in text and ESPN not in text, text


def test_the_goals_page_says_where_its_best_selection_is(db):
    """Under the card's table: on a phone the table's own buttons cover the line above it."""
    captions = [c.value for c in _open("goals_screener").caption]
    assert 'On SportyBet: search "Barcelona", then Over/Under, then Over 1.5.' in captions


def test_the_search_finds_a_team_under_both_names():
    rows = pd.DataFrame([{"sport": "Football", "league": "laliga", "home": ESPN, "away": "Barcelona",
                          "match": f"{ESPN} v Barcelona", "start_utc": pd.Timestamp("2026-12-22 15:00", tz="UTC"),
                          "status": "prediction"}])
    for word in ("bilbao", "athletic club"):
        pd.testing.assert_frame_equal(search.predictions(word, rows), rows)             # the stored row, unchanged


def test_the_phone_messages_use_sportybets_names(db, monkeypatch):
    monkeypatch.setenv("NBA_EDGE_LEAGUES", "laliga")
    goal_list, briefing = goals.goals_message(db_path=db)[1], notify.morning_message(db_path=db)[1]
    assert "Spain - LaLiga" in goal_list
    for body in (goal_list, briefing):
        assert f"{SPORTY} v Barcelona" in body and ESPN not in body


def test_a_live_match_is_named_as_on_sportybet():
    row = {"league": "laliga", "game_id": "1", "home_id": "h", "away_id": "a", "home_name": ESPN,
           "away_name": "Barcelona", "home_goals": 1, "away_goals": 0, "clock_text": "67'"}
    t = live.football_table(pd.DataFrame([row]), {})
    assert t.iloc[0][["League", "Game"]].tolist() == ["Spain - LaLiga", f"{SPORTY} vs Barcelona"]
