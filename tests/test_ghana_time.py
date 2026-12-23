"""Football kick-offs are in Ghana time, the clock SportyBet Ghana uses, on every page and in the phone messages.
Which matches belong to which day has not changed: a day still ends at midnight in New York. Synthetic data."""

import re
import time
from datetime import date, timedelta

import pandas as pd
import pytest

from nba_edge import accumulator as A
from nba_edge.cloud import notify
from nba_edge.db import get_connection
from nba_edge.leagues import daily, goals
from nba_edge.markets.ingest import ingest
from nba_edge.mixed_slip import GH, kickoff_gh
from nba_edge.ui import cards, ghana, glass
from nba_edge.ui import terminal_view as V
from tests import test_leagues as college
from tests.test_accumulator import mem_store  # noqa: F401 - the saved accumulators, in memory
from tests.test_market_evidence import BOS, LAL, Book, _fixture
from tests.test_market_evidence import edb as edb  # noqa: PLC0414 - a database with NBA teams
from tests.test_sportybet_names_shown import (  # noqa: F401
    KEY,
    SPORTY,
    _all,
    _fill,
    _game,
    _iso,
    _open,
    _own_files,
)
from tests.test_terminal import _nba

US_CLOCK = re.compile(r"\bET\b|Eastern|\d\d?:\d\d ?[AP]M|23:59")      # every time stored below is 23:59 in New York
HOURS = r"from \w+ \w+ \d+ \d:00 to \w+ \w+ \d+ \d:00 \(Ghana time\)"


def _shown(page, tab=None, **session) -> str:
    """Everything a page (or one of its tabs) shows, after checking that no time in it is New York time."""
    at = _open(page, **session)
    shown = _all(at if tab is None else at.tabs[tab])
    us = US_CLOCK.search(shown)
    assert not us, (page, session, shown[max(0, us.start() - 150):us.end() + 50])
    return shown


@pytest.fixture
def late():
    """23:59 today in New York: 4:59 in Ghana (3:59 in summer), and already the next date there."""
    for tz in (ghana.ET, GH):             # let a midnight pass, so that no day ends and no clock says 23:59 meanwhile
        now = pd.Timestamp.now(tz=tz)
        left = (now.normalize() + pd.DateOffset(days=1) - now).total_seconds()
        if left < 90:
            time.sleep(left + 1)
    end = pd.Timestamp.now(tz=ghana.ET).replace(hour=23, minute=59, second=0, microsecond=0, nanosecond=0)
    return end.tz_convert("UTC").to_pydatetime()


@pytest.fixture
def db(edb, late):
    """A football match and an NBA game at that time; what was predicted and priced for them was stored a day before."""
    before = late - timedelta(days=1)
    _fill(edb, late, created=before)
    with get_connection(edb) as c:                         # a price that disagrees with the estimate
        c.execute("UPDATE league_games SET total_over = 4, total_under = 1.2, updated_at = ? WHERE game_id = 'up'",
                  (_iso(before),))
    _fixture(edb, "0022600999", BOS, LAL, tip=late)
    ingest(Book("0022600999", BOS, LAL, before), edb)
    _nba(edb, "0022600999", BOS, LAL, 0.52, tip=late, created_at=_iso(before), uncertainty="toss-up")
    return edb


@pytest.mark.parametrize(("first", "last", "text"), [
    (date(2026, 12, 22), None, "Tue Dec 22 5:00 to Wed Dec 23 5:00 (Ghana time)"),
    (date(2026, 12, 30), date(2027, 1, 1), "Wed Dec 30 5:00 to Sat Jan 2 5:00 (Ghana time)"),
    (date(2026, 7, 1), None, "Wed Jul 1 4:00 to Thu Jul 2 4:00 (Ghana time)"),               # New York's summer time
    (date(2026, 11, 1), None, "Sun Nov 1 4:00 to Mon Nov 2 5:00 (Ghana time)")])             # the clocks change there
def test_the_hours_a_day_covers(first, last, text):
    assert ghana.hours(first, last) == text


@pytest.mark.parametrize(("page", "session", "says"), [
    ("today", {}, f"Games {HOURS}"), ("goals_screener", {}, f"Matches {HOURS}"),
    ("goals_screener", {}, r"Gap \(pp\)"),                   # the table of disagreements with the market is there
    ("leagues", {"lg_league": "laliga"}, "start times are Ghana time. The dates are US dates, so .+ Ghana is listed"),
    ("search", {"search_q": "barcelona"}, f"settled, {HOURS}"), ("terminal_overview", {}, f"Games {HOURS}"),
    ("terminal_predictions", {}, f"stored predictions, {HOURS}"),
    ("terminal_predictions", {"term_pr_view": "Table"}, f"stored predictions, {HOURS}"),
    ("accumulator", {}, "Kick-off times are Ghana time"),
    ("accumulator", {"acc_legs": [f"{KEY}:home"]}, "Kick-off times are Ghana time"),
    ("terminal_accumulators", {}, "start times are Ghana time"), ("terminal_markets", {}, "Board built: "),
    ("best_markets", {}, "Ghana time"), ("price_check", {}, "Ghana time"),
    ("mixed_slip", {"acc_legs": [f"{KEY}:home"]}, "Ghana time")])
def test_every_football_page_shows_ghana_time(db, late, page, session, says):
    shown = _shown(page, **session)
    assert SPORTY in shown and kickoff_gh(late) in shown and re.search(says, shown)


@pytest.mark.parametrize(("page", "day", "tab"), [("today", "td_day", None), ("goals_screener", "gs_top_when", 0),
                                                  ("goals_screener", "gs_league_when", 1)])
def test_a_match_after_midnight_stays_in_the_same_list(db, late, page, day, tab):
    """Moving it would change which matches make each day's Top 10 and its record; the page says the hours it covers."""
    today = late.astimezone(ghana.ET).date()
    assert late.astimezone(GH).date() == today + timedelta(days=1)
    for name, n in (("Today", 0), ("Tomorrow", 1)):
        shown = _shown(page, tab, **{day: name})
        assert ghana.hours(today + timedelta(days=n)) in shown and (kickoff_gh(late) in shown) == (name == "Today")
    if page == "goals_screener":
        shown = _shown(page, tab, **{day: "Next 3 days"})
        assert ghana.hours(today, today + timedelta(days=2)) in shown and kickoff_gh(late) in shown


def test_the_phone_messages_say_the_same_time(db, late, monkeypatch):
    monkeypatch.setenv("NBA_EDGE_LEAGUES", "laliga")
    when = f"{late.astimezone(GH):%a %H:%M}"
    top10, briefing = goals.goals_message(db_path=db)[1], notify.morning_message(db_path=db)[1]
    assert f"\n{when} · Spain - LaLiga" in top10 and "Times are Ghana time." in top10
    assert f"{SPORTY} v Barcelona · {when} Ghana time" in briefing and (
        f"Boston Celtics vs Los Angeles Lakers · {when} Ghana time") in briefing
    assert not US_CLOCK.search(top10 + briefing)


def test_nba_games_on_the_today_page(db, late):
    html = next(h.proto.body for h in _open("today").get("html") if "Boston Celtics" in h.proto.body)
    assert f"{kickoff_gh(late)} (Ghana time) · pick <b>Boston Celtics</b>" in html
    assert late.astimezone(ghana.ET).date().isoformat() not in html


def test_other_leagues_list_us_dates_and_show_ghana_time(db_path):
    college._history(db_path)
    college.store.upsert_games([college._upcoming("U1", "T11", "T0", tip="2025-12-14T00:30Z")], db_path)
    assert daily.predict("ncaab", db_path, college.NOW) == 1
    at = _open("leagues", lg_league="ncaab")
    assert at.selectbox(key="lg_day_ncaab").value == "2025-12-13"                       # the evening of the 13th there
    [card] = [h.proto.body for h in at.get("html") if "edge-teams" in h.proto.body]
    assert 'T11<span class="at">vs</span>T0' in card and "Sun Dec 14 0:30 (Ghana time)" in card     # home first
    assert at.dataframe[-1].value[["Game", "Start (Ghana)"]].to_numpy().tolist() == [["T11 vs T0", "Sun Dec 14 0:30"]]


def test_a_page_has_one_clock(db, late, monkeypatch):
    """Home, Market Intelligence and Data Health also say when data came in: Ghana time too, blank if never."""
    assert ghana.times(["2026-12-22T14:05:00Z", None, pd.NaT, "2026-07-01 04:00:00+00:00"]) == [
        "Tue Dec 22 14:05", "", "", "Wed Jul 1 4:00"]
    past = late - timedelta(days=2)
    college.store.upsert_games([_game("stale", "Getafe", "Levante", (None, None), past)], db)
    with get_connection(db) as c:
        c.execute("INSERT INTO evidence_alerts(fingerprint, severity, category, message, status, first_seen_utc, "
                  "last_seen_utc) VALUES ('f', 'warning', 'stale_feed', 'm', 'open', ?, ?)", (_iso(past), _iso(past)))
        run = c.execute("INSERT INTO pipeline_runs(job, trigger, started_at_utc, status) VALUES ('run', 'test', ?, "
                        "'failed')", (_iso(past),)).lastrowid
        c.execute("INSERT INTO pipeline_operations(run_id, seq, operation, source, started_at_utc, completed_at_utc, "
                  "status) VALUES (?, 1, 'x', 'results', ?, ?, 'failed')", (run, _iso(past), _iso(past)))
    start, stored, old = f" {kickoff_gh(late)}", kickoff_gh(late - timedelta(days=1)), kickoff_gh(past)
    for page, tab, title, says in (
            ("terminal_overview", "term_overview_tab", "Fixtures", [start]),
            ("terminal_overview", "term_overview_tab", "Uncertainty", ["Start (Ghana)", "toss-up"]),
            ("terminal_overview", "term_overview_tab", "Data freshness", ["Last success (Ghana)", stored, old]),
            ("terminal_markets", "term_markets_tab", "Prices and value", ["Price captured (Ghana)", stored]),
            ("terminal_markets", "term_markets_tab", "Closing-line movement", [
                f"Boston Celtics vs Los Angeles Lakers ·{start} (Ghana time)", "First seen (Ghana)", "Latest (Ghana)",
                stored]),
            ("terminal_data_health", "term_data_health_tab", "Sources", ["Last failure (Ghana)", stored, old]),
            ("terminal_data_health", "term_data_health_tab", "Failed feeds", ["When (Ghana)", old]),
            ("terminal_data_health", "term_data_health_tab", "Missing information", ["Start (Ghana)", start.strip()]),
            ("terminal_data_health", "term_data_health_tab", "Stale fixtures", ["Start (Ghana)", old]),
            ("terminal_data_health", "term_data_health_tab", "Alerts", ["First seen (Ghana)", old])):
        shown = _shown(page, **{tab: title})
        assert [x for x in says if x.strip() not in shown] == [], (page, title)
    said = []
    monkeypatch.setattr(V.st, "caption", said.append)
    V.as_of("2026-12-23T04:59:00Z", "Board built")
    assert said == ["Board built: Wed Dec 23 4:59 (Ghana time)"]


def test_a_saved_accumulator(db, late, mem_store):  # noqa: F811 - the imported fixture
    legs = A.pool(2)
    A.save_slip("Mine", legs[legs["key"] == f"{KEY}:home"], now=late - timedelta(days=1))
    shown = _shown("accumulator")
    assert f"Saved {kickoff_gh(late - timedelta(days=1))} (Ghana time)" in shown
    [table] = [d.value for d in _open("accumulator").dataframe if "Kick-off (Ghana)" in d.value]
    assert table["Kick-off (Ghana)"].tolist() == [kickoff_gh(late)]


def test_accumulator_legs_are_listed_by_kick_off(db, mem_store, monkeypatch):  # noqa: F811 - the imported fixture
    """The legs' table used to sort by the text of the date (Friday before Thursday)."""
    leg = {"match": "A vs B", "market": "Over 1.5 goals", "prob": 0.8, "price": 1.25, "sport": "Soccer", "side": "o15",
           "competition": "La Liga", "source": "x", "t": pd.Timestamp("2026-12-25 5:00", tz="UTC")}
    assert A.label(leg) == "Fri Dec 25 5:00 · A vs B · Over 1.5 goals (80%) @ 1.25"
    order, now = [6, 0, 3, 5, 1, 4, 2], pd.Timestamp.now(tz="UTC") + timedelta(hours=1)
    legs = pd.DataFrame([{**leg, "key": f"k{i}", "match_key": f"m{i}", "match": f"H{i} vs A{i}",
                          "t": now + timedelta(days=i)} for i in order])                # a leg on each day of a week
    monkeypatch.setattr(V, "acc_pool", lambda *a: legs)
    at = _open("accumulator", acc_legs=legs["key"].tolist())
    [table] = [d.value for d in at.dataframe if "Kick-off (Ghana)" in d.value]
    assert table["Match"].tolist() == [f"H{i} vs A{i}" for i in range(7)]


@pytest.mark.parametrize("page", ["accumulator", "terminal_accumulators"])
def test_the_app_replaces_a_module_from_before_the_update(db, late, page, monkeypatch):
    """Streamlit Cloud reads the pages anew after an update, but keeps the modules it has already loaded."""
    monkeypatch.delattr(A, "_edge_source_mtime")
    monkeypatch.setattr(A, "label", lambda r: "the old label")
    at = _open("terminal_overview", acc_by_name=True).switch_page(f"app_pages/{page}.py").run()    # through streamlit_app.py
    assert not at.exception, at.exception
    shown = _all(at)
    assert f"{kickoff_gh(late)} · {SPORTY} vs Barcelona · " in shown and "the old label" not in shown


def test_a_missing_start_is_not_a_time():
    row = {"home_win_prob": 0.6, "home_abbr": "H", "away_abbr": "A", "home_name": "Home", "away_name": "Away",
           "pred_home_pts": 2, "pred_away_pts": 1, "tipoff_utc": None}
    assert "Start time not stored" in cards.league_card(row)
    assert "Dec 22" in cards.league_card(row | {"game_date": "Dec 22"}) and "Ghana" not in cards.league_card(row)
    row["tipoff_utc"] = "2026-12-23T00:30Z"
    assert "Wed Dec 23 0:30 (Ghana time)" in cards.league_card(row)
    assert glass._time(None) == glass._time(pd.NaT) == "Start time not stored"
