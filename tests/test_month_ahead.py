"""Football up to a month ahead, and picks that pay something: loading the fixtures, the odds a pick is worth, and the pages
that show them. Invented games, chances and prices only; ESPN is never asked."""

import importlib.util
import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nba_edge import acc_quality as Q
from nba_edge import accumulator as A
from nba_edge.db import get_connection, read_sql
from nba_edge.leagues import LEAGUES, SOCCER, daily, espn, goals, store
from nba_edge.system_operator import constraints as C
from nba_edge.system_operator import knowledge as K
from nba_edge.system_operator import parser as P
from nba_edge.ui import slip
from nba_edge.ui import terminal_view as V
from tests.test_sportybet_names_shown import _all, _open, _own_files  # noqa: F401 - no storage, no kept caches

ROOT = Path(__file__).resolve().parent.parent
NOW = datetime(2026, 12, 23, 15, 0, tzinfo=UTC)                                            # 10:00 in New York


def _row(gid, day, status="scheduled", league="epl", score=(None, None), **more):
    return {"league": league, "game_id": gid, "season": 2027, "game_date": day, "tipoff_utc": f"{day}T15:00Z", "home_id": "1",
            "home_name": "Reds", "home_abbr": "RED", "away_id": "2", "away_name": "Blues", "away_abbr": "BLU", "neutral": 0,
            "status": status, "home_score": score[0], "away_score": score[1]} | more


class Feed:
    """Stands in for ESPN: gives the games of the days it is asked for, and remembers the question."""

    def __init__(self, *rows):
        self.rows, self.asked = list(rows), []

    def __call__(self, league, start, end):
        self.asked.append((start.isoformat(), end.isoformat()))
        return [r for r in self.rows if r["league"] == league and start.isoformat() <= r["game_date"] <= end.isoformat()]


def _games(db) -> dict:
    g = read_sql("SELECT game_id, game_date, status FROM league_games ORDER BY game_id", path=db)
    return {r.game_id: (r.game_date, r.status) for r in g.itertuples()}


# ---------------------------------------------------------------- loading the fixtures of the next month
def test_the_fixtures_of_the_next_month_come_about_once_a_day(db_path):
    feed = Feed(_row("a", "2026-12-28"), _row("b", "2026-12-29"), _row("c", "2027-01-23"), _row("d", "2027-01-24"))
    assert daily.refresh_month("epl", db_path, NOW, feed) == 2
    daily.refresh("epl", db_path, NOW, feed)
    assert feed.asked == [("2026-12-29", "2027-01-23"), ("2026-12-22", "2026-12-28")]      # no day between the two is missed
    assert list(_games(db_path)) == ["a", "b", "c"]
    assert daily.refresh_month("epl", db_path, NOW + timedelta(hours=19), feed) == 0 and len(feed.asked) == 2
    assert daily.refresh_month("epl", db_path, NOW + timedelta(hours=21), feed) == 2       # the next day: c and d
    assert feed.asked[2] == ("2026-12-30", "2027-01-24") and list(_games(db_path)) == ["a", "b", "c", "d"]
    assert date(2027, 1, 23) >= NOW.date() + timedelta(days=V.POOL_DAYS)                   # as far as the Builder looks
    other = Feed(_row("e", "2027-01-05", league="laliga"))                                 # every league on its own
    assert daily.refresh_month("laliga", db_path, NOW + timedelta(hours=21), other) == 1


def test_only_football_is_loaded_that_far(db_path, monkeypatch):
    for f in ("ensure_history", "refresh", "fetch_stats", "settle", "predict", "fetch_halftime"):
        monkeypatch.setattr(daily, f, lambda *a, **k: 0)
    monkeypatch.setattr(daily, "refresh_month", lambda league, *a: f"month of {league}")
    assert daily.cycle("epl", db_path, NOW, force=True)["month"] == "month of epl"
    assert "month" not in daily.cycle("nhl", db_path, NOW) and "month" not in daily.cycle("ncaab", db_path, NOW)
    assert [lg for lg in LEAGUES if LEAGUES[lg].get("month_queries")] == list(SOCCER)


def test_a_game_without_a_fixed_time_waits_until_it_has_one(db_path):
    feed = Feed(_row("open", "2027-01-10", time_tbd=True), _row("fixed", "2027-01-10", time_tbd=False),
                _row("off", "2027-01-11", status="postponed", time_tbd=True))
    assert daily.refresh_month("epl", db_path, NOW, feed) == 2
    assert _games(db_path) == {"fixed": ("2027-01-10", "scheduled"), "off": ("2027-01-11", "postponed")}
    feed.rows[0] |= {"time_tbd": False, "tipoff_utc": "2027-01-10T17:30Z"}
    daily.refresh_month("epl", db_path, NOW + timedelta(days=1), feed)
    assert "open" in _games(db_path)


@pytest.mark.parametrize(("valid", "tbd"), [(False, True), (True, False), (None, False)])
def test_espn_says_when_the_time_is_not_fixed_yet(valid, tbd):
    team = {"score": "0", "team": {"id": "1", "displayName": "Reds", "abbreviation": "RED"}}
    comp = {"competitors": [team | {"homeAway": "home"}, team | {"homeAway": "away"}],
            "status": {"type": {"name": "STATUS_SCHEDULED"}}} | ({} if valid is None else {"timeValid": valid})
    got = espn.parse_event("epl", {"id": "9", "date": "2027-01-10T20:00Z", "competitions": [comp]})
    assert got["time_tbd"] is tbd and got["status"] == "scheduled"


def test_nothing_found_is_asked_again_at_the_next_run(db_path):
    feed = Feed()
    assert daily.refresh_month("epl", db_path, NOW, feed) == 0
    feed.rows.append(_row("a", "2027-01-05"))
    assert daily.refresh_month("epl", db_path, NOW + timedelta(hours=6), feed) == 1 and len(feed.asked) == 2


def test_a_failure_stops_nothing_and_is_tried_again(db_path, monkeypatch):
    for f in ("ensure_history", "refresh", "fetch_stats", "settle", "fetch_halftime"):
        monkeypatch.setattr(daily, f, lambda *a, **k: 0)
    monkeypatch.setattr(daily, "predict", lambda *a, **k: 7)

    def down(*a):
        raise RuntimeError("no answer")
    out = daily.cycle("epl", db_path, NOW, fetch=down, force=True)
    assert out["month_error"] == "RuntimeError: no answer" and out["predicted"] == 7 and "month" not in out
    feed = Feed(_row("a", "2027-01-05"))
    assert daily.cycle("epl", db_path, NOW + timedelta(hours=1), fetch=feed, force=True)["month"] == 1


def _seen(db, hours, *ids):
    """These games were last listed ``hours`` ago."""
    t = (datetime.now(UTC) - timedelta(hours=hours)).isoformat(timespec="seconds")
    with get_connection(db) as con:
        con.executemany("UPDATE league_games SET updated_at = ? WHERE game_id = ?", [(t, i) for i in ids])


def test_a_game_that_is_no_longer_listed_goes_and_comes_back_with_its_new_date(db_path):
    rows = [_row("moved", "2027-01-05"), _row("missed once", "2027-01-06"), _row("stays", "2027-01-07"),
            _row("tomorrow", "2026-12-24"), _row("played", "2027-01-08", status="final", score=(1, 0)),
            _row("off", "2027-01-08", status="postponed"), _row("other league", "2027-01-05", league="laliga"),
            _row("next year", "2027-02-20")]
    store.upsert_games(rows, db_path)
    _seen(db_path, 60, "moved", "stays", "tomorrow", "played", "off", "other league", "next year")
    _seen(db_path, 30, "missed once")
    feed = Feed(rows[2])
    daily.refresh_month("epl", db_path, NOW, feed)
    assert set(_games(db_path)) == {r["game_id"] for r in rows} - {"moved"}
    feed.rows.append(_row("moved", "2027-01-20"))
    daily.refresh_month("epl", db_path, NOW + timedelta(days=1), feed)
    assert _games(db_path)["moved"] == ("2027-01-20", "scheduled")


def test_a_game_with_a_saved_prediction_is_never_taken_out(db_path):
    day = "2026-12-25"                                                                     # the first day it looks at
    store.upsert_games([_row(i, day) for i in ("winner saved", "goals saved", "nothing saved", "laliga has it")], db_path)
    with get_connection(db_path) as con:
        for league, gid in (("epl", "winner saved"), ("laliga", "laliga has it")):
            con.execute("INSERT INTO league_predictions(league, game_id, created_at, model_version, game_date, home_id, away_id, "
                        "home_win_prob) VALUES (?, ?, '2026-12-23T01:00:00Z', 'v1', ?, '1', '2', .5)", (league, gid, day))
        con.execute("INSERT INTO goals_predictions(league, game_id, market, created_at, model_version, prob) "
                    "VALUES ('epl', 'goals saved', 'o15', '2026-12-23T01:00:00Z', 'v1', .8)")
    _seen(db_path, 60, "winner saved", "goals saved", "nothing saved", "laliga has it")
    daily.refresh_month("epl", db_path, NOW, Feed(_row("a", "2027-01-05")))
    assert set(_games(db_path)) == {"a", "winner saved", "goals saved"}


def test_a_saved_leg_waits_for_a_game_that_was_moved(db_path):
    leg = {"key": "epl:moved:o15", "side": "o15"}
    slip_ = [{"id": "x", "legs": [leg]}]
    assert A.grade(slip_, db_path)[0]["status"] == "pending"                               # taken out: not lost and not void
    store.upsert_games([_row("moved", "2027-01-20", status="final", score=(2, 1))], db_path)
    assert A.grade(slip_, db_path)[0]["status"] == "won"


def _history(db, last: datetime, league="epl"):
    """Seventy finished games, one every three days: 3-1, 0-0, 1-1 in turn."""
    rows = [_row(f"h{i}", (last - timedelta(days=3 * i)).date().isoformat(), "final", league, ((3, 1), (0, 0), (1, 1))[i % 3])
            for i in range(1, 71)]
    store.upsert_games(rows, db)


def test_no_prediction_is_made_earlier_than_before(db_path, monkeypatch):
    from nba_edge.market_intel import history
    asked = []
    monkeypatch.setattr(history, "record", lambda league, rows, *a: asked.append([r["game_id"] for r in rows]))
    for f in ("ensure_history", "fetch_stats", "fetch_halftime"):
        monkeypatch.setattr(daily, f, lambda *a, **k: 0)
    _history(db_path, NOW)
    feed = Feed(_row("near", "2026-12-24"), _row("far", "2027-01-15", total_line=2.5, total_over=1.8, odds_provider="Book"))
    out = daily.cycle("epl", db_path, NOW, fetch=feed, force=True)
    assert out["month"] == 1 and "goals_error" not in out and "far" in _games(db_path)
    for table in ("goals_predictions", "league_predictions"):
        assert set(read_sql(f"SELECT game_id FROM {table}", path=db_path)["game_id"]) == {"near"}, table
    assert asked == [["near"]]                                                             # the odds history: as before


def test_more_than_two_weeks_are_asked_for_by_month(monkeypatch):
    asked = []
    monkeypatch.setattr(espn, "fetch_month", lambda lg, y, m, s: asked.append((y, m)) or [
        _row("in", f"{y}-{m:02d}-15"), _row("out", f"{y}-{m:02d}-25")])
    monkeypatch.setattr(espn, "fetch_day", lambda lg, d, s: asked.append(d) or [])
    got = espn.fetch_range("epl", date(2026, 12, 14), date(2027, 1, 20), pause=0)
    assert asked == [(2026, 12), (2027, 1)] and [r["game_date"] for r in got] == ["2026-12-15", "2026-12-25", "2027-01-15"]
    asked.clear()
    espn.fetch_range("epl", date(2026, 12, 22), date(2026, 12, 28), pause=0)
    assert len(asked) == 7 and asked[0] == date(2026, 12, 22)                              # the near days: one by one


# ---------------------------------------------------------------- what a pick is worth, and the leagues in turn
def test_the_odds_a_pick_counts_with():
    p = pd.DataFrame([
        ("Soccer", "u55", .97, np.nan, 1.03), ("Soccer", "o15", .80, np.nan, 1.25), ("Soccer", "o15", .802, np.nan, 1.25),
        ("Soccer", "u35", .70, 1.30, 1.30),                # the bookmaker pays less than the chance is worth
        ("Soccer", "u35", .74, 1.61, 1.35),                # much more: it probably knows better
        ("Soccer", "home", .66, 1.75, 1.75), ("NBA", "home", .82, 1.25, 1.25), ("NBA", "away", .90, 1.08, 1.08),
        ("NCAAB", "over141.5", .66, np.nan, 1.52)], columns=["sport", "side", "prob", "price", "want"], index=list("abcdefghi"))
    got = A.worth(p)
    assert got.tolist() == p["want"].tolist() and list(got.index) == list(p.index)
    assert A.worth(p.iloc[:0]).empty
    assert A.worth(p.drop(columns="side"))["e"] == 1.35                                    # a pool from before the sides


def _league_list(*leagues, probs=None):
    return pd.DataFrame({"competition": leagues, "prob": probs or [.9 - i / 100 for i in range(len(leagues))]})


def test_the_leagues_take_turns():
    p = _league_list("A", "A", "A", "B", "C", "B")
    assert A.spread(p)["competition"].tolist() == ["A", "B", "C", "A", "B", "A"]
    assert A.spread(p).index.tolist() == [0, 3, 4, 1, 5, 2]                                # the likeliest of each first
    assert A.spread(p, _league_list("A", "A", "D")).index.tolist() == [3, 4, 5, 0, 1, 2]   # two picked from A already
    assert A.spread(p, _league_list("D")).index.tolist() == A.spread(p, p.iloc[:0]).index.tolist() == [0, 3, 4, 1, 5, 2]
    assert A.spread(p.iloc[:0], p).empty


# ---------------------------------------------------------------- the Builder
SOON = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=5)).floor("min")


def _pick(gid, side, prob, league="epl", days=0, price=np.nan, sport="Soccer"):
    key = f"{league}:{gid}"
    return {"key": f"{key}:{side}", "match_key": key, "sport": sport, "competition": league, "match": f"Reds {gid} vs Blues",
            "t": SOON + pd.Timedelta(days=days), "market": f"Market {side}", "side": side, "prob": prob, "price": price,
            "source": "goals screener" if sport == "Soccer" else "model"}


LIST = [_pick(1, "u55", .97), _pick(1, "o15", .79), _pick(2, "o05", .95, days=20), _pick(2, "o15", .78, days=20),
        _pick(3, "u35", .77, price=1.28), _pick(4, "u35", .75, "laliga", 9), _pick(5, "o15", .72, "serie_a", 29),
        _pick(6, "o25", .66, price=1.95), _pick(7, "btts", .61, "laliga"),
        _pick(8, "home", .83, "nba", price=1.30, sport="NBA"), _pick(9, "home", .88, "nba", price=1.10, sport="NBA")]


@pytest.fixture
def pool(db_path, monkeypatch):
    p = pd.DataFrame(LIST).sort_values("prob", ascending=False, kind="stable", ignore_index=True)
    asked = []
    monkeypatch.setattr(A, "pool", lambda days=5, now=None, **k: asked.append(days) or p)
    return asked


def _listed(at) -> list[str]:
    return [b.key.removeprefix("acc_add_") for b in at.button if (b.key or "").startswith("acc_add_")]


def _said(at) -> str:
    return "\n".join(c.value for c in at.caption)


def _filters(at) -> str:
    return next(e.label for e in at.expander if e.label.startswith("Filters"))


def test_the_builder_starts_with_a_month_and_with_picks_that_pay(pool):
    at = _open("accumulator")
    assert pool == [30] and at.select_slider(key="acc_days").value == 30 and at.pills(key="acc_odds").value == 1.25
    assert _filters(at) == "Filters: next month, 70% or more"
    assert _listed(at) == ["nba:8:home", "epl:1:o15", "epl:2:o15", "epl:3:u35", "laliga:4:u35", "serie_a:5:o15"]
    assert "6 selections, most likely first. 3 more are worth less than 1.25: tap Any to see them." in _said(at)
    assert "Where a pick shows its lowest odds to take, leave it if SportyBet pays less." in _said(at)
    at.pills(key="acc_odds").set_value(0).run()
    assert _listed(at)[:3] == ["epl:1:u55", "epl:2:o05", "nba:9:home"] and len(_listed(at)) == 9
    assert "9 selections, most likely first. Where" in _said(at)
    at.pills(key="acc_odds").set_value(1.10).run()
    assert "7 selections, most likely first. 2 more are worth less than 1.10" in _said(at) and "nba:9:home" in _listed(at)


@pytest.mark.parametrize(("days", "name", "count"), [(1, "day", 3), (5, "5 days", 3), (7, "week", 3), (14, "2 weeks", 4),
                                                     (30, "month", 6)])
def test_a_shorter_window_is_one_tap_away(pool, days, name, count):
    at = _open("accumulator", acc_days=days)                                               # also from before an update
    assert _filters(at) == f"Filters: next {name}, 70% or more" and len(_listed(at)) == count
    assert at.select_slider(key="acc_days").options == ["1 day", "2 days", "3 days", "4 days", "5 days", "1 week", "2 weeks",
                                                        "1 month"]


def test_higher_odds_lower_the_chance_and_the_way_back_restores_it(pool):
    at = _open("accumulator")
    for start in (.70, .80):
        at.slider(key="acc_min").set_value(start).run()
        for least, chance in ((1.40, .60), (1.60, .50), (1.40, .60), (1.10, start), (1.60, .50), (0, start), (1.25, start)):
            at.session_state["acc_show"] = 45
            at.pills(key="acc_odds").set_value(least).run()
            assert at.slider(key="acc_min").value == chance and f"{chance:.0%} or more" in _filters(at), (start, least)
            assert "acc_show" not in at.session_state
    at.slider(key="acc_min").set_value(.55).run()
    at.pills(key="acc_odds").set_value(1.40).run()
    assert at.slider(key="acc_min").value == .55                                           # low enough already: it stays
    assert _listed(at) == ["epl:6:o25", "laliga:7:btts"]


def test_college_and_higher_odds_together(pool, monkeypatch):
    college = _pick(20, "over141.5", .66, "ncaab", sport="NCAAB")
    monkeypatch.setattr(A, "pool", lambda *a, **k: pd.DataFrame([*LIST, college]))
    at = _open("accumulator")
    steps = [("acc_kind", A.COLLEGE_POINTS, .65), ("acc_odds", 1.60, .50), ("acc_odds", 1.40, .60), ("acc_kind", "All", .60),
             ("acc_kind", A.COLLEGE_POINTS, .60), ("acc_odds", 1.25, .65), ("acc_kind", "All", .70)]
    for key, value, chance in steps:
        at.pills(key=key).set_value(value).run()
        assert at.slider(key="acc_min").value == chance, (key, value)


def test_filling_takes_one_from_each_league_first(pool):
    at = _open("accumulator")
    at.button(key="acc_fill_3").click().run()
    assert at.session_state["acc_legs"] == ["nba:8:home", "epl:1:o15", "laliga:4:u35"]
    at.button(key="acc_fill_5").click().run()
    assert at.session_state["acc_legs"][3:] == ["serie_a:5:o15", "epl:2:o15"]              # the fourth league, then a second
    chance = .83 * .79 * .75 * .72 * .78
    assert f"**5 legs picked** · **{chance:.0%}** that all of them win · [See them](#your-legs)" in _said(at)
    last = (SOON + pd.Timedelta(days=29)).strftime("%a %b %d %H:%M").replace(" 0", " ")
    assert f"Fair odds {1 / chance:.2f} · the last game starts {last}" in _said(at)


def test_the_league_filter_has_the_names_of_sportybet(pool):
    at = _open("accumulator")
    leagues = at.multiselect(key="acc_leagues")
    assert leagues.options == ["England - Premier League", "Italy - Serie A", "Spain - LaLiga", "nba"]
    leagues.set_value(["Spain - LaLiga"]).run()
    assert _listed(at) == ["laliga:4:u35"]
    at.pills(key="acc_odds").set_value(1.40).run()
    assert _listed(at) == ["laliga:7:btts"]
    at.multiselect(key="acc_leagues").set_value([]).run()
    assert _listed(at) == ["epl:6:o25", "laliga:7:btts"]


def test_every_row_shows_the_price_or_the_fair_odds(pool):
    rows = [re.sub(r"<[^>]+>", "", m.value) for m in _open("accumulator").markdown if 'class="edge-leg"' in m.value]
    assert "Market home 83% @ 1.30" in rows[0] and "fair" not in rows[0]                    # a stored price
    assert "79% fair 1.27" in rows[1] and "@" not in rows[1]


def test_the_names_are_only_sent_when_the_search_is_opened(pool):
    at = _open("accumulator", acc_legs=["epl:2:o15"])
    assert "acc_legs" not in [m.key for m in at.multiselect] and "Find a leg by name" in [e.label for e in at.expander]
    at.session_state["acc_by_name"] = True
    names = at.run().multiselect(key="acc_legs")
    assert names.value == ["epl:2:o15"] and len(names.options) == 6 and any("Reds 4 vs Blues" in o for o in names.options)
    names.select("laliga:4:u35").run()
    at.session_state["acc_by_name"] = False
    at.run()
    assert at.session_state["acc_legs"] == ["epl:2:o15", "laliga:4:u35"]                   # closing it changes nothing
    assert any(m.label == "Combined probability" and m.value == f"{.78 * .75:.1%}" for m in at.metric)
    at.button(key="acc_drop_epl:2:o15").click().run()
    assert at.session_state["acc_legs"] == ["laliga:4:u35"] and at.run().session_state["acc_legs"] == ["laliga:4:u35"]


@pytest.mark.parametrize(("key", "choice"), [("acc_odds", 1.40), ("acc_kind", A.COLLEGE_POINTS)])
def test_after_another_page_the_choices_start_again_as_before(pool, monkeypatch, key, choice):
    monkeypatch.setattr(A, "pool", lambda *a, **k: pd.DataFrame([*LIST, _pick(20, "over141.5", .66, "ncaab", sport="NCAAB")]))
    at = _open("terminal_overview").switch_page("app_pages/accumulator.py").run()
    at.pills(key=key).set_value(choice).run()
    assert at.slider(key="acc_min").value < .70
    at.switch_page("app_pages/today.py").run()
    at.switch_page("app_pages/accumulator.py").run()
    assert at.pills(key="acc_odds").value == 1.25 and at.pills(key="acc_kind").value == "All"
    assert at.slider(key="acc_min").value == .70 and not at.exception
    at.slider(key="acc_min").set_value(.78).run()
    at.pills(key="acc_odds").set_value(1.10).run()
    assert at.slider(key="acc_min").value == .78                                           # nothing left over from before


def test_my_slips_keeps_the_window_of_the_builder(pool):
    at = _open("terminal_overview").switch_page("app_pages/accumulator.py").run()
    at.button(key="acc_add_epl:1:o15").click().run()
    for days in (14, 30, 1, 7):
        at.select_slider(key="acc_days").set_value(days).run()
        at.switch_page("app_pages/mixed_slip.py").run().run()
        at.switch_page("app_pages/accumulator.py").run()
        assert at.select_slider(key="acc_days").value == days and at.session_state["acc_legs"] == ["epl:1:o15"]
    at = _open("mixed_slip", acc_legs=["serie_a:5:o15"])
    assert "acc_days" not in at.session_state and "missing from the slip" not in _all(at)
    assert slip.COOKIE_DAYS >= V.POOL_DAYS                                                 # a leg stays as long as it can wait


@pytest.mark.parametrize(("hours", "said"), [(1, "1 hours"), (71, "71 hours"), (72, "3 days"), (404, "17 days"), (720, "30 days")])
def test_the_leg_checks_give_far_starts_in_days(hours, said):
    now = pd.Timestamp(NOW)
    assert Q.start_time_check({"t": now + pd.Timedelta(hours=hours)}, {}, now) == (Q.PASS, f"Kicks off in {said}.")


# ---------------------------------------------------------------- the other pages
def test_mixed_accumulators_leaves_them_out_too(pool):
    at = _open("terminal_accumulators", term_acc_days=30)
    table = at.dataframe[0].value
    assert len(table) == 8 and table["Chance"].max() == .83
    at.toggle(key="term_acc_paying").set_value(False).run()
    assert len(at.dataframe[0].value) == 11 and at.dataframe[0].value["Chance"].max() == .97
    assert at.select_slider(key="term_acc_days").options[-1] == "1 month"
    at = _open("terminal_accumulators", term_acc_min=.95)                                  # only the ones that pay nothing
    assert "with these settings yet" in _all(at)


def _brief(*rows):
    today = [r | {"t": pd.Timestamp("2026-12-23T19:00Z")} for r in rows]
    return K.briefing(now=NOW, pool_fn=lambda days: pd.DataFrame(today), include_slips=False)


def test_the_strongest_of_the_day_pay_something(db_path):
    a = _brief(_pick(1, "u55", .97), _pick(1, "o15", .79), _pick(2, "o05", .95), _pick(3, "o15", .74),
               _pick(9, "home", .88, "nba", price=1.10, sport="NBA"))
    assert a.lines[0].endswith("5 selections from 4 matches (3 Soccer, 1 NBA). Strongest at odds of 1.25 or more, one per match:")
    assert list(a.keys) == ["epl:1:o15", "epl:3:o15"] and len(a.table) == 2
    only = _brief(_pick(1, "u55", .97), _pick(2, "o05", .95))                              # nothing else today: better than none
    assert only.lines[0].endswith("2 selections from 2 matches (2 Soccer). Strongest, one per match:")
    assert list(only.keys) == ["epl:1:u55", "epl:2:o05"]


@pytest.mark.parametrize(("rows", "said"), [
    ([("u55", .97), ("o15", .79)], True), ([("u55", .97), ("o05", .95)], False)])
def test_home_says_where_the_others_are_only_if_it_leaves_them_out(db_path, monkeypatch, rows, said):
    now = pd.Timestamp.now(tz="UTC")
    later = now + (now.normalize() + pd.Timedelta(days=1) - now) / 2                       # still today, at any hour
    monkeypatch.setattr(A, "pool", lambda *a, **k: pd.DataFrame([_pick(i, *r) | {"t": later} for i, r in enumerate(rows)]))
    at = _open("terminal_overview")
    assert "Strongest today" in [s.value for s in at.subheader] and "goals-screener estimates" in _said(at)
    assert ("Picks worth less than 1.25" in _said(at)) is said


def test_the_operator_says_why_its_window_is_shorter():
    asks = P.parse("give me 5 football picks for the next 14 days").clarification
    assert "1 to 5 days: only saved predictions are offered here, and those are made about 36 hours before kick-off" in asks
    assert "up to a month ahead" in asks
    shown = "\n".join(C.describe(C.Constraints(defaults_used=("days", "min_prob"))))
    assert "the next 5 days from now (default)" in shown and "70% (Accumulator Lab default)" in shown


# ---------------------------------------------------------------- the replay behind the numbers
@pytest.fixture(scope="module")
def replay():
    spec = importlib.util.spec_from_file_location("month_ahead_replay", ROOT / "scripts/month_ahead_replay.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_replay_knows_only_the_results_of_its_day(replay, db_path, tmp_path):
    _history(db_path, NOW)
    day = pd.Timestamp("2026-10-20T12:00Z")
    said = replay._league(("epl", db_path, [day])).set_index(["match_key", "side"])
    assert said["t"].min() > day and set(said["day"]) == {day}
    known = tmp_path / "known.db"                                                          # the app's own table on that day
    g = store.load_games("epl", db_path)
    later = g["tipoff_utc"] > "2026-10-20T12:00Z"
    assert 0 < later.sum() < len(g)
    g.loc[later, ["status", "home_score", "away_score"]] = ["scheduled", None, None]
    store.upsert_games(g.to_dict("records"), known)
    then = goals.screen_league("epl", known).set_index("game_id")
    for (match, side), r in said.iterrows():
        assert r["prob"] == pytest.approx(then.loc[match.split(":")[1], f"p_{side}"]), (match, side)
    now = goals.screen_league("epl", db_path).set_index("game_id")
    assert any(abs(r["prob"] - now.loc[m.split(":")[1], f"p_{s}"]) > .001 for (m, s), r in said.iterrows())


def test_the_replay_counts_as_the_builder_does(replay):
    day = pd.Timestamp("2026-10-20T12:00Z")
    rows = [("A", 1, "u55", .97, 1), ("A", 1, "o15", .79, 0), ("A", 2, "o15", .78, 1), ("B", 3, "u35", .75, 1), ("C", 4, "o15", .71, 1)]
    e = pd.DataFrame([{"day": day, "sport": "Soccer", "competition": lg, "match_key": f"m{m}", "side": s, "prob": p, "price": np.nan,
                       "won": float(w), "ahead": 3.} for lg, m, s, p, w in rows])
    r = replay.slips(pd.concat([e, e.assign(ahead=9.)]), 5).set_index(["odds", "legs"])
    three = r.loc[("1.25+", 3)]                                                            # one per match, A, B and C
    assert three["stated"] == pytest.approx(.79 * .75 * .71) and three["won"] == 0 and three["different legs"] == 3
    assert r.loc[("any", 3), "won"] == 1 and r.loc[("any", 3), "stated"] == pytest.approx(.97 * .75 * .71)
    assert set(r.index.get_level_values("legs")) == {3}                                    # four matches: no slip of five
