"""Saved slips followed live: how a leg is judged from the score so far, what is read from ESPN's boards and when, and the
page. Invented scores and slips; the boards have the shape of real answers. No network."""

import copy
import itertools
from types import SimpleNamespace

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from nba_edge import accumulator as A
from nba_edge import mixed_slip_store as S
from nba_edge import slip_live as L
from nba_edge.cloud import storage
from nba_edge.leagues import store
from nba_edge.teams import NBA_TEAMS
from nba_edge.ui import cards, slip
from tests.test_accumulator import _game
from tests.test_accumulator import mem_store as mem_store  # noqa: PLC0414 - the saved accumulators, in memory
from tests.test_mixed_slip_page import _login, gated  # noqa: F401 - the app behind its passwords
from tests.test_navigation import ROOT, _app, _go, _links

NOW = pd.Timestamp("2026-12-26 16:05", tz="UTC")
RESULTS = ("home", "draw", "away", "dc1x", "dc12", "dcx2")
GOALS = ("o05", "o15", "o25", "u35", "u45", "u55", "btts")


def _event(gid="1", hs=0, as_=0, minute=60, name="STATUS_SECOND_HALF", period=2, goals=None, start="2026-12-26T15:00Z"):
    """A football match as on ESPN's board; ``goals``: (home or away, minute) of each, by default all in the 50th minute."""
    if goals is None:
        goals = [("home", 50)] * hs + [("away", 50)] * as_
    state = "in" if name in ("STATUS_FIRST_HALF", "STATUS_HALFTIME", "STATUS_SECOND_HALF", "STATUS_EXTRA_TIME",
                             "STATUS_SHOOTOUT") else "pre" if name in ("STATUS_SCHEDULED", "STATUS_DELAYED") else "post"
    ids = {"home": "10", "away": "20"}
    return {"id": gid, "date": start, "competitions": [{
        "status": {"clock": minute * 60.0, "displayClock": f"{minute}'", "period": period, "type": {"name": name, "state": state}},
        "competitors": [{"homeAway": s, "score": str(x), "team": {"id": ids[s]}} for s, x in (("home", hs), ("away", as_))],
        "details": [{"scoringPlay": True, "team": {"id": ids[s]}, "clock": {"value": m * 60.0}} for s, m in goals]
        + [{"scoringPlay": False, "team": {"id": "10"}, "clock": {"value": 60.0}}]
        + [{"scoringPlay": True, "shootout": True, "team": {"id": "20"}, "clock": {"value": 7200.0}}] * (5 if period == 5 else 0)}]}


def _us(league, hs, as_, clock="5:00", period=2, name="STATUS_IN_PROGRESS", home=("BOS", "Boston Celtics"),
        away=("NY", "New York Knicks")):
    m, s = clock.split(":")
    ev = {"id": "1", "date": "2026-12-26T15:00Z", "competitions": [{
        "status": {"clock": int(m) * 60.0 + int(s), "displayClock": clock, "period": period,
                   "type": {"name": name, "state": "post" if name == "STATUS_FINAL" else "in"}},
        "competitors": [{"homeAway": "home", "score": str(hs), "team": {"abbreviation": home[0], "displayName": home[1]}},
                        {"homeAway": "away", "score": str(as_), "team": {"abbreviation": away[0], "displayName": away[1]}}]}]}
    return L.read_event(league, ev)[1]


def _leg(side, league="epl", gid="1", t="2026-12-26T15:00:00+00:00", match="Everton vs Sunderland", **kw):
    sport = {"nba": "NBA", "ncaab": "NCAAB", "nhl": "NHL", "nfl": "NFL"}.get(league, "Soccer")
    return {"key": f"{league}:{gid}:{'pick' if league in ('nba', 'nhl', 'nfl') else side}", "match_key": f"{league}:{gid}",
            "sport": sport, "competition": "Premier League", "match": match, "t": t, "market": f"Pick {side}", "side": side,
            "prob": .7, "price": 1.5, **kw}


def _judge(side, **kw):
    return L.judge(_leg(side), L.read_event("epl", _event(**kw))[1])


def _grade(side, hs, as_):
    return A._leg_status(_leg(side), {("epl", "1"): {"status": "final", "home_score": hs, "away_score": as_}}, {}, {})


# ---------------------------------------------------------------- judging a leg
@pytest.mark.parametrize("side", RESULTS + GOALS)
def test_a_leg_in_play_is_only_decided_when_no_later_goal_can_change_it(side):
    for hs, as_ in itertools.product(range(7), repeat=2):
        state, note = _judge(side, hs=hs, as_=as_)
        ends = {_grade(side, hs + x, as_ + y) for x, y in itertools.product(range(8), repeat=2)}
        now = _grade(side, hs, as_)
        assert state == (now if len(ends) == 1 else {"won": L.WINNING, "lost": L.BEHIND}[now]), (hs, as_)
        assert note


@pytest.mark.parametrize("side", RESULTS + GOALS)
def test_a_finished_match_is_graded_by_the_apps_own_rules(side):
    for hs, as_ in itertools.product(range(7), repeat=2):
        assert _judge(side, hs=hs, as_=as_, name="STATUS_FULL_TIME")[0] == _grade(side, hs, as_)


@pytest.mark.parametrize(("side", "score", "said"), [
    ("o15", (0, 0), "2 more goals needed"), ("o15", (1, 0), "1 more goal needed"), ("o25", (2, 1), "3 goals already"),
    ("u35", (0, 0), "3 more goals allowed"), ("u35", (1, 1), "1 more goal allowed"), ("u35", (2, 1), "no more goals allowed"),
    ("u35", (3, 1), "4 goals already"), ("btts", (0, 0), "both must still score"), ("btts", (1, 0), "Sunderland AFC must still score"),
    ("btts", (0, 2), "Everton must still score"), ("btts", (1, 1), "both have scored"),
    ("home", (2, 0), "2 goals ahead"), ("home", (1, 1), "level, must win"), ("home", (0, 1), "1 goal behind"),
    ("away", (0, 1), "1 goal ahead"), ("draw", (1, 1), "level"), ("draw", (2, 0), "2 goals apart, must end level"),
    ("dc1x", (0, 0), "level is enough"), ("dc1x", (0, 1), "1 goal behind"), ("dcx2", (0, 1), "1 goal ahead"),
    ("dc12", (1, 1), "level, must not end level"), ("dc12", (1, 0), "1 goal apart")])
def test_the_page_says_what_a_leg_still_needs(side, score, said):
    assert _judge(side, hs=score[0], as_=score[1])[1] == said


def test_a_goal_before_half_time():
    def state(**kw):
        return _judge("h1o05", **kw)[0]
    first = {"name": "STATUS_FIRST_HALF", "period": 1, "minute": 30}
    assert state(**first) == L.BEHIND and state(hs=1, goals=[], **first) == L.WON     # in the first half the score is enough
    assert state(name="STATUS_HALFTIME", minute=45) == state(name="STATUS_HALFTIME", minute=45, period=1) == L.LOST
    assert state(hs=1, name="STATUS_HALFTIME", minute=45, goals=[]) == L.WON
    assert state() == L.LOST                                                           # no goal at all in the second half
    assert state(as_=1, goals=[("away", 45)]) == L.WON                                 # 45'+3' is listed as the 45th minute
    assert state(as_=1, goals=[("away", 46)]) == L.LOST
    assert state(hs=1, as_=1, goals=[("away", 46)]) == L.UNKNOWN                       # a goal is missing in the list
    assert state(hs=2, goals=[("home", 12), ("home", 70)], name="STATUS_FULL_TIME") == "won"
    assert state(hs=1, goals=[("home", 70)], name="STATUS_FULL_TIME") == "lost"
    assert state(hs=1, goals=[], name="STATUS_FULL_TIME") == L.UNKNOWN


def test_extra_time_does_not_count():
    goals = [("home", 20), ("away", 90), ("home", 95)]                                 # 1-1 after 90 minutes, then 2-1
    for name in ("STATUS_EXTRA_TIME", "STATUS_SHOOTOUT", "STATUS_FINAL_AET", "STATUS_FINAL_PEN"):
        game = {"hs": 2, "as_": 1, "goals": goals, "name": name, "period": 3}
        assert _judge("draw", **game) == ("won", "1–1 after 90 minutes"), name
        assert _judge("home", **game)[0] == "lost" and _judge("o25", **game)[0] == "lost", name
        assert _judge("draw", **game | {"goals": goals[:2]}) == (L.UNKNOWN, "went to extra time, SportyBet counts 90 minutes")
    assert _judge("draw", **game | {"name": "STATUS_A_NEW_NAME"})[0] == "won"                 # a third period is extra time
    shootout = L.read_event("epl", _event(hs=1, as_=1, name="STATUS_FINAL_PEN", period=5, goals=[("home", 20), ("away", 90)]))[1]
    assert shootout["clock"] == "penalties" and L.judge(_leg("draw"), shootout)[0] == "won"


def test_matches_that_are_off():
    assert _judge("home", name="STATUS_POSTPONED") == (L.VOID, "postponed or interrupted, SportyBet may wait for it")
    assert _judge("home", hs=1, name="STATUS_ABANDONED") == (L.VOID, "called off")
    board = dict([L.read_event("epl", _event(name="STATUS_POSTPONED"))])
    leg = L.follow([_slip(_leg("home"))], {}, {("epl", "20261226"): board}, NOW)[0]["legs"][0]
    assert (leg["state"], leg["score"], leg["clock"]) == (L.VOID, "", "")                      # not 0–0


@pytest.mark.parametrize(("side", "score", "clock", "period", "state", "said"), [
    ("over141.5", (30, 30), "2:00", 1, L.BEHIND, "82 more points needed, at this pace 133"),
    ("under141.5", (30, 30), "2:00", 1, L.WINNING, "81 more points allowed, at this pace 133"),
    ("over141.5", (36, 36), "2:00", 1, L.WINNING, "70 more points needed, at this pace 160"),
    ("under141.5", (36, 36), "2:00", 1, L.BEHIND, "69 more points allowed, at this pace 160"),
    ("over141.5", (10, 8), "17:00", 1, L.BEHIND, "124 more points needed"),              # too early for a pace
    ("under141.5", (10, 8), "17:00", 1, L.WINNING, "123 more points allowed"),
    ("over141.5", (71, 71), "5:00", 2, L.WON, "142 points already"), ("under141.5", (71, 71), "5:00", 2, L.LOST, "142 points already"),
    ("over141.5", (70, 70), "3:00", 3, L.BEHIND, "2 more points needed"),                # overtime counts, but has no pace
    ("under141", (70, 71), "0:30", 2, L.BEHIND, "no more points allowed, at this pace 143")])
def test_an_over_under_on_points_is_judged_by_the_pace(side, score, clock, period, state, said):
    game = _us("ncaab", *score, clock, period)
    assert L.judge(_leg(side, "ncaab"), game) == (state, said)


def test_a_whole_line_hit_exactly_is_void_at_the_end():
    game = _us("ncaab", 70, 71, "0:00", 2, "STATUS_FINAL")
    assert L.judge(_leg("under141", "ncaab"), game)[0] == "void" and L.judge(_leg("over140.5", "ncaab"), game)[0] == "won"


def test_winners_of_other_sports_count_overtime():
    assert L.judge(_leg("home", "nba"), _us("nba", 101, 94)) == (L.WINNING, "7 points ahead")
    assert L.judge(_leg("away", "nba"), _us("nba", 90, 90)) == (L.BEHIND, "level")
    assert L.judge(_leg("away", "nhl"), _us("nhl", 2, 1)) == (L.BEHIND, "1 goal behind")
    over = _us("nba", 120, 118, "0:00", 5, "STATUS_FINAL")
    assert over["clock"] == "after overtime" and L.judge(_leg("home", "nba"), over)[0] == "won"


@pytest.mark.parametrize(("league", "period", "clock", "name", "text", "share"), [
    ("nba", 3, "6:00", "STATUS_IN_PROGRESS", "Q3 6:00", 2.5 / 4), ("nba", 2, "0:00", "STATUS_HALFTIME", "half-time", .5),
    ("nba", 1, "0:00", "STATUS_END_PERIOD", "end of Q1", .25), ("nba", 5, "2:10", "STATUS_IN_PROGRESS", "overtime 2:10", None),
    ("ncaab", 2, "10:00", "STATUS_IN_PROGRESS", "2nd half 10:00", .75), ("nhl", 3, "20:00", "STATUS_IN_PROGRESS",
                                                                        "3rd period 20:00", 2 / 3)])
def test_the_clock_of_the_other_sports(league, period, clock, name, text, share):
    game = _us(league, 1, 1, clock, period, name)
    assert game["clock"] == text and game["share"] == (None if share is None else pytest.approx(share))


# ---------------------------------------------------------------- reading the boards
# ESPN's own codes, as on its board of December 23, 2026, when all 30 teams played
ESPN_CODES = ["ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DAL", "DEN", "DET", "GS", "HOU", "IND", "LAC", "LAL", "MEM", "MIA", "MIL", "MIN", "NO", "NY", "OKC", "ORL", "PHI", "PHX", "POR", "SA", "SAC", "TOR", "UTAH", "WSH"]


def test_nba_games_are_found_by_their_teams():
    read = [L.read_event("nba", {"id": "9", "date": "2026-12-26T22:00Z", "competitions": [{"status": {}, "competitors": [
        {"homeAway": "home", "team": {"abbreviation": code}}, {"homeAway": "away", "team": {"abbreviation": "BOS"}}]}]})[0]
        for code in ESPN_CODES]
    assert sorted(x.split("-")[0] for x in read) == sorted(NBA_TEAMS) and {x.split("-")[1] for x in read} == {"BOS"}


def test_one_request_per_competition_and_day(monkeypatch):
    asked = []

    def get(url, params=None, **kw):
        asked.append((url, params))
        if "ita.1" in url:
            raise OSError("no answer")
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"events": [_event("7", 1, 0), {"id": "8"}]})
    monkeypatch.setattr("requests.get", get)
    got = L.boards([("epl", "20261226"), ("ncaab", "20261226"), ("nba", "20261225"), ("serie_a", "20261226")])
    assert len(asked) == 4 and list(got[("epl", "20261226")]) == ["7"] and got[("serie_a", "20261226")] is None
    said = {u.split("/sports/")[1]: p for u, p in asked}
    assert said["soccer/eng.1/scoreboard"]["dates"] == "20261226" and said["basketball/nba/scoreboard"] == {"dates": "20261225"}
    assert said["basketball/mens-college-basketball/scoreboard"]["groups"] == "50"        # every college game, not the ranked ones
    assert L.boards([]) == {} and len(asked) == 4


def _slip(*legs, status="pending", **kw):
    return {"id": kw.pop("id", "a"), "title": "T", "status": status, "legs": [{"status": "pending", **x} for x in legs], **kw}


def test_only_legs_that_have_started_and_have_no_result_are_asked_for():
    legs = [_leg("o15", gid="1"), _leg("o15", gid="2", t="2026-12-26T16:10:00+00:00"),              # playing, and about to start
            _leg("o15", gid="3", t="2026-12-26T17:30:00+00:00"),                                    # later today
            _leg("o15", "serie_a", "4", t="2026-12-26T12:00:00+00:00", status="won"),               # has its result
            _leg("o15", "laliga", "5", t="2026-12-22T12:00:00+00:00"),                              # too long ago
            _leg("home", "liga_mx", "6", t="2026-12-26T02:00:00+00:00"),                            # still the 25th in New York
            _leg("home", "old_league", "7"), _leg("home", "nba", "8", t="2026-12-26T00:30:00+00:00")]
    assert L.wanted([_slip(*legs)], {}, NOW) == [("epl", "20261226"), ("liga_mx", "20261225"), ("nba", "20261225")]


def test_a_match_that_was_moved_waits_for_its_new_time():
    moved = {("epl", "1"): {"start": pd.Timestamp("2026-12-29 20:00", tz="UTC"), "status": "scheduled"}}
    s = _slip(_leg("o15"))
    assert L.wanted([s], moved, NOW) == []
    leg = L.follow([s], moved, {}, NOW)[0]["legs"][0]
    assert leg["state"] == L.WAITING and leg["start"].day == 29
    assert "Tue Dec 29 20:00" in cards.live_slip(L.follow([s], moved, {}, NOW)[0])


def test_which_slips_are_shown():
    def at(day, status="pending", *more):
        return _slip(_leg("o15", t=f"2026-12-{day}T17:00:00+00:00", status=status), *more, status=status)
    later = _leg("o15", gid="2", t="2027-01-20T15:00:00+00:00")
    slips = [at(27), at(20), at(18), at(25, "won"), at(24, "won"),          # a day after its last game, open ones a week
             at(25, "lost", later), at(24, "lost", later),                  # a lost one: a day after the leg that lost it
             _slip({**later, "t": None})]
    assert L.current(slips, {}, NOW) == [slips[0], slips[1], slips[3], slips[5]]


def test_open_slips_come_first_and_a_lost_leg_loses_the_slip():
    board = dict(L.read_event("epl", e) for e in (_event("1", 1, 0), _event("2", 2, 2), _event("3", 0, 0, name="STATUS_SCHEDULED")))
    live = {("epl", "20261226"): board}
    late = "2026-12-26T20:00:00+00:00"
    slips = [_slip(_leg("u35", gid="2"), _leg("o15", gid="9", t=late), id="lost"), _slip(_leg("o15", gid="9", t=late), id="later"),
             _slip(_leg("o05"), id="won"), _slip(_leg("o15"), _leg("home"), _leg("o05"), _leg("o15", gid="9", t=late), id="playing"),
             _slip(_leg("home", gid="3"), id="now")]
    out = L.follow(slips, {}, live, NOW)
    assert [(s["id"], s["state"], s["playing"]) for s in out] == [
        ("playing", "open", True), ("now", "open", False), ("later", "open", False), ("lost", "lost", True), ("won", "won", True)]
    assert L.in_words(out[0]["counts"]) == "1 won, 1 winning, 1 not yet, 1 to start" and L.in_words(out[3]["counts"]) == "1 lost, 1 to start"
    assert out[1]["legs"][0]["note"] == "about to start"
    shown = [cards.live_slip(s) for s in out]
    assert 'red">Lost' in shown[3] and 'green">Won' in shown[4] and 'orange">Not yet' in shown[0] and 'blue">In play' in shown[0]


def test_the_legs_that_matter_now_come_first():
    board = dict(L.read_event("epl", e) for e in (_event("1", 1, 1), _event("2", 3, 0), _event("3", 2, 0)))
    live = {("epl", "20261226"): board}
    s = _slip(_leg("o15", gid="4", t="2026-12-24T15:00:00+00:00", status="won"), _leg("o15", gid="5", t="2026-12-27T15:00:00+00:00"),
              _leg("o15", gid="6", t="2026-12-26T19:00:00+00:00"), _leg("home", gid="7"), _leg("home", gid="1"), _leg("o25", gid="2"))
    assert [x["key"].split(":")[1] for x in L.follow([s], {}, live, NOW)[0]["legs"]] == ["1", "2", "7", "6", "5", "4"]
    lost = _slip(*s["legs"], _leg("dcx2", gid="8", t="2026-12-23T15:00:00+00:00", status="lost"))
    assert L.follow([lost], {}, live, NOW)[0]["legs"][0]["key"].split(":")[1] == "8"        # the leg that lost the slip


def test_a_missing_score_is_said_and_never_guessed():
    s = _slip(_leg("o15"))
    for live, note in (({("epl", "20261226"): None}, "the score can't be read right now"),
                       ({("epl", "20261226"): {}}, "not on the live score list, it may have been moved"),
                       ({}, "waiting for the result")):
        leg = L.follow([s], {}, live, NOW)[0]["legs"][0]
        assert (leg["state"], leg["score"], leg["note"]) == (L.UNKNOWN, "", note)
        assert "1 leg · 1 without a result" in cards.live_slip(L.follow([s], {}, live, NOW)[0])


# ---------------------------------------------------------------- the page
@pytest.fixture
def saved(db_path, mem_store, monkeypatch, tmp_path):
    """Two saved slips: an accumulator with a leg that has its result, one in play, one to start and an NBA leg that is over
    on the board only; and a SportyBet slip with one leg in play."""
    st.cache_data.clear()
    now = pd.Timestamp.now(tz="UTC").floor("min")
    ago, soon = (now - pd.Timedelta(hours=1)).isoformat(), (now + pd.Timedelta(hours=5)).isoformat()
    store.upsert_games([_game("epl", "1", "final", 2, 1), _game("epl", "2", "scheduled"), _game("epl", "3", "scheduled")], db_path)
    from nba_edge.db import get_connection
    with get_connection(db_path) as con:
        con.execute("UPDATE league_games SET tipoff_utc = ? WHERE game_id = '2'", (ago,))
        con.execute("UPDATE league_games SET tipoff_utc = ? WHERE game_id = '3'", (soon,))
        con.execute("INSERT INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id, away_team_id, home_team, away_team,"
                    " status, source, updated_at) VALUES ('0022600901', '2026-27', '2026-12-26', ?, 1, 2, 'BOS', 'NYK',"
                    " 'scheduled', 't', 'now')", (ago,))
    mem_store["accumulators.json"] = [{
        "id": "a1", "name": "Boxing <b>Day</b>", "created_at": ago, "prob": .2, "price": 6.4, "legs": [
            _leg("o15", gid="1"), _leg("home", gid="2", match="Tottenham Hotspur vs AFC Bournemouth", t=ago),
            _leg("o15", gid="3", t=soon), _leg("home", "nba", "0022600901", match="NYK @ BOS", t=ago)]}]
    mixed = {"id": "m1", "bookmaker": "SportyBet", "booking_code": "ABC123", "created_at": ago, "sportybet_odds": 2.5, "stake": None,
             "legs": [_leg("btts", gid="2", match="Tottenham Hotspur vs AFC Bournemouth", t=ago)]}
    monkeypatch.setattr(S, "load", lambda: copy.deepcopy([mixed, {**mixed, "id": "m2", "booking_code": "GONE", "removed_at": ago}]))
    asked = []

    def board(league, day, timeout=10):
        asked.append((league, day))
        if league == "nba":
            return {"BOS-NYK": _us("nba", 110, 101, "0:00", 4, "STATUS_FINAL")}
        return dict([L.read_event("epl", _event("2", 1, 0, minute=52))])
    monkeypatch.setattr(L, "board", board)
    return SimpleNamespace(db=db_path, store=mem_store, asked=asked)


def _page() -> AppTest:
    at = AppTest.from_file(str(ROOT / "app_pages" / "live_slips.py"), default_timeout=60).run()
    assert not at.exception, at.exception
    return at


def _html(at) -> str:
    return "\n".join(h.proto.body for h in at.get("html"))


def test_the_page_follows_every_open_slip(saved):
    before = copy.deepcopy(saved.store)
    at = _page()
    shown = _html(at)
    assert "Boxing &lt;b&gt;Day&lt;/b&gt;" in shown and "Booking code ABC123" in shown and "GONE" not in shown
    assert "4 legs @ 6.40 · 2 won, 1 winning, 1 to start" in shown and "1 leg @ 2.50 · 1 not yet" in shown
    assert "Tottenham vs Bournemouth" in shown and "Hotspur" not in shown                       # names as on SportyBet
    assert "1 goal ahead" in shown and "1–0" in shown and "52&#x27;" in shown and "Bournemouth must still score" in shown
    assert "Boston Celtics vs New York Knicks" in shown and "110–101" in shown
    assert sorted(x[0] for x in saved.asked) == ["epl", "nba"] and not at.warning
    assert saved.store == before                                                                  # nothing is changed
    assert any("SportyBet's settlement decides" in c.value for c in at.caption)


def test_a_feed_that_fails_costs_only_its_scores(saved, monkeypatch):
    good = L.board
    monkeypatch.setattr(L, "board", lambda league, day: good(league, day) if league == "nba" else 1 / 0)
    at = _page()
    assert "The live scores of 1 competition can't be read right now" in at.warning[0].value
    assert "4 legs @ 6.40 · 2 won, 1 to start, 1 without a result" in _html(at)


def test_without_an_open_slip_the_page_says_how_to_get_one(db_path, mem_store, monkeypatch):
    monkeypatch.setattr(S, "load", list)
    monkeypatch.setattr(L, "board", lambda *a: pytest.fail("no board is needed"))
    at = _page()
    assert "Save your legs in the Accumulator Builder" in at.info[0].value and "live_slip" not in _html(at)


def test_slips_that_cannot_be_read_are_named(db_path, monkeypatch):
    def broken(*a, **k):
        raise storage.StorageError("no key")
    monkeypatch.setattr(storage, "read_json", broken)
    monkeypatch.setattr(S, "load", broken)
    at = _page()
    assert [w.value.split(" can't")[0] for w in at.warning] == ["Saved accumulators", "Saved SportyBet slips"] and not at.info


def test_every_way_to_the_page(saved):
    to = ("live_slips", "Follow your saved slips live")
    at = _app()
    assert to in _links(_go(at, "mixed_slip")) and to in _links(_go(at, "accumulator"))


@pytest.mark.parametrize(("pending", "there"), [("2", True), ("0", False)])
def test_home_links_to_it_while_a_slip_is_open(db_path, monkeypatch, pending, there):
    from nba_edge.system_operator import knowledge as K
    monkeypatch.setattr(K, "briefing", lambda *a, **k: K.Answer("briefing", "Daily briefing: today", [
        "Today: no games.", "Yesterday: no settled predictions.", f"Slips: {pending} saved slip(s) still pending.",
        "Data: everything is fresh."]))
    assert (("live_slips", "Follow your saved slips live") in _links(_app())) == there


def test_the_page_is_for_the_owner_only(gated):  # noqa: F811
    from nba_edge import access
    pro = _login("pro-pass-2")
    with pytest.raises(ValueError, match="Could not find a navigation page"):
        pro.switch_page(slip.LIVE)
    page = AppTest.from_file(str(ROOT / slip.LIVE), default_timeout=60)
    page.session_state[access.ROLE_KEY] = access.PRO
    page.run()
    assert [e.value for e in page.error] == ["This section is part of the personal workspace."] and not page.get("html")
