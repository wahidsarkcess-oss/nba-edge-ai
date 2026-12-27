"""AI System Operator: college basketball ("5 college over/under picks").

The app's own college picks (nba_edge.leagues.playable) on request: an over/under for every game with a bookmaker's line, and
the winners, which SportyBet often locks. Never when college was not named, never a line or chance of the operator's own.
Invented games, chances and prices only: 18 December 2026, 10:00, beside those of tests/test_system_operator.py.
"""

# ruff: noqa: F811 - the imported fixture is an argument of the tests

from datetime import UTC, datetime

import pandas as pd
import pytest
from scipy.stats import norm

from nba_edge import accumulator as A
from nba_edge.system_operator import constraints as C
from nba_edge.system_operator import engine as E
from nba_edge.system_operator import parser as P
from nba_edge.system_operator import retrieval as R
from tests.test_college_over_under import _put
from tests.test_system_operator import NOW, _pool_fn, _run, db  # noqa: F401 - the NBA and football games

MADE = "2026-12-18T06:00:00Z"


def at(day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, day, hour, minute, tzinfo=UTC)


@pytest.fixture
def games(db):
    """Five college games: three winners SportyBet keeps open (two of them short), one locked at 1.01, one without prices or
    a line."""
    _put(db, "c1", "Auburn Tigers", "Lehigh Mountain Hawks", t=at(19, 1, 30), made=MADE)
    _put(db, "c2", "Duke Blue Devils", "Army Black Knights", t=at(18, 23), pred=(72., 60.), line=145.5, price=(1.01, 21.), p=.97,
         made=MADE)
    _put(db, "c3", "Gonzaga Bulldogs", "Baylor Bears", t=at(19, 18), pred=(80., 79.), line=150.5, p=.75, price=(1.55, 2.4),
         made=MADE)
    _put(db, "c4", "Kansas Jayhawks", "Utah Utes", t=at(18, 21), line=None, p=.93, price=(None, None), made=MADE)
    _put(db, "c5", "Houston Cougars", "Rice Owls", t=at(18, 21, 30), pred=(70., 60.), line=139., p=.88, price=(1.12, 6.),
         made=MADE)
    return db


def _c(text: str) -> C.Constraints:
    r = P.parse(text)
    assert r.ok, r.clarification
    return r.constraints


def _keys(p) -> list[str]:
    return p.selected["key"].tolist()


POINTS = ["ncaab:c2:points", "ncaab:c1:points", "ncaab:c3:points", "ncaab:c5:points"]        # likeliest first, then the earliest


# ---------------------------------------------------------------- reading the request
@pytest.mark.parametrize("text, markets", [
    ("5 college over/under picks", ("points",)), ("5 college overs", ("points_over",)), ("5 college unders", ("points_under",)),
    ("5 over/under picks from college", ("points",)), ("5 college basketball over under picks", ("points",)),
    ("Give me 5 NCAA basketball overs and unders", ("points",)), ("5 ncaab overs", ("points_over",)), ("5 cbb unders", ("points_under",)),
    ("5 college hoops picks", ("points",)), ("5 college picks", ("points",)), ("5 NCAA men's basketball legs", ("points",)),
    ("5 university basketball picks", ("points",)), ("5 college winners", ("win",)), ("5 college match winners", ("win",)),
    ("Give me 5 college basketball winners", ("win",)),
])
def test_college_requests(text, markets):
    c = _c(text)
    assert c.sports == ("NCAAB",) and c.markets == markets and c.count == 5 and c.open_sports == () and c.market_counts == ()


@pytest.mark.parametrize("text, said", [("5 college picks", True), ("5 college over/under picks", False), ("5 college winners", False)])
def test_why_college_picks_are_over_unders_is_said(text, said):
    assert any("SportyBet locks most college winners" in n for n in P.parse(text).notes) == said


@pytest.mark.parametrize("text", ["5 picks", "5 legs today", "5 basketball picks", "5 NBA legs", "10 odds", "5 over/under picks",
                                  "Show me all predictions today", "5 football and NBA picks", "5 winners"])
def test_college_only_when_it_is_named(text):
    assert "NCAAB" not in _c(text).sports


@pytest.mark.parametrize("text, sports, markets, open_sports", [
    ("5 NBA and college picks", ("NBA", "NCAAB"), ("points",), ("NBA",)),
    ("5 NBA and college over/under picks", ("NBA", "NCAAB"), ("points",), ()),
    ("5 picks: college over/under and football", ("Soccer", "NCAAB"), ("points",), ("Soccer",)),
    ("5 football and college over/under picks", ("Soccer", "NCAAB"), ("over_under", "points"), ()),
    ("5 over/under picks for football and college", ("Soccer", "NCAAB"), ("over_under", "points"), ()),
    ("college overs, football unders", ("Soccer", "NCAAB"), ("points_over", "unders"), ()),
    ("overs college, unders football", ("Soccer", "NCAAB"), ("points_over", "unders"), ()),
    ("college overs and football over 1.5 goals", ("Soccer", "NCAAB"), ("goals_o15", "points_over"), ()),
    ("5 college picks and over 1.5 goals", ("Soccer", "NCAAB"), ("goals_o15", "points"), ()),
    ("5 NBA, football and college picks", ("NBA", "Soccer", "NCAAB"), ("points",), ("NBA", "Soccer")),
])
def test_college_beside_other_sports(text, sports, markets, open_sports):
    c = _c(text)
    assert (c.sports, c.markets, c.open_sports) == (sports, markets, open_sports)


@pytest.mark.parametrize("text, counts, markets", [
    ("2 college overs and 3 football unders", (("points_over", 2), ("Soccer", 3)), ("points_over", "unders")),
    ("2 college overs and 3 football overs", (("points_over", 2), ("Soccer", 3)), ("overs", "points_over")),
    ("3 overs and 2 college picks", (("overs", 3), ("NCAAB", 2)), ("overs", "points")),
    ("2 overs and 3 college overs", (("overs", 2), ("points_over", 3)), ("overs", "points_over")),
    ("3 college picks and 2 NBA picks", (("NCAAB", 3), ("NBA", 2)), ("points",)),
    ("3 NBA and 2 college over/under", (("NBA", 3), ("points", 2)), ("points",)),
])
def test_a_number_for_each(text, counts, markets):
    c = _c(text)
    assert c.market_counts == counts and c.markets == markets and c.count == 5


@pytest.mark.parametrize("text, ask", [
    ("5 college over 141.5", "The line of a college over/under cannot be chosen ('over 141.5')"),
    ("5 college picks under 150 points", "cannot be chosen ('under 150 points')"),
    ("5 college o/u 145.5", "cannot be chosen"),
    ("5 college btts", "Both teams to score (yes) is a football market. College basketball has over/unders on points"),
    ("5 college over 1.5 goals", "Over 1.5 goals is a football market."),
    ("5 college football picks", "Which of those do you want?"), ("5 ncaaf legs", "Which of those do you want?"),
    ("5 women's college basketball picks", "Which of those do you want?"),
])
def test_what_college_does_not_have_is_asked_about(text, ask):
    r = P.parse(text)
    assert not r.ok and ask in r.clarification and not any("SportyBet locks" in n for n in r.notes)


def test_college_football_and_womens_basketball_are_named_as_missing():
    assert any(n.startswith("college football is not supported by the operator") for n in P.parse("5 college football picks").notes)
    assert any(n.startswith("women's college basketball is not supported") for n in P.parse("5 women's college basketball picks").notes)
    r = P.parse("5 NBA and college football picks")
    assert r.ok and r.constraints.sports == ("NBA",)


@pytest.mark.parametrize("text, sports", [
    ("5 legs without NBA", ("Soccer",)), ("5 legs no football", ("NBA",)), ("5 legs except the NBA games", ("Soccer",)),
    ("everything but football today", ("NBA",)), ("5 legs without NBA or college", ("Soccer",)),
    ("5 legs without college", ("NBA", "Soccer")),
    ("5 legs without NBA and football only", ("Soccer",)), ("5 NBA and college legs, no NBA", ("NCAAB",)),
    ("Give me 5 legs and remove the NBA games from the slip", ("Soccer",)), ("5 NBA legs without football", ("NBA",)),
])
def test_a_sport_left_out(text, sports):
    assert _c(text).sports == sports


def test_leaving_out_every_sport_is_asked_about():
    assert "only college basketball is left" in P.parse("5 legs without NBA or football").clarification
    assert "That leaves no sport" in P.parse("5 college legs without college").clarification


def test_the_request_is_shown_as_read():
    lines = C.describe(_c("5 college over/under picks"))
    assert "Sports: College basketball" in lines and "Markets: college over/under (total points)" in lines
    assert "Minimum system probability per selection: 65% for college over/unders, as in the Accumulator Builder" in lines
    lines = C.describe(_c("5 NBA, football and college picks"))
    assert "Sports: NBA, Football and College basketball" in lines
    assert ("Minimum system probability per selection: 70% (Accumulator Lab default), 65% for college over/unders, as in the "
            "Accumulator Builder") in lines
    assert "Minimum system probability per selection: 60%" in C.describe(_c("5 college picks at least 60%"))
    assert "Sports: NBA and Football (none named; college basketball only when you name it)" in C.describe(_c("5 picks"))


# ---------------------------------------------------------------- the lists
def test_the_picks_are_the_apps_own(games):
    p = _run(games, "5 college over/under picks").proposal
    assert _keys(p) == POINTS and p.status == "verified_with_disclosures"
    pool = A.pool(5, now=NOW, db_path=games).set_index("key")
    for r in p.selected.to_dict("records"):
        row = pool.loc[r["key"]]
        assert (r["side"], r["market"], r["prob"], r["match"], r["t"]) == (row["side"], row["market"], row["prob"], row["match"], row["t"])
        assert r["source_table"] == "league_predictions" and r["prediction_id"] and pd.isna(r["price"]) and r["confidence"] is None
        assert r["stored_prob"] == r["prob"] and "chance read from the bookmaker's total of" in r["confidence_basis"]
    assert p.selected["side"].tolist() == ["under152.5", "over141.5", "over143.5", "under145.5"]
    assert p.selected["prob"].tolist()[0] == pytest.approx(norm.cdf(7 / 16.8))
    assert any("You asked for 5 selections; only 4 qualify" in u for u in p.unmet)
    said = " ".join(p.disclosures)
    assert "7 points on the safe side of the bookmaker's line" in said and "SportyBet may show another line" in said


def test_only_overs_or_only_unders(games):
    assert _keys(_run(games, "5 college overs").proposal) == [POINTS[1], POINTS[2]]
    assert _keys(_run(games, "5 college unders").proposal) == [POINTS[0], POINTS[3]]


def test_a_minimum_chance_of_ones_own_counts(games):
    """65% is the default for over/unders only; what the user says counts for every pick."""
    p = _run(games, "5 college over/under picks at least 66%").proposal
    assert _keys(p) == POINTS[:3]                                                      # the fourth has 65.06%
    p = _run(games, "5 college over/under picks at least 70%").proposal
    assert p.selected.empty and set(p.excluded.loc[p.excluded["key"].isin(POINTS), "reason_code"]) == {"below_min_prob"}
    assert any("No college over/under pick qualifies" in u for u in p.unmet)
    # the default for winners stays 70%
    c = _c("5 college winners")
    assert c.least_prob("NCAAB", "home") == .70 and c.least_prob("NCAAB", "over141.5") == .65 and c.least_prob("Soccer", "over25") == .70


def test_a_request_that_names_no_sport_has_no_college_pick(games):
    p = _run(games, "20 picks any odds").proposal
    assert not any(k.startswith("ncaab") for k in _keys(p))
    assert set(p.excluded.loc[p.excluded["key"].str.startswith("ncaab"), "reason_code"]) == {"sport_not_requested"}


def test_winners_that_sportybet_probably_locks_are_no_legs(games):
    p = _run(games, "5 college winners any odds").proposal
    assert _keys(p) == ["ncaab:c1:pick", "ncaab:c5:pick", "ncaab:c3:pick"]
    out = p.excluded.set_index("key")
    assert out.loc["ncaab:c2:pick", "reason_code"] == out.loc["ncaab:c4:pick", "reason_code"] == "probably_locked"
    assert out.loc["ncaab:c2:pick", "reason"] == "SportyBet probably locks this winner: its price is under 1.05 or not known."
    assert not any("over/under takes the side" in d for d in p.disclosures)
    # with the usual smallest odds only the one worth 1.25 or more is left
    assert _keys(_run(games, "5 college winners").proposal) == ["ncaab:c3:pick"]


def test_an_open_search_shows_them_and_says_so(games):
    p = _run(games, "Show me college winners").proposal
    assert set(_keys(p)) == {f"ncaab:c{i}:pick" for i in range(1, 6)}
    assert any("SportyBet probably locks some of these college winners" in u for u in p.unmet)
    p = _run(games, "Show me college over/under picks").proposal
    assert set(_keys(p)) == set(POINTS) and not any("probably locks" in u for u in p.unmet)


def test_one_pick_per_game(games):
    """A game's winner and its over/under are one match in a list with a number."""
    p = _run(games, "6 college winners and over/unders any odds").proposal
    assert len(p.selected) == p.selected["match_key"].nunique() == 4 and "same_match" in set(p.excluded["reason_code"])
    assert _keys(p) == ["ncaab:c1:pick", "ncaab:c5:pick", "ncaab:c3:pick", "ncaab:c2:points"]


def test_college_beside_the_nba_and_football(games):
    p = _run(games, "2 college overs, 1 NBA and 2 football picks").proposal
    assert p.selected["sport"].value_counts().to_dict() == {"NCAAB": 2, "NBA": 1, "Soccer": 2}
    assert p.selected["rank"].is_monotonic_increasing and p.status != "failed"
    assert set(p.selected.loc[p.selected["sport"] == "NCAAB", "key"]) == {POINTS[1], POINTS[2]}


def test_the_college_games_of_tonight(games):
    p = _run(games, "5 college picks tonight").proposal
    assert _keys(p) == [POINTS[0], POINTS[1], POINTS[3]]                    # 23:00, 01:30 and 21:30, not tomorrow at 18:00
    assert _keys(_run(games, "5 college picks today").proposal) == [POINTS[0], POINTS[3]]


def test_a_slip_of_college_over_unders(games):
    """An accumulator: no combined odds without prices, and the same chance as the Builder's own calculation."""
    p = _run(games, "Give me 3 college over/under legs").proposal
    assert _keys(p) == POINTS[:3] and p.combined["agree"] is True and p.combined["price"] is None
    assert p.combined["independent_prob"] == pytest.approx(p.selected["prob"].prod())
    assert p.combined["prob"] == pytest.approx(p.combined["independent_prob"], abs=1e-9)
    assert all(ch["status"] != "fail" for ch in p.checks)
    assert {ch["check"]: ch["status"] for ch in p.checks}["Supported sports only"] == "pass"


@pytest.mark.parametrize("limits", ["minimum individual odds 1.4", "maximum individual odds 1.6"])
def test_odds_limits_judge_an_over_under_by_its_chance_or_leave_it_out(games, limits):
    """As for football goals: a minimum of the user's own counts with 1 / chance, a maximum needs a stored price."""
    p = _run(games, f"Give me 3 college over/under legs {limits}").proposal
    assert _keys(p) == (POINTS[:3] if "minimum" in limits else [])
    if "maximum" in limits:
        assert set(p.excluded.loc[p.excluded["key"].isin(POINTS), "reason_code"]) == {"no_price"}


def test_combined_odds_need_stored_prices(games):
    p = _run(games, "3 college over/under legs, minimum combined odds 2").proposal
    assert p.selected.empty and set(p.excluded.loc[p.excluded["key"].isin(POINTS), "reason_code"]) == {"no_price"}


# ---------------------------------------------------------------- traced to the stored prediction
def _tampered(db_, **change):
    """The pool with one value of Duke's under changed after it was read."""
    def f(days):
        p = A.pool(days, now=NOW, db_path=db_)
        for col, value in change.items():
            p[col] = p[col].astype(object)
            p.loc[p["key"] == POINTS[0], col] = value
        return p
    return f


@pytest.mark.parametrize("change, detail", [
    ({"prob": .70}, "probability differs from the record"), ({"side": "over138.5"}, "the over/under differs from the one the record gives"),
    ({"side": "under153.5"}, "the over/under differs"), ({"price": 1.50}, "price differs from the record"),
    ({"t": pd.Timestamp(at(18, 22))}, "kick-off"),
])
def test_an_over_under_that_is_not_the_records_is_left_out(games, change, detail):
    p = _run(games, "5 college over/under picks", pool_fn=_tampered(games, **change)).proposal
    assert POINTS[0] not in _keys(p) and set(_keys(p)) == set(POINTS[1:])
    out = p.excluded.set_index("key").loc[POINTS[0]]
    assert out["reason_code"] == "record_mismatch" and detail in out["reason"]


def test_a_line_that_moved_since_the_pool_was_read_is_left_out(games):
    old = A.pool(5, now=NOW, db_path=games)
    from nba_edge.db import get_connection
    with get_connection(games) as conn:
        conn.execute("UPDATE league_games SET total_line = 149.5 WHERE game_id = 'c2'")
    p = _run(games, "5 college over/under picks", pool_fn=lambda days: old).proposal
    assert POINTS[0] not in _keys(p)
    assert "the over/under differs" in p.excluded.set_index("key").loc[POINTS[0], "reason"]
    fresh = _run(games, "5 college over/under picks").proposal
    assert fresh.selected.set_index("key").loc[POINTS[0], "side"] == "under156.5"


def test_a_pick_without_a_record_is_left_out(games):
    extra = pd.DataFrame([{**A.pool(5, now=NOW, db_path=games).set_index("key").loc[POINTS[0]].to_dict(), "key": "ncaab:zz:points",
                           "match_key": "ncaab:zz", "match": "Nobody @ Nowhere"}])
    p = _run(games, "5 college over/under picks", pool_fn=_pool_fn(games, extra)).proposal
    assert "ncaab:zz:points" not in _keys(p)
    assert p.excluded.set_index("key").loc["ncaab:zz:points", "reason_code"] == "no_record"


@pytest.mark.parametrize("change, reason", [
    ({"prob": .80}, "probability differs"), ({"side": "away"}, "picked side differs"), ({"price": 1.75}, "price differs"),
])
def test_a_winner_that_is_not_the_records_is_left_out(games, change, reason):
    def f(days):
        p = A.pool(days, now=NOW, db_path=games)
        for col, value in change.items():
            p.loc[p["key"] == "ncaab:c3:pick", col] = value
        return p
    p = _run(games, "5 college winners", pool_fn=f).proposal
    assert "ncaab:c3:pick" not in _keys(p) and reason in p.excluded.set_index("key").loc["ncaab:c3:pick", "reason"]


def test_a_winner_is_traced_to_its_price(games):
    p = _run(games, "5 college winners").proposal
    r = p.selected.iloc[0]
    assert r["price"] == 1.55 and "DraftKings price stored with prediction #" in r["price_source"] and "ml_home" in r["price_source"]
    assert r["price_bookmaker"] == "DraftKings" and r["price_captured_at"] == MADE


def test_the_trace_reads_the_stored_record_and_changes_nothing(games):
    import hashlib
    import sqlite3

    def snapshot():
        with sqlite3.connect(games) as con:
            return hashlib.sha256(repr([con.execute(f"SELECT * FROM {t} ORDER BY 1, 2").fetchall()
                                        for t in ("league_predictions", "league_games")]).encode()).hexdigest()
    before = snapshot()
    legs = A.pool(5, now=NOW, db_path=games)
    legs = legs[legs["sport"] == "NCAAB"]
    traces = R.trace(legs, games)
    assert all(t["ok"] for t in traces) and len(traces) == 9 and snapshot() == before
    with sqlite3.connect(games) as con:
        ids = {i for (i,) in con.execute("SELECT prediction_id FROM league_predictions WHERE league = 'ncaab'")}
    assert {t["prediction_id"] for t in traces} == ids and len(ids) == 5


# ---------------------------------------------------------------- what is shown
def test_the_table_names_the_sport_and_the_teams(games):
    p = _run(games, "5 college over/under picks").proposal
    t = E.selected_table(p)
    assert set(t["Sport"]) == {"College basketball"} and t["Fixture"].tolist()[0] == "Duke Blue Devils vs Army Black Knights"
    assert t["Market / system selection"].tolist()[0] == "Under 152.5 points" and set(t["Price source"]) == {"no stored price"}


def test_the_groups_of_markets():
    assert C.market_group("NCAAB", "over141.5") == "college over/under" and C.market_group("NCAAB", "home") == "college match winner"
    assert C.market_group("NBA", "home") == "NBA match winner"
    assert C.market_sports("points") == {"NCAAB"} and C.market_sports("win") == {"NBA", "Soccer", "NCAAB"}
    assert C.market_sports("btts") == {"Soccer"}
    assert C.has_market("points", "NCAAB", "over141.5") and not C.has_market("points", "Soccer", "over25")
    assert C.has_market("points_over", "NCAAB", "over141.5") and not C.has_market("points_under", "NCAAB", "over141.5")
    assert not C.has_market("points", "NCAAB", "home") and not C.has_market("over_under", "NCAAB", "over141.5")
    assert C.groups_overlap("points", "points_over") and not C.groups_overlap("points_over", "points_under")
    assert C.groups_overlap("NCAAB", "points") and not C.groups_overlap("Soccer", "points") and C.groups_overlap("NCAAB", "win")
    assert not C.groups_overlap("overs", "points_over")


def test_at_most_so_many_per_market(games):
    p = _run(games, "5 NBA and college picks, at most 1 per market").proposal
    assert len(p.selected) == 2 and set(p.selected["sport"]) == {"NBA", "NCAAB"}
