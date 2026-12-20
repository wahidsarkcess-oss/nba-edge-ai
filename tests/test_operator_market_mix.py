"""Mixed markets in one accumulator: numbers per sport or market ("2 over 1.5 and 2 BTTS", "3 NBA and 3 football"),
a limit per market ("from different markets", "at most 2 per market") and NBA with a football market ("NBA and over
1.5 goals"). The selection walk is unchanged: the system's own order, one selection per match, and a group that falls
short is reported, never filled from another sport or market. Synthetic data only."""

from collections import Counter
from datetime import timedelta

import pytest

from nba_edge.leagues import goals
from nba_edge.system_operator import constraints as C
from nba_edge.system_operator import parser as P
from tests.test_goals_predictions import NOW as GOALS_NOW
from tests.test_goals_predictions import _op, league  # noqa: F401 - league fixture with saved goals records
from tests.test_system_operator import FIXTURES, _run, _seed_fixtures, db  # noqa: F401 - seeded NBA + football


def _c(text):
    r = P.parse(text)
    assert r.ok, r.clarification
    return r.constraints


# ---------------------------------------------------------------- reading the request
@pytest.mark.parametrize("text, counts, total", [
    ("Give me 6 legs: 2 over 1.5, 2 BTTS and 2 double chance",
     (("goals_o15", 2), ("btts", 2), ("double_chance", 2)), 6),
    ("Give me 3 NBA and 3 football legs", (("NBA", 3), ("Soccer", 3)), 6),
    ("Give me 2 NBA legs and 4 football legs", (("NBA", 2), ("Soccer", 4)), 6),
    ("Build an acca with 2 over 2.5 and 3 under 3.5", (("goals_o25", 2), ("goals_u35", 3)), 5),
    ("Give me 4 legs: 2 NBA and 2 double chance 1X", (("NBA", 2), ("dc_1x", 2)), 4),
    ("Give me 1 BTTS, 1 over 1.5 and 1 first half over 0.5", (("btts", 1), ("goals_o15", 1), ("goals_h1o05", 1)), 3),
])
def test_numbers_per_sport_or_market_are_read_in_the_order_written(text, counts, total):
    c = _c(text)
    assert dict(c.market_counts) == dict(counts) and c.count == total
    assert all(k in c.sports if k in C.SPORTS else k in c.markets for k, _n in c.market_counts)


@pytest.mark.parametrize("text, count, markets", [
    # one number stays the number of selections, exactly as before
    ("Give me 6 over 1.5 selections", 6, ("goals_o15",)), ("Give me 6 NBA legs", 6, ()),
    ("Give me 12 NBA and football selections today", 12, ()), ("Give me 4 BTTS selections", 4, ("btts",)),
    ("Show me 5 1X2 football selections", 5, ("result",)),        # "1X2" is not 1 x X2
    ("Give me 6 football selections 1X2 and double chance", 6, ("result", "double_chance")),
])
def test_a_single_number_is_still_the_number_of_selections(text, count, markets):
    c = _c(text)
    assert (c.count, c.markets, c.market_counts, c.max_per_market) == (count, markets, (), None)


@pytest.mark.parametrize("text, ask", [
    ("Give me 6 legs, 2 over 1.5 and 2 btts", "add up to 4, but you asked for 6"),
    ("Give me 2 football and 2 BTTS legs", "overlap"),
    ("Give me 2 NBA and 2 match winners", "overlap"),
])
def test_numbers_that_cannot_work_are_asked_about(text, ask):
    r = P.parse(text)
    assert not r.ok and ask in r.clarification


@pytest.mark.parametrize("text, limit", [
    ("Give me 6 legs from different markets", 1), ("Give me 6 legs, each from a different market", 1),
    ("Give me 5 legs across different markets", 1), ("Give me 6 legs, no repeated markets", 1),
    ("Give me 6 legs at most 2 per market", 2), ("Give me 8 legs, no more than 3 from each market", 3),
    ("Give me 6 legs with max 2 selections per market", 2),
])
def test_a_limit_per_market(text, limit):
    c = _c(text)
    assert c.max_per_market == limit and c.count in (5, 6, 8)
    assert any(f"At most {limit} selection" in line for line in C.describe(c))


def test_nba_with_a_football_market_means_both_sports():
    r = P.parse("Give me 5 legs NBA and over 1.5 goals")
    c = r.constraints
    assert r.ok and c.sports == ("NBA", "Soccer") and c.open_sports == ("NBA",) and c.markets == ("goals_o15",)
    assert any("Football was added because over 1.5 goals is a football market" in n for n in r.notes)
    assert any(line.startswith("NBA: any market") for line in C.describe(c))
    # with an NBA market named too, NBA keeps that market only
    c = _c("Give me 5 legs: NBA to win and BTTS")
    assert c.sports == ("NBA", "Soccer") and c.open_sports == () and set(c.markets) == {"win", "btts"}
    # a number for a football market adds football even when the NBA legs are counted
    c = _c("Give me 2 NBA legs and 2 double chance")
    assert c.sports == ("NBA", "Soccer") and c.market_counts == (("NBA", 2), ("double_chance", 2))
    # football alone, or no sport named, is unchanged
    assert _c("Give me 5 football legs over 1.5").sports == ("Soccer",)
    assert _c("Give me 5 legs over 1.5").open_sports == ()


# ---------------------------------------------------------------- validation
def test_numbers_per_market_are_validated_strictly():
    ok = C.from_dict({"count": 4, "markets": ["btts", "goals_o15"], "market_counts": [["btts", 2], ["goals_o15", 2]]})
    assert ok.market_counts == (("btts", 2), ("goals_o15", 2))
    assert ok.to_dict()["market_counts"] == [["btts", 2], ["goals_o15", 2]]
    bad = [({"count": 5, "markets": ["btts", "goals_o15"], "market_counts": [["btts", 2], ["goals_o15", 2]]},
            "add up to 4, not 5"),
           ({"count": 4, "markets": ["double_chance", "dc_1x"], "market_counts": [["double_chance", 2], ["dc_1x", 2]]},
            "overlap"),
           ({"count": 2, "markets": ["btts"], "market_counts": [["btts", 1], ["goals_o15", 1]]}, "also be requested"),
           ({"count": 2, "sports": ["NBA"], "market_counts": [["NBA", 1], ["Soccer", 1]]}, "also be requested"),
           ({"count": 2, "markets": ["btts"], "market_counts": [["corners", 2]]}, "unknown sport or market"),
           ({"count": 2, "markets": ["btts"], "market_counts": [["btts", 2]], "max_per_market": 1}, "not both"),
           ({"count": 2, "max_per_market": 0}, "limit per market must be 1"),
           ({"count": 2, "sports": ["Soccer"], "open_sports": ["NBA"]}, "open to every market")]
    for d, msg in bad:
        with pytest.raises(C.ConstraintError) as e:
            C.from_dict(d)
        assert any(msg in p for p in e.value.problems), (d, e.value.problems)


def test_market_groups():
    assert C.market_group("NBA", "home") == "NBA match winner"
    assert C.market_group("Soccer", "away") == "football match winner"
    assert C.market_group("Soccer", "dc1x") == C.market_group("Soccer", "dcx2") == "double chance"
    assert C.market_group("Soccer", "o15") == "over 1.5 goals" != C.market_group("Soccer", "o25")
    assert not C.groups_overlap("NBA", "btts") and C.groups_overlap("NBA", "win") and C.groups_overlap("Soccer", "btts")


# ---------------------------------------------------------------- selection
@pytest.fixture
def mixed(db):  # noqa: F811 - the imported fixture
    _seed_fixtures(db, FIXTURES)
    return db


def _ranks_increase(sel):
    return list(sel["rank"]) == sorted(sel["rank"])


def test_numbers_per_sport_take_each_sports_first_selections_in_the_system_order(mixed):
    full = _run(mixed, "Give me 8 legs with minimum probability 60%").proposal.selected
    p = _run(mixed, "Give me 1 NBA and 2 football legs with minimum probability 60%").proposal
    sel = p.selected
    assert Counter(sel["sport"]) == {"NBA": 1, "Soccer": 2} and _ranks_increase(sel)
    # each sport holds its own first selections from the unrestricted walk
    assert list(sel.loc[sel["sport"] == "NBA", "key"]) == list(full.loc[full["sport"] == "NBA", "key"])[:1]
    assert list(sel.loc[sel["sport"] == "Soccer", "key"]) == list(full.loc[full["sport"] == "Soccer", "key"])[:2]
    assert "group_full" in set(p.excluded["reason_code"]) and not p.unmet


def test_numbers_per_market_never_fill_a_short_group_from_another(mixed):
    p = _run(mixed, "Give me 2 NBA and 10 double chance legs with minimum probability 60%").proposal
    sel = p.selected
    n_nba = int((sel["sport"] == "NBA").sum())
    assert n_nba == 2 and set(sel.loc[sel["sport"] == "Soccer", "side"]) <= {"dc1x", "dc12", "dcx2"}
    assert any(u.startswith("Short of the number you asked for: double chance") and
               "No selection from another sport or market was used instead" in u for u in p.unmet)
    # football winners qualify but were not asked for: excluded, never used to fill the gap
    winners = p.excluded[(p.excluded["sport"] == "Soccer") & p.excluded["key"].str.endswith((":home", ":away"))]
    assert set(winners["reason_code"]) <= {"market_not_requested", "below_min_prob", "same_match", "no_record"}


def test_a_limit_per_market_keeps_the_system_order(mixed):
    p = _run(mixed, "Give me 8 legs at most 1 per market with minimum probability 60%").proposal
    groups = [C.market_group(s, x) for s, x in zip(p.selected["sport"], p.selected["side"], strict=True)]
    assert len(groups) == len(set(groups)) >= 2 and _ranks_increase(p.selected)
    assert "market_limit" in set(p.excluded["reason_code"])
    assert any("under a limit of 1 per market" in u for u in p.unmet)
    two = _run(mixed, "Give me 8 legs at most 2 per market with minimum probability 60%").proposal.selected
    assert max(Counter(C.market_group(s, x) for s, x in zip(two["sport"], two["side"], strict=True)).values()) <= 2


def test_nba_with_a_football_market_returns_both(mixed):
    p = _run(mixed, "Give me 6 legs NBA and double chance with minimum probability 60%").proposal
    assert set(p.selected["sport"]) == {"NBA", "Soccer"}
    assert set(p.selected.loc[p.selected["sport"] == "Soccer", "side"]) <= {"dc1x", "dc12", "dcx2"}


def test_numbers_per_goals_market_use_saved_goals_predictions(league):  # noqa: F811 - the imported fixture
    goals.record_predictions("epl", league, GOALS_NOW - timedelta(hours=1))
    res = _op(league, "Give me 1 over 1.5 and 1 BTTS with minimum probability 50%")
    p = res.proposal
    assert res.kind == "proposal", res.clarification
    assert sorted(p.selected["side"]) == ["btts", "o15"] and p.selected["match_key"].nunique() == 2
    assert set(p.selected["source_table"]) == {"goals_predictions"} and not p.unmet


@pytest.mark.parametrize("text", [
    # the selections are said to be NBA, or the market is limited with "only": NBA alone, exactly as before
    "Give me 6 NBA selections, double chance markets only", "Give me 5 NBA legs and over 1.5",
    "Give me 6 legs, NBA only, over 1.5", "Give me 4 legs NBA and only double chance",
])
def test_nba_selections_or_an_only_market_keep_nba_alone(text):
    c = _c(text)
    assert c.sports == ("NBA",) and c.open_sports == ()
