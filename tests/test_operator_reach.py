"""AI System Operator: "10 odds", "safe 3 odds": as many of the system's own picks as it takes, one after the other in the
system's order, never a search for a combination that fits. Invented games of 18 December 2026 only."""

# ruff: noqa: F811 - the imported fixture is an argument of the tests

import math

import pytest

from nba_edge import accumulator as A
from nba_edge.system_operator import constraints as C
from nba_edge.system_operator import engine as E
from nba_edge.system_operator import parser as P
from tests.test_system_operator import _pool_fn, _run, db  # noqa: F401 - the games

# the strong favourites Everton and Arsenal, then Leeds or draw, Boston and Miami by their chance
FIRST_FIVE = ["epl:504:home", "epl:501:home", "epl:502:dc1x", "nba:0022600101:pick", "nba:0022600102:pick"]


# ---------------------------------------------------------------- reading the request
@pytest.mark.parametrize("text, odds", [
    ("10 odds", 10), ("Give me 3 odds today", 3), ("safe 3 odds", 3), ("3 safe odds", 3), ("2 sure odds for tomorrow", 2),
    ("5-odds slip", 5), ("a slip of about 10 odds", 10), ("accumulator of 5 odds", 5), ("around 15 odds", 15), ("2.5 odds", 2.5),
    ("10 combined odds", 10), ("10 total odds", 10), ("10+ odds", 10), ("at least 10 odds", 10), ("odds of 10 or more", 10),
    ("minimum 10 odds", 10), ("10 odds with over 1.5 goals", 10), ("20 odds football over 1.5 goals", 20), ("100 odds", 100),
    ("10 odds from NBA only", 10), ("10 odds without Arsenal", 10), ("10 odds at least 75%", 10),
])
def test_odds_without_a_number_of_selections(text, odds):
    r = P.parse(text)
    assert r.ok, r.clarification
    c = r.constraints
    assert (c.reach_odds, c.count, c.intent) == (odds, None, "proposal")
    assert c.min_combined_odds is None and c.max_combined_odds is None and "min_odds" in c.defaults_used or c.min_odds is None


@pytest.mark.parametrize("text, ask", [
    # with a number of selections, or a maximum, the odds can mean several things: asked about, as before
    ("5 legs 10 odds", "Should odds of 10 be a minimum or a maximum, and per selection or combined?"),
    ("10 combined odds, 6 legs", "Should combined odds of 10 be a minimum or a maximum?"),
    ("Give me 5 legs at least 10 odds", "Should odds of 10 be per selection or combined?"),
    ("2 NBA and 3 football legs 10 odds", "Should odds of 10 be a minimum or a maximum"),
    ("at most 10 odds", "Should odds of 10 be per selection or combined?"), ("odds 2", "minimum or a maximum"),
    ("odds of 10", "minimum or a maximum"), ("1.5 odds", "Should odds of 1.5 be a minimum or a maximum"),
    ("Give me 3 odds and 5 odds", "Which odds should the list reach: 3, 5? Please give one number."),
])
def test_odds_that_can_mean_several_things_are_asked_about(text, ask):
    r = P.parse(text)
    assert not r.ok and ask in r.clarification and r.clarification.count("?") == 1


def test_a_target_with_a_number_of_selections_stays_a_target():
    c = P.parse("Give me 5 legs 10+ odds").constraints
    assert (c.min_combined_odds, c.reach_odds, c.count) == (10.0, None, 5)
    r = P.parse("Give me an accumulator")
    assert "How many selections" in r.clarification and "Or say '10 odds'" in r.clarification


def test_the_request_is_shown_as_read():
    lines = C.describe(P.parse("10 odds today").constraints)
    assert ("Selections: the first that qualify, in the system's own order, until together they are worth odds of 10 (at most 50)"
            in lines)
    assert "A selection without a stored bookmaker price counts with what its chance is worth: 80% is 1.25" in lines


@pytest.mark.parametrize("change, problem", [
    ({"count": 5}, "give either a number of selections or the odds the list should reach, not both"),
    ({"intent": "list"}, "odds to reach belong to an accumulator"), ({"reach_odds": 1.0}, "decimal price above 1.00"),
    ({"reach_odds": float("inf")}, "decimal price"), ({"reach_odds": "10"}, "decimal price"),
    ({"min_combined_odds": 5.0}, "not both"), ({"max_combined_odds": 5.0}, "not both"),
])
def test_what_does_not_fit_together_is_refused(change, problem):
    base = {"intent": "proposal", "reach_odds": 10.0}
    assert C.validate(C.Constraints(**base)).reach_odds == 10.0
    with pytest.raises(C.ConstraintError, match=problem):
        C.validate(C.Constraints(**(base | change)))


def test_the_odds_survive_saving_the_request():
    c = P.parse("10 odds tonight").constraints
    assert C.from_dict(c.to_dict()) == c and c.to_dict()["reach_odds"] == 10.0


# ---------------------------------------------------------------- the lists
def _keys(p) -> list[str]:
    return p.selected["key"].tolist()


@pytest.mark.parametrize("odds, legs", [(2, 3), (2.35, 3), (2.36, 4), (2.94, 4), (3, 5), (4, 5)])
def test_the_first_picks_in_order_until_the_odds_are_reached(db, odds, legs):
    """1.45, 1.30, 1.25 (80%, no price), 1.25, 1.40: together 1.45, 1.89, 2.36, 2.95, 4.12."""
    p = _run(db, f"{odds} odds").proposal
    assert _keys(p) == FIRST_FIVE[:legs] and p.selected["rank"].is_monotonic_increasing
    worth = math.prod(A.worth(p.selected))
    assert p.combined["worth"] == pytest.approx(worth) and worth >= odds > worth / A.worth(p.selected).iloc[-1]
    assert not any("worth odds of about" in u for u in p.unmet) and p.status != "failed"
    head = E.headline(p)
    assert f"worth odds of about {worth:.2f} together ({odds:g} asked for)" in head and "combined odds" not in head
    check = [ch for ch in p.checks if ch["check"] == "Odds to reach"]
    assert len(check) == 1 and check[0]["status"] == "pass" and f"about {worth:.2f} together" in check[0]["note"]


def test_picks_after_the_odds_are_reached_say_so(db):
    p = _run(db, "2 odds").proposal
    out = p.excluded.set_index("key")
    assert out.loc["nba:0022600101:pick", "reason_code"] == "odds_reached"
    assert out.loc["nba:0022600101:pick", "reason"] == "Qualifies, but the selections before it are worth odds of 2 already."


def test_the_same_list_as_a_number_of_selections(db):
    """No search: it is the list of "5 legs", and the odds only tell where it ends."""
    assert _keys(_run(db, "3 odds").proposal) == _keys(_run(db, "Give me 5 legs").proposal)


def test_odds_out_of_reach_say_so_and_what_gives_more(db):
    p = _run(db, "10 odds").proposal
    assert _keys(p) == FIRST_FIVE and p.status == "verified_with_disclosures"
    assert any(u.startswith("These 5 selections are worth odds of about 4.12 together, not 10. No other selection qualifies")
               and "a lower minimum chance ('at least 60%') can give more." in u.lower() and "more days" not in u.lower()
               for u in p.unmet), p.unmet
    today = _run(db, "10 odds today").proposal
    assert any("More days ('the next 5 days') or a lower minimum chance" in u for u in today.unmet)
    assert not any("any odds" in u for u in (*p.unmet, *today.unmet))              # shorter picks would not help
    one = _run(db, "10 odds, Chelsea").proposal
    assert one.selected.empty or any(u.startswith("This selection is worth odds of about") for u in one.unmet)


def test_an_accumulator_never_has_more_than_its_most(db, monkeypatch):
    monkeypatch.setattr(C, "MAX_LEGS", 3)
    p = _run(db, "10 odds").proposal
    assert _keys(p) == FIRST_FIVE[:3]
    assert any("is the most an accumulator can have" in u for u in p.unmet)
    assert set(p.excluded.loc[p.excluded["key"].isin(FIRST_FIVE), "reason_code"]) == {"beyond_count"}


def test_own_smallest_odds_count_what_a_pick_without_a_price_is_worth(db):
    """As with a number of selections: Leeds or Wolves (no price, 75%) is worth 1.33, Leeds or draw (80%) only 1.25."""
    want = ["epl:504:home", "epl:501:home", "epl:502:dc12", "nba:0022600102:pick"]
    p = _run(db, "3 odds, minimum individual odds 1.30").proposal
    assert (p.constraints.reach_odds, p.constraints.min_odds, _keys(p)) == (3.0, 1.3, want)
    assert _keys(_run(db, "Give me 4 legs, minimum individual odds 1.30").proposal) == want
    assert p.excluded.set_index("key").loc["epl:502:dc1x", "reason_code"] == "below_min_worth"


def test_an_nba_pick_without_a_price_is_left_out(db):
    p = _run(db, "3 odds", pool_fn=_pool_fn(db, unpriced_nba=True)).proposal
    assert not any(k.startswith("nba") for k in _keys(p))
    assert p.excluded.set_index("key").loc["nba:0022600101:pick", "reason_code"] == "no_price"


def test_nothing_qualifies(db):
    p = _run(db, "10 odds at least 97%").proposal
    assert p.selected.empty and p.status == "empty" and p.combined["worth"] is None and E.headline(p).startswith("None of the")


def test_one_pick_per_match(db):
    p = _run(db, "100 odds any odds").proposal
    assert p.selected["match_key"].is_unique and len(p.selected) == 7
