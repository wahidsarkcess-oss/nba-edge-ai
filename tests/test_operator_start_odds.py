"""The AI System Operator starts at the Accumulator Builder's smallest odds when a number of picks is asked for, so that
Under 5.5 and Over 0.5 goals at about 1.03 no longer come first; "any odds" gives every pick, and what the user says
always counts instead. It also reads over/under without a line. Synthetic data only."""

from datetime import timedelta

import pandas as pd
import pytest

from nba_edge import accumulator as A
from nba_edge.leagues import goals
from nba_edge.system_operator import constraints as C
from nba_edge.system_operator import engine as E
from nba_edge.system_operator import parser as P
from nba_edge.system_operator import proposal as PR
from tests.test_goals_predictions import NOW as GOALS_NOW
from tests.test_goals_predictions import _op, league  # noqa: F401 - league fixture with saved goals records
from tests.test_system_operator import (  # noqa: F401 - seeded data
    NOW,
    _page_env,
    _page_run,
    _page_text,
    _pool_fn,
    _run,
    db,
)


def _c(text):
    r = P.parse(text)
    assert r.ok, r.clarification
    return r.constraints


def _codes(p):
    return dict(zip(p.excluded["key"], p.excluded["reason_code"], strict=True))


# ---------------------------------------------------------------- when it starts at 1.25
@pytest.mark.parametrize("text", [
    "Give me 5 football legs for today", "Show me the strongest 8 system predictions", "Build a 5-leg NBA accumulator",
    "Give me 5 over under picks for today", "Give me 3 double chance 1X selections", "Give me 4 BTTS selections",
    "Give me 6 legs minimum combined odds 10", "Give me 5 legs at least 75% probability",
    "Give me 6 legs with combined odds between 3 and 6", "Give me 5 legs maximum odds 1.60",
    "Give me 5 legs NBA and over 0.5 goals",               # the NBA legs; the named line is shown whatever it pays
])
def test_a_number_of_picks_starts_at_the_builders_smallest_odds(text):
    c = _c(text)
    assert c.min_odds == c.starts_at == A.MIN_ODDS == 1.25 and "min_odds" in c.defaults_used
    assert any("1.25 is the default minimum, as in the Accumulator Builder" in x and "any odds" in x
               for x in C.describe(c))


@pytest.mark.parametrize("text, least", [
    ("Give me 5 legs at least 80% probability", 1.10), ("Give me 5 legs at least 85%", 1.10),
    ("Give me 5 legs maximum odds 1.35", 1.10), ("Give me 4 selections, maximum combined odds 2.5", 1.10),
    ("Give me 5 legs at least 90%", None), ("Give me 5 legs maximum odds 1.20", None),
    ("Give me 5 legs maximum combined odds 1.4", None),
])
def test_it_starts_lower_where_1_25_leaves_no_room_beside_the_users_limits(text, least):
    c = _c(text)
    assert c.min_odds == c.starts_at == least
    shown = "\n".join(C.describe(c))
    assert ("1.10 is the default minimum, as 1.25 would leave little room beside your other limits" in shown) == bool(least)


@pytest.mark.parametrize("text", [
    "Give me 5 football legs at any odds", "Give me 5 legs, any odds", "Give me 5 legs with any odd",
    "Give me 5 legs whatever the odds", "Give me 5 legs regardless of the odds", "Give me 5 legs with no minimum odds",
    "Give me 5 legs without an odds limit", "Give me 5 legs, odds don't matter", "Give me 5 legs no matter the odds",
    "Give me 5 legs at all odds", "Show me 5 football picks at any price",
])
def test_any_odds_gives_every_pick(text):
    r = P.parse(text)
    assert r.ok and r.constraints.min_odds is None and r.constraints.starts_at is None and r.constraints.count == 5
    assert any(n.startswith("Any odds:") for n in r.notes)


def test_any_odds_beside_another_wish():
    for text in ("Give me 6 legs, any odds, different markets", "Give me 6 legs from different markets at any odds",
                 "Give me 6 legs with no minimum odds, different markets"):
        c = _c(text)
        assert (c.min_odds, c.max_per_market, c.count) == (None, 1, 6), text


@pytest.mark.parametrize("text, low, high", [
    ("Give me 5 legs with odds of at least 1.50", 1.50, None), ("Give me 5 legs with odds above 1.05", 1.05, None),
    ("Give me 5 legs with odd above 1.10", 1.10, None), ("Give me 5 legs any odds above 1.10", 1.10, None),
    ("Give me 5 legs between 1.10 and 1.35", 1.10, 1.35),
])
def test_the_users_own_minimum_counts_instead(text, low, high):
    c = _c(text)
    assert (c.min_odds, c.max_odds, c.starts_at) == (low, high, None) and "default minimum" not in "".join(C.describe(c))


@pytest.mark.parametrize("text", ["Give me 5 over 0.5 goals selections", "Give me 4 legs under 5.5 goals",
                                  "Give me 4 legs: 2 over 1.5 and 2 under 3.5", "Show me football predictions today",
                                  "Find system predictions between 1.10 and 1.35", "Show me NBA predictions",
                                  "Maximum individual odds 1.35."])
def test_a_line_you_name_and_a_search_without_a_number_have_no_default_minimum(text):
    assert _c(text).starts_at is None


def test_the_odd_even_market_is_not_read_as_odds():
    r = P.parse("Give me 5 odd/even picks")
    assert not r.ok and "Should odds" not in r.clarification


@pytest.mark.parametrize("text, low, high", [
    ("Give me 5 legs 1.25+ odds", 1.25, None), ("Give me 5 legs odds 1.25+", 1.25, None),
    ("Give me 5 legs with odds of 1.25 or more", 1.25, None), ("Give me 5 legs 1.4 odds and above", 1.4, None),
    ("Give me 5 legs at least 1.4 odds", 1.4, None), ("Give me 5 legs with odds not less than 1.3", 1.3, None),
    ("Give me 5 legs with odds higher than 1.3", 1.3, None), ("Give me 5 legs, odds should be at least 1.3", 1.3, None),
    ("Give me 5 legs with odds starting from 1.3", 1.3, None), ("Give me 5 legs with a price above 1.3", 1.3, None),
    ("Give me 5 legs 2+ odds per leg", 2.0, None), ("Give me 5 legs over 1.5 odds", 1.5, None),
    ("Give me 5 legs with odds of 1.6 or less", None, 1.6), ("Give me 5 legs with odds not above 1.6", None, 1.6),
    ("Give me 5 legs with odds 1.25 to 1.60", 1.25, 1.6), ("Give me 5 legs with odds 1.5-2.0", 1.5, 2.0),
    ("Give me 5 legs with odds of 1.3 and up to 1.6", 1.3, 1.6),
    ("Give me 5 legs with odds 1.25 and up, over 1.5 goals", 1.25, None), ("Give me 5 legs, each odd above 1.3", 1.3, None),
    ("Give me 5 legs with an odd of 1.3 or more", 1.3, None),
])
def test_a_limit_per_pick_is_read_however_it_is_written(text, low, high):
    c = _c(text)
    own = low if c.starts_at is None else None
    assert (own, c.max_odds, c.count) == (low, high, 5) and c.min_combined_odds is None and c.max_combined_odds is None


@pytest.mark.parametrize("text, low, high", [
    ("Give me 5 legs 1.25+", 1.25, None), ("Give me 5 legs 1.40 and above", 1.40, None),
    ("Give me 5 legs not less than 1.25", 1.25, None), ("Give me 5 legs that pay at least 1.25", 1.25, None),
    ("Give me 5 legs 1.25 to 1.60", 1.25, 1.60), ("Give me 5 legs min 1.25 max 1.60", 1.25, 1.60),
    ("Find predictions 1.10 to 1.35", 1.10, 1.35),
])
def test_two_decimals_alone_are_read_as_odds_and_it_says_so(text, low, high):
    r = P.parse(text)
    assert r.ok and (r.constraints.min_odds, r.constraints.max_odds, r.constraints.starts_at) == (low, high, None)
    assert any("as individual decimal odds" in n for n in r.notes)


def test_the_slips_own_odds_stay_the_slips():
    for text, low in (("Give me 5 legs 10+ odds", 10), ("Give me 5 legs 2+ odds", 2), ("Give me 5 legs total odds 1.4+", 1.4),
                      ("Give me 5 legs with combined odds 10 or more, over 1.5 goals", 10),
                      ("Accumulator with combined odds 10 and above, 6 legs", 10),
                      ("Give me 5 legs with combined odds 5 or higher", 5)):
        c = _c(text)
        assert c.min_combined_odds == low and c.min_odds == c.starts_at, text


@pytest.mark.parametrize("text, ask", [
    ("Give me 5 legs odds 5+", "Should odds of 5 be per selection or combined?"),
    ("Give me 5 legs at least 10 odds", "Should odds of 10 be per selection or combined?"),
    ("Give me 5 legs with odds of 1.25 and over 1.5 goals", "Should odds of 1.25 be a minimum or a maximum"),
    ("Give me odds of 1.25 up to 5 legs", "Should odds of 1.25 be a minimum or a maximum"),
    ("Give me 5 legs 1.5 to 2.5", "couldn't tell what '1.5', '2.5'"), ("Give me 5 legs 1.5+", "couldn't tell what '1.5'"),
    ("Give me 4 legs over 1.50 and over 2.50", "couldn't tell what '1.50', '2.50'"),
    ("Give me 4 home wins", "couldn't tell what '4'"),                    # match winners would include away wins
    ("Give me 5 legs over 3.5", "If you meant odds, say for example 'minimum odds 3.5'."),
])
def test_what_could_mean_two_things_is_asked(text, ask):
    r = P.parse(text)
    assert not r.ok and ask in r.clarification, r.clarification


# ---------------------------------------------------------------- which picks that gives
def test_picks_worth_less_are_left_out_in_the_systems_own_order(db):  # noqa: F811 - the imported fixture
    pool = A.favourites_first(_pool_fn(db)(5))
    pool["worth"] = A.worth(pool)
    expect, seen = [], set()
    for r in pool.to_dict("records"):
        if r["source"] == "model" and r["prob"] >= 0.70 and r["worth"] >= 1.25 and r["match_key"] not in seen:
            seen.add(r["match_key"])
            expect.append(r["key"])
    p = _run(db, "Give me 4 NBA and football selections").proposal
    assert list(p.selected["key"]) == expect[:4] == ["epl:504:home", "epl:501:home", "epl:502:dc1x",
                                                     "nba:0022600101:pick"]
    codes = _codes(p)
    # 95% and 90% double chances without a price, the NBA favourite at 1.12 and the home win at 1.15
    assert {codes[k] for k in ("epl:503:dc1x", "epl:501:dc1x", "nba:0022600104:pick", "epl:503:home")} == {"low_odds"}
    why = p.excluded.set_index("key")["reason"]
    assert why["nba:0022600104:pick"] == ("Worth 1.12, less than the 1.25 the operator starts at. Say 'any odds' to "
                                          "include it.")
    checks = {c["check"]: c["status"] for c in p.checks}
    assert checks["Individual odds limits"] == "pass" and p.status != "failed"
    # the chance decides where no price is stored; the price itself stays missing and is said to be
    leeds = p.selected.set_index("key").loc["epl:502:dc1x"]
    assert pd.isna(leeds["price"]) and "no stored price: its chance is worth 1.25 (limit: at least 1.25)" in leeds["why"]
    assert E.selected_table(p).set_index("Fixture").loc["Leeds vs Wolves", "Price source"] == "no stored price"
    assert any("have no stored price" in d and "bookmakers usually pay a little less" in d for d in p.disclosures)


def test_too_few_picks_say_how_to_get_the_others(db):  # noqa: F811
    p = _run(db, "Give me 12 NBA and football selections").proposal
    low = int((p.excluded["reason_code"] == "low_odds").sum())
    assert 4 <= len(p.selected) < 12 and low
    assert f"{low} selections worth less than 1.25 were left out. Say 'any odds' to include them." in p.unmet
    label = {s["code"]: s["reason"] for s in E.exclusion_summary(p)}["low_odds"]
    assert label.startswith("Worth less than the odds the operator starts at (say 'any odds'")
    more = _run(db, "Give me 12 NBA and football selections at any odds").proposal
    assert len(more.selected) >= len(p.selected) and not any("any odds" in u for u in more.unmet)
    assert not any("any odds" in u for u in _run(db, "Give me 2 NBA selections").proposal.unmet)      # nothing is short


def test_an_open_search_still_shows_every_pick(db):  # noqa: F811
    p = _run(db, "Show me football predictions").proposal
    assert {"epl:503:dc1x", "epl:501:dc1x", "epl:503:home"} <= set(p.selected["key"])
    assert "low_odds" not in set(p.excluded["reason_code"])
    # with an odds limit it lists stored prices only, as before
    q = _run(db, "Show me football predictions minimum odds 1.2").proposal
    assert q.selected["price"].notna().all() and _codes(q)["epl:502:dc1x"] == "no_price"


def test_a_minimum_of_your_own_keeps_football_picks_without_a_price(db):  # noqa: F811
    p = _run(db, "Give me 5 football selections minimum odds 1.2").proposal
    sel = p.selected.set_index("key")
    # 80% without a price is worth 1.25; a stored price counts as it is (Everton at 1.45, Arsenal at 1.30), 1.15 is too low
    assert {"epl:501:home", "epl:502:dc1x", "epl:504:home"} == set(sel.index) and pd.isna(sel.loc["epl:502:dc1x", "price"])
    assert _codes(p)["epl:501:dc12"] == "same_match"      # 82% without a price is worth 1.22: it qualifies, after Arsenal's win
    why = p.excluded.set_index("key")["reason"]
    assert why["epl:503:dc1x"] == "No stored price, and its 95.0% chance is worth 1.05, below the 1.20 minimum."
    assert why["epl:503:home"] == "Odds 1.15 are below the 1.20 minimum."
    top = _run(db, "Give me 5 football selections between 1.15 and 1.22").proposal
    assert _codes(top)["epl:502:dc1x"] == "above_max_worth" and _codes(top)["epl:501:home"] == "above_max_odds"
    assert set(top.selected["key"]) == {"epl:501:dc12", "epl:504:dc12", "epl:503:home"}


def test_a_maximum_a_combined_target_and_the_nba_still_need_a_stored_price(db):  # noqa: F811
    bare = _pool_fn(db, unpriced_nba=True)
    for text in ("Give me 3 NBA selections minimum odds 1.2", "Give me 3 NBA selections minimum combined odds 2"):
        q = _run(db, text, pool_fn=bare).proposal
        assert q.selected.empty and _codes(q)["nba:0022600101:pick"] == "no_price"
    for text in ("Give me 4 football selections maximum odds 1.60", "Give me 4 football selections minimum combined odds 2"):
        q = _run(db, text).proposal
        assert q.selected["price"].notna().all() and _codes(q)["epl:502:dc1x"] == "no_price"
    # the default minimum is not a limit you set: an NBA pick without a price is judged by its chance (75%, 80%, 90%)
    p = _run(db, "Give me 3 NBA selections", pool_fn=bare).proposal
    assert set(p.selected["key"]) == {"nba:0022600101:pick", "nba:0022600102:pick"} and p.selected["price"].isna().all()
    assert _codes(p)["nba:0022600104:pick"] == "low_odds"


def test_odds_with_a_plus_find_as_many_picks_as_a_minimum_in_words(db):  # noqa: F811
    words = _run(db, "Give me 5 football selections with odds of at least 1.25").proposal.selected
    assert len(words) and words["price"].isna().any()
    for text in ("Give me 5 football selections 1.25+ odds", "Give me 5 football selections 1.25+",
                 "Give me 5 football selections, odds not less than 1.25"):
        p = _run(db, text).proposal
        assert list(p.selected["key"]) == list(words["key"]) and p.constraints.min_combined_odds is None


def test_an_nba_number_beside_a_football_market_keeps_the_nba_picks(db):  # noqa: F811
    p = _run(db, "Give me 2 NBA and 2 football double chance picks at any odds").proposal
    assert p.constraints.open_sports == ("NBA",) and list(p.selected["sport"]).count("NBA") == 2
    fb = p.selected[p.selected["sport"] == "Soccer"]
    assert len(fb) == 2 and fb["side"].isin(["dc1x", "dcx2", "dc12"]).all()


def test_the_last_check_refuses_a_pick_outside_the_odds(db):  # noqa: F811
    def verdict(text, change, name="Individual odds limits"):
        p = _run(db, text).proposal
        sel = p.selected.copy()
        for column, value in change.items():
            sel.loc[sel.index[0], column] = value
        rules, _ = PR._checks(sel, _pool_fn(db)(5), p.constraints, p.window, pd.Timestamp(NOW), db, p.combined, [])
        return next(r["status"] for r in rules if r["check"] == name)

    start = "Give me 3 football selections"
    assert verdict(start, {}) == "pass" and verdict(start, {"price": 1.05}) == "fail"
    assert verdict(start, {"price": None, "prob": 0.97}) == "fail"                      # worth 1.03 by its chance
    assert verdict(start, {"price": 1.45, "prob": 0.97, "side": "o05"}) == "fail"       # goals: the lower of the two
    own = "Give me 3 football selections with odds between 1.15 and 1.60"
    assert verdict(own, {}) == "pass" and verdict(own, {"price": 1.05}) == "fail" and verdict(own, {"price": 1.9}) == "fail"
    assert verdict(own, {"price": None, "prob": 0.5}) == "fail"
    named = "Give me 3 legs NBA and over 0.5 goals"
    assert verdict(named, {"price": None, "prob": 0.97, "side": "o05"}) == "pass"
    nba = "Give me 2 NBA selections with odds of at least 1.10"
    assert verdict(nba, {}, "Odds present and valid") == "pass"
    assert verdict(nba, {"price": None}, "Odds present and valid") == "fail"
    assert verdict(start, {"price": None}, "Odds present and valid") == "warn"          # said, not refused


def test_the_lower_of_price_and_chance_counts_for_goals_as_in_the_builder():
    row = {"sport": "Soccer", "side": "o25", "prob": 0.85, "price": 1.40}
    worth = float(A.worth(pd.DataFrame([row])).iloc[0])                    # 1.18: a much better price is not trusted
    start = _c("Give me 5 football over/under picks")
    assert PR._outside_odds(start, row, 1.40, worth) == ("low_odds", {"price": 1.18, "prob": 0.85, "lim": 1.25})
    own = _c("Give me 5 football over/under picks with odds of at least 1.25")          # the stored price counts
    assert PR._outside_odds(own, row, 1.40, worth) is None
    named = _c("Give me 5 legs NBA and over 2.5 goals")                                 # a line you name
    assert named.starts_at == 1.25 and PR._outside_odds(named, row, 1.40, worth) is None
    assert PR._outside_odds(named, {**row, "side": "home"}, 1.12, 1.12)[0] == "low_odds"


def test_goals_that_pay_next_to_nothing_no_longer_come_first(league):  # noqa: F811
    goals.record_predictions("epl", league, GOALS_NOW - timedelta(hours=1))
    before = _op(league, "Give me 2 football legs at any odds").proposal.selected
    assert (A.worth(before) < 1.10).all()                                               # the 1.0x picks
    p = _op(league, "Give me 2 football legs").proposal
    assert (A.worth(p.selected) >= 1.25).all() and "low_odds" in set(p.excluded["reason_code"])
    line = _op(league, "Give me 2 legs over 0.5 goals").proposal                        # named: whatever it pays
    assert set(line.selected["side"]) == {"o05"} and (A.worth(line.selected) < 1.25).any()


# ---------------------------------------------------------------- over/under without a line
@pytest.mark.parametrize("text, markets, count", [
    ("Give me 5 over under picks for today", ("over_under",), 5), ("Give me 5 over/under picks", ("over_under",), 5),
    ("Give me 5 unders and overs for today", ("over_under",), 5), ("5 overs and unders tomorrow", ("over_under",), 5),
    ("Give me 5 o/u legs", ("over_under",), 5), ("Give me 5 football over under goals selections", ("over_under",), 5),
    ("Give me 4 legs over or under", ("over_under",), 4), ("Give me 5 overs for today", ("overs",), 5),
    ("Give me 5 under picks", ("unders",), 5), ("Give me 3 unders", ("unders",), 3),
    ("Give me 5 over goals picks", ("overs",), 5), ("Give me 4 BTTS for tomorrow", ("btts",), 4),
    ("Give me 5 over 1.5 for today", ("goals_o15",), 5), ("Give me 4 first half over under picks", ("goals_h1o05",), 4),
    ("Give me 5 strongest unders tomorrow", ("unders",), 5), ("Give me 5 safest over under picks", ("over_under",), 5),
    ("Give me 5 unders 3.5", ("goals_u35",), 5), ("Give me 4 over/under 1.5", ("goals_o15",), 4),
    ("5 o/u 2.5", ("goals_o25",), 5), ("Give me over under 5 picks for today", ("over_under",), 5),
    ("Over/under 5 legs tomorrow", ("over_under",), 5), ("Give me over/under 2.5 5 picks", ("goals_o25",), 5),
])
def test_over_under_is_read_as_a_market(text, markets, count):
    c = _c(text)
    assert (c.markets, c.count) == (markets, count)


def test_over_under_means_every_full_time_line():
    match = {(k, x): s for (half, k, x), s in C.GOAL_LINES.items() if half == "match"}
    assert set(C.MARKETS["over_under"]) == set(match.values())
    assert set(C.MARKETS["overs"]) == {s for (k, _x), s in match.items() if k == "over"}
    assert set(C.MARKETS["unders"]) == {s for (k, _x), s in match.items() if k == "under"}
    assert "h1o05" not in C.MARKETS["over_under"] and "btts" not in C.MARKETS["over_under"]


def test_over_under_with_a_line_gives_the_stored_sides_of_that_line():
    r = P.parse("Give me 5 over/under 3.5 picks")
    assert r.ok and r.constraints.markets == ("goals_u35",) and r.constraints.count == 5
    assert "Over 3.5 goals is not in the stored predictions, so only under 3.5 goals is used." in r.notes
    r = P.parse("Give me 5 picks over/under 2.5 goals")
    assert r.ok and r.constraints.markets == ("goals_o25",) and any(n.startswith("Under 2.5 goals is not") for n in r.notes)
    for text, line in (("Give me 5 over/under 6.5 picks", "6.5"), ("Give me 5 picks over/under 3 goals", "3")):
        r = P.parse(text)
        assert not r.ok and f"Over/under {line} is not a line in the stored predictions" in r.clarification
    assert "not a line" not in (P.parse("Give me 5 legs over/under 75%").clarification or "")      # a chance, no line


@pytest.mark.parametrize("text", ["Give me 5 legs over/under with 75% or more", "Give me 5 over/under picks 75%+",
                                  "Give me 5 over/under picks, 75% and above", "Give me 5 over/under picks 75% or more chance"])
def test_a_chance_is_read_as_the_builder_writes_it(text):
    c = _c(text)
    assert (c.min_prob, c.markets, c.count) == (0.75, ("over_under",), 5) and "min_prob" not in c.defaults_used


@pytest.mark.parametrize("text", ["Give me 5 NBA over under picks", "Give me 5 NBA unders", "5 over/under picks for the NBA"])
def test_nba_points_totals_are_asked_about_never_replaced(text):
    r = P.parse(text)
    assert not r.ok and "NBA over/under (total points) picks are not among the operator's predictions" in r.clarification
    assert not any("Football was added" in n for n in r.notes)


@pytest.mark.parametrize("text, markets, said", [
    ("Give me 3 NBA legs and 3 over/under", ("over_under",), "the NBA legs are match winners."),
    ("Give me 3 NBA and 3 football over/under picks", ("over_under",), "the NBA legs are match winners."),
    ("Give me 3 NBA and 3 football over 1.5 picks", ("goals_o15",), None),
    ("Give me 6 NBA and football over/under picks", ("over_under",), "only football goals were used."),
])
def test_nba_beside_football_over_under(text, markets, said):
    r = P.parse(text)
    c = r.constraints
    assert r.ok and c.sports == ("NBA", "Soccer") and c.markets == markets and c.count == 6
    assert c.open_sports == (("NBA",) if said != "only football goals were used." else ())
    told = [n for n in r.notes if n.startswith("NBA over/under (total points)")]
    assert (told[0].endswith(said) and len(told) == 1) if said else not told


def test_over_under_beside_other_words():
    c = _c("Give me 6 legs: 3 over/under and 3 BTTS")
    assert c.market_counts == (("over_under", 3), ("btts", 3)) and c.count == 6
    assert _c("Give me 2 over/under 2.5 and 2 BTTS").market_counts == (("goals_o25", 2), ("btts", 2))
    c = _c("Give me 5 over under picks for the next 3 days with odds between 1.3 and 1.6")
    assert (c.markets, c.days, c.min_odds, c.max_odds) == (("over_under",), 3, 1.3, 1.6)
    c = _c("Give me 5 legs NBA and over/under goals")
    assert c.sports == ("NBA", "Soccer") and c.open_sports == ("NBA",)
    for text, ask in (("Give me 5 legs without unders", "Leaving out a market (under goals (any line))"),
                      ("Give me 4 legs: 2 over 1.5 and 2 over/under", "overlap"),
                      ("Give me 6 legs, 2 over 1.5", "couldn't tell what '2'")):
        r = P.parse(text)
        assert not r.ok and ask in r.clarification, r.clarification
    # the words as limits and chances are read as before
    assert _c("Give me 5 legs over 75%").markets == () and _c("Give me 5 legs with odds under 1.5").markets == ()
    assert _c("Give me 5 legs over the next 2 days").markets == ()
    # "1.35 over 1.5" is no number of selections
    assert _c("Give me 4 legs maximum odds 1.35 over 1.5 goals").count == 4


def test_over_under_picks_are_saved_goals_predictions(league):  # noqa: F811
    goals.record_predictions("epl", league, GOALS_NOW - timedelta(hours=1))
    p = _op(league, "Give me 2 over under picks at any odds").proposal
    assert len(p.selected) == 2 and set(p.selected["side"]) <= set(C.MARKETS["over_under"])
    assert set(p.selected["source_table"]) == {"goals_predictions"} and p.selected["match_key"].nunique() == 2
    assert _op(league, "Delete my over/under slip").clarification.startswith("The operator is read-only")


# ---------------------------------------------------------------- the page
def test_the_page_says_where_the_odds_start(_page_env):  # noqa: F811
    text = _page_text(_page_run())
    assert "a number of picks starts at **1.25**" in text and "any odds" in text
    text = _page_text(_page_run("Give me 1 NBA selection"))                 # 82% without a price is worth 1.22
    assert "1 selection worth less than 1.25 was left out. Say 'any odds' to include it." in text
    text = _page_text(_page_run("Give me 1 NBA selection at any odds"))
    assert "1 selection retrieved" in text and "Any odds: picks that pay next to nothing are included too." in text
    text = _page_text(_page_run("help"))
    assert "Give me 5 over/under picks for today" in text and "a number of picks starts at 1.25" in text
