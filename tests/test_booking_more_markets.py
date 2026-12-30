"""Booking codes for the other football markets (nba_edge.booking_markets): only exact matches in the provider's own list, each read back
here in the provider's words, and everything else refused with a reason. The stand-in provider only: no network, no key, no credit."""

import itertools
import re

import pytest

from nba_edge import booking_markets as B
from nba_edge import football_coverage as C
from nba_edge import football_markets as G
from nba_edge import stats_markets as S
from nba_edge.booking import workflow as W
from nba_edge.ui import more_markets, slip
from tests.test_booking_codes import NOW, Answer, _pool, desk, provider  # noqa: F401
from tests.test_booking_search_results import _football

SCORES = {f"{h}:{a}" for h in range(5) for a in range(5)} | {"any_other"}
YES, LINES, SIDES = {"no", "yes"}, {"over", "under"}, {"home", "away"}
# the entries of the provider's public list that are used, with their outcomes (GET /v1/markets, read 2026-12-30)
LISTED = {
    "full:goals:draw_no_bet:any": SIDES, "full:goals:btts:any": YES, "full:goals:btts:combo=gg_ng_2plus:any": YES, "full:goals:total:any": LINES,
    "full:goals:winning_margin:any": {"any_other", "away_1", "away_2", "away_3_plus", "draw", "home_1", "home_2", "home_3_plus", "other"},
    "full:goals:exact:any": {"0", "1", "2", "3", "4", "5", "6+"}, "full:goals:team_total:home": LINES, "full:goals:team_total:away": LINES,
    "full:goals:clean_sheet:home": YES, "full:goals:clean_sheet:away": YES, "both_halves:goals:yes_no_prop:any": YES,
    **{f"full:goals:yes_no_prop:combo={x}:{s}": YES for x in ("win_either_half", "win_both_halves") for s in SIDES},
    "full:goals:combo:combo=result_3way+total:any": {"home_over", "home_under", "away_over", "away_under", "yes", "no"},
    **{f"{h}:goals:result_3way:any": {"away", "draw", "home"} for h in ("h1", "h2")}, **{f"{h}:goals:total:any": LINES for h in ("h1", "h2")},
    **{f"{h}:goals:btts:any": YES for h in ("h1", "h2")}, "full:goals:htft:any": {"1/1", "1/2", "1/X", "2/1", "2/2", "2/X", "X/1", "X/2", "X/X"},
    "full:goals:correct_score:any": SCORES, "h1:goals:correct_score:any": SCORES, "full:goals:next_goal:any": {"away", "home", "no_goal"},
    "full:goals:last_event:any": {"away", "home", "none"}, "full:goals:result_3way:any:never_down": {"away", "draw", "home"},
    "first_10_minutes:goals:total:any": LINES, "full:goals:yes_no_prop:combo=own_goal:any": YES, "full:goals:yes_no_prop:combo=penalty_awarded:any": YES,
    **{f"{p}:corners:{x}": LINES for p in ("full", "h1") for x in ("total:any", "team_total:home", "team_total:away")},
    "full:corners:last_event:any": {"away", "home", "none"}, "full:corners:race:any": SIDES, "full:cards:yes_no_prop:any": YES,
    "full:red_cards:yes_no_prop:any": YES, **{f"full:{k}:{x}": LINES for k in ("shots", "shots_on_target") for x in ("total:any", "team_total:home", "team_total:away")}}


def _check(desk, *rows) -> W.Preparation:  # noqa: F811 - the imported fixture's name
    return desk.prepare([r["key"] for r in rows], _pool(*rows), W.SPORTYBET)


GOALS = {c: x for c, x in B.NAMES.items() if G.known(c)}


def test_every_name_is_in_the_providers_list():
    for code, (key, outcome, line) in B.NAMES.items():
        assert key.startswith("football:") and outcome in LISTED[key.removeprefix("football:")], code
        needs = any(f":{x}:" in key for x in ("total", "team_total", "race", "next_goal")) or "+total" in key
        assert (line is not None) == needs, code
    assert {k.removeprefix("football:") for k, *_ in B.NAMES.values()} == set(LISTED)
    assert len(set(B.NAMES.values())) == len(B.NAMES) and not set(B.NAMES.values()) & {x for (_, s), x in W.MARKETS.items() if s not in B.NAMES}


def _means(key: str, outcome: str, line: str | None, first: tuple, full: tuple) -> str:
    """What the provider's words say about a result, read from the key alone."""
    period, _, kind, *more = key.removeprefix("football:").split(":")
    second = full[0] - first[0], full[1] - first[1]
    h, a = {"full": full, "h1": first, "h2": second, "both_halves": full}[period]
    winner = {"home": h > a, "away": a > h, "draw": h == a}
    subject, combo = more[-1], more[0]
    over = {"over": lambda n: n > float(line), "under": lambda n: n < float(line)}
    if kind == "draw_no_bet":
        return "void" if h == a else "won" if winner[outcome] else "lost"
    if kind == "result_3way":
        won = winner[outcome]
    elif kind == "winning_margin":
        side, n = outcome.split("_")[:2]
        by = h - a if side == "home" else a - h
        won = by >= 3 if outcome.endswith("plus") else by == int(n)
    elif kind == "btts":
        won = (min(h, a) >= (2 if "2plus" in combo else 1)) == (outcome == "yes")
    elif kind == "exact":
        won = h + a >= 6 if outcome == "6+" else h + a == int(outcome)
    elif kind in ("total", "team_total"):
        won = over[outcome]({"any": h + a, "home": h, "away": a}[subject])
    elif kind == "clean_sheet":
        won = {"home": a, "away": h}[subject] == 0
    elif kind == "combo":
        side, word = outcome.split("_")
        won = winner[side] and over[word](h + a)
    elif kind == "htft":
        sign = lambda x: "1" if x[0] > x[1] else "2" if x[1] > x[0] else "X"  # noqa: E731
        won = outcome == f"{sign(first)}/{sign(full)}"
    elif kind == "correct_score":
        won = outcome == f"{h}:{a}"
    elif period == "both_halves":
        won = (sum(first) > 0 and sum(second) > 0) == (outcome == "yes")
    else:
        i = 0 if subject == "home" else 1
        halves = [x[i] > x[1 - i] for x in (first, second)]
        won = {"combo=win_either_half": any, "combo=win_both_halves": all}[combo](halves)
    return "won" if won else "lost"


@pytest.mark.parametrize("code", GOALS)
def test_the_goal_markets_mean_the_same_at_the_provider(code):
    key, outcome, line = GOALS[code]
    for h, a, more_h, more_a in itertools.product(range(4), repeat=4):
        first, full = (h, a), (h + more_h, a + more_a)
        assert G.result(code, *full, first) == _means(key, outcome, line, first, full), (first, full)


def test_the_counted_markets_have_the_same_words_and_lines():
    what = {"corners": "corners", "h1corners": "corners", "shots": "shots", "sot": "shots_on_target"}
    counted = {c: x for c, x in B.NAMES.items() if re.fullmatch(r"(h1)?(corners|shots|sot)-(home-|away-)?[ou]\d+", c)}
    for code, (key, outcome, line) in counted.items():
        kind, *side, end = code.split("-")
        period = "h1" if kind.startswith("h1") else "full"
        assert key == f"football:{period}:{what[kind]}:" + (f"team_total:{side[0]}" if side else "total:any")
        assert outcome[0] == end[0] and line.replace(".", "") == end[1:]
        label = S.of(code).label.replace("{home}", "H").replace("{away}", "A").lower()
        assert f"{outcome} {line}" in label and ("first half" in label) == (period == "h1")
    assert len(counted) > 200


@pytest.mark.parametrize(("code", "name"), [
    ("first-home", ("full:goals:next_goal:any", "home", "1")), ("last-away", ("full:goals:last_event:any", "away", None)),
    ("race7-away", ("full:corners:race:any", "away", "7")), ("corners-last-home", ("full:corners:last_event:any", "home", None)),
    ("goal10", ("first_10_minutes:goals:total:any", "over", "0.5")), ("no-goal10", ("first_10_minutes:goals:total:any", "under", "0.5")),
    ("redcard", ("full:red_cards:yes_no_prop:any", "yes", None)), ("no-both-cards", ("full:cards:yes_no_prop:any", "no", None)),
    ("owngoal", ("full:goals:yes_no_prop:combo=own_goal:any", "yes", None)), ("no-penalty", ("full:goals:yes_no_prop:combo=penalty_awarded:any", "no", None)),
    ("neverdown-away", ("full:goals:result_3way:any:never_down", "away", None))])
def test_the_others_one_by_one(code, name):
    assert B.NAMES[code] == (f"football:{name[0]}", *name[1:])


@pytest.mark.parametrize(("code", "why"), [
    ("ah-home-m1.5", B.HANDICAP), ("h1ah-home-p0", B.HANDICAP), ("eh01-x", B.HANDICAP), ("corners-hc-away-p2.5", B.HANDICAP), ("bookings-hc-home-m0.5", B.HANDICAP),
    ("cards-home-o15", B.COUNT), ("h1cards-u25", B.COUNT), ("h2cards-o15", B.MISSING), ("yellow-o35", B.MISSING), ("draw-o15", B.MIXED), ("1x-gg", B.MIXED),
    ("corners-9", B.EXACT), ("run2-home", B.STREAK), ("no-run3", B.STREAK), ("goal15", B.MISSING), ("h2corners-o45", B.MISSING), ("penalty-goal", B.MISSING),
    ("bookings-first-home", B.MISSING), ("player-goal_1_Joao", B.PLAYER)])
def test_everything_else_is_refused_with_its_reason(code, why):
    assert B.why_not(code) == why == slip.no_code(code) and code not in B.NAMES and ("Soccer", code) not in W.MARKETS


def test_each_market_is_either_there_or_refused():
    for code in (*G.MARKETS, *S.MARKETS, "player-goal_1_X"):
        assert (code in B.NAMES) == (B.why_not(code) is None)
    assert not [c for c in (*G.FAILED, *S.FAILED) if c in B.NAMES]                      # what failed on past matches is not booked either
    assert B.why_not("o15") is None and B.why_not("pick") is None and slip.no_code("home") is None


def test_a_check_asks_for_exactly_that_market_and_shows_it(desk, provider):  # noqa: F811
    codes = ["score-2-1", "home-o25", "corners-o85", "race5-home", "first-home", "h1-draw", "redcard", "neverdown-home", "goals-6", "htft-1x"]
    teams = ["Arsenal vs Everton", "Leeds vs Fulham", "Barcelona vs Getafe", "Bayern vs Mainz", "Inter vs Torino", "Lyon vs Nantes", "Porto vs Braga",
             "Ajax vs Utrecht", "Celtic vs Hibernian", "Galatasaray vs Konyaspor"]
    rows = [_football(i, match, side=c) for i, (match, c) in enumerate(zip(teams, codes, strict=True))]
    done = _check(desk, *rows)
    assert not done.problems and [(x.leg.market_key, x.outcome, x.line) for x in done.review.lines] == [B.NAMES[c] for c in codes]
    sent = provider.sent("/resolve")[0]["picks"]
    assert [(p["key"], p["outcome"], p.get("line")) for p in sent] == [B.NAMES[c] for c in codes] and "/book" not in provider.paths()


@pytest.mark.parametrize("wrong", [{"line": "2"}, {"line": None}, {"key": "football:full:goals:total:any"}])
def test_an_answer_with_another_line_or_market_is_refused(desk, provider, wrong):  # noqa: F811
    def answer(body):
        plan = provider.resolve(body)
        plan["picks"][0]["market"] |= wrong
        return plan
    provider.answers["/resolve"] = lambda body: Answer(200, answer(body))
    done = _check(desk, _football(2, "Arsenal vs Everton", side="first-home"))
    assert done.review is None and "another market, line or selection" in done.problems[0].message


def test_what_another_bookmaker_may_count_in_its_own_way_is_for_sportybet_only(desk, provider):  # noqa: F811
    rows = [_football(2, "Arsenal vs Everton", side="corners-o85"), _football(3, "Leeds vs Fulham", side="score-1-0")]
    keys = [r["key"] for r in rows]
    legs, problems = W._legs(keys, _pool(*rows), W.ONEXBET, NOW)
    assert [x.side for x in legs] == ["score-1-0"] and [p.message for p in problems] == [W.REASONS["sportybet_only"]]
    legs, problems = W._legs(keys, _pool(*rows), W.SPORTYBET, NOW)
    assert len(legs) == 2 and not problems


def test_the_builder_says_which_picks_a_code_can_have():
    assert more_markets._codes(["score-2-1", "gg2"]) == "Booking Codes can take these from a chance of 50% on."
    assert more_markets._codes(["corners-o85", "corners-9"]) == f"Booking Codes can't take all of these. {B.EXACT}"
    assert more_markets._codes(["ah-home-m1"]) == f"Booking Codes can't take these. {B.HANDICAP}"


def test_the_list_says_for_every_market_whether_a_code_can_have_it():
    rows = {r.name: r for v in C.by_group().values() for r in v if r.state != C.NOT}
    said = {name: B.of_market(name) for name in rows}
    assert all((state == "yes") == (why == "") for state, why in said.values())
    assert not [x for x in said.values() if x == ("no", B.MISSING)] or all(
        B._plain(B._CALLED.get(n, n)) in {B._plain(m.name) for m in (G.MARKETS | S.MARKETS).values()} for n, x in said.items() if x == ("no", B.MISSING))
    assert said["Correct Score"] == ("yes", "") and said["Winning Team and Over/Under"] == ("part", B.MIXED)
    assert said["Anytime Goalscorer"] == said["Player to Receive a Card"] == ("no", B.PLAYER) and said["Goals Handicap"] == ("no", B.HANDICAP)
    assert all(more_markets._code(r).startswith(" Booking codes: ") for r in rows.values())
