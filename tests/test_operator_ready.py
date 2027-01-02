"""AI System Operator: ready requests as buttons ("5 football legs today", "10 odds"), offered only when the app has picks for them
(``system_operator.ready``). Made-up games only."""

import re
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from nba_edge import accumulator as A
from nba_edge.system_operator import engine as E
from nba_edge.system_operator import parser as P
from nba_edge.system_operator import proposal as PR
from nba_edge.system_operator import ready as RY
from tests.test_operator_changes import games  # noqa: F401 - the fixture
from tests.test_system_operator import NOW, db  # noqa: F401 - the fixture

# ruff: noqa: F811


def _pool(db, now) -> pd.DataFrame:
    return A.pool(30, now=now, db_path=db)


def _run(text, db, now, pool):
    return E.run(text, now=now, db_path=db, pool_fn=lambda days: pool[pool["t"] <= now + timedelta(days=days)].reset_index(drop=True))


def test_the_offers_for_these_games(games):
    assert RY.offers(_pool(games, NOW), NOW, games) == [
        "Give me 5 football legs today", "Give me 2 NBA legs tonight", "Give me 3 college over/under legs", "3 odds today", "10 odds",
        "What's today looking like?", "How did my accumulators do?"]


@pytest.mark.parametrize("now", [NOW, datetime(2026, 12, 18, 17, tzinfo=UTC), datetime(2026, 12, 19, 1, tzinfo=UTC), datetime(2026, 12, 19, 12, tzinfo=UTC),
                                 datetime(2026, 12, 20, 12, tzinfo=UTC), datetime(2026, 12, 21, 12, tzinfo=UTC)])
def test_a_button_never_leads_to_an_empty_or_shorter_list(games, now):
    """At any time of the day, and when the matches run out: as many picks as the button says, or the odds that it names."""
    pool = _pool(games, now)
    offers = RY.offers(pool, now, games)
    assert offers[-2:] == list(RY.QUESTIONS) and len(set(offers)) == len(offers)
    for text in offers[:-2]:
        p = _run(text, games, now, pool).proposal
        assert p.status in ("verified", "verified_with_disclosures"), text
        if legs := re.match(r"Give me (\d+) ", text):
            assert len(p.selected) == p.constraints.count == int(legs[1]) >= RY.LEAST, text
        else:
            assert p.combined["worth"] >= p.constraints.reach_odds == float(text.split()[0]), text
        assert p.selected["match_key"].is_unique
    for text in RY.QUESTIONS:
        assert _run(text, games, now, pool).kind == "answer"


def test_no_picks_no_ready_requests(games):
    empty = _pool(games, datetime(2026, 12, 25, tzinfo=UTC))
    assert empty.empty and RY.offers(empty, NOW, games) == list(RY.QUESTIONS)


def test_a_day_with_few_picks_gives_way_to_the_next_choice(games):
    """Two matches today and five tomorrow: the button is for tomorrow. Two in all are still offered, one is not."""
    pool = _pool(games, NOW)
    wins = pool[(pool["sport"] == "Soccer") & pool["side"].eq("home") & (pool["prob"] >= 0.70) & (pool["price"] >= 1.25)].sort_values("t")
    today, later = wins[wins["t"] < datetime(2026, 12, 19, tzinfo=UTC)], wins[wins["t"] >= datetime(2026, 12, 19, tzinfo=UTC)]

    def football(rows) -> list[str]:
        return [x for x in RY.offers(rows.reset_index(drop=True), NOW, games) if "football" in x]
    tomorrow = later[later["t"] < datetime(2026, 12, 20, tzinfo=UTC)]
    assert (len(today) >= 3, len(tomorrow)) == (True, 3)
    assert football(pd.concat([today.head(2), tomorrow])) == ["Give me 3 football legs tomorrow"]
    assert football(pd.concat([today.head(3), tomorrow])) == ["Give me 3 football legs today"]
    assert football(pd.concat([today.head(2), later[later["t"] >= datetime(2026, 12, 20, tzinfo=UTC)].head(1)])) == ["Give me 3 football legs"]
    assert football(today.head(2)) == ["Give me 2 football legs today"]
    assert football(today.head(1)) == []


def test_what_the_button_says():
    assert RY.label("Give me 5 football legs today") == "5 football legs today"
    assert (RY.label("10 odds"), RY.label(RY.QUESTIONS[0])) == ("10 odds", RY.QUESTIONS[0])


@pytest.mark.parametrize("text", [
    "Give me 5 football legs", "Give me 5 football legs today", "Give me 4 double chance legs", "Give me 5 legs", "Give me 2 NBA legs tonight",
    "Give me 3 college over/under legs", "3 odds", "10 odds", "5 odds tomorrow", "Give me 5 legs without Spain", "Give me 20 legs any odds",
    "Give me 4 legs at least 80%", "Give me 5 legs odds of at least 1.4", "Give me 5 evening legs", "Give me 4 legs without draws",
])
def test_the_quick_look_finds_what_the_operator_then_shows(games, text):
    """``proposal.likely`` skips the stored records and the checks, so it must take the same picks in the same order."""
    pool, asked = _pool(games, NOW), P.parse(text)
    assert asked.ok, asked.clarification
    quick = [r["key"] for r in PR.likely(asked.constraints, pool, NOW, games)]
    assert quick and quick == list(_run(text, games, NOW, pool).proposal.selected["key"])
