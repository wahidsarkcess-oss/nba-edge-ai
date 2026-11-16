"""Explicit NBA team table used by name-based odds providers (E5a)."""

import pytest

from nba_edge.markets.providers.nba_teams import NBA_TEAMS, PROVIDER_TEAM_NAMES, resolve_team


def test_thirty_teams_with_distinct_ids_tricodes_and_names():
    assert len(NBA_TEAMS) == 30
    ids = [tid for tid, _ in NBA_TEAMS.values()]
    names = [name for _, name in NBA_TEAMS.values()]
    assert len(set(ids)) == 30 and len(set(names)) == 30
    assert all(1610612737 <= tid <= 1610612766 for tid in ids)        # the NBA franchise id range
    assert set(ids) == set(range(1610612737, 1610612767))
    assert all(len(t) == 3 and t.isupper() for t in NBA_TEAMS)


def test_every_team_resolves_from_its_official_name_to_exactly_itself():
    for tri, (tid, name) in NBA_TEAMS.items():
        assert resolve_team("the_odds_api", name) == (tri, tid)


def test_aliases_are_unambiguous_and_cover_every_team():
    names = PROVIDER_TEAM_NAMES["the_odds_api"]
    folded = [" ".join(n.split()).casefold() for n in names]
    assert len(folded) == len(set(folded))                               # no alias listed twice
    assert set(names.values()) == set(NBA_TEAMS)                         # every team reachable, nothing else
    extra = {n: t for n, t in names.items() if NBA_TEAMS[t][1] != n}
    assert extra == {"Los Angeles Clippers": "LAC"}                      # the only non-official alias, documented
    assert resolve_team("the_odds_api", "Los Angeles Clippers") == resolve_team("the_odds_api", "LA Clippers")
    assert resolve_team("the_odds_api", "Los Angeles Clippers") != resolve_team("the_odds_api", "Los Angeles Lakers")


@pytest.mark.parametrize("name", ["Lakers", "LA Lakers", "Los Angeles", "Clippers", "Seattle SuperSonics", "LAL",
                                  "Boston Celtic", "New Jersey Nets", "", "   ", None, 1610612747, "Boston  Celtics FC"])
def test_unknown_names_are_rejected_not_guessed(name):
    assert resolve_team("the_odds_api", name) is None


def test_whitespace_and_case_are_normalised_but_nothing_else():
    assert resolve_team("the_odds_api", "  boston   CELTICS ") == ("BOS", 1610612738)
    assert resolve_team("the_odds_api", "Boston-Celtics") is None
    assert resolve_team("another_provider", "Boston Celtics") is None      # names are listed per provider
