"""Team and league names in an operator request: "5 Premier League legs", "Everton predictions", "Arsenal vs Chelsea".

A name limits the picks to it, one that can mean several teams is asked about, and one the app does not know or cover is
named back: picks of another team or league are never shown in its place. Synthetic data only."""

import sqlite3

import pytest

from nba_edge.leagues import SOCCER, store
from nba_edge.system_operator import constraints as C
from nba_edge.system_operator import engine as E
from nba_edge.system_operator import names as NM
from nba_edge.system_operator import parser as P
from tests.test_system_operator import (  # noqa: F401 - seeded NBA + football, and the page's own set-up
    NOW,
    _page_env,
    _page_run,
    _run,
    _snapshot,
    db,
)


def _c(text):
    r = P.parse(text)
    assert r.ok, r.clarification
    return r.constraints


def _ask(text):
    r = P.parse(text)
    assert not r.ok, r.constraints
    return r.clarification


# ---------------------------------------------------------------- leagues
@pytest.mark.parametrize(
    "text, leagues, count",
    [
        ("Give me 5 Premier League legs", ("epl",), 5),
        ("give me 5 epl picks for tomorrow", ("epl",), 5),
        ("Give me 5 premier league", ("epl",), 5),
        ("5 legs from La Liga", ("laliga",), 5),
        ("Give me 5 Ligue 1 legs", ("ligue1",), 5),
        ("Give me 5 Ghana Premier League legs", ("ghana",), 5),
        ("Give me 5 Ghanaian league legs", ("ghana",), 5),
        ("Give me 4 legs from the Premier League of Russia", ("russia",), 4),
        ("Brazil Serie A predictions", ("brasileirao",), None),
        ("Give me 5 Spanish league legs", ("laliga",), 5),
        ("Give me 5 legs from Spain", ("laliga", "laliga2"), 5),
        ("Give me 5 Champions League legs", ("ucl",), 5),
        ("Give me 5 legs from the top 5 leagues", NM._BIG_FIVE, 5),
        ("Give me 5 Premier League and Serie A legs", ("epl", "serie_a"), 5),
        # a number that belongs to the name, and one that belongs to the legs
        ("Give me 5 Bundesliga 2 legs", ("bundesliga2",), 5),
        ("Give me 2 Bundesliga legs", ("bundesliga",), 2),
        ("Give me Bundesliga 2 legs", ("bundesliga",), 2),
        ("2. Bundesliga predictions", ("bundesliga2",), None),
    ],
)
def test_a_league_is_read(text, leagues, count):
    c = _c(text)
    assert (c.leagues, c.count, c.sports, c.teams) == (leagues, count, ("Soccer",), ())


def test_a_shared_league_name_is_the_usual_one_and_says_so_or_is_asked_about():
    r = P.parse("Give me 5 Premier League legs")
    assert r.ok and r.notes == ["Read 'Premier League' as England's. For Ghana's or Russia's, add the country."]
    assert "League: England - Premier League" in C.describe(r.constraints)
    assert P.parse("Give me 5 Ghana Premier League legs").notes == []
    ask = _ask("Give me 5 Super League legs")
    assert "Greece - Super League" in ask and "China - Chinese Super League" in ask and "add the country" in ask
    assert _c("Give me 5 Greek Super League legs").leagues == ("greece",)


@pytest.mark.parametrize(
    "text, name",
    [
        ("Give me 5 FA Cup legs", "FA Cup"),
        ("Give me 5 legs from the CAF Champions League", "CAF Champions League"),
        ("Give me 5 Nigerian Premier League legs", "Nigeria"),
        ("World Cup predictions", "World Cup"),
        ("Give me 5 Kazakh Premier League legs", "Kazakh Premier League"),
        ("Give me 5 League Two legs", "League Two"),
    ],
)
def test_a_competition_the_app_does_not_cover_is_named(text, name):
    ask = _ask(text)
    assert ask.startswith("The app has no predictions for ") and name in ask and "nothing was shown in its place" in ask


# ---------------------------------------------------------------- teams
@pytest.mark.parametrize(
    "text, teams",
    [
        ("Show me Everton predictions", ("epl:Everton",)),
        ("Everton's games", ("epl:Everton",)),
        ("Man United and Man City picks", ("epl:Manchester United", "epl:Manchester City")),
        ("Man Utd picks", ("epl:Manchester United",)),
        ("Bayern predictions", ("bundesliga:Bayern Munich",)),
        ("Atlético Madrid predictions", ("laliga:Atletico Madrid",)),
        ("PSG predictions", ("ligue1:Paris Saint-Germain",)),
        ("Kotoko predictions", ("ghana:Asante Kotoko",)),
        ("Hannover 96 predictions", ("bundesliga2:Hannover 96",)),
        ("Queen's Park picks", ("scot_champ:Queen's Park",)),
        ("Real Sociedad II picks", ("laliga2:Real Sociedad II",)),
        ("Everton (Chile) picks", ("chile:Everton CD",)),
        ("Inter picks", ("serie_a:Internazionale",)),
        ("Inter Miami picks", ("mls:Inter Miami CF",)),
        ("Lakers picks", ("nba:LAL",)),
        ("Golden State Warriors picks", ("nba:GSW",)),
        ("76ers and Knicks picks", ("nba:PHI", "nba:NYK")),
        ("LAL picks", ("nba:LAL",)),
        ("cavs picks", ("nba:CLE",)),
    ],
)
def test_a_team_is_read(text, teams):
    c = _c(text)
    assert c.teams == teams and c.count is None and set(c.sports) == {NM.sport_of(t) for t in teams}
    assert any(line.startswith("Team") for line in C.describe(c))


def test_a_name_of_several_teams_is_asked_about_unless_the_request_decides():
    ask = _ask("Show me Spurs predictions")
    assert "Tottenham (England)" in ask and "San Antonio Spurs (NBA)" in ask and "Which one do you mean?" in ask
    assert _c("Show me NBA Spurs predictions").teams == ("nba:SAS",)
    assert _c("football picks for Spurs").teams == ("epl:Tottenham Hotspur",)
    assert _c("Spurs and Lakers picks").teams == ("nba:SAS", "nba:LAL")
    assert _c("Arsenal vs Spurs").matches == (("epl:Arsenal", "epl:Tottenham Hotspur"),)
    assert "Man City (England) or Man Utd (England)" in _ask("Give me 5 Manchester legs")
    assert _c("Santos (Brazil) picks").teams == ("brasileirao:Santos",) and "Santos Brazil" in _ask("Santos picks")


def test_every_example_given_in_a_question_is_understood():
    """What an ambiguous name asks for must work when it is typed."""
    cat = NM.catalog()
    for w, teams in cat.teams.items():
        if sum(lv == max(teams.values()) for lv in teams.values()) < 2:
            continue
        ask = NM.read(f" {' '.join(w)} picks ", f" x {' '.join(w).title()} picks "[2:], (), cat).asks
        if ask:
            eg = ask[0].rsplit("for example '", 1)[1].rstrip("'.")
            again = NM.read(f" {eg.lower()} picks ", None, (), cat)
            assert not again.asks and len(again.teams) == 1, (w, eg, again)


@pytest.mark.parametrize(
    "text", ["Give me 5 Zamalek legs", "give me 5 zamalek legs", "Show me picks for Al Ahly", "Zamalek vs Arsenal B"]
)
def test_a_name_the_app_does_not_know_is_named_back(text):
    r = P.parse(text)
    said = " ".join([r.clarification or "", *r.notes])
    assert "I don't know '" in said and ("zamalek" in said.lower() or "Al Ahly" in said)


def test_a_misspelt_name_or_word_gets_a_suggestion():
    assert "Did you mean Everton (England)?" in _ask("Show me Evertn predictions")
    assert "Did you mean Germany - Bundesliga?" in _ask("Give me 5 Bundesligga legs")
    r = P.parse("Give me 5 legs tommorow")
    assert r.ok and r.notes == ["Not used: 'tommorow'. Did you mean 'tomorrow'?"]


def test_known_names_go_on_beside_an_unknown_one():
    r = P.parse("Give me 5 legs from Serie A and Zamalek")
    assert r.ok and r.constraints.leagues == ("serie_a",)
    assert any(n.startswith("I don't know 'Zamalek' as a team or league, so it was not used.") for n in r.notes)
    r = P.parse("Give me 5 legs from the Premier League and the FA Cup")
    assert r.ok and r.constraints.leagues == ("epl",) and "The app has no predictions for FA Cup." in r.notes


@pytest.mark.parametrize(
    "text",
    [
        "give me 5 nice legs",
        "Show me the strongest 8 system predictions",
        "Show Me The Strongest 8 Predictions",
        "5 good legs today Ghana time",
        "Give me 5 legs with odds from 1.30",
        "MIN odds 1.25 5 legs",
        "Start with 5 legs",
        "Give me 5 sure legs",
        "Give me 5 over/under picks for today",
        "GIVE ME 5 LEGS TODAY",
    ],
)
def test_ordinary_words_are_not_names(text):
    r = P.parse(text)
    assert r.constraints is not None and not r.constraints.named and r.constraints.sports == C.SPORTS and r.notes == []


def test_capitals_tell_a_name_from_a_word():
    assert _c("Show me Nice predictions").teams == ("ligue1:Nice",) and _c("give me 5 nice legs").teams == ()
    assert "Did you mean Derby County (England)?" in _ask("Derby picks")  # a first word has a capital anyway
    assert _c("Show me Derby picks").teams == ("championship:Derby County",)


def test_no_name_is_made_of_ordinary_words_only():
    cat = NM.catalog()
    clash = [w for w in cat.teams if all(x in NM._VOCAB for x in w) and " ".join(w) not in NM._WEAK]
    assert not clash
    # every league has its own names, and each reads back as that league
    for lg in SOCCER:
        for name in (NM.league_label(lg), NM.LEAGUES[lg]["label"] if lg != "epl" else "epl"):
            found = NM.read(f" 5 {name.lower()} legs ", None, (), cat)
            assert found.leagues == [lg], (name, found)


def test_every_team_the_app_lists_is_found_by_both_of_its_names():
    cat, missed = NM.catalog(), []
    from nba_edge import sportybet_names as N

    for lg in SOCCER:
        for espn, sporty in {} if lg in NM.CUPS else dict.fromkeys(N._teams(lg).values()):
            for name in (espn, sporty):
                w = NM.words(name)
                if f"{lg}:{espn}" not in cat.teams.get(w, {}):
                    missed.append((lg, name))
    # words of any request, so they need more: "Nations FC"
    assert missed == [("ghana", "Nations"), ("peru", "UTC"), ("bolivia", "The Strongest"), ("bolivia", "The Strongest")]
    assert _c("Nations FC picks").teams == ("ghana:Nations",)


# ---------------------------------------------------------------- several names, numbers and exclusions
def test_numbers_per_name():
    c = _c("Give me 3 Premier League and 2 La Liga legs")
    assert c.name_counts == (("league:epl", 3), ("league:laliga", 2)) and c.count == 5 and not c.market_counts
    c = _c("Give me 6 legs: 3 premier league, 2 bundesliga and 1 nba")
    assert dict(c.name_counts) == {"league:epl": 3, "league:bundesliga": 2, "NBA": 1} and c.sports == C.SPORTS
    c = _c("Give me 2 Arsenal and 1 Lakers picks")
    assert dict(c.name_counts) == {"team:epl:Arsenal": 2, "team:nba:LAL": 1}
    assert "add up to 5, but you asked for 6" in _ask("Give me 6 legs: 3 Premier League and 2 La Liga")
    assert "overlap" in _ask("Give me 3 Premier League and 2 football legs")
    assert "not both" in _ask("Give me 2 Premier League, 2 La Liga, 2 BTTS and 2 over 1.5 legs")
    assert "one number" in _ask("Give me 3 Premier League legs and 2 BTTS")


def test_names_can_be_left_out():
    c = _c("Give me 5 football legs except Arsenal and Chelsea")
    assert c.not_teams == ("epl:Arsenal", "epl:Chelsea") and not c.named and c.sports == ("Soccer",)
    c = _c("Give me 10 football legs, no Premier League")
    assert c.not_leagues == ("epl",) and c.count == 10 and c.leagues == ()
    c = _c("Give me 5 La Liga legs without Barcelona over 1.5")
    assert (c.leagues, c.not_teams, c.markets) == (("laliga",), ("laliga:Barcelona",), ("goals_o15",))
    assert _c("Take the Lakers out and give me 5 NBA legs").not_teams == ("nba:LAL",)


def test_a_sport_named_without_a_team_keeps_every_team():
    c = _c("Give me 5 NBA and Premier League legs")
    assert (
        c.sports == C.SPORTS
        and c.leagues == ("epl",)
        and c.named_sports == {"Soccer"}
        and "NBA: every team" in C.describe(c)
    )


def test_saved_slips_are_not_searched_by_name_and_it_says_so():
    assert "cannot be looked up by team or league yet" in _ask("Show me my saved Arsenal accumulator")
    r = P.parse("Show me my latest accumulator with Arsenal")
    assert r.ok and r.constraints.intent == "walkthrough" and any("'Arsenal' was not used" in n for n in r.notes)


def test_holidays_are_not_taken_for_teams():
    assert "today, tomorrow or the next N days" in _ask("Give me 5 Premier League legs for Boxing Day")


def test_names_are_validated_strictly():
    ok = {
        "count": 2,
        "sports": ["Soccer"],
        "leagues": ["epl"],
        "teams": ["laliga:Barcelona"],
        "matches": [["epl:Arsenal", "epl:Chelsea"]],
    }
    c = C.from_dict(ok)
    assert (
        c.leagues == ("epl",)
        and c.matches == (("epl:Arsenal", "epl:Chelsea"),)
        and c.to_dict()["matches"] == [["epl:Arsenal", "epl:Chelsea"]]
    )
    for bad, msg in [
        ({"leagues": ["nope"]}, "unknown league"),
        ({"teams": ["Arsenal"]}, "unknown team"),
        ({"teams": ["nba:XYZ"]}, "unknown team"),
        ({"matches": [["epl:Arsenal"]]}, "unknown team"),
        ({"sports": ["NBA"]}, "sport that was not requested"),
        ({"not_leagues": ["epl"]}, "both asked for and left out"),
        ({"leagues": "epl"}, "list of names"),
        ({"name_counts": [["league:laliga", 2]]}, "must also be requested"),
    ]:
        with pytest.raises(C.ConstraintError) as e:
            C.from_dict({**ok, **bad})
        assert any(msg in p for p in e.value.problems), (bad, e.value.problems)


# ---------------------------------------------------------------- the picks
def test_only_the_league_named_is_shown(db):  # noqa: F811 - the imported fixture
    before = _snapshot(db)
    full = _run(db, "Give me 10 football legs with minimum probability 60%").proposal.selected
    p = _run(db, "Give me 10 Premier League legs with minimum probability 60%").proposal
    assert list(p.selected["key"]) == list(full["key"]) and len(full)  # the seeded football is all England's
    assert {
        "check": "Teams and leagues",
        "status": "pass",
        "note": "Every selection fits the names in your request.",
    } in p.checks
    p = _run(db, "Give me 5 La Liga legs").proposal
    assert p.selected.empty and p.status == "empty"
    assert "No LaLiga (Spain) pick qualifies" in E.headline(
        p
    ) and "No other team or league was used instead" in E.headline(p)
    assert any(u.startswith("Spain - LaLiga: no upcoming match") for u in p.unmet)
    assert _snapshot(db) == before


def test_only_the_team_named_is_shown(db):  # noqa: F811
    p = _run(db, "Show me Everton predictions").proposal
    assert len(p.selected) and set(p.selected["match"]) == {"Everton vs Burnley"}
    assert set(p.excluded.loc[p.excluded["match"] != "Everton vs Burnley", "reason_code"]) <= {
        "name_not_requested",
        "sport_not_requested",
    }
    p = _run(db, "Show me Celtics and Arsenal predictions").proposal
    assert {m for m in p.selected["match"]} == {"New York Knicks @ Boston Celtics", "Arsenal vs Fulham"}
    p = _run(db, "Arsenal vs Fulham").proposal
    assert set(p.selected["match"]) == {"Arsenal vs Fulham"}
    p = _run(db, "Arsenal vs Everton").proposal
    assert p.selected.empty and any(u.startswith("Arsenal vs Everton: no upcoming match") for u in p.unmet)


def test_a_team_to_win_is_never_its_opponent(db):  # noqa: F811
    assert list(_run(db, "Celtics to win").proposal.selected["key"]) == ["nba:0022600101:pick"]
    p = _run(db, "Knicks to win").proposal
    assert p.selected.empty and "other_side" in set(p.excluded["reason_code"])
    assert any(
        u.startswith("New York Knicks: the system's pick in Boston Celtics vs New York Knicks is Boston Celtics to win")
        for u in p.unmet
    )


def test_what_kept_a_named_team_out_is_said_with_what_to_add(db):  # noqa: F811
    p = _run(db, "Show me Nuggets predictions").proposal  # 60%, under the usual 70%
    assert p.selected.empty
    said = next(u for u in p.unmet if u.startswith("Denver Nuggets: no pick reaches the 70% minimum"))
    assert "Denver Nuggets to win" in said and "Add 'at least" in said
    least = said.split("Add '")[1].split("'")[0]
    assert len(_run(db, f"Show me Nuggets predictions {least}").proposal.selected) == 1


def test_numbers_per_name_are_never_filled_from_another(db):  # noqa: F811
    p = _run(db, "Give me 1 Arsenal and 1 Lakers and 2 Bulls legs any odds with minimum probability 60%").proposal
    assert sorted(p.selected["match_key"]) == ["epl:501", "nba:0022600102", "nba:0022600104"]
    assert any(
        "Chicago Bulls (NBA) 1 of 2" in u and "No selection from another team or league was used instead" in u
        for u in p.unmet
    )


def test_left_out_names_never_appear(db):  # noqa: F811
    p = _run(db, "Give me 10 legs except Arsenal and the Celtics with minimum probability 60%").proposal
    assert len(p.selected) and not p.selected["match"].str.contains("Arsenal|Celtics").any()
    assert "name_left_out" in set(p.excluded["reason_code"])


def test_a_match_without_a_saved_prediction_yet_is_named_with_its_start(db):  # noqa: F811
    store.upsert_games(
        [
            {
                "league": "laliga",
                "game_id": "900",
                "season": 2027,
                "game_date": "2026-12-22",
                "tipoff_utc": "2026-12-22T20:00Z",
                "home_id": "1",
                "home_name": "Barcelona",
                "home_abbr": "BAR",
                "away_id": "2",
                "away_name": "Getafe",
                "away_abbr": "GET",
                "neutral": 0,
                "status": "scheduled",
                "home_score": None,
                "away_score": None,
            }
        ],
        db,
    )
    said = " ".join(_run(db, "Show me Barca predictions").proposal.unmet)
    assert (
        "Barcelona: no saved prediction yet. The match is Barcelona vs Getafe, Tue Dec 22 20:00 (Ghana time)." in said
    )
    said = " ".join(_run(db, "Give me 5 La Liga legs today").proposal.unmet)
    assert "Spain - LaLiga: no match in these dates. The next one is Barcelona vs Getafe" in said


def test_teams_of_the_stored_matches_are_known_too(db):  # noqa: F811
    with sqlite3.connect(db) as con:
        con.execute("UPDATE league_games SET home_name = 'Notlisted Rovers' WHERE game_id = '504'")
        con.execute("UPDATE league_predictions SET home_name = 'Notlisted Rovers' WHERE game_id = '504'")
    assert "I don't know 'Notlisted Rovers'" in _ask("Show me Notlisted Rovers predictions")
    assert set(_run(db, "Show me Notlisted Rovers predictions").proposal.selected["match"]) == {
        "Notlisted Rovers vs Burnley"
    }


def test_a_cup_match_counts_for_the_team_of_its_country_only():
    row = {"match_key": "ucl:1", "match": "Arsenal vs Barcelona"}
    assert (
        NM.plays("epl:Arsenal", row) and NM.plays("laliga:Barcelona", row) and not NM.plays("ecuador:Barcelona SC", row)
    )
    assert not NM.plays("epl:Everton", {"match_key": "chile:1", "match": "Everton vs Colo Colo"})
    assert NM.plays("nba:LAL", {"match_key": "nba:1", "match": "Miami Heat @ Los Angeles Lakers"})


# ---------------------------------------------------------------- questions about results
def test_accuracy_is_for_the_names_asked_about(db):  # noqa: F811
    with sqlite3.connect(db) as con:
        con.execute(
            "UPDATE league_predictions SET home_score = 2, away_score = 0, settled_at = '2026-12-18T23:00:00Z' WHERE game_id IN "
            "('501', '504')"
        )
    a = _run(db, "How accurate are football picks?").answer
    assert a.table.loc[0, "Settled"] == 2
    a = _run(db, "How accurate are Everton picks?").answer
    assert (
        a.table.loc[0, "Settled"] == 1
        and "Everton (England)" in a.title
        and list(a.table["Predictions"])[0].startswith("Football")
    )
    a = _run(db, "How accurate are La Liga picks?").answer
    assert a.table.loc[0, "Settled"] == 0 and "Spain - LaLiga" in a.title
    a = _run(db, "How accurate are Zamalek picks?").answer
    assert a.table is None and "I don't know 'Zamalek'" in a.lines[0]


def test_results_of_saved_slips_say_that_a_name_was_not_used(db):  # noqa: F811
    loaders = {"load_accumulators": lambda: [], "load_mixed": lambda: []}
    a = _run(db, "How did my Arsenal accumulators do?", saved_loaders=loaders).answer
    assert a.topic == "slips" and "'Arsenal' was not used" in a.lines[-1]
    assert "Teams and leagues:" in " ".join(E.run("help", now=NOW, db_path=db).answer.lines)


# ---------------------------------------------------------------- the page
def test_the_page_answers_for_the_team_named(_page_env):  # noqa: F811 - the imported fixture
    at = _page_run("Show me Celtics predictions")
    assert any("Team: Boston Celtics (NBA)" in m.value for m in at.markdown) and at.dataframe
    at = _page_run("Give me 5 La Liga legs")
    assert any("No LaLiga (Spain) pick qualifies" in w.value for w in at.warning)
    assert any(w.value.startswith("Spain - LaLiga: no ") for w in at.warning)
    at = _page_run("Give me 5 Zamalek legs")
    assert any("I don't know 'Zamalek' as a team or league" in w.value for w in at.warning)
