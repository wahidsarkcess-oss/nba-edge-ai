"""Every game is shown as SportyBet lists it: the home team first, NBA teams by their full names, its start in Ghana
time, and with what to search and tap. What is stored keeps "MIA @ BOS". Synthetic data: invented games, chances, odds."""

import json
import re
import time
from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from nba_edge import live, missed_games
from nba_edge import mixed_slip as M
from nba_edge import sportybet_names as N
from nba_edge.cloud import notify
from nba_edge.db import get_connection
from nba_edge.leagues import goals, messages
from nba_edge.markets import value
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.players import projections
from nba_edge.system_operator import knowledge
from nba_edge.ui import cards, glass, points_view, spotlight
from tests import nba_slate as S
from tests import test_intelligence as TI
from tests.test_accumulator import mem_store  # noqa: F401 - the saved accumulators, in memory
from tests.test_market_evidence import edb as edb  # noqa: PLC0414 - a database with NBA teams
from tests.test_sportybet_names_shown import _all, _open, _own_files, db  # noqa: F401 - db: one football match today

GAME, FINISHED = "Boston Celtics vs Los Angeles Lakers", "New York Knicks vs Miami Heat"
# fine: the badge with a team's initials ("LAL"), and in the search "Boston Celtics (BOS)" and "Lakers, BOS, Arsenal"
CODE = re.compile(r'(?<!\w)(?<!edge-badge\\">)(?<!Celtics \()(?:BOS|LAL|NYK|MIA)(?!\w|, Arsenal)')
AWAY_FIRST = re.compile(r"(?:Celtics|Lakers|Knicks|Heat|Bruins|Leafs)(?: @ | at )[A-Z]")
US_CLOCK = re.compile(r"\bET\b|Eastern|\d\d?:\d\d ?[AP]M|\(UTC\)")
NBA_LEG = f"nba:{S.NEXT}:pick"


# ---------------------------------------------------------------- names
@pytest.mark.parametrize(("stored", "sport", "shown"), [
    ("MIA @ BOS", "NBA", "Boston Celtics vs Miami Heat"), ("Miami Heat at Boston Celtics", "NBA", "Boston Celtics vs Miami Heat"),
    ("LAC @ LAL", "NBA", "Los Angeles Lakers vs LA Clippers"),
    ("Toronto Maple Leafs @ Boston Bruins", "NHL", "Boston Bruins vs Toronto Maple Leafs"),
    ("BOS @ NYR", "NHL", "NYR vs BOS"),                                        # another sport's codes: no NBA team's name
    ("Miami at Duke", "NCAAB", "Miami at Duke"), ("Boston Celtics vs Miami Heat", "NBA", "Boston Celtics vs Miami Heat"),
    ("", "NBA", ""), (None, "NBA", None)])
def test_a_game_is_written_home_team_first(stored, sport, shown):
    assert N.home_first(stored, sport) == shown


def test_the_texts_beside_it():
    assert [N.home_score(s) for s in ("98-104", "98-104 (OT)", "", None)] == ["104-98", "98-104 (OT)", "", None]
    assert [N.nba(s) for s in ("MIA", "MIA +5.5", "LAC to win", "MIA @ BOS", "Over 221.5", "OUT", None)] == [
        "Miami Heat", "Miami Heat +5.5", "LA Clippers to win", "Miami Heat @ Boston Celtics", "Over 221.5", "OUT", None]
    assert [N.nick(s) for s in ("MIA", "POR -3.5", "Boston Celtics", "Under 221.5")] == [
        "Heat", "Blazers -3.5", "Boston Celtics", "Under 221.5"]
    assert N.search("nba", GAME) == "Celtics" and N.search("nba", "Orlando Magic vs Philadelphia 76ers") == "Magic"


def test_order_and_score_change_together_and_only_in_a_row_that_says_its_sport():
    saved = {"key": "nba:1:pick", "match": "MIA @ BOS", "market": "MIA to win", "score": "98-104", "result": "98-104"}
    before = dict(saved)
    assert N.row(saved) == saved | {"match": "Miami Heat @ Boston Celtics", "market": "Miami Heat to win"}
    assert N.row(saved | {"sport": "NBA"}) == saved | {
        "sport": "NBA", "match": "Boston Celtics vs Miami Heat", "market": "Miami Heat to win", "score": "104-98",
        "result": "104-98"}
    assert saved == before
    table = N.rows(pd.DataFrame([
        {"sport": "NBA", "league": "nba", "match": "MIA @ BOS", "score": "98-104"},
        {"sport": "NBA", "league": "nba", "match": "Boston Celtics vs Miami Heat", "score": "104-98"},     # turned already
        {"sport": "NHL", "league": "nhl", "match": "Toronto Maple Leafs @ Boston Bruins", "score": "5-2"},
        {"sport": "Football", "league": "epl", "match": "Arsenal v Everton", "score": "2-1"}]))
    assert table[["match", "score"]].to_numpy().tolist() == [
        ["Boston Celtics vs Miami Heat", "104-98"], ["Boston Celtics vs Miami Heat", "104-98"],
        ["Boston Bruins vs Toronto Maple Leafs", "2-5"], ["Arsenal v Everton", "2-1"]]


def test_a_slip_still_reads_the_two_teams_from_the_stored_label():
    pool = pd.DataFrame([{"key": f"nba:1:{side}", "match_key": f"nba:{side}", "sport": "NBA", "competition": "NBA",
                          "match": "Miami Heat @ Boston Celtics", "t": pd.Timestamp("2026-12-24", tz="UTC"), "side": side,
                          "market": "x", "prob": .6, "price": 1.8} for side in ("home", "away")])
    slip, missing = M.build(list(pool["key"]), pool)
    assert not missing and set(slip["match"]) == {"Miami Heat @ Boston Celtics"}
    assert set(slip["sb_match"]) == {"Boston Celtics vs Miami Heat"}
    assert slip["sb_pick"].tolist() == ["Home (Boston Celtics)", "Away (Miami Heat)"]


# ---------------------------------------------------------------- what to search and tap
@pytest.mark.parametrize(("league", "home", "away", "side", "text"), [
    ("nba", "BOS", "MIA", "home", 'search "Celtics", then Winner (incl. overtime), then Home (Boston Celtics).'),
    ("nba", "BOS", "MIA", "away", 'search "Celtics", then Winner (incl. overtime), then Away (Miami Heat).'),
    ("laliga", "Athletic Club", "Barcelona", "home", "then 1X2, then Home (Athletic Bilbao)."),
    ("laliga", "Athletic Club", "Barcelona", "draw", "then 1X2, then Draw."),
    ("laliga", "Athletic Club", "Barcelona", "away", "then 1X2, then Away (Barcelona).")])
def test_the_steps_to_a_winner_pick(league, home, away, side, text):
    assert N.directions(league, home, away, side).startswith("On SportyBet: search ")
    assert N.directions(league, home, away, side).endswith(text)


def test_no_steps_where_sportybets_words_were_not_checked():
    assert N.directions("nhl", "Boston Bruins", "Toronto Maple Leafs", "home") == ""
    assert N.directions("nba", "BOS", "MIA", "") == N.directions("laliga", "Getafe", "Levante", "") == ""


NBA_ROW = {"prediction_id": 7, "home_team": "BOS", "away_team": "MIA", "home_win_prob": .38, "pred_home_pts": 104.2,
           "pred_away_pts": 109.7, "model_version": "v1", "uncertainty": "lean", "actual_home_pts": None}
LEAGUE_ROW = {"league": "nhl", "home_name": "Boston Bruins", "home_abbr": "BOS", "away_name": "Toronto Maple Leafs",
              "away_abbr": "TOR", "home_win_prob": .58, "pred_home_pts": 3.4, "pred_away_pts": 2.7}
FOOTBALL_ROW = {"league": "laliga", "home_name": "Getafe", "home_abbr": "GET", "away_name": "Barcelona", "away_abbr": "BAR",
                "home_win_prob": .15, "draw_prob": .2, "pred_home_pts": .7, "pred_away_pts": 2.1}


def _at(hours: float) -> str:
    return (datetime.now(UTC) + timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")


def test_the_nba_card():
    soon = cards.prediction_card(NBA_ROW | {"tipoff_utc": _at(2)})
    assert 'Boston Celtics<span class="at">vs</span>Miami Heat' in soon and "pick <b>Miami Heat</b>" in soon
    assert soon.index("Boston Celtics 38%") < soon.index('class="fav">Miami Heat 62%') and "Pred 104–110" in soon
    assert re.search(r'class="h " style="width:38.0%"></span><span class="a fav" style="width:62.0%"', soon)
    assert "then Away (Miami Heat)." in soon and kickoff_gh(_at(2)) in soon
    assert "On SportyBet" not in cards.prediction_card(NBA_ROW | {"tipoff_utc": _at(-1)})          # it has started
    over = cards.prediction_card(NBA_ROW | {"tipoff_utc": _at(2), "actual_home_pts": 98, "actual_away_pts": 104,
                                            "settled_at": "x", "correct": 1})
    assert "Final <b>98–104</b>" in over and "On SportyBet" not in over


def test_the_card_of_another_league():
    soon = cards.league_card(LEAGUE_ROW | {"tipoff_utc": _at(2)})
    assert 'Boston Bruins<span class="at">vs</span>Toronto Maple Leafs' in soon and "Pick <b>Boston Bruins</b>" in soon
    assert soon.index("Boston Bruins 58%") < soon.index("Toronto Maple Leafs 42%") and "Pred 3.4–2.7" in soon
    assert "On SportyBet" not in soon
    assert "Final <b>2–5</b>" in cards.league_card(LEAGUE_ROW | {"home_score": 2, "away_score": 5, "correct": 0})
    football = cards.league_card(FOOTBALL_ROW | {"tipoff_utc": _at(2)})
    assert football.index("Getafe 15%") < football.index("Draw 20%") < football.index("Barcelona 65%")
    assert "Pred 0.7–2.1" in football and "then 1X2, then Away (Barcelona)." in football
    assert "On SportyBet" not in cards.league_card(FOOTBALL_ROW | {"tipoff_utc": _at(-1)})


def test_the_glass_card():
    row = {"sport": "NBA", "league": "nba", "home": "Boston Celtics", "away": "Miami Heat", "pick": "Miami Heat",
           "pick_prob": .62, "p_home": .38, "pred_home": 104.2, "pred_away": 109.7, "status": "prediction",
           "start_utc": pd.Timestamp(_at(2))}
    html = glass.prediction_card_html(row)
    left, right = html.index("edge-pc-team left"), html.index("edge-pc-team right pick")
    assert left < html.index('title="Boston Celtics"') < right < html.index('title="Miami Heat"')
    assert ">104-110<" in html and "then Away (Miami Heat)." in html
    for change in ({"status": "settled"}, {"start_utc": pd.Timestamp(_at(-1))}, {"pick": None}, {"start_utc": None}):
        assert "On SportyBet" not in glass.prediction_card_html(row | change)
    draw = {**row, "sport": "Football", "league": "laliga", "home": "Getafe", "away": "Levante", "pick": "Draw"}
    assert "then 1X2, then Draw." in glass.prediction_card_html(draw)


def test_the_goals_card():
    row = {"rank": 3, "league": "laliga", "home_name": "Athletic Club", "away_name": "Barcelona", "status": "scheduled",
           "t": pd.Timestamp(_at(2)), "best": "o15", "best_prob": .834, "best_hit": None, "passes": 5, "risk": "Low"}
    for key, name in goals.MARKETS.items():
        html = cards.goal_card(row | {"best": key})
        assert f"3. {name}" in html and "Athletic Bilbao vs Barcelona" in html and ">83%<" in html
        assert "On SportyBet: search" in html and "None" not in html and "Spain - LaLiga" in html
    for change, chip in (({"t": pd.Timestamp(_at(-1))}, "Started"), ({"best_hit": 1}, "Won"), ({"best_hit": 0}, "Lost"),
                         ({"status": "postponed"}, "postponed")):
        html = cards.goal_card(row | change)
        assert f">{chip}</span>" in html and "On SportyBet" not in html


# ---------------------------------------------------------------- the pages
@pytest.fixture
def slate(edb):
    for tz in (S.ET, UTC):                                 # let a midnight pass, so that "today" stays the same day
        now = pd.Timestamp.now(tz=tz)
        left = (now.normalize() + pd.DateOffset(days=1) - now).total_seconds()
        if left < 90:
            time.sleep(left + 1)
    return {**S.fill(edb), "db": edb}


def _visit(page, **session):
    if page != "dashboard":
        return _open(page, **session)
    at = _open("terminal_overview").switch_page("app_pages/dashboard.py").run()            # it links to other pages
    assert not at.exception, at.exception
    return at


def _stored(path) -> str:
    with get_connection(path) as c:
        return repr([tuple(r) for t in ("fixtures", "predictions", "market_predictions", "league_games", "sharp_quotes",
                                        "league_predictions") for r in c.execute(f"SELECT * FROM {t} ORDER BY game_id")])


@pytest.mark.parametrize(("page", "session", "says"), [
    ("daily_games", {"dg_date": "day"}, ["Celtics–Lakers", "113–108", "Boston Celtics 62% → <b>47%", "New Absence (Celtics)",
                                         "Los Angeles Lakers +5.5", "{tip} (Ghana time)"]),
    ("edge_today", {}, ["**Los Angeles Lakers +5.5** · " + GAME, "{tip} (Ghana time)", ",Los Angeles Lakers,D,2.15"]),
    ("today", {}, ["{tip} (Ghana time)", "On SportyBet: search"]),
    ("match_centre", {"mc_day": "day"}, [f"**{GAME}**", "{tip} (Ghana time)", "Boston Celtics by",
                                         "Prediction recorded {made} (Ghana time)"]),
    ("price_check", {"pc_sport": "NBA"}, [GAME + " · {tip}", "On SportyBet: search"]),
    ("best_markets", {}, [GAME, "{tip} (Ghana time)", "On SportyBet: search &quot;Celtics&quot;."]),
    ("accumulator", {"acc_min": .5, "acc_by_name": True}, ["{tip} · " + GAME]),
    ("mixed_slip", {"acc_legs": [NBA_LEG]}, [GAME, "{tip}"]),
    ("terminal_accumulators", {"term_acc_min": .5}, [GAME, "{tip}"]),
    ("terminal_predictions", {"term_pr_view": "Table"}, ["{tip}," + GAME, ",113-108,"]),
    ("terminal_predictions", {"term_pr_view": "Table", "term_pr_days": "Yesterday"}, [FINISHED, ",104-107,", ",95-101,"]),
    ("terminal_overview", {"term_overview_tab": "Fixtures"}, [GAME, "On SportyBet: search"]),
    ("terminal_markets", {"term_markets_tab": "Prices and value"}, [GAME, "{tip}"]),
    ("terminal_markets", {"term_markets_tab": "Closing-line movement"}, [GAME + " · {tip} (Ghana time)"]),
    ("dashboard", {}, [GAME, "{tip} (Ghana time)", "Value: Lakers @ 2.15"]),
    ("search", {"search_q": "celtics"}, ["Boston Celtics", "On SportyBet: search"]),
    ("prediction_tracker", {}, ["Pred 113–108", "Final <b>95–101</b>", "{tip} (Ghana time)"]),
    ("prediction_tracker", {"tr_layout": "Table"}, ["Boston Celtics,Los Angeles Lakers,0.62", "{made}"]),
    ("roi_clv", {}, [FINISHED, "Miami Heat <span class"]), ("roi_clv", {"roi_layout": "Table"}, [FINISHED]),
    ("performance_ledger", {}, ["New York Knicks,Miami Heat"]), ("market_backtesting", {}, ["New York Knicks,Miami Heat"]),
    ("performance_monitoring", {}, ["Miami Heat"]), ("totals_spreads", {"ts_status": "All"}, [GAME, FINISHED, "{priced}"]),
    ("market_evidence", {}, [GAME, FINISHED, "Miami Heat won 101-95", "{made}"]),
    ("data_collection", {}, [GAME, "{tip}", "{priced}"]),
    ("market_intelligence", {"mi_date": "day"}, [GAME + ",{tip},scheduled,4,4,{priced}"]), ("market_movement", {}, [GAME, "{priced}"]),
    ("markets_dashboard", {"mk_date": "day"}, [GAME + ",{tip}", ",{priced},24,0"]),
    ("model_vs_market", {}, [GAME, "{made}", "{priced}"]),
    ("odds_explorer", {}, [GAME, "Tip-off {tip} (Ghana time)", ",A,{priced},complete,", ",{priced},A,home,"]),
    ("ev_explorer", {}, [GAME, "tip-off {tip} (Ghana time)", "Prediction made {made}", "**{priced} (Ghana time)**"]),
    ("value_board", {}, [GAME, "{tip}", ",{priced},1.9,"]),
    ("leagues", {"lg_league": "nhl"}, ['Boston Bruins<span class=\\"at\\">vs</span>Toronto Maple Leafs', "{tip}"])])
def test_a_page_shows_the_evening_as_sportybet_does(slate, mem_store, page, session, says):  # noqa: F811
    before = _stored(slate["db"])
    shown = _all(_visit(page, **{k: slate["day"] if v == "day" else v for k, v in session.items()}))
    for k in ("tip", "made", "priced"):
        says = [x.replace(f"{{{k}}}", kickoff_gh(slate[k])) for x in says]
    assert [x for x in says if x not in shown and x.replace("<b>", "\\u003cb\\u003e") not in shown] == []
    for wrong in (CODE, AWAY_FIRST) if page == "markets_dashboard" else (CODE, AWAY_FIRST, US_CLOCK):
        found = wrong.search(shown)
        assert not found, shown[max(0, found.start() - 150):found.end() + 50]
    assert _stored(slate["db"]) == before


def test_the_public_record_home_team_first(db_path, monkeypatch, tmp_path):
    TI._fixture(db_path, "G1", home="BOS", away="LAL", hs=98, as_=104)
    TI._prediction(db_path, "G1", p_home=.3, margin=-6.0)
    TI._quotes(db_path, "G1", captured="2026-12-05T14:00:00Z")                            # before the prediction
    TI._market_total(db_path, "G1", 209.0, "under", 214.5)
    TI.MS.settle_markets(db_path, TI.NOW)
    at = TI._app(monkeypatch, tmp_path).switch_page("app_pages/performance_record.py").run()
    assert not at.exception, at.exception
    [table] = [d.value for d in at.dataframe if "Final" in d.value]
    assert set(table["Game"]) == {GAME} and set(table["Final"]) == {"98-104"}
    assert set(table["Pick"]) == {"Los Angeles Lakers to win", "Los Angeles Lakers +5.5", "Under 214.5"}


def test_live_scores_home_team_first(db_path, monkeypatch):
    table = pd.DataFrame([{"Game": "MIA @ BOS", "Score": "50-61", "Clock": "Q3 4:10", "Home win": .8,
                           "Expected final": "101-114", "Expected total": 215.0, "total_sd": 9.0}])
    monkeypatch.setattr(live, "nba_in_play", lambda *a, **k: True)
    monkeypatch.setattr(live, "leagues_in_play", lambda *a, **k: [])
    monkeypatch.setattr(live, "fetch_nba", lambda **k: table)
    monkeypatch.setattr(live, "nba_table", lambda *a: table)
    at = _open("live")
    row = at.dataframe[0].value.iloc[0]
    assert (row["Game"], row["Score"], row["Expected final"]) == ("Boston Celtics vs Miami Heat", "61-50", "114-101")
    assert at.selectbox(key="live_nba_game").value == "Boston Celtics vs Miami Heat"


def test_expected_points_home_team_first(db_path, monkeypatch):
    teams = {"home_team": "BOS", "away_team": "MIA"}
    games = pd.DataFrame([{**teams, "t": pd.Timestamp("2026-12-23T00:30Z"), "home_pts": 114.0, "away_pts": 105.0,
                           "total": 219.0, "sd_total": 14.0}])
    players = pd.DataFrame([{**teams, "home": h, "player_name": n, "projection": 20.0, "season_avg": 21.0, "exp_min": 33.0,
                             "opp_factor": 1.0, "status": ""} for h, n in ((1, "Home Player"), (0, "Away Player"))])
    monkeypatch.setattr(points_view.P, "upcoming", lambda **k: games)
    monkeypatch.setattr(projections, "upcoming", lambda **k: players)
    at = AppTest.from_string("from nba_edge.ui.points_view import points_view\npoints_view()", default_timeout=60).run()
    assert at.dataframe[0].value.loc[0, ["Tip-off (Ghana)", "Game"]].tolist() == [
        "Wed Dec 23 0:30", "Boston Celtics vs Miami Heat"]
    assert dict(zip(at.dataframe[1].value["Player"], at.dataframe[1].value["Team"])) == {
        "Home Player": "Boston Celtics", "Away Player": "Miami Heat"}


def test_tonight_names_the_game_under_the_pick():
    pick = {"pick": "MIA", "opp": "BOS", "pick_home": False, "prob": .62, "tip": "Wed Dec 23 0:30", "total": None,
            "margin": 5.1, "confidence": "lean", "lineup_complete": True, "value": .07, "value_team": "MIA",
            "value_odds": 2.15, "spotlight": "Most confident"}
    html = spotlight.html_for({"record": None, "form": [], "day": date(2026, 12, 22), "picks": [pick, pick]})
    assert html.count(">Miami Heat</div>") == 2 and html.count(">Boston Celtics vs Miami Heat</div>") == 2
    assert "Wed Dec 23 0:30 (Ghana time)" in html and html.count("Heat @ 2.15") == 2 and "Miami Heat @" not in html


@pytest.mark.parametrize(("page", "pick", "chance"), [("goals_screener", "Best selection", "Estimate"),
                                                      ("terminal_accumulators", "Selection", "Chance")])
def test_pick_and_chance_stand_beside_the_match_on_a_phone(db, page, pick, chance):  # noqa: F811
    [table] = [d for d in _open(page).dataframe if pick in d.value]
    assert list(table.value.columns)[:3] == ["Match", pick, chance]
    columns = json.loads(table.proto.columns)
    assert sum(columns[c]["width"] for c in ("Match", pick, chance)) <= 345               # an iPhone shows about 358
    assert table.proto.row_height > 64                              # from here on Streamlit wraps a long name in its cell


def test_the_top_ten_on_today_is_cards(db):  # noqa: F811 - the imported fixture
    at = _open("today")
    assert not at.dataframe
    first = next(h.proto.body for h in at.get("html") if "Screens passed" in h.proto.body)
    assert '<div class="edge-teams">1. ' in first and "On SportyBet: search" in first


# ---------------------------------------------------------------- phone messages and the AI operator
def test_messages_about_other_things_than_the_daily_picks(slate):
    row = {"pick": "MIA +5.5", "bookmaker": "sportybet", "price": 2.2, "home_team": "BOS", "away_team": "MIA",
           "tipoff_utc": "2026-12-23T00:30:00Z", "sharp_fair_odds": 2.0, "edge": .1, "model_agrees": True}
    assert value.alert_message([row]).startswith("**Miami Heat +5.5** at Sportybet 2.20  \nBoston Celtics vs Miami Heat · "
                                                 "Wed 00:30 Ghana time  \nPinnacle fair 2.00")
    assert messages._game(LEAGUE_ROW) == "Boston Bruins vs Toronto Maple Leafs"
    assert messages._score(LEAGUE_ROW, "nhl") == ", pred 3.4-2.7"
    with get_connection(slate["db"]) as c:
        c.execute("INSERT INTO fixtures SELECT * FROM fixtures WHERE 0")
        c.execute("CREATE TEMP TABLE f AS SELECT * FROM fixtures WHERE game_id = ?", (S.OVER,))
        c.execute("UPDATE f SET game_id = 'missed', status = 'final'")
        c.execute("INSERT INTO fixtures SELECT * FROM f")
    assert f": {FINISHED}. These games started" in missed_games.gap_alert(slate["db"])[1]
    assert knowledge._final_score({"match_key": f"nba:{S.OVER}", "key": f"nba:{S.OVER}:pick"}, slate["db"]) == (
        "New York Knicks 95-101 Miami Heat")


def test_a_busy_night_still_fits_the_picks_message(slate):
    """ntfy sends a text over 4,096 bytes as a file: the names may not make a game's part much longer than its codes did."""
    _, body = notify.predictions_message("2000-01-01T00:00:00Z", slate["db"])
    game = next(part for part in body.split("\n\n") if part.startswith(f"**{GAME}**"))
    assert f"\n{slate['tip']:%a %H:%M} Ghana time  \n" in game and "Predicted score: Celtics 113 – 108 Lakers" in game
    assert "**Boston Celtics to win** · 62% likely" in game and "Value price: Los Angeles Lakers to win at 2.15" in game
    assert len(game.encode()) < 460 and not CODE.search(body)
