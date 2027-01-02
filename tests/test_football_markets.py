"""The other football markets of a match (nba_edge.football_markets): the chances, the results, and the pages that show them.
Invented matches and chances only."""

import html
import re
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from nba_edge import accumulator as A
from nba_edge import code_markets as B
from nba_edge import football_coverage as C
from nba_edge import football_markets as F
from nba_edge import linked_legs as L
from nba_edge import mixed_slip as M
from nba_edge import slip_live, slip_losses
from nba_edge.booking import workflow as W
from nba_edge.db import get_connection, init_db
from nba_edge.leagues import store
from nba_edge.ui import slip
from tests.test_booking_codes import provider  # noqa: F401 - the stand-in provider, never the real one
from tests.test_booking_page import _open, fixtures  # noqa: F401
from tests.test_mixed_slip_page import SOON

ROOT = Path(__file__).resolve().parent.parent
SHOWN = {"home": .50, "draw": .25, "away": .25, "o05": .92, "o15": .75, "o25": .52, "u35": .72, "u45": .86, "u55": .94, "btts": .53}
H1 = .71
KICK = pd.Timestamp("2030-01-05T20:00:00Z")
KEY = "epl:9"


def _grid():
    g = F.grid(1.6, 1.1, SHOWN)
    assert g is not None
    return g


def _pool(key=KEY, match="Arsenal vs Everton", shown=None, t=KICK) -> pd.DataFrame:
    rows = [{"key": f"{key}:{side}", "match_key": key, "sport": "Soccer", "competition": "Premier League", "match": match, "t": t,
             "market": side, "side": side, "prob": p, "price": np.nan, "source": "model", "neutral": False}
            for side, p in ((shown or SHOWN) | {"h1o05": H1}).items()]
    return pd.DataFrame(rows)


@pytest.fixture
def db(tmp_path):
    """Two matches with a saved result prediction."""
    path = tmp_path / "test.db"
    init_db(path)
    with get_connection(path) as con:
        con.executemany("INSERT INTO league_predictions(league, game_id, created_at, model_version, game_date, home_id, away_id, home_win_prob, "
                        "pred_margin, pred_total, pred_home_pts, pred_away_pts, draw_prob) VALUES ('epl', ?, '2030-01-04', 'v', '2030-01-05', "
                        "'1', '2', .5, .5, 2.7, 1.6, 1.1, .25)", [("9",), ("10",)])
    return path


# ---------------------------------------------------------------- the list of markets
def test_every_code_is_one_of_a_kind_and_can_be_kept_on_the_device():
    assert len(F.ALL) == len({m.code for m in F.ALL}) and set(F.FAILED) < {m.code for m in F.ALL}
    assert not set(F.MARKETS) & (set(L.LINKABLE) | {"h1o05", "pick", "points"} | set(F.FAILED))          # none replaces a pick of the list
    for code, m in F.MARKETS.items():
        assert slip._LEG.fullmatch(f"{KEY}:{code}@0") and m.group in F.GROUPS and m.name and m.pick and m.label
        assert A.points_line(code) is None


USERS_LIST = """1X2 (Home / Draw / Away)|Double Chance (1X, X2, 12)|Draw No Bet|1X2 – Never Down|Winning Margin|Match Winner|To Qualify|Half Time Result
Full Time Result|Half Time / Full Time|1st Half 1X2|2nd Half 1X2|Over/Under Goals|Home Team Over/Under Goals|Away Team Over/Under Goals
Both Teams to Score (GG/NG)|Both Teams to Score 2+|1st Half Over/Under Goals|2nd Half Over/Under Goals|1st Half GG/NG|2nd Half GG/NG
Exact Total Goals|Correct Score|Half Time Correct Score|Winning Team and Over/Under|Double Chance and Over/Under|Double Chance and GG/NG|Next Goal
Last Goal|First Goal|No Goal|2+ Goals Streak|3+ Goals Streak|Total Match Corners Over/Under|Home Team Corners Over/Under
Away Team Corners Over/Under|1st Half Total Corners Over/Under|2nd Half Total Corners Over/Under|1st Half Home Team Corners Over/Under
1st Half Away Team Corners Over/Under|2nd Half Home Team Corners Over/Under|2nd Half Away Team Corners Over/Under|First Corner|Last Corner
Race to 3 Corners|Race to 5 Corners|Race to 7 Corners|Race to 9 Corners|Corner Handicap|Exact Corner Count|Total Yellow Cards Over/Under
Total Red Cards Over/Under|Home Team Cards|Away Team Cards|First Card|Last Card|Player to Receive a Card|Red Card in Match|1st Half Cards
2nd Half Cards|Card Handicap|Total Shots Over/Under|Home Team Shots|Away Team Shots|Total Shots on Target|Home Team Shots on Target
Away Team Shots on Target|Player Shots|Player Shots on Target|Player Shots on Target in 1st Half|Player Shots on Target in 2nd Half
Player Shots on Target Each Half|Anytime Goalscorer|First Goalscorer|Last Goalscorer|Player to Score in 1st Half|Player to Score in 2nd Half
Player to Score in Both Halves|Player to Score or Assist|Player to Score and Assist|Player Assists|Player Passes|Player Total Attempted Passes
Player Tackles|Player Fouls|Player Offsides|Player Saves|Player Steals|Player to Be Carded|First Player Booked|Player to Score a Header
Player to Score with Right Foot|Player to Score with Left Foot|Player to Score a Free Kick|Player to Score in First 10 Minutes
Goal in First 10 Minutes|Goal in First 15 Minutes|Goal in First 30 Minutes|Goal in Last 15 Minutes|Goal in Both Halves|Goal in Each Half
When Will the First Goal Be Scored?|When Will the Nth Goal Be Scored?|Over/Under Goals in Specific Time Intervals
Team to Score in Specific Time Intervals|Asian Handicap|European Handicap|Home Team Handicap|Away Team Handicap|1st Half Handicap
2nd Half Handicap|Goals Handicap|Own Goal|Penalty Awarded|Penalty Scored|Both Teams to Receive Cards|Team to Keep a Clean Sheet
Team to Score First|Team to Score Last|Team to Win Either Half|Team to Win Both Halves|Winning Method"""


def test_the_coverage_answers_every_market_that_was_asked_for():
    rows = [r for group in C.by_group().values() for r in group]
    assert {r.name for r in rows} == set(re.split(r"[|\n]", USERS_LIST)) and len(C.by_group()) == 9
    assert all(r.state in C.ICON and r.note for r in rows)
    assert all(r.note.startswith("Left out") == (r.state == C.NOT) for r in rows)


# ---------------------------------------------------------------- the chances
def test_the_scores_say_what_the_app_already_shows():
    g = _grid()
    h, a = np.indices(g.shape)
    where = {"home": h > a, "draw": h == a, "away": h < a, "o05": h + a > 0, "o15": h + a > 1, "o25": h + a > 2, "u35": h + a < 4,
             "u45": h + a < 5, "u55": h + a < 6, "btts": (h > 0) & (a > 0)}
    assert g.sum() == pytest.approx(1) and {k: g[w].sum() for k, w in where.items()} == pytest.approx(SHOWN, abs=.003)


def test_a_first_half_goal_is_as_likely_as_the_app_shows():
    p = F.by_half(_grid(), F.first_half_share(_grid(), H1))
    a, b, _, _ = np.indices(p.shape)
    assert p.sum() == pytest.approx(1) and p[a + b > 0].sum() == pytest.approx(H1, abs=.003)
    assert F.first_half_share(_grid(), None) == F.first_half_share(_grid(), np.nan) == F.SHARE
    assert F.first_half_share(_grid(), .99) == pytest.approx(F.SHARE_RANGE[1], abs=1e-6)                      # never out of its range


@pytest.mark.parametrize("change", [{"home": None}, {"draw": np.nan}, {"btts": "?"}, {"home": .80}, {"away": 0.0, "home": .75}, {"o05": .55, "btts": .53}])
def test_without_numbers_that_fit_together_there_is_nothing(change):
    assert F.grid(1.6, 1.1, SHOWN | change) is None
    assert F.grid(1.6, 1.1, {k: v for k, v in SHOWN.items() if k not in change}) is None


@pytest.mark.parametrize("goals", [(None, 1.1), (np.nan, 1.1), (np.inf, 1.0), ("x", 1)])
def test_unreadable_expected_goals_give_nothing(goals):
    assert F.grid(*goals, SHOWN) is None


def test_what_belongs_together_adds_up():
    c = {k: w for k, (w, _) in F.chances(_grid(), H1).items()}
    back = {k: b for k, (_, b) in F.chances(_grid(), H1).items()}
    assert set(c) == set(F.MARKETS)
    for one, other in (("nobtts", None), ("gg2", "nogg2"), ("h1gg", "h1ng"), ("h2o15", "h2u15"), ("both-halves", "not-both-halves")):
        assert c[one] + (c[other] if other else SHOWN["btts"]) == pytest.approx(1, abs=.003)
    assert sum(c[f"goals-{n}"] for n in range(7)) == pytest.approx(1)
    assert sum(v for k, v in c.items() if k.startswith("htft-")) == pytest.approx(1)
    assert sum(c[f"by{n}-home"] for n in (1, 2, 3)) == pytest.approx(SHOWN["home"], abs=.003)
    assert c["dnb-home"] == pytest.approx(SHOWN["home"], abs=.003) and back["dnb-home"] == pytest.approx(SHOWN["draw"], abs=.003)
    assert c["eh01-1"] == c["ah-home-m1.5"] == pytest.approx(c["by2-home"] + c["by3-home"])                    # a win by 2 or more
    assert c["ah-home-m1"] == pytest.approx(c["eh01-1"]) and back["ah-home-m1"] == pytest.approx(c["by1-home"])
    assert c["home-o25"] + c["home-u25"] == pytest.approx(SHOWN["home"], abs=.003) and c["home-o25"] < SHOWN["home"]
    assert sum(1 for v in back.values() if v) == sum(1 for m in F.MARKETS.values() if m.back)


def test_what_failed_the_test_on_past_matches_is_not_offered():
    assert not set(F.FAILED) & set(F.chances(_grid(), H1)) and set(F.FAILED) < set(F.chances(_grid(), H1, every=True))
    assert not any(map(F.known, F.FAILED)) and not any(map(F.can_link, F.FAILED))


# ---------------------------------------------------------------- results
@pytest.mark.parametrize(("side", "score", "first", "said"), [
    ("dnb-home", (2, 1), None, "won"), ("dnb-home", (1, 1), None, "void"), ("dnb-away", (2, 1), None, "lost"),
    ("by1-home", (2, 1), None, "won"), ("by3-away", (0, 5), None, "won"), ("by2-away", (0, 3), None, "lost"),
    ("u05", (0, 0), None, "won"), ("o35", (2, 2), None, "won"), ("u25", (2, 1), None, "lost"), ("nobtts", (3, 0), None, "won"),
    ("gg2", (2, 2), None, "won"), ("gg2", (2, 1), None, "lost"), ("goals-6", (5, 2), None, "won"), ("goals-3", (2, 1), None, "won"),
    ("team-home-o15", (2, 0), None, "won"), ("team-away-u25", (0, 3), None, "lost"), ("clean-home", (1, 0), None, "won"), ("clean-away", (1, 0), None, "lost"),
    ("ah-home-m1", (2, 1), None, "void"), ("ah-home-m1", (3, 1), None, "won"), ("ah-away-p1.5", (2, 1), None, "won"), ("ah-away-p1.5", (3, 1), None, "lost"),
    ("eh01-x", (2, 1), None, "won"), ("eh01-1", (2, 1), None, "lost"), ("eh20-2", (0, 3), None, "won"), ("eh20-x", (0, 2), None, "won"),
    ("home-o25", (2, 1), None, "won"), ("1x-u15", (0, 0), None, "won"), ("12-ng", (0, 0), None, "lost"), ("x2-gg", (1, 1), None, "won"),
    ("score-2-1", (2, 1), None, "won"), ("score-2-1", (1, 2), None, "lost"),
    ("h1-draw", (2, 1), (1, 1), "won"), ("h2-home", (2, 1), (1, 1), "won"), ("h1o25", (3, 1), (2, 1), "won"), ("h2u05", (2, 1), (2, 1), "won"),
    ("h1gg", (1, 1), (1, 0), "lost"), ("h2gg", (3, 1), (1, 0), "won"), ("htft-x1", (1, 0), (0, 0), "won"), ("htft-21", (2, 1), (0, 1), "won"),
    ("both-halves", (2, 0), (1, 0), "won"), ("not-both-halves", (2, 0), (0, 0), "won"), ("either-away", (2, 1), (2, 0), "won"),
    ("both-home", (2, 0), (1, 0), "won"), ("both-home", (2, 0), (2, 0), "lost"), ("htscore-1-0", (2, 2), (1, 0), "won"),
    ("h1ah-home-p0", (1, 0), (0, 0), "void"), ("h2ah-away-p1", (1, 0), (0, 0), "void"), ("h2ah-away-p0.5", (1, 0), (1, 0), "won"),
    ("h1-home", (2, 1), None, "pending"), ("h1-home", (2, 1), (None, None), "pending"), ("htft-11", (2, 1), (np.nan, 0), "pending"),
    ("h1-home", (0, 0), (1, 0), "pending")])                                                                   # more at half-time than at the end
def test_the_result_of_a_pick(side, score, first, said):
    assert F.result(side, *map(float, score), first) == said


@pytest.mark.parametrize(("side", "score", "first", "half_over", "said"), [
    ("score-2-1", (1, 1), None, False, ("lost", True)), ("score-2-1", (3, 1), None, False, ("lost", False)),
    ("team-home-o15", (2, 0), None, False, ("won", False)), ("nobtts", (1, 1), None, True, ("lost", False)),
    ("h1-home", (1, 0), (1, 0), False, ("won", True)), ("h1-home", (1, 3), (1, 0), True, ("won", False)),
    ("both-home", (1, 1), (0, 0), True, ("lost", False)), ("htft-11", (1, 1), (1, 0), True, ("lost", True)),
    ("ah-home-m1", (1, 0), None, True, ("void", True)), ("h1o25", (1, 0), None, True, ("pending", True))])
def test_a_pick_during_the_match(side, score, first, half_over, said):
    assert F.now(side, *map(float, score), first, half_over) == said


@pytest.mark.parametrize(("side", "first", "said"), [
    ("h1-home", (0, 4), "lost"), ("h1-away", (5, 0), "lost"), ("h1-home", (4, 0), "won"), ("h1-draw", (4, 0), "lost"),
    ("h1ah-home-p0", (0, 4), "lost"), ("h1ah-away-p0", (4, 0), "lost"), ("htft-11", (0, 5), "lost"), ("both-home", (0, 4), "lost"),
    ("h1ah-home-p0", (0, 11), "lost"), ("h1ah-home-p0", (11, 0), "won")])                          # here only the stake can still come back
def test_in_the_first_half_many_goals_can_still_change_a_pick(side, first, said):
    """Four goals or more of one team before half-time are rare, but until then nothing is decided."""
    assert F.now(side, *map(float, first), tuple(map(float, first)), False) == (said, True)
    game = _live(*map(float, first), tuple(map(float, first)), False)
    state = slip_live.judge({"key": f"{KEY}:{side}", "side": side, "match": "Arsenal vs Everton"}, game)[0]
    assert state == (slip_live.WINNING if said == "won" else slip_live.BEHIND)


def test_a_pick_is_called_decided_in_the_first_half_only_if_no_goals_can_change_it():
    """Every market of the halves, from 0-0 to 5-5, with every way in which up to eight more goals can fall. Eight are enough to turn each
    of them: six for the lead at half-time after 0-5 and two for another result at the end."""
    more = [x for x in np.ndindex(9, 9, 9, 9) if sum(x) <= 8]
    decided = 0
    for side in (c for c, m in F.MARKETS.items() if m.half):
        for home, away in np.ndindex(6, 6):
            at, can_change = F.now(side, home, away, (home, away), False)
            ends = {F.result(side, home + x + v, away + y + w, (home + x, away + y)) for x, y, v, w in more}
            assert at == F.result(side, home, away, (home, away)) and can_change == (ends != {at}), (side, home, away)
            decided += not can_change
    assert decided > 100


def _live(home, away, first, half_over, live=True):
    return {"status": "live" if live else "final", "live": live, "home": home, "away": away, "after_90": (home, away), "extra": False,
            "half_over": half_over, "first_half": None if first is None else sum(first), "first_half_by_side": first}


@pytest.mark.parametrize(("side", "game", "state"), [
    ("score-1-0", _live(1., 0., (1., 0.), False), slip_live.WINNING), ("score-0-0", _live(1., 0., (1., 0.), False), slip_live.LOST),
    ("team-home-o05", _live(1., 0., None, True), slip_live.WON), ("h1-draw", _live(1., 0., None, True), slip_live.UNKNOWN),
    ("dnb-home", _live(1., 1., (1., 1.), True), slip_live.BEHIND), ("dnb-home", _live(1., 1., (1., 1.), True, live=False), slip_live.VOID),
    ("h2-away", _live(1., 2., (1., 0.), True, live=False), slip_live.WON), ("h2-away", _live(1., 2., None, True, live=False), slip_live.UNKNOWN)])
def test_live_slips_follow_these_picks(side, game, state):
    got, note = slip_live.judge({"key": f"{KEY}:{side}", "side": side, "match": "Arsenal vs Everton"}, game)
    assert got == state and (note or not game["live"])


def test_the_board_gives_the_first_half_of_each_team():
    comp = {"competitors": [{"homeAway": "home", "team": {"id": "1"}, "score": "2"}, {"homeAway": "away", "team": {"id": "2"}, "score": "1"}],
            "status": {"period": 2, "type": {"name": "STATUS_SECOND_HALF", "state": "in"}},
            "details": [{"scoringPlay": True, "team": {"id": i}, "clock": {"value": at}} for i, at in (("1", 600), ("2", 2700), ("1", 3000))]}
    _, game = slip_live.read_event("epl", {"id": "9", "competitions": [comp]})
    assert game["first_half_by_side"] == (1, 1) and game["first_half"] == 2
    comp["details"].pop()                                                                       # a goal is missing from the list
    assert slip_live.read_event("epl", {"id": "9", "competitions": [comp]})[1]["first_half_by_side"] is None


def test_saved_slips_are_graded_from_the_stored_scores(tmp_path):
    path = tmp_path / "g.db"
    init_db(path)
    game = {"league": "epl", "season": 2030, "game_date": "2030-01-05", "tipoff_utc": "2030-01-05T20:00Z", "home_id": "1", "home_name": "Arsenal",
            "home_abbr": "ARS", "away_id": "2", "away_name": "Everton", "away_abbr": "EVE", "neutral": 0, "status": "final", "home_score": 2, "away_score": 1}
    store.upsert_games([game | {"game_id": "9"}, game | {"game_id": "10"}, game | {"game_id": "11", "status": "final_et"}], path)
    with get_connection(path) as con:
        con.execute("INSERT INTO league_halftime VALUES ('epl', '9', 0, 1, 'now')")

    def status(gid, side):
        leg = {"key": f"epl:{gid}:{side}", "match_key": f"epl:{gid}", "side": side}
        return A.grade([{"legs": [leg]}], path)[0]["status"]
    assert [status("9", s) for s in ("score-2-1", "htft-21", "h1-home", "ah-home-m1")] == ["won", "won", "lost", "void"]
    assert [status("10", s) for s in ("score-2-1", "htft-21")] == ["won", "pending"]             # no half-time score yet
    assert status("11", "score-2-1") == "void" and status("9", "no-such-market") == "void"
    assert status("9", "o15") == "won" and status("9", "h1o05") == "won" and status("10", "h1o05") == "pending"      # as before


# ---------------------------------------------------------------- the picks of a match
def test_the_picks_of_a_match_have_the_shape_of_the_pool(db):
    rows = F.picks([KEY], _pool(), db)
    assert list(rows) == A.COLS and set(rows["side"]) == set(F.MARKETS) and rows["key"].is_unique
    assert rows["price"].isna().all() and rows["prob"].between(0, 1).all() and rows["source"].eq(F.SOURCE).all()
    assert not rows["market"].str.contains("[{}]").any() and {"Arsenal to keep a clean sheet", "Correct score 2-1"} <= set(rows["market"])
    dnb = rows.set_index("side").loc["dnb-home"]
    assert dnb["prob"] == pytest.approx(SHOWN["home"] / (1 - SHOWN["draw"]), abs=.005) and "stake back" in dnb["market"]


def test_a_match_without_a_result_prediction_or_goals_has_none(db):
    assert F.picks(["epl:77"], _pool("epl:77"), db).empty and F.picks([KEY], _pool().head(0), db).empty
    assert F.picks([KEY], _pool()[lambda x: x["side"] != "home"], db).empty and F.picks([KEY], _pool(), db.parent / "none.db").empty
    late = _pool("epl:10", t=KICK - pd.Timedelta(hours=1))
    only_goals = _pool("epl:11")[lambda x: ~x["side"].isin(["home", "draw", "away"])]
    assert F.matches(pd.concat([_pool(), late, only_goals]))["match_key"].tolist() == ["epl:10", KEY] and F.matches(_pool().head(0)).empty


def test_the_pool_changes_only_for_picked_ones(db):
    pool = _pool()
    before = pool.copy(deep=True)
    assert F.with_picked(pool, [], db) is pool and F.with_picked(pool, [f"{KEY}:home", "nba:1:pick", None, "x"], db) is pool
    assert F.with_picked(pool, ["epl:77:score-1-0"], db) is pool                                 # a match that is over or unknown
    got = F.with_picked(pool, [f"{KEY}:score-1-0", f"{KEY}:home", f"{KEY}:h1-draw", f"{KEY}:score-1-0"], db)
    pd.testing.assert_frame_equal(got.head(len(pool)), pool)
    pd.testing.assert_frame_equal(pool, before)
    assert sorted(got["side"].tail(2)) == ["h1-draw", "score-1-0"] and len(got) == len(pool) + 2 and got["neutral"].dtype == bool


def test_the_list_of_picks_itself_has_none_of_them():
    from nba_edge.leagues.goals import EXTRA, MARKETS
    assert not set(F.MARKETS) & {*EXTRA, *MARKETS} and not set(F.MARKETS) & set(M.SOCCER_MARKETS)


# ---------------------------------------------------------------- on a slip
def _two(db, *sides):
    pool = F.with_picked(_pool(), [f"{KEY}:{s}" for s in sides], db).set_index("key", drop=False)
    return pool.loc[[f"{KEY}:{s}" for s in sides]].reset_index(drop=True)


def test_two_picks_of_one_match_are_linked_and_not_multiplied(db):
    legs = _two(db, "home", "team-home-o15")
    c = A.combine(legs, lambda k: _grid())
    assert c["linked"] and c["prob"] > 1.2 * legs["prob"].prod() and c["prob"] <= legs["prob"].min()
    assert A.combine(_two(db, "score-0-0", "home"), lambda k: _grid())["prob"] == 0              # they rule each other out


@pytest.mark.parametrize("side", ["h1-home", "dnb-home", "ah-home-m1", "htft-11"])
def test_halves_and_stakes_that_come_back_stay_one_per_match(db, side):
    assert not L.can_link("Soccer", side)
    with pytest.raises(ValueError, match="one leg per match"):
        A.combine(_two(db, "home", side), lambda k: _grid())


def test_my_slips_names_the_market_and_says_that_the_name_is_not_checked(db):
    key = f"{KEY}:score-2-1"
    legs, missing = M.build([key], F.with_picked(_pool(), [key], db))
    r = legs.iloc[0]
    assert not missing and r["supported"] and (r["slip_market"], r["slip_outcome"]) == ("Correct Score (90 minutes)", "2:1")
    assert r["sb_market"] == "Correct Score (SportyBet may name it differently)" and "Correct Score" in M.checklist_text(legs)
    assert M.validate(legs, {key: "8.50"}, now=datetime(2030, 1, 1, tzinfo=UTC))["status"].tolist() == ["ok"]
    assert slip_losses.market("Soccer", "score-2-1") == "Correct Score" and slip_losses.market("Soccer", "o15") == "Over 1.5 goals"


def test_only_those_with_an_exact_match_get_a_booking_code(db):
    keys = [f"{KEY}:ah-home-m1.5", f"{KEY}:score-2-1"]
    pool, now = F.with_picked(_pool(), keys, db), datetime(2030, 1, 5, tzinfo=UTC)
    legs, problems = W.legs_from_pool(keys[:1], pool, now)
    assert legs == [] and [p.message for p in problems] == [B.HANDICAP]
    legs, problems = W.legs_from_pool(keys[1:], pool, now)
    assert not problems and [(x.market_key, x.outcome, x.line) for x in legs] == [("football:full:goals:correct_score:any", "2:1", None)]
    assert slip.bookable([*keys, f"{KEY}:o15"]) == [f"{KEY}:score-2-1", f"{KEY}:o15"]


# ---------------------------------------------------------------- the pages
@pytest.fixture
def pages(db, monkeypatch):
    st.cache_data.clear()
    for name in ("NBA_EDGE_STORAGE_REPO", "NBA_EDGE_STORAGE_TOKEN", "NBA_EDGE_STORAGE_WRITE_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NBA_EDGE_DB_PATH", str(db))
    monkeypatch.setattr(A, "pool", lambda *a, **k: _pool(t=pd.Timestamp.now(tz="UTC").floor("h") + pd.Timedelta(hours=20)))
    real = F._expected
    monkeypatch.setattr(F, "_expected", lambda keys, path: real(keys, db))
    yield
    st.cache_data.clear()


def _page(name, legs=(), **state) -> AppTest:
    at = AppTest.from_file(str(ROOT / "app_pages" / f"{name}.py"), default_timeout=120)
    at.session_state["acc_legs"] = list(legs)
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    assert not at.exception, at.exception
    return at


def _said(at) -> str:
    return "\n".join(x.value for kind in (at.markdown, at.caption, at.warning, at.error, at.info) for x in kind)


def test_the_builder_offers_them_only_when_they_are_opened(pages, monkeypatch):
    asked = []
    real = F.picks
    monkeypatch.setattr(F, "picks", lambda *a, **k: asked.append(a[0]) or real(*a, **k))
    at = _page("accumulator")
    assert not asked and "clean sheet" not in _said(at)
    at = _page("accumulator", more_box=True, more_group=F.TEAMS)
    assert asked == [[KEY]] and "Arsenal to keep a clean sheet" in _said(at)


def test_a_picked_one_is_a_leg_like_any_other(pages):
    key = f"{KEY}:team-home-o05"
    at = _page("accumulator", more_box=True, more_group=F.TEAMS)
    at.button(key=f"more_add_{key}").click().run()
    assert not at.exception and at.session_state["acc_legs"] == [key]
    assert "1 leg picked" in _said(at) and slip.NO_CODE_MARKET not in _said(at)
    at.button(key=f"acc_drop_{key}").click().run()
    assert at.session_state["acc_legs"] == []


def test_a_picked_one_without_a_booking_code_says_so(pages):
    said = _said(_page("accumulator", [f"{KEY}:ah-home-m1.5"], more_box=True, more_group=F.HANDICAP))
    assert slip.NO_CODE_MARKET in said and B.HANDICAP in said


def test_fill_my_slip_never_takes_one(pages):
    at = _page("accumulator", more_box=True)
    at.button(key="acc_fill_3").click().run()
    assert at.session_state["acc_legs"] and not any(F.known(k.rpartition(":")[2]) for k in at.session_state["acc_legs"])


def test_the_coverage_is_there_on_request(pages):
    assert "Race to 5 Corners" not in _said(_page("accumulator", more_box=True))
    assert "Race to 5 Corners" in _said(_page("accumulator", more_box=True, more_coverage=True))


def test_without_such_a_match_the_page_says_when_they_come(pages, monkeypatch):
    only_goals = _pool(t=pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=9))[lambda x: ~x["side"].isin(["home", "draw", "away"])]
    monkeypatch.setattr(A, "pool", lambda *a, **k: only_goals)
    assert "about a day and a half before kick-off" in _said(_page("accumulator", more_box=True))


def test_my_slips_shows_the_picked_market(pages):
    said = _said(_page("mixed_slip", [f"{KEY}:score-2-1"]))
    assert "Correct Score (90 minutes)" in said and "SportyBet may name it differently" in said and "Blocked: missing leg" not in said


def test_other_pages_keep_a_picked_one_and_know_its_match(db, monkeypatch):
    """A page that adds picks reads the shared pool, which does not have the picked market."""
    real = F._expected
    monkeypatch.setattr(F, "_expected", lambda keys, path: real(keys, db))
    drawn = []
    monkeypatch.setattr(slip, "button", lambda r, key, blocked=False, name=False: drawn.append((r["side"], blocked)))
    for side, blocked in (("h1-home", True), ("team-home-o05", False)):            # a half stands alone, a full-time pick can be linked
        monkeypatch.setattr(st, "session_state", {"acc_legs": [f"{KEY}:{side}"]})
        slip.add_buttons([([(f"{KEY}:home", "home")], "x", st.container())], _pool)
        assert drawn.pop() == ("home", blocked)


def test_booking_codes_checks_a_picked_one_like_any_other(pages, monkeypatch, fixtures):
    key = f"{KEY}:team-home-o05"
    mine = [r for r in F.with_picked(_pool(t=SOON), [key]).to_dict("records") if r["side"] in ("home", "team-home-o05")]
    monkeypatch.setattr(F, "with_picked", lambda pool, keys, *a: pool)
    fixtures.expires = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(minutes=10)).isoformat()
    at = _open(monkeypatch, rows=mine, legs=[key], bookmaker=W.SPORTYBET)
    said = "\n".join(x.value for kind in (at.markdown, at.caption) for x in kind)
    assert not at.exception and slip.NO_CODE_MARKET not in said and at.multiselect
    at.button(key="bc_check").click().run()
    [sent] = fixtures.sent("/resolve")[0]["picks"]
    assert not at.exception and (sent["key"], sent["outcome"], sent.get("line")) == ("football:full:goals:team_total:home", "over", "0.5")
    assert at.session_state["bc_prepared"]["done"].review and "/book" not in fixtures.paths()


def test_the_line_of_50_percent_holds_for_these_codes_too(pages, monkeypatch, fixtures):
    key = f"{KEY}:score-2-1"
    mine = [r for r in F.with_picked(_pool(t=SOON), [key]).to_dict("records") if r["side"] in ("home", "score-2-1")]
    monkeypatch.setattr(F, "with_picked", lambda pool, keys, *a: pool)
    at = _open(monkeypatch, rows=mine, legs=[key], bookmaker=W.SPORTYBET)
    assert not at.exception and "A code takes only picks of 50% or more" in "\n".join(x.value for x in at.markdown)
    assert at.button(key="bc_check").disabled and fixtures.calls == []


@pytest.mark.parametrize(("side", "why"), [("ah-away-p1.5", B.HANDICAP), ("1x-o15", B.MIXED)])
def test_the_reason_why_a_pick_has_no_code_fits_on_a_phone(pages, monkeypatch, fixtures, side, why):  # noqa: F811
    """A label is one line that is never broken, so a whole sentence in it runs off the screen. The sentence stands beside it."""
    key = f"{KEY}:{side}"
    mine = [r for r in F.with_picked(_pool(t=SOON), [key]).to_dict("records") if r["side"] in ("home", side)]
    monkeypatch.setattr(F, "with_picked", lambda pool, keys, *a: pool)
    at = _open(monkeypatch, rows=mine, legs=[key], bookmaker=W.SPORTYBET)
    [row] = [x.value for x in at.markdown if "edge-chip" in x.value and "Arsenal vs Everton" in x.value]
    assert not at.exception and re.findall(r'<span class="edge-chip[^>]*>(.*?)</span>', row) == ["No booking code"]
    assert f"</span> {html.escape(why)}</div>" in row and fixtures.calls == []


def test_every_row_with_a_button_beside_its_text_is_shown_whole():
    """Streamlit pulls up what follows a text, and in such a row that cuts off the last line. The style sheet has to take that away for
    every one of these lists, also for a new one."""
    css = (ROOT / "nba_edge/ui/assets/edge.css").read_text(encoding="utf-8")
    code = "\n".join(f.read_text(encoding="utf-8") for d in ("app_pages", "nba_edge/ui") for f in sorted((ROOT / d).glob("*.py")))
    rows = set(re.findall(r'st\.container\(horizontal=True, wrap=False,[^\n]*key=f"(\w+_)\{', code))
    assert {"acc_row_", "acc_mine_", "bc_row_", "bc_mine_", "more_row_"} <= rows
    whole = re.search(r':is\(([^()]*)\)\s*\[data-testid="stMarkdownContainer"\] \{ margin-bottom: 0; \}', css)[1]
    line = re.search(r"([^{}]*)\{\s*padding-bottom: 0\.7rem; border-bottom:", css)[1]
    assert not [k for k in rows if f'[class*="st-key-{k}"]' not in whole or f'[class*="st-key-{k}"]' not in line]


def test_booking_codes_names_the_pick_and_never_offers_one(pages, monkeypatch, fixtures):
    key = f"{KEY}:ah-home-m1.5"
    mine = [r for r in F.with_picked(_pool(t=SOON), [key]).to_dict("records") if r["side"] in ("home", "btts", "ah-home-m1.5")]
    monkeypatch.setattr(F, "with_picked", lambda pool, keys, *a: pool)
    at = _open(monkeypatch, rows=mine, legs=[key])
    said = "\n".join(x.value for kind in (at.markdown, at.caption) for x in kind)
    assert not at.exception and slip.NO_CODE_MARKET in said and "Remove that pick below" in said and "Arsenal -1.5" in said
    assert not any(b.key and b.key.startswith("bc_add") and "ah-home" in b.key for b in at.button)
