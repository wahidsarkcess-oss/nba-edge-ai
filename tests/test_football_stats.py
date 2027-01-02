"""Corners, cards, shots, goal times and players (nba_edge.stats_markets): the facts of a match, the chances, the results, the collection
and the pages. Invented matches, players and numbers only; no request leaves the computer."""

import itertools
import json
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from nba_edge import accumulator as A
from nba_edge import counts as C
from nba_edge import goal_times as T
from nba_edge import linked_legs as L
from nba_edge import match_facts as MF
from nba_edge import mixed_slip as M
from nba_edge import more_football as B
from nba_edge import slip_live, slip_losses
from nba_edge import stats_markets as S
from nba_edge import stats_model as SM
from nba_edge.booking import workflow as W
from nba_edge.db import get_connection, init_db, read_sql
from nba_edge.leagues import daily, match_stats, store
from nba_edge.ui import more_markets, slip
from tests.test_football_markets import KEY, SHOWN, _grid, _page, _pool, _said, db, pages  # noqa: F401

PLAYERS = [f"{i:03d}" for i in range(1, 12)]


# ---------------------------------------------------------------- an invented match summary
def _summary(home=("1", "Atlético Madrid"), away=("2", "Alavés"), box=None, events=(), lines=(), did=None, players=True) -> dict:
    """``events``: (type, minute as shown, half, team id, player ids). ``lines``: (text, minute, half or None). ``did``: {player id: stats}."""
    def stats(side):
        x = {"wonCorners": 3, "yellowCards": 0, "redCards": 0, "totalShots": 9, "shotsOnTarget": 4, "foulsCommitted": 10, "offsides": 1, "saves": 2,
             "penaltyKickShots": 0, "penaltyKickGoals": 0} | (box or {}).get(side, {})
        return [{"name": k, "displayValue": str(v)} for k, v in x.items() if v is not None]

    def squad(team, side):
        rows = [{"athlete": {"id": f"{team}{p}", "displayName": f"Player {team}{p}"}, "starter": int(p) <= 11, "position": {"abbreviation": "G" if p == "001" else "F"},
                 "stats": [{"name": k, "value": v} for k, v in ({k: 0 for k in MF.PLAYER} | (did or {}).get(f"{team}{p}", {})).items()]} for p in PLAYERS]
        return {"homeAway": side, "roster": rows}
    return {"header": {"competitions": [{"competitors": [
                {"homeAway": "home", "team": {"id": home[0], "displayName": home[1]}, "linescores": [{"displayValue": "1"}, {"displayValue": "0"}]},
                {"homeAway": "away", "team": {"id": away[0], "displayName": away[1]}, "linescores": [{"displayValue": "0"}, {"displayValue": "1"}]}]}]},
            "boxscore": {"teams": [{"team": {"id": home[0]}, "statistics": stats("home")}, {"team": {"id": away[0]}, "statistics": stats("away")}]},
            "keyEvents": [{"type": {"text": kind}, "clock": {"displayValue": at}, "period": {"number": half}, "team": {"id": team}, "text": text,
                           "participants": [{"athlete": {"id": i}} for i in who]} for kind, at, half, team, who, text in events],
            "commentary": [{"text": text, "time": {"displayValue": at}} | ({"play": {"period": {"number": half}, "team": {"displayName": home[1]}}} if half else {})
                           for text, at, half in lines],
            "rosters": [squad(home[0], "home"), squad(away[0], "away")] if players else []}


GOALS = [("Goal", "45'+2'", 1, "1", ["1009", "1010"], "Goal! right footed shot"), ("Penalty - Scored", "80'", 2, "2", ["2009"], "converts the penalty with a left footed shot")]


# ---------------------------------------------------------------- the facts
def test_a_second_yellow_card_counts_as_the_red_one_alone_and_nobody_off_the_pitch_counts():
    f = MF.small(_summary(events=[("Yellow Card", "20'", 1, "1", ["1005"], ""), ("Yellow Card", "60'", 2, "1", ["1005"], ""), ("Red Card", "60'", 2, "1", ["1005"], ""),
                                  ("Yellow Card", "70'", 2, "2", ["2999"], ""), ("Yellow Card", "30'", 1, "2", ["2003"], "")],
                          box={"home": {"yellowCards": 2, "redCards": 1}, "away": {"yellowCards": 1}},
                          did={"1005": {"yellowCards": 2, "redCards": 1}, "2003": {"yellowCards": 1}}))
    assert [c[2:] for c in MF.cards(f)] == [["home", "1005", "Y"], ["away", "2003", "Y"], ["home", "1005", "R"]]
    assert [MF.count(f, k) for k in ("yellow", "red", "bookings")] == [(1, 1), (1, 0), (3, 1)]
    assert MF.count(f, "bookings", 1) == (1, 1) and MF.count(f, "bookings", 2) == (2, 0)


def test_cards_are_not_known_when_an_event_is_missing():
    f = MF.small(_summary(box={"home": {"yellowCards": 1}}, did={"1005": {"yellowCards": 1}}))
    assert MF.cards(f) is None and MF.count(f, "yellow") is None and MF.count(f, "corners") == (3, 3)


def test_whose_corner_it_was_comes_from_the_text():
    """Older matches name the wrong team beside the text, leave the half out, and write the names without accents."""
    lines = [("Corner, Atletico Madrid. Conceded by A.", "3'", 1), ("Corner,Alaves. Conceded by B.", "45'+1'", None), ("Corner, Alaves. Conceded by B.", "46'", None)]
    f = MF.small(_summary(lines=lines, box={"home": {"wonCorners": 1}, "away": {"wonCorners": 2}}))
    assert MF.corner_order(f) == ["home", "away", "away"] and MF.count(f, "corners", 1) == (1, 1) and MF.count(f, "corners", 2) == (0, 1)
    f = MF.small(_summary(lines=lines[:2], box={"home": {"wonCorners": 1}, "away": {"wonCorners": 2}}))
    assert MF.corner_order(f) is None and MF.count(f, "corners", 1) is None and MF.count(f, "corners") == (1, 2)


@pytest.mark.parametrize("box", [{"home": {"wonCorners": 0, "totalShots": 0}, "away": {"wonCorners": 0, "totalShots": 0}}, {"home": {"wonCorners": None, "totalShots": None}}])
def test_numbers_that_were_never_filled_in_are_not_zeros(box):
    f = MF.small(_summary(box=box))
    assert MF.count(f, "corners") is None and MF.count(f, "shots") is None and MF.count(f, "sot") is None and MF.penalties(f, 0, 0) is None


def test_goals_need_the_final_score_and_keep_their_minute():
    f = MF.small(_summary(events=GOALS))
    assert [(g[0], g[1], g[2], g[5]) for g in MF.goals(f, 1, 1)] == [(45, 1, "home", "r"), (80, 2, "away", "l")]
    assert MF.goals(f, 2, 1) is None and MF.goals({}, 0, 0) == [] and MF.goals(None, 1, 0) is None
    assert T.interval(45, 1) == "31-45" and T.interval(46, 2) == "46-60" and T.interval(15, 1) == "1-15" and T.interval(90, 2) == "76-90"


def test_a_summary_without_teams_is_nothing():
    assert MF.small({}) is None and MF.count(None, "corners") is None and MF.players({}) == {}


# ---------------------------------------------------------------- the arithmetic
def test_the_counts_of_both_teams_add_up():
    p = C.joint(5.4, 4.2, 60, 13, 0, 40)
    h, a = np.indices(p.shape)
    assert p.sum() == pytest.approx(1) and (p * h).sum() == pytest.approx(5.4, abs=.01) and (p * a).sum() == pytest.approx(4.2, abs=.01)
    one, two = C.thin(p, .45), C.thin(p, .55)
    assert (one * (h + a)).sum() + (two * (h + a)).sum() == pytest.approx(9.6, abs=.02)
    even = C.joint(5.4, 4.2, 60, 1e4, .8, 40)
    assert even[h == a].sum() > C.joint(5.4, 4.2, 60, 1e4, 0, 40)[h == a].sum()


def test_races_orders_and_streaks_match_every_order_counted_out():
    def orders(h, a):
        return [["home" if i in x else "away" for i in range(h + a)] for x in itertools.combinations(range(h + a), h)]
    race, first = C.race(3, 8)[0], T.first_table(8)
    for h, a in ((3, 2), (4, 3), (2, 4), (5, 0), (0, 3)):
        o = orders(h, a)
        won = [next((x for i, x in enumerate(q) if q[:i + 1].count(x) == 3), "") == "home" for q in o]
        assert race[h, a] == pytest.approx(np.mean(won)) and first[h, a] == pytest.approx(np.mean([q[-1] == "home" for q in o]))
        for i, t in enumerate(T.streak_table(8, 2)):
            runs = [T.longest_runs(q) for q in o]
            assert t[h, a] == pytest.approx(np.mean([(r["home"], r["away"], max(r.values()))[i] >= 2 for r in runs]))


def test_the_quarter_hours_of_a_goal_add_up():
    n, share = T.totals(_grid()), .46
    s = T.shares(share)
    assert sum(s[q] for q in T.INTERVALS) == pytest.approx(1) and s["1-30"] == pytest.approx(s["1-15"] + s["16-30"])
    for k in (1, 2, 3):
        assert sum(T.nth_goal(n, k, share).values()) == pytest.approx(1)
    assert T.nth_goal(n, 1, share)["1-15"] == pytest.approx(T.at_least(n, s["1-15"])) and T.at_least(n, .3, 2) < T.at_least(n, .3)


# ---------------------------------------------------------------- the markets
def _numbers(**more) -> dict:
    who = {"side": "home", "pos": "F", "goals": .4, "assists": .2, "shots": 2.6, "sot": 1.1, "fouls": 1.2, "offsides": .4, "card": .15, "header": .2, "right": .6, "left": .2}
    return {"corners": [5.4, 4.2], "bookings": [2.1, 2.4], "yellow": [1.8, 2.0], "red": [.09, .12], "shots": [13.5, 11.0], "sot": [4.6, 3.7], "penalties": [.21, .15],
            "checked": ["times", "feet", "corners", "corner_order", "cards", "shots", "sot", "penalties", "players"],
            "players": [who | {"id": "1009", "name": "João O'Brien"}, {"id": "2001", "name": "Kim Keeper", "side": "away", "pos": "G", "saves": 3.2}]} | more


def _before(**more) -> S.Before:
    return S.Before(_numbers(**more), _grid(), .43)


def test_every_code_is_one_of_a_kind_and_can_be_kept_on_the_device():
    from nba_edge import football_markets as F
    codes = [m.code for m in S.ALL] + [S.player_code(k, "1009", "João O'Brien Ø. Müller-Łukasz") for k in S.EVERY_PLAYER]
    assert len(set(codes)) == len(codes) and not set(codes) & set(F._EVERY)
    for c in codes:
        assert slip._LEG.fullmatch(f"{KEY}:{c}@0") and S.known(c) and not F.known(c) and A.points_line(c) is None and not L.can_link("Soccer", c)
        assert S.of(c).group in B.GROUPS and B.source(c) == B.STATS and B.name(c) and all(B.describe(c, "Arsenal vs Everton"))
    assert set(S.FAILED) <= {m.code for m in S.ALL} and set(S.FAILED_PLAYER) <= set(S.EVERY_PLAYER)
    assert not S.known("player-nothing_1_X") and not S.known(None) and not S.known("o15") and B.player(codes[-1]) == "Joao O'Brien O. Muller-Lukasz"


def test_chances_are_chances_and_the_two_sides_of_a_line_make_one():
    b = _before()
    p = {m.code: m.chance(b) for m in S.ALL}
    assert all(-1e-9 <= x <= 1 + 1e-9 for x in p.values())
    for code in p:
        if code.startswith("no-"):
            assert p[code] + p[code[3:]] == pytest.approx(1)
        elif "-o" in code and code.replace("-o", "-u") in p:
            assert p[code] + p[code.replace("-o", "-u")] == pytest.approx(1)
    assert p["corners-first-home"] + p["corners-first-away"] == pytest.approx(1, abs=.001) and p["first-home"] + p["first-away"] == pytest.approx(1 - _grid()[0, 0])
    assert p["redcard"] == pytest.approx(p["red-o05"]) and p["corners-hc-home-m0.5"] + p["corners-hc-away-p0.5"] == pytest.approx(1)
    assert p["race9-home"] < p["race5-home"] < p["race3-home"] and p["goal10"] < p["goal15"] < p["goal30"]


def test_a_match_offers_only_what_its_league_can_be_graded_on():
    b = _before()
    all_ = S.offers(b)
    assert all(S.FAR <= p <= 1 - S.FAR for _, p in all_.values()) and "corners-o85" in all_ and any("saves" in c for c in all_)
    assert not any("saves" in c for c in all_ if "1009" in c) and not any("goal" in c for c in all_ if "2001" in c)
    few = S.offers(_before(checked=["corners"]))
    assert few and {S.of(c).group for c in few} == {S.CORNERS} and "corners-first-home" not in few and "h1corners-o35" not in few
    assert S.offers(_before(checked=[])) == {}


# ---------------------------------------------------------------- the results
def _played(**more) -> dict:
    lines = [("Corner, Alaves. Conceded by A.", "3'", 1), ("Corner, Atletico Madrid. Conceded by B.", "20'", 1), ("Corner, Atletico Madrid. Conceded by B.", "50'", 2),
             ("Corner, Atletico Madrid. Conceded by B.", "70'", 2)]
    d = dict(events=[*GOALS, ("Yellow Card", "30'", 1, "2", ["2004"], ""), ("Red Card", "75'", 2, "1", ["1006"], "")], lines=lines,
             box={"home": {"wonCorners": 3, "redCards": 1}, "away": {"wonCorners": 1, "yellowCards": 1, "penaltyKickShots": 1, "penaltyKickGoals": 1}},
             did={"1009": {"totalGoals": 1, "totalShots": 3, "shotsOnTarget": 2}, "1010": {"goalAssists": 1}, "2009": {"totalGoals": 1}, "2004": {"yellowCards": 1},
                  "1006": {"redCards": 1}, "2001": {"saves": 4}})
    return MF.small(_summary(**(d | more)))


@pytest.mark.parametrize(("side", "said"), [
    ("first-home", "won"), ("last-away", "won"), ("last-home", "lost"), ("run2", "lost"), ("goal30", "lost"), ("no-goal30", "won"), ("goal-late", "won"),
    ("nth1-31-45", "won"), ("nth2-76-90", "won"), ("nth3-none", "won"), ("in76-90-o05", "won"), ("in76-90-u15", "won"), ("in76-90-away", "won"), ("in76-90-home", "lost"),
    ("corners-o65", "lost"), ("corners-4", "won"), ("corners-home-o25", "won"), ("corners-hc-away-p1.5", "lost"), ("corners-hc-away-p2.5", "won"), ("h1corners-u25", "won"),
    ("h2corners-home-o15", "won"), ("corners-first-away", "won"), ("corners-last-home", "won"), ("race3-home", "won"), ("race3-away", "lost"), ("race5-home", "lost"),
    ("yellow-o15", "lost"), ("red-o05", "won"), ("redcard", "won"), ("cards-home-o15", "won"), ("cards-away-o15", "lost"), ("h2cards-o15", "won"), ("both-cards", "won"),
    ("bookings-first-away", "won"), ("bookings-last-home", "won"), ("bookings-hc-home-m0.5", "won"), ("shots-o175", "won"), ("sot-away-u45", "won"),
    ("owngoal", "lost"), ("penalty", "won"), ("penalty-goal", "won")])
def test_results(side, said):
    assert S.result(side, 1, 1, _played()) == said and B.result(side, 1.0, 1.0, None, _played()) == said
    assert S.result(side, 1, 1, None) == "pending"


@pytest.mark.parametrize(("kind", "player", "said"), [
    ("goal", "1009", "won"), ("goal", "1008", "lost"), ("goal-first", "1009", "won"), ("goal-last", "2009", "won"), ("goal-h1", "1009", "won"), ("goal-h2", "1009", "lost"),
    ("goal-both", "1009", "lost"), ("goal-10", "1009", "lost"), ("goal-or-assist", "1010", "won"), ("goal-and-assist", "1009", "lost"), ("assist1", "1010", "won"),
    ("goal-right", "1009", "won"), ("goal-left", "2009", "won"), ("goal-header", "1009", "lost"), ("shots3", "1009", "won"),
    ("shots4", "1009", "lost"), ("sot2", "1009", "won"), ("saves4", "2001", "won"), ("saves5", "2001", "lost"), ("card", "1006", "won"), ("card-first", "2004", "won"),
    ("card-first", "1006", "lost"), ("goal", "7777", "void")])
def test_results_of_players(kind, player, said):
    code = S.player_code(kind, player, "Some One")
    assert S.result(code, 1, 1, _played()) == said and S.result(code, 1, 1, None) == "pending" and S.result(code, 1, 1, _played(players=False)) == "pending"


@pytest.mark.parametrize(("kind", "said"), [
    ("goal", "won"), ("goal-first", "won"), ("goal-last", "lost"), ("goal-h2", "lost"), ("fouls1", "lost"), ("offsides1", "lost"),
    ("shots3", "void"), ("sot1", "void"), ("sot-h1", "void"), ("sot-each", "void"), ("assist1", "void"), ("card", "void")])
def test_a_player_who_came_on_later_counts_as_in_sportybets_rules(kind, said):
    f = _played()
    next(p for p in f["pl"] if p[0] == "1009")[3] = 0
    assert S.result(S.player_code(kind, "1009", "X"), 1, 1, f) == said


def test_nobody_knows_whether_a_late_player_was_on_before_the_first_goal():
    f = _played()
    next(p for p in f["pl"] if p[0] == "2009")[3] = 0                                      # scored, but not first
    assert S.result(S.player_code("goal-first", "2009", "X"), 1, 1, f) == "pending"
    assert S.result(S.player_code("goal", "7777", "X"), 1, 1, f) == "void"                 # never played


def test_never_down():
    n = 7
    for h, a in itertools.product(range(5), repeat=2):
        orders = set(itertools.permutations(["home"] * h + ["away"] * a)) if h + a < 8 else set()
        if orders and h > a:
            assert T.never_behind_table(n)[h, a] == pytest.approx(np.mean([not T.was_behind(list(x), "home") for x in orders]))
        elif h <= a:
            assert T.never_behind_table(n)[h, a] == 0
    p = {c: x for c, (_, x) in S.offers(_before()).items()}
    assert 0 < p["neverdown-home"] < np.tril(_before().grid, -1).sum() and 0 < p["neverdown-away"] < np.triu(_before().grid, 1).sum()

    assert not T.was_behind(["home", "away", "home"], "home") and T.was_behind(["away", "home", "home"], "home")
    assert S.result("neverdown-home", 1, 1, _played()) == "lost" and S.result("neverdown-home", 1, 1, None) == "pending"


def test_shots_on_target_by_half_need_the_whole_commentary():
    code = S.player_code("sot-each", "1009", "X")
    assert S.result(code, 1, 1, _played()) == "pending"
    f = _played()
    f["shot"] = [[10, 1, "home", "Player 1009", "Shot On Target"], [60, 2, "home", "Player 1009", "Goal"], [61, 2, "home", "Player 1009", "Shot Off Target"]]
    assert S.result(code, 1, 1, f) == "won"


def test_a_pick_waits_while_its_own_numbers_are_missing():
    f = _played(lines=[])
    assert S.result("corners-first-home", 1, 1, f) == "pending" and S.result("corners-u65", 1, 1, f) == "won" and S.result("race5-home", 1, 1, f) == "lost"
    assert S.result("first-home", 3, 1, f) == "pending"                                          # the events don't give the final score


# ---------------------------------------------------------------- the players' model
def test_only_regular_starters_are_offered():
    row = lambda i, start: [i, f"P{i}", "home", start, "F", 1, 0, 3, 1, 1, 0, 0, 0, 0, 0]          # noqa: E731
    games = [{"a": row("a", 1), "b": row("b", int(k < 6)), "c": row("c", 0)} for k in range(12)]
    assert set(SM.regular(games)) == {"a"} and len(SM.regular(games)["a"]) == 12 and SM.regular(games[:5]) == {}
    m = SM.player(SM.regular(games)["a"], "F", 1.5, 1.2)
    assert set(m) == set(SM.RATED) - {"saves"} and .3 < m["goals"] < 1 and set(SM.player([row("g", 1)] * 8, "G", 1.5, 1.2)) == {"saves"}
    assert SM.player(SM.regular(games)["a"], "F", 2.5, 1.2)["goals"] > m["goals"]


def test_positions_have_the_five_kinds():
    for said, kind in {"G": "G", "CD-L": "D", "LB": "D", "SW": "D", "CM-R": "M", "DM": "M", "LM": "M", "AM-L": "A", "RF": "A", "F": "F", "CF-R": "F", None: "D"}.items():
        assert SM.position([[0, 0, 0, 1, said]]) == kind


# ---------------------------------------------------------------- collecting and predicting
def _day(k: int) -> str:
    return (datetime(2030, 1, 1, tzinfo=UTC) + timedelta(days=k)).date().isoformat()


@pytest.fixture
def league(tmp_path):
    """A league of eight teams with 28 rounds of invented matches, their summaries, and one upcoming match with a result prediction."""
    path, rng, games, summaries = tmp_path / "s.db", np.random.default_rng(3), [], {}
    init_db(path)
    for k in range(28):
        order = rng.permutation(8) + 1
        for h, a in zip(order[:4], order[4:]):
            gid = f"{1000 + len(games)}"
            games.append({"league": "epl", "game_id": gid, "season": 2030, "game_date": _day(5 * k), "tipoff_utc": f"{_day(5 * k)}T15:00Z", "home_id": str(h),
                          "home_name": f"Team{h}", "home_abbr": "H", "away_id": str(a), "away_name": f"Side{a}", "away_abbr": "A", "neutral": 0, "status": "final",
                          "home_score": 1, "away_score": 1})
            n = [int(x) for x in rng.poisson([5 + h / 2, 4])]
            goals = [("Goal", "45'+2'", 1, str(h), [f"{h}009", f"{h}010"], "right footed shot"), ("Goal", "80'", 2, str(a), [f"{a}009"], "header")]
            summaries[gid] = _summary((str(h), f"Team{h}"), (str(a), f"Side{a}"), box={"home": {"wonCorners": n[0] + 1}, "away": {"wonCorners": n[1] + 1}}, events=goals,
                                      did={f"{t}009": {"totalGoals": 1, "totalShots": 2, "shotsOnTarget": 1} for t in (h, a)})
    store.upsert_games([*games, games[0] | {"game_id": "9", "game_date": _day(141), "tipoff_utc": f"{_day(141)}T15:00Z", "home_id": "8", "away_id": "1", "status": "scheduled",
                                            "home_score": None, "away_score": None}], path)
    with get_connection(path) as con:
        con.execute("INSERT INTO league_predictions(league, game_id, created_at, model_version, game_date, home_id, away_id, home_win_prob, pred_margin, pred_total, "
                    "pred_home_pts, pred_away_pts, draw_prob) VALUES ('epl', '9', 'now', 'v', ?, '8', '1', .5, .5, 2.7, 1.6, 1.1, .25)", (_day(141),))
    return path, summaries


NOW = datetime(2030, 1, 1, 12, tzinfo=UTC) + timedelta(days=140)


def test_the_numbers_of_an_upcoming_match_are_saved_once(league):
    path, summaries = league
    assert match_stats.predict("epl", path, NOW) == 0                                            # nothing collected yet: nothing offered
    assert match_stats.save("epl", summaries, path) == 112 and match_stats.predict("epl", path, NOW) == 1 and match_stats.predict("epl", path, NOW) == 0
    x = match_stats.saved(["epl:9", "epl:1000"], path)
    assert set(x) == {"epl:9"}
    x = x["epl:9"]
    assert x["corners"][0] > x["corners"][1] + 1 and {"times", "corners", "cards", "shots", "sot", "players"} <= set(x["checked"]) and "corner_order" not in x["checked"]
    assert len(x["players"]) == 22 and sum(p["pos"] == "G" for p in x["players"]) == 2 and max(x["players"], key=lambda p: p.get("goals", 0))["id"].endswith("009")
    for sql in ("UPDATE match_stats_predictions SET numbers = '{}'", "DELETE FROM match_stats_predictions"):
        with pytest.raises(Exception, match="immutable|deleted"), get_connection(path) as con:
            con.execute(sql)


def test_only_earlier_matches_count(league):
    path, summaries = league
    match_stats.save("epl", summaries, path)
    match_stats.predict("epl", path, NOW)
    before = match_stats.saved(["epl:9"], path)["epl:9"]
    with get_connection(path) as con:
        con.execute("DROP TRIGGER trg_match_stats_predictions_no_delete")
        con.execute("DELETE FROM match_stats_predictions")
    later = {"league": "epl", "game_id": "5000", "season": 2030, "game_date": _day(141), "tipoff_utc": f"{_day(141)}T12:00Z", "home_id": "8", "home_name": "Team8", "home_abbr": "H",
             "away_id": "1", "away_name": "Side1", "away_abbr": "A", "neutral": 0, "status": "final", "home_score": 1, "away_score": 1}
    store.upsert_games([later], path)
    match_stats.save("epl", {"5000": _summary(("8", "Team8"), ("1", "Side1"), box={"home": {"wonCorners": 25, "totalShots": 60}})}, path)
    match_stats.predict("epl", path, NOW)
    after = match_stats.saved(["epl:9"], path)["epl:9"]
    assert {k: after[k] for k in ("corners", "shots", "players")} == {k: before[k] for k in ("corners", "shots", "players")}


def test_a_league_without_such_data_offers_nothing(league):
    path, summaries = league
    match_stats.save("epl", {k: v | {"boxscore": {}, "keyEvents": [], "rosters": []} for k, v in summaries.items()}, path)
    assert match_stats.predict("epl", path, NOW) == 0 and match_stats.saved(["epl:9"], path) == {}


def test_one_request_per_match_gives_the_half_time_score_and_the_facts(league, monkeypatch):
    path, summaries = league
    asked = []

    def summary(lg, gid):
        asked.append(gid)
        return summaries[gid]
    with get_connection(path) as con:                                                            # half-time scores were collected before
        con.executemany("INSERT INTO league_halftime VALUES ('epl', ?, 1, 0, 'now')", [(i,) for i in summaries])
    monkeypatch.setattr(match_stats, "DAYS", 40000)
    assert daily.fetch_halftime("epl", path, limit=30, summary=summary) == 0 and len(asked) == 30 and len(set(asked)) == 30
    daily.fetch_halftime("epl", path, limit=200, summary=summary)
    assert len(asked) == len(set(asked)) == 112 and daily.fetch_halftime("epl", path, limit=30, summary=summary) == 0 and len(asked) == 112
    assert read_sql("SELECT COUNT(*) n FROM match_facts", path=path)["n"].iloc[0] == 112


def test_a_failed_request_is_tried_again_and_stops_nothing(league, monkeypatch):
    path, summaries = league
    monkeypatch.setattr(match_stats, "DAYS", 40000)
    monkeypatch.setattr(daily, "HALFTIME_WARMUP", 1000)

    def broken(lg, gid):
        if gid == "1111":
            raise OSError("no answer")
        return summaries[gid]
    assert daily.fetch_halftime("epl", path, limit=5, summary=broken) == 4
    assert "1111" in match_stats.missing("epl", path, now=NOW) and read_sql("SELECT home_ht, away_ht FROM league_halftime", path=path).iloc[0].tolist() == [1, 0]
    monkeypatch.setattr(match_stats, "save", lambda *a: 1 / 0)
    assert daily.fetch_halftime("epl", path, limit=5, summary=lambda lg, gid: summaries[gid]) == 5


def test_facts_are_small_and_come_back_as_they_were():
    f = _played()
    assert match_stats.unpack(match_stats.pack(f)) == json.loads(json.dumps(f)) and len(match_stats.pack(f)) < 1500


# ---------------------------------------------------------------- on a slip and on the pages
@pytest.fixture
def with_stats(db):  # noqa: F811
    with get_connection(db) as con:
        con.execute("INSERT INTO match_stats_predictions VALUES ('epl', '9', '2030-01-04', 'v', ?)", (json.dumps(_numbers()),))
    return db


GOAL = S.player_code("goal", "1009", "João O'Brien")


def test_the_picks_have_the_shape_of_the_pool_and_keep_the_others(with_stats):
    from nba_edge import football_markets as F
    rows = B.picks([KEY], _pool(), with_stats)
    assert list(rows) == A.COLS and rows["key"].is_unique and rows["price"].isna().all() and rows["prob"].between(0, 1).all()
    assert not rows["market"].str.contains("[{}]").any() and {"Arsenal to score first", "João O'Brien to score", "Correct score 2-1"} <= set(rows["market"])
    pd.testing.assert_frame_equal(rows.head(len(F.MARKETS)), F.picks([KEY], _pool(), with_stats))
    assert set(rows.groupby("source").size().index) == {F.SOURCE, B.STATS} and B.picks(["epl:10"], _pool("epl:10"), with_stats)["source"].eq(F.SOURCE).all()


def test_the_pool_changes_only_for_picked_ones(with_stats):
    pool = _pool()
    assert B.with_picked(pool, [f"{KEY}:o15"], with_stats) is pool and B.with_picked(pool, [f"epl:77:{GOAL}"], with_stats) is pool
    got = B.with_picked(pool, [f"{KEY}:{GOAL}", f"{KEY}:score-1-0", f"{KEY}:corners-o85"], with_stats)
    assert sorted(got["side"].tail(3)) == ["corners-o85", GOAL, "score-1-0"] and got["neutral"].dtype == bool
    pd.testing.assert_frame_equal(got.head(len(pool)), pool)


@pytest.mark.parametrize("side", ["corners-o85", GOAL, "first-home"])
def test_they_stay_one_per_match_and_are_never_multiplied(with_stats, side):
    legs = B.with_picked(_pool(), [f"{KEY}:{side}"], with_stats).set_index("key", drop=False).loc[[f"{KEY}:home", f"{KEY}:{side}"]].reset_index(drop=True)
    with pytest.raises(ValueError, match="one leg per match"):
        A.combine(legs, lambda k: _grid())


def test_my_slips_booking_codes_and_the_record_know_them(with_stats):
    keys = [f"{KEY}:{GOAL}", f"{KEY}:corners-o85"]
    legs, missing = M.build(keys[:1], B.with_picked(_pool(), keys, with_stats))
    assert not missing and (legs.iloc[0]["slip_market"], legs.iloc[0]["slip_outcome"]) == ("Anytime Goalscorer", "Joao O'Brien")
    assert legs.iloc[0]["sb_market"] == "Anytime Goalscorer (SportyBet may name it differently)"
    got, problems = W.legs_from_pool(keys[1:], B.with_picked(_pool(), keys, with_stats), datetime(2030, 1, 5, tzinfo=UTC))
    assert [(x.market_key, x.outcome, x.line) for x in got] == [("football:full:corners:total:any", "over", "8.5")] and [p.message for p in problems] == [] and slip.bookable([*keys, f"{KEY}:o15"]) == [f"{KEY}:corners-o85", f"{KEY}:o15"]
    assert slip_losses.market("Soccer", GOAL) == "Anytime Goalscorer" and slip_losses.market("Soccer", "corners-o85") == "Total Match Corners Over/Under"


def test_saved_slips_are_graded_from_the_stored_facts(league):
    path, summaries = league

    def status(gid, side):
        return A.grade([{"legs": [{"key": f"epl:{gid}:{side}", "match_key": f"epl:{gid}", "side": side}]}], path)[0]["status"]
    home = read_sql("SELECT home_id FROM league_games WHERE game_id = '1000'", path=path)["home_id"].iloc[0]
    scorer = S.player_code("goal-first", f"{home}009", "Player X")
    assert status("1000", "first-home") == status("1000", scorer) == "pending" and status("1000", "score-1-1") == "won"
    match_stats.save("epl", {"1000": summaries["1000"]}, path)
    assert [status("1000", s) for s in ("first-home", scorer, "first-away", "goal-late")] == ["won", "won", "lost", "won"] and status("9", "first-home") == "pending"


def test_a_live_slip_says_that_they_are_checked_afterwards():
    game = {"home": 1, "away": 0, "after_90": (1, 0), "live": True, "status": "live", "first_half": 1, "first_half_by_side": (1, 0), "half_over": False}
    leg = {"key": f"{KEY}:corners-o85", "side": "corners-o85", "sport": "Soccer", "match": "Arsenal vs Everton"}
    assert slip_live.judge(leg, game) == (slip_live.UNKNOWN, slip_live.AFTERWARDS) == slip_live.judge(leg, game | {"live": False, "status": "final"})


def test_the_builder_shows_the_new_kinds_and_a_picked_player_is_a_leg(with_stats, pages):  # noqa: F811
    said = _said(_page("accumulator", more_box=True, more_group=S.CORNERS))
    assert "corners" in said and more_markets.CARDS not in said
    assert more_markets.CARDS in _said(_page("accumulator", more_box=True, more_group=S.CARDS))
    at = _page("accumulator", more_box=True, more_group=S.PLAYERS, more_market="Anytime Goalscorer")
    assert "João O&#x27;Brien to score" in _said(at) and "the stake comes back" in _said(at)
    at.button(key=f"more_add_{KEY}:{GOAL}").click().run()
    assert not at.exception and at.session_state["acc_legs"] == [f"{KEY}:{GOAL}"] and slip.NO_CODE_MARKET in _said(at)


def test_a_match_without_them_shows_the_goal_markets_alone(pages):  # noqa: F811
    at = _page("accumulator", more_box=True, more_group=S.CORNERS)                               # the kind that was chosen for another match
    assert at.session_state["more_group"] != S.CORNERS and "corners in" not in _said(at)


# ---------------------------------------------------------------- changes of the game as a whole
def _counts(before: int, lately: int, day=pd.Timestamp("2026-12-01")) -> pd.DataFrame:
    """A match a day for 300 days, half of them in each league: ``before`` shots, and ``lately`` in the last 90 days."""
    rows = [{"date": day - pd.Timedelta(days=k), "league": ["a", "b"][k % 2], **{f"{s}_{c}": np.nan for s in "ha" for c in SM.COUNTED},
             "h_shots": n / 2, "a_shots": n / 2} for k in range(1, 301) for n in [lately if k <= SM.LATELY_DAYS else before]]
    return pd.DataFrame(rows)


def test_more_shots_everywhere_lately_raise_what_is_expected():
    day = pd.Timestamp("2026-12-01")
    same, more = SM.Levels(_counts(24, 24), day), SM.Levels(_counts(24, 28), day)
    assert same.team("shots", "a") == pytest.approx(1) and same.player("shots") == pytest.approx(1)
    assert 1 < more.team("shots", "a") < 28 / 24 and more.team("shots", "new") == pytest.approx(more.all_["shots"]) and more.player("shots") > 1
    assert more.team("corners", "a") == 1 and more.player("goals") == 1                    # nothing known, nothing changed


def test_the_level_sees_no_match_of_the_day_or_later():
    day = pd.Timestamp("2026-12-01")
    later = _counts(24, 24).assign(date=lambda d: d["date"] + pd.Timedelta(days=301), h_shots=40)
    assert SM.Levels(pd.concat([_counts(24, 28), later]), day).all_ == SM.Levels(_counts(24, 28), day).all_
    assert SM.Levels(_counts(24, 28).iloc[:0], day).team("shots", "a") == 1


def test_more_goals_move_the_goal_times_and_keep_a_whole_distribution():
    g = _grid()
    more, n = T.with_more(g, 1.1), np.add.outer(np.arange(g.shape[0]), np.arange(g.shape[1]))
    assert more.sum() == pytest.approx(1) and (more >= 0).all() and (more * n).sum() == pytest.approx(1.1 * (g / g.sum() * n).sum(), rel=1e-3)
    assert T.with_more(g, 1.0) is g and match_stats.goals_level(3000, 2000) == 1.15 and match_stats.goals_level(9, 3) == 1.0


def test_penalties_come_from_the_events_when_the_team_numbers_miss_them():
    events = [("Penalty - Scored", "20'", 1, "1", ["1009"], ""), ("Penalty - Missed", "60'", 2, "2", ["2009"], "")]
    f = MF.small(_summary(events=events, box={"home": {"penaltyKickShots": 0}}))
    assert MF.penalties(f, 1, 0) == (2, 1) and MF.penalties(f, 2, 0) is None and MF.penalties(None, 1, 0) is None


def test_no_offside_at_all_is_taken_as_not_counted():
    assert MF.count(MF.small(_summary()), "offsides") == (1, 1)
    assert MF.count(MF.small(_summary(box={"home": {"offsides": 0}, "away": {"offsides": 0}})), "offsides") is None
    row = SM.without_offsides([1] * 20)
    assert row[SM.DID["offsides"]] is None and sum(x is None for x in row) == 1 and len(row) == 20
