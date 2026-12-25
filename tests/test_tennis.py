"""Tennis: the ratings and the chance, what is read from ESPN's board, which matches get a prediction and when, how they are
settled, and every place that shows them. Invented players and matches; the board has the shape of real answers. No network."""

import csv
import gzip
import json
import math
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest
import requests

from nba_edge import acc_quality as Q
from nba_edge import accumulator as A
from nba_edge import search as S
from nba_edge import slip_live as L
from nba_edge import slip_reminders
from nba_edge.db import get_connection, read_sql
from nba_edge.leagues import LEAGUES, TENNIS, cli, daily, health, messages, store
from nba_edge.leagues import tennis as T
from nba_edge.system_operator import engine, knowledge
from nba_edge.ui import cards
from scripts import tennis_ratings
from tests.test_ghana_time import late  # noqa: F401 - 23:59 today in New York
from tests.test_navigation import _app, _go
from tests.test_sportybet_names_shown import _all, _open, _own_files  # noqa: F401 - local files instead of the storage

NOW = datetime(2027, 3, 10, 12, 0, tzinfo=UTC)
NAMES = {"1": "Ana Alvarez", "2": "Bo Berg", "3": "Carl Cole", "4": "Dan de Jong", "5": "New Player", "11": "Li Xu",
         "TBD": "TBD", "Bye": "Bye"}


# ---------------------------------------------------------------- an invented board
def _match(number, a, b, hours=20, status="STATUS_SCHEDULED", sets=(), winner=None, now=NOW, timed=True, turn="Round 2"):
    """A singles match of the players ``a`` and ``b`` as on ESPN's board, ``hours`` from now; ``sets`` are (a's games, b's)."""
    state = "pre" if status == "STATUS_SCHEDULED" else "in" if status in ("STATUS_IN_PROGRESS", "STATUS_SUSPENDED") else "post"
    start = pd.Timestamp(now) + pd.Timedelta(hours=hours)
    return {"id": str(number), "date": start.strftime("%Y-%m-%dT%H:%MZ"), "timeValid": timed,
            "status": {"type": {"name": status, "state": state}}, "round": {"displayName": turn}, "venue": {"court": "1"},
            "competitors": [{"id": p, "winner": winner == p, "linescores": [{"value": float(s[i])} for s in sets],
                             "athlete": {"displayName": NAMES[p], "shortName": NAMES[p]}} for i, p in enumerate((a, b))]}


def _event(*matches, league="atp", number="77", name="Test Open presented by A Bank", major=False, city="Miami, USA"):
    return {"id": f"{number}-2027", "name": name, "major": major, "venue": {"displayName": city},
            "groupings": [{"grouping": {"slug": "mens-doubles"}, "competitions": [{"id": "9999"}]},
                          {"grouping": {"slug": T.EVENTS[league]}, "competitions": list(matches)}]}


def _start(day: date) -> T.Ratings:
    """Four players with a dozen matches in the weeks before ``day``: 1 beats 2 most of the time, 3 and 4 are about even."""
    r, n = T.Ratings(), T.day_number(pd.Timestamp(day, tz="UTC"))
    for i in range(12):
        r.add(n - 40 + i, "hard", "1", "2", i % 4 != 0, (12, 6))
        r.add(n - 40 + i, "hard", "3", "4", i % 2 != 0, (12, 9))
    return r


@pytest.fixture
def board(db_path, monkeypatch):
    """What the feed answers: ``events`` per tour, or an error. ``asked`` keeps the days it was asked for."""
    out = SimpleNamespace(events={"atp": [], "wta": []}, asked=[], broken=False, db=db_path)

    class Answer:
        def __init__(self, tour):
            self.tour = tour

        def raise_for_status(self):
            pass

        def json(self):
            return json.loads(json.dumps({"events": out.events[self.tour]}))

    def get(url, params=None, **_):
        if out.broken:
            raise requests.ConnectionError("no answer")
        out.asked.append(params["dates"])
        return Answer(url.split("/tennis/")[1][:3])
    monkeypatch.setattr(requests.Session, "get", lambda self, url, **k: get(url, **k))
    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(T, "time", SimpleNamespace(sleep=lambda s: None))             # only here: the pages need theirs
    monkeypatch.setattr(T, "start_ratings", lambda league: (_start(NOW.date()), T.day_number(NOW) - 20))
    return out


def _run(board, *matches, league="atp", now=NOW, **event):
    """The feed lists these matches, and the pipeline runs."""
    board.events[league] = [_event(*matches, league=league, **event)] if matches else []
    return daily.cycle(league, board.db, now)


def _games(board):
    return read_sql("SELECT game_id, status, home_score, away_score FROM league_games", path=board.db).set_index("game_id")


# ---------------------------------------------------------------- ratings and the chance
def test_the_chance_is_the_tested_formula():
    assert T.chance("atp", 0) == T.chance("wta", 0) == 0.5
    assert T.chance("atp", 100) == pytest.approx(1 / (1 + 10 ** (-100 * .72587374 / 400)))
    assert T.chance("wta", 100) == pytest.approx(1 / (1 + 10 ** (-100 * .79891788 / 400)))
    assert T.chance("atp", 100, 5) > T.chance("atp", 100, 3) and T.chance("wta", 100, 5) == T.chance("wta", 100, 3)
    assert T.chance("atp", -80, 5) == pytest.approx(1 - T.chance("atp", 80, 5))


def test_the_first_match_of_two_new_players_by_hand():
    r = T.Ratings()
    r.add(0, "clay", "1", "2", True, (12, 6))
    stake = 150 * (1 + 3 * (6 / 18 - .2)) / 5 ** .3
    assert r.overall["1"] == [pytest.approx(1500 + stake / 2), 1] and r.overall["2"] == [pytest.approx(1500 - stake / 2), 1]
    assert r.rating("1", "clay", 1) == pytest.approx(1500 + stake / 2)
    assert r.rating("1", "grass", 1) == pytest.approx(1500 + stake / 2)          # nothing known on grass: the overall rating


def test_the_ratings_after_a_few_matches_as_the_tested_model_has_them():
    r = T.Ratings()
    for match in ((0, "clay", "1", "2", True, (12, 6)), (7, "hard", "1", "2", False, (10, 13)), (9, "hard", "2", "3", True, (6, 0), False),
                  (60, "clay", "3", "1", True, (19, 17))):
        r.add(*match)
    assert [r.rating(p, on, 100) for p in "123" for on in T.SURFACES] == pytest.approx(
        [1481.6521, 1496.1690, 1483.1586, 1615.2035, 1559.5577, 1607.8033, 1370.2126, 1387.0641, 1375.6041], abs=1e-4)
    assert {p: list(d) for p, d in r.finished.items()} == {"1": [0, 7, 60], "2": [0, 7], "3": [60]}


def test_a_surprise_a_clear_win_and_a_new_player_move_a_rating_more():
    def moved(better, games, matches=12):
        r = T.Ratings()
        r.overall = {"1": [1700.0 if better else 1300.0, matches], "2": [1500.0, 12]}
        r.add(0, "hard", "1", "2", True, games)
        return r.overall["1"][0] - (1700 if better else 1300)
    usual = moved(True, (12, 8))
    assert moved(False, (12, 8)) > usual and moved(True, (12, 2)) > usual and moved(True, (12, 8), matches=1) > usual > 0


def test_a_rating_fades_after_a_month_without_a_match_and_the_surface_counts_for_30_percent():
    r = T.Ratings()
    r.overall, r.on, r.last = {"1": [1800.0, 50]}, {("1", "clay"): [1600.0, 9]}, {"1": 100}
    assert r.rating("1", "hard", 130) == 1800 and r.rating("1", "clay", 130) == pytest.approx(.7 * 1800 + .3 * 1600)
    assert r.rating("1", "hard", 495) == pytest.approx(1500 + 300 * math.exp(-1.2))
    assert r.rating("unknown", "hard", 0) == 1500


def test_a_player_is_known_after_ten_finished_matches_in_two_years():
    r = T.Ratings()
    for day in range(10):
        r.add(day, "hard", "1", "2", True, (12, 6), finished=day != 4)
    assert not r.known("1", 20) and r.overall["1"][1] == 10            # one of the ten ended by retirement: rated all the same
    r.add(10, "hard", "1", "2", True, (12, 6))
    assert r.known("1", 20) and r.known("1", 730) and not r.known("1", 731) and not r.known("3", 20)


def _played(day=0, status="final", gid="1"):
    """A stored match that player 1 won, ``day`` days from now."""
    t = pd.Timestamp(NOW) + pd.Timedelta(days=day)
    return {"home_id": "1", "away_id": "2", "winner": "home", "status": status, "home_games": 12, "away_games": 6, "t": t,
            "day": T.day_number(t), "surface": "hard", "game_id": gid}


@pytest.mark.parametrize(("status", "rated", "finished"), [
    ("final", 1, 1), ("retired", 1, 0), ("walkover", 0, 0), ("defaulted", 0, 0), ("cancelled", 0, 0), ("live", 0, 0)])
def test_which_matches_move_the_ratings(status, rated, finished):
    r = T.Ratings()
    T.add_match(r, _played(status=status))
    T.add_match(r, {**_played(9), "winner": None})
    assert r.overall.get("1", [0, 0])[1] == rated and len(r.finished.get("1", ())) == finished


def test_a_match_listed_twice_counts_once():
    def rated(*days):
        r = T.Ratings()
        for i, d in enumerate(days):
            T.add_match(r, _played(d, gid=str(i)))
        return r.overall["1"][1]
    assert rated(0, 2) == 1 and rated(0, 9) == 2 and rated(0) == 1


def test_the_file_the_ratings_start_from_covers_both_tours():
    for league in TENNIS:
        r, until = T.start_ratings(league)
        assert until >= (date(2026, 12, 23) - T.EPOCH).days and len(r.overall) > 1000
        assert all(1000 < x < 2500 for x, _ in r.overall.values()) and max(r.last.values()) <= until
        assert 200 < sum(r.known(p, until) for p in r.overall) < 800
        assert all(len(d) <= 10 and list(d) == sorted(d) for d in r.finished.values())


def test_the_file_gives_back_the_ratings_it_was_written_from(tmp_path, capsys):
    rows, r = [], T.Ratings()
    for i in range(40):
        a, b = ("1", "2") if i % 3 else ("2", "11")
        done = {"status": "retired" if i == 7 else "final", "winner": "home" if i % 4 else "away", "home_games": 12,
                "away_games": i % 11, "tipoff_utc": f"2026-{1 + i // 28:02d}-{1 + i % 28:02d}T10:00Z"}
        rows.append({"league": "atp", "game_id": f"{i}-{a}-{b}", "home_id": a, "away_id": b,
                     "surface": T.SURFACES[i % 2], **done})
    with gzip.open(tmp_path / "m.gz", "wt") as f:
        f.writelines(json.dumps(x) + "\n" for x in ({"until": "2026-12-01"}, *rows))
    tennis_ratings.write(tmp_path / "m.gz", tmp_path / "start.csv")
    for m in tennis_ratings.load(tmp_path / "m.gz")[1]["atp"]:
        T.add_match(r, m)
    back, until = T.start_ratings("atp", tmp_path / "start.csv")
    assert until == (date(2026, 12, 1) - T.EPOCH).days and "3 players" in capsys.readouterr().out
    assert back.last == r.last and back.finished == r.finished and set(back.on) == set(r.on)
    for p in ("1", "2", "11"):
        for on in T.SURFACES:
            assert back.rating(p, on, until) == pytest.approx(r.rating(p, on, until), abs=.01)
    with open(tmp_path / "start.csv", encoding="utf-8") as f:
        assert len(list(csv.reader(f))) == 2 + 3


@pytest.mark.parametrize(("place", "event", "day", "on"), [
    ("Paris, France", "Roland Garros", date(2027, 5, 25), "clay"), ("Paris, France", "Rolex Paris Masters", date(2026, 11, 1), "hard"),
    ("Paris, France", "Olympics", date(2024, 7, 28), "clay"), ("London, Great Britain", "Wimbledon", date(2027, 7, 1), "grass"),
    ("London, Great Britain", "ATP Finals", date(2019, 11, 12), "hard"), ("Stuttgart, Germany", "Boss Open", date(2027, 6, 9), "grass"),
    ("Stuttgart, Germany", "Porsche Grand Prix", date(2027, 4, 20), "clay"), ("São Paulo, Brazil", "SP Open", date(2026, 9, 9), "hard"),
    ("Kitzbühel, Austria", "Generali Open", date(2027, 7, 20), "clay"), ("Halle, Germany", "Terra Wortmann", date(2027, 6, 15), "grass"),
    ("Melbourne, Australia", "Australian Open", date(2027, 1, 18), "hard"), (None, "", date(2027, 1, 1), "hard")])
def test_the_city_and_the_month_give_the_surface(place, event, day, on):
    assert T.surface(place, event, day) == on


# ---------------------------------------------------------------- reading the board
def test_a_finished_match_as_a_row():
    m = _match(5, "11", "2", -20, "STATUS_FINAL", [(6, 4), (3, 6), (7, 6)], winner="11")
    r = T.read("atp", _event(m), m)
    assert (r["game_id"], r["home_id"], r["home_name"], r["away_name"]) == ("5-2-11", "2", "Bo Berg", "Li Xu")    # 2 before 11
    assert (r["status"], r["home_score"], r["away_score"], r["winner"]) == ("final", 1, 2, "away")
    assert (r["home_games"], r["away_games"], r["best_of"], r["surface"], r["time_known"]) == (16, 16, 3, "hard", 1)
    assert (r["event_id"], r["event"], r["round"], r["place"]) == ("77-2027", "Test Open presented by A Bank", "Round 2", "Miami, USA")
    assert r["game_date"] == "2027-03-09" and r["season"] == 2027 and r["neutral"] == 1
    coming = _match(5, "11", "2")
    assert T.read("atp", _event(coming), coming)["winner"] is None and len(list(T.singles("atp", {"events": [_event(m, coming)]}))) == 2


@pytest.mark.parametrize("other", ["TBD", "Bye", "1"])
def test_a_match_without_two_known_players_is_no_match_yet(other):
    m = _match(5, "1", other)
    assert T.read("atp", _event(m), m) is None and T.board("atp", {"events": [_event(m)]}) == {}


def test_best_of_five_is_for_men_in_the_main_draw_of_a_major():
    m, q = _match(5, "1", "2"), _match(6, "1", "2", turn="Qualifying 2nd Round")
    assert [T.read(lg, _event(x, major=major), x)["best_of"] for lg, x, major in (
        ("atp", m, True), ("atp", q, True), ("atp", m, False), ("wta", m, True))] == [5, 3, 3, 3]


def test_a_final_with_a_set_missing_has_no_score():
    m = _match(5, "1", "2", -3, "STATUS_FINAL", [(6, 4), (3, 6)], winner="1")
    r = T.read("atp", _event(m), m)
    assert (r["status"], r["home_score"], r["away_score"], r["winner"]) == ("final", None, None, "home")


@pytest.mark.parametrize(("status", "stored"), [
    ("STATUS_RETIRED", "retired"), ("STATUS_WALKOVER", "walkover"), ("STATUS_DEFAULTED", "defaulted"),
    ("STATUS_CANCELED", "cancelled"), ("STATUS_IN_PROGRESS", "live"), ("STATUS_SUSPENDED", "live"), ("STATUS_POSTPONED", "scheduled")])
def test_what_the_other_states_are_stored_as(status, stored):
    m = _match(5, "1", "2", -1, status, [(6, 4)], winner="1")
    assert T.read("atp", _event(m), m)["status"] == stored and T.read("atp", _event(m), m)["home_score"] is None


# ---------------------------------------------------------------- the pipeline
def test_a_match_is_predicted_once_and_settled_by_the_sets(board):
    assert _run(board, _match(5, "1", "2"), _match(6, "4", "3")) == {"refreshed": 2, "settled": 0, "predicted": 2}
    before = daily.load_predictions("atp", board.db)
    r, day = _start(NOW.date()), T.day_number(NOW) + 1
    want = T.chance("atp", r.rating("1", "hard", day) - r.rating("2", "hard", day))
    assert before.set_index("game_id")["home_win_prob"]["5-1-2"] == pytest.approx(want) and want > .6
    assert set(before["model_version"]) == {"atp-ratings-v1"} and before["ml_home"].isna().all()
    assert _run(board, _match(5, "1", "2", 21), _match(6, "4", "3"), now=NOW + timedelta(hours=1))["predicted"] == 0
    done = _match(5, "1", "2", 21, "STATUS_FINAL", [(6, 4), (6, 7), (6, 1)], "1"), _match(6, "4", "3", 20, "STATUS_FINAL", [(6, 0), (6, 1)], "4")
    assert _run(board, *done, now=NOW + timedelta(hours=24)) == {"refreshed": 2, "settled": 2, "predicted": 0}
    after = daily.load_predictions("atp", board.db)
    same = ["prediction_id", "home_win_prob", "created_at", "home_games"]
    assert after[same].equals(before[same]) and after.set_index("game_id")["correct"].to_dict() == {"5-1-2": 1, "6-3-4": 0}
    p = T.picks(board.db).to_dict("records")
    assert [(r["pick"], r["other"], T.state(r), T.sets(r)) for r in p] == [
        ("Carl Cole", "Dan de Jong", "lost", "0-2"), ("Ana Alvarez", "Bo Berg", "won", "2-1")]
    assert messages.results_line("atp", board.db, date(2027, 3, 11)) == \
        "_Tennis men picks yesterday 1-1 (50%) · to date 1-1 (50%) (tracking)._"


@pytest.mark.parametrize(("hours", "timed", "predicted"), [
    (35, True, 1), (37, True, 0), (11, False, 1), (13, False, 0), (0.5, True, 1), (-0.5, True, 0)])
def test_a_match_is_predicted_in_the_day_and_a_half_before_it(board, hours, timed, predicted):
    assert _run(board, _match(5, "1", "2", hours, timed=timed))["predicted"] == predicted


def test_the_result_of_the_same_day_does_not_count_and_the_day_before_does(board):
    done = [_match(8, "3", "2", -20, "STATUS_FINAL", [(6, 0), (6, 0)], "3"), _match(9, "4", "1", -2, "STATUS_FINAL", [(6, 0), (6, 0)], "4")]
    _run(board, *done, _match(5, "1", "2", 8))
    r, day = _start(NOW.date()), T.day_number(NOW)
    r.add(day - 1, "hard", "2", "3", False, (0, 12))
    want = T.chance("atp", r.rating("1", "hard", day) - r.rating("2", "hard", day))
    assert daily.load_predictions("atp", board.db)["home_win_prob"][0] == pytest.approx(want)


def test_a_new_player_gets_no_prediction(board):
    assert _run(board, _match(5, "1", "5"))["predicted"] == 0 and T.picks(board.db).empty


def test_a_replaced_player_makes_another_match_and_the_old_one_is_called_off(board):
    _run(board, _match(5, "1", "2"))
    assert _run(board, _match(5, "1", "4"), now=NOW + timedelta(hours=2)) == {"refreshed": 1, "settled": 0, "predicted": 1}
    assert _games(board)["status"].to_dict() == {"5-1-2": "cancelled", "5-1-4": "scheduled"}
    assert [(T.state(r, NOW), r["other"]) for r in T.picks(board.db).to_dict("records")] == [
        ("cancelled", "Bo Berg"), ("upcoming", "Dan de Jong")]


def test_a_match_that_the_draw_no_longer_lists_is_called_off_a_day_after_its_start(board):
    _run(board, _match(5, "1", "2"), _match(6, "3", "4"))
    for hours, status in ((25, "scheduled"), (45, "cancelled")):
        _run(board, _match(6, "3", "4"), now=NOW + timedelta(hours=hours))
        assert _games(board)["status"]["5-1-2"] == status
    _run(board, now=NOW + timedelta(days=5))                              # the whole tournament is missing: nothing to go by
    assert _games(board)["status"]["6-3-4"] == "scheduled"


def test_a_match_listed_under_two_numbers_gets_one_prediction(board):
    assert _run(board, _match(5, "1", "2"), _match(8, "2", "1", 21))["predicted"] == 1
    assert _run(board, _match(5, "1", "2"), _match(8, "2", "1", 21), now=NOW + timedelta(hours=1))["predicted"] == 0


def test_a_feed_that_does_not_answer_is_reported_and_asked_again_from_the_same_day(board):
    _run(board)
    first, board.asked, board.broken = board.asked, [], True
    with pytest.raises(requests.ConnectionError):
        _run(board, now=NOW + timedelta(days=4))
    board.broken = False
    _run(board, now=NOW + timedelta(days=5))
    assert (first[0], first[-1]) == ("20270217", "20270312")                      # from the day before the ratings file ends
    assert board.asked == ["20270309", "20270312", "20270315", "20270317"]        # every third day, and two days ahead


def test_one_failed_answer_is_asked_for_again(board, monkeypatch):
    get, left = requests.Session.get, [2]

    def shaky(self, url, **k):
        left[0] -= 1
        if left[0] >= 0:
            raise requests.ConnectionError("no answer")
        return get(self, url, **k)
    monkeypatch.setattr(requests.Session, "get", shaky)
    assert _run(board, _match(5, "1", "2"))["predicted"] == 1


def test_the_newest_model_version_is_the_pick_of_a_match(board, monkeypatch):
    _run(board, _match(5, "1", "2"))
    monkeypatch.setitem(daily.MODEL_VERSION, "atp", "atp-ratings-v2")
    monkeypatch.setattr(T, "chance", lambda *_: .2)
    _run(board, _match(5, "1", "2"), now=NOW + timedelta(hours=1))
    assert len(daily.load_predictions("atp", board.db)) == 2
    assert T.picks(board.db)[["pick", "prob"]].values.tolist() == [["Bo Berg", .8]]


def test_a_stand_in_date_is_no_alarm_for_three_days(board):
    _run(board, *(_match(i, "1", "2", -80, timed=False) for i in range(5, 9)))
    assert health.overdue("atp", board.db, NOW) == 0 and health.overdue("atp", board.db, NOW + timedelta(hours=5)) == 4
    assert "more than 84 h ago" in health.problems(["atp"], {}, board.db, NOW + timedelta(hours=5))[0][1]
    assert health.overdue_hours("epl") == 12


def test_the_tools_for_team_sports_do_not_take_tennis(capsys):
    with pytest.raises(SystemExit):
        cli.main(["refresh", "atp"])
    assert "invalid choice" in capsys.readouterr().err


# ---------------------------------------------------------------- words
@pytest.mark.parametrize(("status", "hours", "timed", "correct", "state"), [
    ("scheduled", 5, 1, None, "upcoming"), ("scheduled", -1, 1, None, "started"), ("scheduled", -60, 0, None, "upcoming"),
    ("scheduled", -73, 0, None, "started"), ("live", -1, 1, None, "started"), ("live", -1, 0, None, "started"),
    ("final", -5, 1, 1, "won"), ("final", -5, 1, 0, "lost"), ("final", -5, 1, None, "started"), ("retired", -5, 1, None, "retired"),
    ("walkover", 5, 1, None, "walkover"), ("cancelled", 5, 0, None, "cancelled")])
def test_how_a_match_stands(status, hours, timed, correct, state):
    r = {"status": status, "t": pd.Timestamp(NOW) + pd.Timedelta(hours=hours), "time_known": timed, "correct": correct}
    assert T.state(r, NOW) == state


@pytest.mark.parametrize(("name", "shown"), [
    ("Brisbane International presented by ANZ", "Brisbane International (men)"), ("Miami Open", "Miami Open (men)"),
    ("Internazionali BNL d'Italia", "Internazionali BNL d'Italia (men)"), ("Adelaide International", "Adelaide International (men)"),
    ("Abierto Mexicano Telcel presentado por HSBC", "Abierto Mexicano Telcel (men)"), (None, "Tennis (men)")])
def test_a_tournament_is_named_without_its_sponsor(name, shown):
    assert T.tournament("atp", name) == shown


def test_what_to_type_and_tap_on_sportybet():
    r = {"league": "atp", "home_name": "Jesper de Jong", "away_name": "Félix Auger-Aliassime", "pick": "Félix Auger-Aliassime"}
    assert T.directions(r) == ('On SportyBet: search "Jong" or "Aliassime", then the winner of the match, then Félix '
                               "Auger-Aliassime.")
    assert T._word("Li Xu") == "Li Xu" and T._word("Mimi Xu") == "Mimi" and T._word("Iga Świątek") == "Swiatek"


# ---------------------------------------------------------------- the Accumulator Builder and saved slips
def _pool(board, days=5, now=NOW):
    return A.pool(days, now=now, db_path=board.db)


def test_the_builder_offers_matches_with_a_start_time(board):
    _run(board, _match(5, "1", "2", 20), _match(6, "3", "4", 8, timed=False), _match(7, "1", "4", 30, timed=True))
    _run(board, _match(5, "1", "2", 20), league="wta", name="Dubai", now=NOW)
    p = _pool(board)
    assert sorted(p["key"]) == ["atp:5-1-2:pick", "atp:7-1-4:pick", "wta:5-1-2:pick"] and p["prob"].is_monotonic_decreasing
    r = p.set_index("key").loc["atp:5-1-2:pick"]
    assert (r["sport"], r["competition"], r["match"], r["market"], r["side"]) == (
        "Tennis", "Tennis - Test Open (men)", "Ana Alvarez vs Bo Berg", "Ana Alvarez to win", "home")
    assert pd.isna(r["price"]) and A.kind(r["sport"], r["side"]) == "Tennis" and "Tennis" in A.KINDS
    assert _pool(board, days=1)["key"].str.startswith(("atp:5", "wta:5")).all() and len(_pool(board, now=NOW + timedelta(days=2))) == 0


def test_a_moved_match_keeps_its_place_in_the_builder_and_a_started_one_leaves_it(board):
    _run(board, _match(5, "1", "2", 2))
    _run(board, _match(5, "1", "2", 6), now=NOW + timedelta(hours=1))
    assert _pool(board, now=NOW + timedelta(hours=3))["t"].tolist() == [pd.Timestamp(NOW) + pd.Timedelta(hours=6)]
    _run(board, _match(5, "1", "2", 6, "STATUS_IN_PROGRESS", [(1, 0)]), now=NOW + timedelta(hours=3))
    assert _pool(board, now=NOW + timedelta(hours=3)).empty


def _leg(gid="5-1-2", side="home", league="atp", t="2027-03-11T08:00:00+00:00"):
    return {"key": f"{league}:{gid}:pick", "match_key": f"{league}:{gid}", "sport": "Tennis", "competition": "Tennis - Test Open (men)",
            "match": "Ana Alvarez vs Bo Berg", "t": t, "market": f"{'Ana Alvarez' if side == 'home' else 'Bo Berg'} to win",
            "side": side, "prob": .7, "price": None}


@pytest.mark.parametrize(("status", "sets", "home", "away"), [
    ("STATUS_FINAL", [(6, 4), (6, 4)], "won", "lost"), ("STATUS_FINAL", [(6, 4), (4, 6), (1, 6)], "lost", "won"),
    ("STATUS_RETIRED", [(6, 4), (3, 0)], "void", "void"), ("STATUS_WALKOVER", [], "void", "void"),
    ("STATUS_DEFAULTED", [(6, 4)], "void", "void"), ("STATUS_CANCELED", [], "void", "void"),
    ("STATUS_IN_PROGRESS", [(6, 4)], "pending", "pending"), ("STATUS_FINAL", [(6, 4), (4, 6)], "pending", "pending")])
def test_how_a_saved_leg_is_graded(board, status, sets, home, away):
    _run(board, _match(5, "1", "2", -2, status, sets, winner="1"))
    slips = A.grade([{"id": side, "legs": [_leg(side=side)]} for side in ("home", "away")], board.db)
    assert [s["legs"][0]["status"] for s in slips] == [home, away]


def _rows(*keys, sport="Soccer", competition=None):
    return pd.DataFrame([{"key": f"{k}:{i}:home", "match_key": f"{k}:{i}", "sport": sport, "competition": competition or k,
                          "prob": .9 - i / 100} for i, k in enumerate(keys)])


def test_men_and_women_take_one_turn_each_however_many_tournaments_they_play():
    p = pd.concat([_rows("atp", "atp", "atp"), _rows("wta"), _rows("epl", "epl")], ignore_index=True)
    p["competition"] = [f"Tennis - Open {i} ({who})" for i, who in enumerate(("men", "men", "men", "women"))] + ["Premier League"] * 2
    assert A.spread(p)["match_key"].tolist() == ["atp:0", "wta:0", "epl:0", "atp:1", "epl:1", "atp:2"]
    assert A.spread(p, p.iloc[:1])["match_key"].tolist() == ["wta:0", "epl:0", "atp:0", "epl:1", "atp:1", "atp:2"]
    assert A.spread(p, p.iloc[:0])["match_key"].tolist() == A.spread(p)["match_key"].tolist()               # nothing picked yet
    assert A.spread(p.iloc[:0], p).empty and A.spread(p.iloc[:0], p.iloc[:0]).empty


def test_the_other_sports_keep_their_turns():
    p = _rows("epl", "epl", "nba", "laliga", "epl", "nba", "ncaab", "laliga")
    p["competition"] = ["Cup (men)" if c == "epl" else c for c in p["competition"]]
    turn, picked = p.groupby("competition").cumcount(), p.iloc[[0, 1, 2]]
    assert A.spread(p)["key"].tolist() == p.loc[turn.sort_values(kind="stable").index, "key"].tolist()        # as before tennis
    turn += [picked["competition"].value_counts().get(c, 0) for c in p["competition"]]
    assert A.spread(p, picked)["key"].tolist() == p.loc[turn.sort_values(kind="stable").index, "key"].tolist()


def test_the_leg_checks_know_tennis(board):
    _run(board, _match(5, "1", "2"))
    legs = _pool(board)
    checked, _ = Q.check_legs(legs, now=pd.Timestamp(NOW), db_path=board.db)
    assert checked["fixture"].tolist() == [Q.PASS] and Q.calibration_group("Tennis", "home", "model") == ("Tennis", "winner")
    done = [_match(5, "1", "2", 20, "STATUS_FINAL", [(6, 0), (6, 0)], "1")]
    _run(board, *done, now=NOW + timedelta(hours=24))
    _run(board, *done, league="wta", now=NOW - timedelta(hours=30))
    rows = Q._league_rows(board.db, "2027-03-20")
    assert rows["sport"].tolist() == ["Tennis"] and rows["y"].tolist() == [1.0]
    _run(board, _match(6, "3", "4", 40), now=NOW + timedelta(hours=24))
    legs = _pool(board, now=NOW + timedelta(hours=24))
    _run(board, _match(6, "3", "4", 40, "STATUS_WALKOVER"), now=NOW + timedelta(hours=26))
    assert Q.check_legs(legs, now=pd.Timestamp(NOW + timedelta(hours=26)), db_path=board.db)[0]["fixture"].tolist() == [Q.FAIL]


def test_a_reminder_says_starts():
    assert slip_reminders.leg_line(_leg(), NOW) == \
        "Ana Alvarez vs Bo Berg - Ana Alvarez to win: starts Thu Mar 11 8:00 (Ghana time)"


# ---------------------------------------------------------------- a saved slip, live
def _live(status="STATUS_IN_PROGRESS", sets=(), side="home", hours=-1):
    m = _match(5, "1", "2", hours, status, sets)
    game = T.board("atp", {"events": [_event(m)]})["5-1-2"]
    return (*L.judge(_leg(side=side), game), f"{game['home']:.0f}-{game['away']:.0f}", game["clock"])


@pytest.mark.parametrize(("sets", "home", "away", "score", "clock"), [
    ([], ("behind", "level"), ("behind", "level"), "0-0", "set 1"),
    ([(4, 2)], ("winning", "level in sets, ahead in this one"), ("behind", "level in sets, behind in this one"), "0-0", "set 1, 4–2"),
    ([(6, 5)], ("winning", "level in sets, ahead in this one"), ("behind", "level in sets, behind in this one"), "0-0", "set 1, 6–5"),
    ([(6, 6)], ("behind", "level"), ("behind", "level"), "0-0", "set 1, 6–6"),
    ([(6, 4)], ("winning", "1 set ahead"), ("behind", "1 set behind"), "1-0", "set 2"),
    ([(7, 6), (0, 5)], ("winning", "1 set ahead"), ("behind", "1 set behind"), "1-0", "set 2, 0–5"),
    ([(7, 5), (4, 6), (1, 2)], ("behind", "level in sets, behind in this one"), ("winning", "level in sets, ahead in this one"), "1-1", "set 3, 1–2"),
    ([(6, 4), (6, 2), (3, 6)], ("winning", "1 set ahead"), ("behind", "1 set behind"), "2-1", "set 4"),
    ([(6, 4), (6, 2), (3, 3)], ("winning", "2 sets ahead"), ("behind", "2 sets behind"), "2-0", "set 3, 3–3")])
def test_a_match_in_play_is_judged_by_the_sets_and_then_by_the_games(sets, home, away, score, clock):
    assert _live(sets=sets) == (*home, score, clock) and _live(sets=sets, side="away") == (*away, score, clock)


def test_a_match_that_is_over_or_given_up_on_the_live_board():
    assert _live("STATUS_FINAL", [(6, 4), (6, 4)]) == ("won", "", "2-0", "final")
    assert _live("STATUS_FINAL", [(6, 4), (6, 4)], "away") == ("lost", "", "2-0", "final")
    assert _live("STATUS_RETIRED", [(6, 4), (1, 0)])[:2] == ("void", "a player gave up, SportyBet has its own rule for it")
    assert _live("STATUS_WALKOVER")[:2] == ("void", "not played") and _live("STATUS_CANCELED")[:2] == ("void", "called off")


def test_live_slips_reads_the_board_of_the_tour(board, monkeypatch):
    now = pd.Timestamp(NOW)
    legs = [_leg(t="2027-03-10T11:00:00+00:00"), _leg("6-3-4", t="2027-03-10T11:30:00+00:00"), _leg("7-1-4", t="2027-03-10T15:00:00+00:00")]
    board.events["atp"] = [_event(_match(5, "1", "2", -1, "STATUS_IN_PROGRESS", [(6, 4), (2, 1)]), _match(6, "3", "4", -.5), _match(7, "1", "4", 3))]
    slips = [{"id": "a", "title": "T", "legs": [{**leg, "status": "pending"} for leg in legs]}]
    asked = L.wanted(slips, {}, now)
    boards = L.boards(asked)
    assert asked == [("atp", "20270310")] and set(boards) == set(asked)
    (s,) = L.follow(slips, {}, boards, now)
    assert [(x["state"], x["score"], x["clock"], x["note"]) for x in s["legs"]] == [
        ("winning", "1–0", "set 2, 2–1", "1 set ahead"), ("waiting", "", "", "waiting for its court"), ("waiting", "", "", "")]
    html = cards.live_slip({**s, "title": "T"})
    assert "Ana Alvarez to win" in html and "set 2, 2–1" in html
    stored = {("atp", "5-1-2"): {"status": "retired", "start": now, "home_score": None, "away_score": None}}
    slips[0]["legs"][0]["status"] = "void"
    assert L.follow(slips, stored, {}, now)[0]["legs"][-1]["note"] == "a player gave up, SportyBet has its own rule for it"


# ---------------------------------------------------------------- the phone
def _phone(board, hour, day=10):
    now = datetime(2027, 3, day, hour, 1, tzinfo=UTC)
    if msg := T.phone_message(now, board.db):
        health.mark_sent(msg[2], board.db)
    return msg


def test_the_phone_gets_the_surest_picks_twice_a_day_and_each_of_them_once(board):
    early = datetime(2027, 3, 10, 5, 0, tzinfo=UTC)
    listed = [_match(5, "1", "2", 5, now=early), _match(6, "3", "4", 20, now=early), _match(9, "2", "3", 16, now=early)]
    _run(board, *listed, now=early)
    chance = T.picks(board.db).set_index("game_id")["prob"]
    assert .6 < chance["9-2-3"] < chance["5-1-2"] < .8 and chance["6-3-4"] < .6
    assert _phone(board, 5) is None                                                            # before 6:00 in Ghana
    title, body, keys = _phone(board, 6)
    assert title == "2 tennis picks · Wed 10 Mar" and keys == ["tennis:2027-03-10:1", "tennis:atp:5-1-2", "tennis:atp:9-2-3"]
    assert f"👉 Ana Alvarez to win: {chance['5-1-2']:.0%} likely, fair odds {1 / chance['5-1-2']:.2f}" in body
    assert "Wed 10:00 · Test Open (men)" in body and "void" in body and "Dan de Jong" not in body
    listed += [_match(7, "1", "4", 20, now=early), _match(8, "1", "3", 27, now=early)]         # the order of play came out
    _run(board, *listed, now=early + timedelta(hours=3))
    assert _phone(board, 8) is None and _phone(board, 14) is None                              # one message before 15:00
    title, body, keys = _phone(board, 15)
    assert title.startswith("1 tennis pick ·") and keys == ["tennis:2027-03-10:2", "tennis:atp:7-1-4"]     # 9 was sent already
    assert "Thu 01:00" in body and _phone(board, 16) is None and _phone(board, 23) is None
    assert _phone(board, 6, 11)[2] == ["tennis:2027-03-11:1", "tennis:atp:8-1-3"]              # 8:00 was for this morning


def test_the_message_stops_at_ten_and_leaves_out_what_pays_too_little(board, monkeypatch):
    rows = [{"league": "wta", "game_id": f"{i}-1-2", "home_name": f"H{i}", "away_name": f"A{i}", "pick": f"H{i}", "event": "Open",
             "status": "scheduled", "time_known": 1, "t": pd.Timestamp(NOW) + pd.Timedelta(hours=1), "prob": p}
            for i, p in enumerate([.81, .8, .59, .6, *[.7 + i / 1000 for i in range(12)]])]
    rows += [{**rows[4], "game_id": "x", "pick": "No time", "time_known": 0, "prob": .79}, {**rows[4], "game_id": "y", "pick": "Over", "status": "final", "prob": .79},
             {**rows[4], "game_id": "z", "pick": "Started", "t": pd.Timestamp(NOW) - pd.Timedelta(minutes=5), "prob": .79}]
    monkeypatch.setattr(T, "picks", lambda db_path=None: pd.DataFrame(rows))
    title, body, keys = T.phone_message(NOW, board.db)
    assert title.startswith("10 tennis picks") and len(keys) == 11 and "fair odds. 4 more are in the app." in body
    assert body.index("H1 to win: 80% likely, fair odds 1.25") < body.index("H15 to win") < body.index("H14 to win")
    assert not any(x in body for x in ("H0 ", "H2 ", "H3 ", "No time", "Over", "Started"))


@pytest.fixture
def pipeline(board, monkeypatch):
    """The pipeline's notification step with a phone and nothing really sent."""
    from nba_edge.cloud import notify, storage
    monkeypatch.setenv("NBA_EDGE_NTFY_TOPIC", "t")
    monkeypatch.setenv("NBA_EDGE_LEAGUES", "atp,wta")
    out = SimpleNamespace(sent=[], pushed=0, ok=True)
    monkeypatch.setattr(notify, "send", lambda title, msg, **k: out.sent.append((title, k.get("page"))) or out.ok)
    monkeypatch.setattr(storage, "push", lambda *a, **k: setattr(out, "pushed", out.pushed + 1))
    monkeypatch.setattr(notify, "quiet_now", lambda now=None: True)                                # US night, Ghana morning
    monkeypatch.setattr(T, "phone_message", lambda: None if len(read_sql(
        "SELECT 1 FROM notification_log WHERE key = 'tennis:x'", path=board.db)) else ("2 tennis picks", "b", ["tennis:x", "tennis:y"]))
    return out


def test_the_pipeline_sends_it_once_and_no_message_per_tour(board, pipeline):
    from nba_edge.cloud import job
    soon = datetime.now(UTC)
    _run(board, _match(5, "1", "2", 1, now=soon), now=soon)                    # today's match: another league would list it
    pipeline.ok = False
    job._notify("cycle", ("monitor",), {}, True, "2027-03-10T06:01:00Z")
    pipeline.ok = True
    for _ in range(2):
        job._notify("cycle", ("run",), {}, True, "2027-03-10T06:16:00Z")
    assert pipeline.sent == [("2 tennis picks", "tennis")] * 2 and pipeline.pushed == 1      # not delivered: tried again, once
    assert set(read_sql("SELECT key FROM notification_log", path=board.db)["key"]) == {"tennis:x", "tennis:y"}


def test_no_tennis_message_without_tennis_and_an_error_stops_nothing_else(board, pipeline, monkeypatch, capsys):
    from nba_edge.cloud import job
    monkeypatch.setenv("NBA_EDGE_LEAGUES", "nhl")
    job._notify("cycle", ("monitor",), {}, True, "2027-03-10T06:01:00Z")
    assert pipeline.sent == []
    monkeypatch.setenv("NBA_EDGE_LEAGUES", "all")
    monkeypatch.setattr(T, "phone_message", lambda: 1 / 0)
    job._notify("cycle", ("monitor",), {}, True, "2027-03-10T06:01:00Z")
    assert "tennis picks: ZeroDivisionError" in capsys.readouterr().out


# ---------------------------------------------------------------- the AI System Operator
@pytest.mark.parametrize("text", ["Show me tennis picks", "tennis"])
def test_the_operator_says_where_the_tennis_picks_are(board, text):
    res = engine.run(text, now=NOW, db_path=board.db)
    said = f"{res.clarification} {res.notes}"
    assert "tennis is not supported by the operator" in said and "on the Tennis page and in the Accumulator Builder" in said


def test_the_operator_knows_the_page_and_the_record(board):
    assert "Tennis (Tennis Centre)" in knowledge.answer("What does the Tennis page show?", db_path=board.db).title
    assert knowledge.answer("How accurate are tennis picks?", now=NOW, db_path=board.db).lines == [
        "Tennis match winner: no settled predictions in all time."]
    assert not any("Tennis" in x for x in knowledge.answer("How accurate are the picks?", now=NOW, db_path=board.db).lines)
    _run(board, _match(5, "1", "2"), _match(6, "3", "4"))
    _run(board, _match(5, "1", "2", 20, "STATUS_FINAL", [(6, 0), (6, 0)], "1"), _match(6, "3", "4", 20, "STATUS_RETIRED", [(6, 0)], "3"),
         now=NOW + timedelta(hours=24))
    a = knowledge.answer("How accurate are tennis picks?", now=NOW, db_path=board.db)
    assert a.lines[0].startswith("Tennis match winner: 1 settled, 100.0% won") and len(a.table) == 1
    assert [x for x in knowledge.answer("How accurate are the picks?", now=NOW, db_path=board.db).lines if "Tennis" in x] == a.lines
    assert not any("Tennis" in x for x in knowledge.answer("How accurate are NBA picks?", now=NOW, db_path=board.db).lines)


# ---------------------------------------------------------------- the pages
@pytest.fixture
def played(board):
    """Two matches to come, one whose start is not known, and yesterday's: won, lost and given up."""
    now = datetime.now(UTC)
    past = [("20", "1", "2"), ("21", "3", "4"), ("22", "1", "4")]
    coming = [_match(30, "1", "2", 3, now=now), _match(31, "4", "3", 22, now=now), _match(32, "2", "3", 9, now=now, timed=False)]
    _run(board, *(_match(*x, -20, now=now) for x in past), now=now - timedelta(hours=30))
    _run(board, _match(*past[0], -20, "STATUS_FINAL", [(6, 3), (4, 6), (6, 3)], "1", now), _match(*past[1], -21, "STATUS_FINAL", [(3, 6), (3, 6)], "4", now),
         _match(*past[2], -22, "STATUS_RETIRED", [(6, 3)], "1", now), *coming, now=now)
    return board


def test_the_tennis_page(played):
    at = _open("tennis")
    shown = _all(at)
    assert "3 matches" in shown and "For 1 the start time is not out yet" in shown and "Start time not out yet" in shown
    for text in ("Ana Alvarez to win", "Test Open (men) · Round 2 · Miami, USA", "best of 3 sets", "search &quot;Alvarez&quot; or"):
        assert text in shown, text
    recent, record = (d.value for d in at.dataframe)
    assert recent["Result"].tolist() == ["✅ Won 2-1", "❌ Lost 0-2", "Void: a player gave up"]
    assert {m.label: m.value for m in at.metric} == {"Record": "1-1", "Right": "50.0%", "Void": "1",
                                                     "Stated on average": at.metric[2].value}
    assert record["Picks in the test"].sum() == 15541 and record["Picks in the app"].sum() == 2
    adds = [b for b in at.button if b.label.startswith("Add:")]
    assert sorted(b.label for b in adds) == ["Add: Ana Alvarez to win", "Add: Carl Cole to win"]              # not without a time
    next(b for b in adds if "Ana" in b.label).click().run()
    assert not at.exception and at.session_state["acc_legs"] == ["atp:30-1-2:pick"]
    at.pills(key="tn_tour").set_value("Women").run()
    assert not at.exception and "No tennis match to show right now" in _all(at) and len(at.dataframe) == 1


def test_the_tennis_page_before_the_season(db_path):
    shown = _all(_open("tennis"))
    assert "No tennis match to show right now" in shown and "first days of January" in shown and "The last seven days" not in shown


def test_today_home_search_and_the_menu(played, late):  # noqa: F811 - the imported fixture
    start = T.picks(played.db).set_index("game_id").at["30-1-2", "t"]           # in 3 hours: at night that is the next day
    day, other = ("Today", "Tomorrow") if start <= late else ("Tomorrow", "Today")
    at = _open("today", td_day=day)
    assert any(s.value.endswith("Tennis") for s in at.subheader) and "Ana Alvarez to win" in _all(at)
    assert "Ana Alvarez to win" not in _all(_open("today", td_day=other))
    assert "Start time not out yet" not in _all(at)                                            # its day may be a stand-in
    assert any(o.startswith("Tennis · ") for o in at.pills(key="td_show").options)
    at = _open("search", search_q="alva")
    assert "Tennis · 3" in [s.value for s in at.subheader]                      # a match to come and two of yesterday
    assert not set(_open("leagues").selectbox(key="lg_league").options) & {LEAGUES[k]["label"] for k in TENNIS}
    at = _app()
    assert ("tennis", "Tennis") in [(e.proto.page, e.proto.label) for e in at.get("page_link")]
    _go(at, "accumulator")
    assert "Tennis" in at.pills(key="acc_kind").options


def test_players_are_found_by_any_part_of_their_name(played):
    p, now = T.picks(played.db), pd.Timestamp.now(tz="UTC")
    assert S.tennis("jong", p, now)["game_id"].tolist() == S.tennis("DAN de", p, now)["game_id"].tolist() == ["31-3-4", "21-3-4", "22-1-4"]
    assert S.tennis("alvarez vs berg", p, now)["game_id"].tolist() == ["30-1-2", "20-1-2"]          # both players of a match
    for nothing in ("j", "vs", "nobody", "dan berg"):
        assert S.tennis(nothing, p, now).empty, nothing
    assert S.tennis("jong", p.iloc[:0], now).empty


def test_a_card_escapes_names_and_shows_the_result():
    r = {"league": "wta", "status": "final", "correct": 0, "t": pd.Timestamp(NOW), "tipoff_utc": "2027-03-10T12:00Z", "time_known": 1,
         "prob": .7, "event": "Open <1>", "round": "Final", "place": "Rome, Italy", "surface": "clay", "best_of": 3, "side": "away",
         "pick": "B <b>", "home_name": "A", "away_name": "B <b>", "home_score": 2.0, "away_score": 1.0}
    html = cards.tennis_card(r)
    assert "B &lt;b&gt; to win" in html and "Open &lt;1&gt; (women) · Final · Rome, Italy" in html and "<b>" not in html
    assert '<span class="edge-chip red">Lost 1-2</span>' in html and ">1.43<" in html and "On SportyBet" not in html


def test_a_database_from_before_tennis_gets_its_table(db_path):
    with get_connection(db_path) as conn:
        conn.execute("DROP TABLE tennis_matches")
    assert T.picks(db_path).empty and A.pool(5, now=NOW, db_path=db_path).empty
    store.upsert_games([], db_path)
    assert len(read_sql("SELECT name FROM sqlite_master WHERE name = 'tennis_matches'", path=db_path)) == 1
