"""One long slip or several short ones (slip_split), what the saved slips lost on (slip_losses), the weekly betting limit (betting_limit),
and their cards. Invented picks and slips only; the limit is kept in a temporary file."""
# ruff: noqa: F811 - a fixture comes from another test file

from __future__ import annotations

import itertools
import json
import math
import random
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from nba_edge import betting_limit as B
from nba_edge import mixed_slip_store as S
from nba_edge import slip_check as K
from nba_edge import slip_losses as L
from nba_edge import slip_split as W
from nba_edge import slip_text as T
from nba_edge.ui import cards
from tests.test_mixed_slip_store import gh  # noqa: F401 - a pretend release on GitHub


# ================================================================ one long slip or several short ones
def _unit(prob: float, odds: float | None = None, name: str = "x", picks: int = 1) -> W.Unit:
    return W.Unit(name, prob, odds or 1 / prob, picks)


def _picks(n: int, prob: float = .8, odds: float | None = 1.3) -> list[W.Pick]:
    return [W.Pick(f"Pick {i}", f"epl:{i}", "Soccer", "o15", prob, odds) for i in range(n)]


def test_the_ways_to_split_twelve_picks():
    ways = W.ways([_unit(.8, 1.3)] * 12, 12)
    assert [w.name for w in ways] == ["1 slip of 12 picks", "2 slips of 6 picks", "3 slips of 4 picks", "4 slips of 3 picks",
                                      "12 slips of 1 pick"]
    assert [w.stake for w in ways] == [12, 6, 4, 3, 1]                          # the same money each time
    long, two, three, four, singles = ways
    assert (long.something, long.ahead) == pytest.approx((.8 ** 12, .8 ** 12)) and long.most == long.least == pytest.approx(12 * 1.3 ** 12)
    assert three.something == pytest.approx(1 - (1 - .8 ** 4) ** 3)
    assert three.most == pytest.approx(3 * 4 * 1.3 ** 4) and three.least == pytest.approx(4 * 1.3 ** 4)
    assert long.something < two.something < three.something < four.something < singles.something
    assert long.back == pytest.approx((.8 * 1.3) ** 12) and singles.back == pytest.approx(.8 * 1.3)


def test_a_profit_is_more_than_all_slips_cost():
    """Three slips at even odds: one that wins brings back 2 of 3 staked, so two have to win."""
    way = W.ways([_unit(.5, math.sqrt(2))] * 6, 3)[2]
    p = .25
    assert way.name == "3 slips of 2 picks" and way.something == pytest.approx(1 - (1 - p) ** 3)
    assert way.ahead == pytest.approx(3 * p ** 2 * (1 - p) + p ** 3) and way.least == pytest.approx(2)
    exact = W.ways([_unit(.5, 2)] * 2, 2)[1]                                    # two singles at 2.00: one that wins brings back the stake
    assert exact.name == "2 slips of 1 pick" and exact.ahead == pytest.approx(.25) and exact.something == pytest.approx(.75)


def test_one_slip_alone_can_be_the_one_that_pays_least():
    singles = W.ways([_unit(.8, 1.2), _unit(.7, 1.5), _unit(.5, 3.0)], 9)[-1]
    assert singles.stake == 3 and singles.least == pytest.approx(3.6) and singles.most == pytest.approx(3 * (1.2 + 1.5 + 3.0))


def test_every_way_against_all_outcomes_counted_by_hand():
    rnd = random.Random(5)
    units = [_unit(rnd.uniform(.4, .95), rnd.uniform(1.1, 2.2), str(i)) for i in range(9)]
    for way in W.ways(units, 10):
        something = ahead = back = 0
        for wins in itertools.product((True, False), repeat=len(units)):
            won = dict(zip(units, wins, strict=True))
            p = math.prod(u.prob if won[u] else 1 - u.prob for u in units)
            pays = sum(way.stake * math.prod(u.odds for u in slip) for slip in way.slips if all(won[u] for u in slip))
            something, ahead, back = something + p * (pays > 0), ahead + p * (pays > 10 + 1e-9), back + p * pays
        assert (way.something, way.ahead, way.back) == pytest.approx((something, ahead, back / 10)), way.name


@pytest.mark.parametrize(("n", "names"), [
    (0, []), (1, []), (2, ["1 slip of 2 picks", "2 slips of 1 pick"]), (3, ["1 slip of 3 picks", "3 slips of 1 pick"]),
    (4, ["1 slip of 4 picks", "2 slips of 2 picks", "4 slips of 1 pick"]),
    (7, ["1 slip of 7 picks", "2 slips of 3 or 4 picks", "3 slips of 2 or 3 picks", "7 slips of 1 pick"]),
    (21, ["1 slip of 21 picks", "2 slips of 10 or 11 picks", "3 slips of 7 picks", "4 slips of 5 or 6 picks"])])
def test_which_ways_there_are(n, names):
    assert [w.name for w in W.ways([_unit(.7, name=str(i)) for i in range(n)], 10)] == names


def test_every_pick_is_in_one_slip_and_the_slips_are_about_equal():
    units = [_unit(p / 100, name=str(p)) for p in range(50, 98, 4)]
    for n in (2, 3, 4):
        slips = W.deal(units, n)
        assert sorted(u.name for s in slips for u in s) == sorted(u.name for u in units) and {len(s) for s in slips} == {12 // n}
        chances = sorted(W.chance(s) for s in slips)
        assert chances[-1] < 1.6 * chances[0]
    assert W.deal(units, 3) == W.deal(list(reversed(units)), 3)


def test_twenty_singles_are_quick():
    w = W.ways([_unit(.6 + i / 100, 1.5, str(i)) for i in range(20)], 20)[-1]
    assert len(w.slips) == 20 and 0 < w.ahead < w.something < 1


def test_picks_become_units():
    units, gone, real = W.group(_picks(3))
    assert [(u.prob, u.odds, u.picks) for u in units] == [(.8, 1.3, 1)] * 3 and (gone, real) == (0, True)
    units, gone, real = W.group([*_picks(1), W.Pick("No price", "epl:9", "Soccer", "o15", .5)])
    assert units[1].odds == 2 and (gone, real) == (0, False)                    # fair odds, and the page says so
    assert W.group([*_picks(1), *_picks(1)])[0] == W.group(_picks(1))[0]        # the same pick twice is one
    assert W.group([]) == ([], 0, True)
    assert W.group([W.Pick("No chance", "epl:9", "Soccer", "o15", 0.0)]) == ([], 1, True)


def test_picks_of_one_match_stay_together_or_out(monkeypatch):
    two = [*_picks(1), W.Pick("Arsenal", "epl:0", "Soccer", "home", .6, 1.5)]
    units, gone, _ = W.group([*two, *_picks(3)[1:]], lambda key: None)          # no score model: no chance for the two together
    assert (len(units), gone) == (2, 2)
    from nba_edge import accumulator as A
    seen = []
    monkeypatch.setattr(A, "combine", lambda rows, grid_fn: seen.append((list(rows["side"]), grid_fn)) or {"prob": .5})
    units, gone, real = W.group([*two, *_picks(3)[1:]], max)
    assert (len(units), gone, real) == (3, 0, False) and seen == [(["o15", "home"], max)]
    assert units[0] == W.Unit("Pick 0 + Arsenal", .5, 2, 2) and W.ways(units, 10)[0].name == "1 slip of 4 picks"


# ================================================================ what the saved slips lost on
def _leg(key: str, status: str, prob: float | None = .75, side: str = "o15", sport: str = "Soccer", competition: str = "Serie A") -> dict:
    return {"key": f"{key}:{side}", "match_key": key, "side": side, "status": status, "sport": sport, "competition": competition,
            "match": "Roma vs Lazio", "market": side, "prob": prob}


def _slip(status: str, *legs: dict) -> dict:
    return {"status": status, "legs": list(legs), "name": "x"}


@pytest.mark.parametrize(("sport", "side", "name"), [
    ("Soccer", "o15", "Over 1.5 goals"), ("Soccer", "u35", "Under 3.5 goals"), ("Soccer", "btts", "Both teams to score"),
    ("Soccer", "home", "Team to win"), ("Soccer", "away", "Team to win"), ("Soccer", "draw", "Draw"), ("Soccer", "dc1x", "Double chance"),
    ("Soccer", "dc12", "Double chance"), ("Soccer", "h1o05", "A goal in the first half"), ("NBA", "home", "NBA winner"),
    ("NCAAB", "away", "College winner"), ("NCAAB", "over141.5", "College over/under"), ("Tennis", "home", "Tennis winner"),
    ("NHL", "away", "NHL winner")])
def test_the_kind_of_a_pick(sport, side, name):
    assert L.market(sport, side) == name


def test_what_broke_the_slips():
    slips = [
        _slip("lost", _leg("serie_a:1", "lost"), _leg("serie_a:2", "won"), _leg("serie_a:3", "won", side="home")),
        # by one pick
        _slip("lost", _leg("serie_a:4", "lost"), _leg("serie_a:5", "lost", side="home"), _leg("serie_a:6", "won")),
        # by two
        _slip("lost", _leg("serie_a:7", "lost"), _leg("serie_a:8", "pending")),                    # lost, but nobody knows yet by how many
        _slip("won", _leg("serie_a:9", "won"), _leg("serie_a:10", "void")),
        _slip("pending", _leg("serie_a:11", "won"), _leg("serie_a:12", "pending")), _slip("void", _leg("serie_a:13", "void")),
        _slip("pending")]
    x = L.study(slips)
    assert (x.slips, x.lost, x.by_one, x.by_two, x.waiting) == (4, 3, 1, 1, 1)
    goals, winner = x.markets
    assert (goals.name, goals.picks, goals.lost, goals.broke, goals.alone) == ("Over 1.5 goals", 6, 3, 3, 1)
    assert (winner.name, winner.picks, winner.lost, winner.broke, winner.alone) == ("Team to win", 2, 1, 1, 0)
    assert goals.expected == pytest.approx(6 * .25) and goals.verdict == "few" and goals.share == .5
    assert x.lengths == [("1 to 3 picks", 4, 1)] and [g.name for g in x.leagues] == ["Italy - Serie A"]


def test_the_same_picks_count_once():
    """A slip of the Builder is often saved on My Slips too, and a pick is often on several slips."""
    slip = _slip("lost", _leg("serie_a:1", "lost"), _leg("serie_a:2", "won"))
    again = _slip("lost", _leg("serie_a:2", "won"), _leg("serie_a:1", "lost"))
    other = _slip("lost", _leg("serie_a:1", "lost"), _leg("serie_a:3", "won"))
    x = L.study([slip, again, other])
    assert (x.slips, x.lost, x.by_one) == (2, 2, 2)
    assert (x.markets[0].picks, x.markets[0].lost, x.markets[0].broke, x.markets[0].alone) == (3, 1, 2, 2)


def test_the_chances_and_the_lengths_have_their_groups():
    legs = [_leg(f"serie_a:{i}", "won", p) for i, p in enumerate((.55, .599, .60, .70, .795, .80, .99))]
    x = L.study([_slip("won", *legs)])
    assert [(g.name, g.picks) for g in x.chances] == [("Under 60%", 2), ("60 to 69%", 1), ("70 to 79%", 2), ("80% and more", 2)]
    slips = [_slip("won" if n == 3 else "lost", *(_leg(f"b:{n}.{i}", "won" if n == 3 or i else "lost") for i in range(n)))
             for n in (3, 4, 6, 7, 9, 10, 15)]
    assert L.study(slips).lengths == [("1 to 3 picks", 1, 1), ("4 to 6 picks", 2, 0), ("7 to 9 picks", 2, 0), ("10 picks or more", 2, 0)]


@pytest.mark.parametrize(("lost", "picks", "prob", "verdict"), [
    (9, 9, .9, "few"), (9, 10, .8, "worse"), (3, 10, .7, "as said"), (0, 40, .6, "better"), (12, 40, .7, "as said"), (24, 40, .7, "worse"),
    (4, 10, .7, "as said"), (2, 10, .7, "as said")])                                           # one more or less is chance
def test_a_verdict_needs_enough_picks_and_a_clear_difference(lost, picks, prob, verdict):
    group, = L.study([_slip("lost", *(_leg(f"serie_a:{i}", "lost" if i < lost else "won", prob) for i in range(picks)))]).markets
    assert group.verdict == verdict and group.expected == pytest.approx(picks * (1 - prob))


def test_gaps_in_saved_slips_do_no_harm():
    odd = {"key": None, "side": None, "status": "lost", "sport": None, "competition": None, "match": None, "market": None}
    x = L.study([_slip("lost", odd), _slip("lost", _leg("serie_a:1", "lost", None), {**_leg("serie_a:2", "won"), "prob": None,
                                                                                     "model_prob": .8})])
    group = next(g for g in x.markets if g.name == "Over 1.5 goals")
    assert x.slips == 2 and group.picks == 2 and group.expected is None and group.verdict == "few"      # one pick has no chance
    assert [g.name for g in x.chances] == ["80% and more"] and "None" not in [g.name for g in x.leagues]
    assert L.study([]) == L.Losses() and L.study([_slip("pending", _leg("serie_a:1", "pending"))]).waiting == 1


# ================================================================ the weekly limit
NOW = datetime(2026, 12, 30, 12, tzinfo=UTC)                  # a Wednesday; its week began on Monday the 28th


def _saved(stake: float | None, days: float = 0, **more) -> dict:
    return {"id": "x", "stake": stake, "created_at": (NOW - timedelta(days=days)).isoformat(timespec="seconds"), **more}


def _limit(amount: float | None, days: float = 0) -> dict:
    return {"amount": amount, "set_at": (NOW - timedelta(days=days)).isoformat()}


def test_the_stakes_of_this_week_are_added_up():
    slips = [_saved(20), _saved(35.5, 1), _saved(None, 1), _saved(50, 9), _saved(99, 1, removed_at="2026-12-30T10:00:00+00:00"),
             _saved(7, 2.4), _saved(5, 2.6)]                                    # the last two: Monday 02:24, Sunday 21:36
    w = B.week([_limit(100, 30)], slips, NOW)
    assert (w.start.isoformat(), w.limit, w.staked, w.slips, w.without) == ("2026-12-28", 100, 62.5, 3, 1)
    assert w.left == 37.5 and w.level == "" and w.before is None
    none = B.week([], slips, NOW)
    assert none.limit is None and none.level == "" and none.staked == 62.5 and none.over_with(1000) is None


@pytest.mark.parametrize(("staked", "level"), [(0, ""), (79.99, ""), (80, "near"), (99.99, "near"), (100, "reached"), (100.01, "over")])
def test_when_it_warns(staked, level):
    assert B.Week(B.monday(NOW), 100, staked).level == level


def test_a_stake_that_goes_over_the_limit():
    slip = _saved(20)
    w = B.week([_limit(100, 1)], [slip, _saved(60)], NOW)
    assert w.over_with(20) is None and w.over_with(20.01) == .01 and w.over_with(30) == 10      # a new slip
    assert w.over_with(40, slip) is None and w.over_with(45, slip) == 5                         # in place of its 20
    assert w.over_with(500, _saved(None, 9)) is None and w.over_with(None) is None              # a slip of last week
    assert w.over_with(500, _saved(None, removed_at="x")) is None


def test_a_limit_raised_during_the_week_says_so():
    def before(*changes):
        return B.week(changes, [], NOW).before
    assert before(_limit(100, 9), _limit(150)) == 100 and before(_limit(100, 1), _limit(150)) == 100
    assert before(_limit(100, 9), _limit(80)) is None and before(_limit(100, 9)) is None and before(_limit(150, 9), _limit(100, 8)) is None
    assert before(_limit(100, 9), _limit(None, 1), _limit(200)) == 100                          # off and on again
    assert before(_limit(100, 9), _limit(None, 8), _limit(50, 1), _limit(70)) == 50
    assert before(_limit(100, 9), _limit(200, 1), _limit(100)) is None                          # and back down
    assert B.week([_limit(150), _limit(100, 9)], [], NOW).limit == 150                          # the newest counts, wherever it stands


def test_the_week_begins_on_monday_in_ghana():
    for moment, monday in (("2026-12-28T00:00:00+00:00", "2026-12-28"), ("2026-12-27T23:59:59+00:00", "2026-12-21"),
                           ("2026-12-28T01:30:00+02:00", "2026-12-21"), ("2027-01-01T12:00:00+00:00", "2026-12-28")):
        assert B.monday(datetime.fromisoformat(moment)).isoformat() == monday


@pytest.fixture
def limit_file(tmp_path, monkeypatch):
    for name in ("NBA_EDGE_STORAGE_REPO", "NBA_EDGE_STORAGE_TOKEN", "NBA_EDGE_STORAGE_WRITE_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NBA_EDGE_BETTING_LIMIT_PATH", str(tmp_path / "limit.json"))
    monkeypatch.setenv("NBA_EDGE_MIXED_SLIPS_PATH", str(tmp_path / "slips.json"))
    return tmp_path / "limit.json"


def test_the_limit_is_kept(limit_file):
    assert B.load() == [] and not limit_file.exists()
    B.save(100, NOW - timedelta(days=9))
    B.save("150.004", NOW)
    assert [r["amount"] for r in B.load()] == [100, 150] and B.week(B.load(), [], NOW).before == 100
    B.save(None, NOW + timedelta(hours=1))
    assert B.week(B.load(), [], NOW).limit is None and len(json.loads(limit_file.read_text())) == 3
    assert not (limit_file.parent / "slips.json").exists()                      # the saved slips are not touched
    for i in range(B.KEEP + 5):
        B.save(10 + i, NOW + timedelta(hours=2 + i))
    assert len(B.load()) == B.KEEP and B.load()[-1]["amount"] == 10 + B.KEEP + 4


@pytest.mark.parametrize("amount", [0, -5, .001, float("nan"), float("inf"), "abc", True, 2_000_000])
def test_no_limit_that_is_no_amount(limit_file, amount):
    with pytest.raises(ValueError, match="positive amount"):
        B.save(amount)
    assert not limit_file.exists()


@pytest.mark.parametrize("text", [
    "{}", "[1]", "[{}]", '[{"amount": 5}]', '[{"amount": 5, "set_at": "x"}]', '[{"amount": 5, "set_at": 7}]', "[", "null",
    '[{"amount": NaN, "set_at": "2026-12-30T12:00:00+00:00"}]', '[{"amount": "5", "set_at": "2026-12-30T12:00:00+00:00"}]',
    '[{"amount": true, "set_at": "2026-12-30T12:00:00+00:00"}]', '[{"amount": 0, "set_at": "2026-12-30T12:00:00+00:00"}]',
    '[{"set_at": "2026-12-30T12:00:00+00:00"}]'])
def test_a_damaged_file_is_refused_and_never_replaced(limit_file, text):
    limit_file.write_text(text)
    with pytest.raises(S.StoreError):
        B.load()
    with pytest.raises(S.StoreError):
        B.save(50)
    assert limit_file.read_text() == text


def test_the_limit_in_the_cloud(gh, limit_file, monkeypatch):
    """On the private release, in a file of its own: first there is none, and the saved slips stay as they are."""
    monkeypatch.setenv("NBA_EDGE_STORAGE_REPO", "owner/data")
    monkeypatch.setenv("NBA_EDGE_STORAGE_TOKEN", "read-token")
    monkeypatch.setenv("NBA_EDGE_STORAGE_WRITE_TOKEN", "write-token")
    others = [gh.add(name, b"[]") for name in ("accumulators.json", "mixed_slips.json", "nba_edge.db.gz")]
    assert B.load() == [] and not gh.writes()
    B.save(100, NOW)
    B.save(None, NOW + timedelta(days=1))
    assert [r["amount"] for r in B.load()] == [100, None] and len(gh.named("betting_limit.json")) == 1 and not limit_file.exists()
    assert all(gh.assets[x["id"]]["data"] == b"[]" for x in others) and len(gh.assets) == 4
    monkeypatch.delenv("NBA_EDGE_STORAGE_WRITE_TOKEN")
    before = len(gh.writes())
    with pytest.raises(S.StoreError, match="NBA_EDGE_STORAGE_WRITE_TOKEN"):
        B.save(50)
    assert len(B.load()) == 2 and len(gh.writes()) == before


# ================================================================ the cards
@pytest.mark.parametrize(("p", "said"), [
    (0, "0%"), (.0004, "under 1%"), (.0099, "under 1%"), (.01, "1.0%"), (.046, "4.6%"), (.0994, "9.9%"), (.0996, "10%"), (.5, "50%"),
    (.746, "75%"), (.9949, "99%"), (.996, "over 99%"), (1, "100%")])
def test_a_chance_in_words(p, said):
    assert cards.share(p) == said


BAD = "<script>alert(1)</script>"


def test_pasted_text_is_only_text():
    """Whatever somebody pasted stands on the page as words, never as code."""
    leg = T.Leg(BAD, f"{BAD}&", "", f"over {BAD}", T.WORDS, 1.5)
    page = cards.checked_leg(1, K.Checked(leg, K.UNREAD, why=f"What is {BAD}?", notes=(BAD,)))
    game = K.Game("epl", "1", BAD, "Everton", pd.Timestamp("2026-12-30T15:00:00Z"))
    page += cards.checked_leg(2, K.Checked(T.Leg("Arsenal", "", "home", BAD), K.OPEN, game, "home", .7, K.APP, better={
        "market": BAD, "prob": .8, "sport": "Soccer", "competition": BAD, "match": f"{BAD} vs Everton"}))
    page += cards.loss_rows([L.Group(BAD, 3, 1, .8, 1)]) + cards.length_rows([(BAD, 1, 1)])
    page += cards.slip_way(W.ways([_unit(.5), _unit(.5)], 10)[0], True)
    assert "<script" not in page and page.count("&lt;script&gt;alert(1)&lt;/script&gt;") >= 8


def test_the_card_of_a_checked_pick():
    game = K.Game("epl", "1", "Arsenal", "Everton", pd.Timestamp("2026-12-30T15:00:00Z"))
    leg = T.Leg("Arsenal", "Everton", "over2.5", "Over 2.5", odds=1.8)
    html = cards.checked_leg(3, K.Checked(leg, K.OPEN, game, "over2.5", .55, K.APP, .68))
    for words in ("3. Over 2.5 goals", "Arsenal vs Everton", "England - Premier League", "Wed Dec 30 15:00",
                  "On your slip: Arsenal vs Everton, Over 2.5", "Pays 1.80, fair odds 1.82", "55%", ">App<", ">Risky<", "odds say 68%"):
        assert words in html, words
    html = cards.checked_leg(1, K.Checked(leg, K.OPEN, game, "over2.5", .4, K.ODDS))
    assert ">Bookmakers<" in html and ">Weak<" in html
    html = cards.checked_leg(1, K.Checked(leg, K.OPEN, game, "over2.5", why="No odds yet."))
    assert ">No number<" in html and "No odds yet." in html and "%" not in html and "fair odds" not in html
    day = K.Game("atp", "1", "Carlos Alcaraz", "Jannik Sinner", pd.Timestamp("2026-12-30T00:00:00Z"), timed=False)
    assert ">Wed Dec 30<" in cards.checked_leg(1, K.Checked(T.Leg("Sinner", "", "home", "Sinner"), K.OPEN, day, "away", .7, K.APP))


def test_every_state_has_a_word():
    states = {v for k, v in vars(K).items() if k.isupper() and isinstance(v, str) and k not in ("APP", "ODDS")}
    assert states == set(cards.STATE)


def test_the_cards_of_the_split_and_of_the_losses():
    long, *_, singles = W.ways([_unit(.8, 1.3, str(i)) for i in range(6)], 12)
    html = cards.slip_way(long, True)
    assert "1 slip of 6 picks" in html and "It wins" in html and "At least one wins" not in html and "GHS 12.00<" in html
    html = cards.slip_way(singles, False)
    assert "GHS 2.00 on each" in html and "You make a profit" in html and "from 2.60" in html and "come back" not in html
    fair = W.ways([_unit(.8, 1.2, str(i)) for i in range(6)], 12)[0]
    assert "On average 78 of every 100 staked come back." in cards.slip_way(fair, True) and "come back" not in cards.slip_way(fair, False)
    worse = L.Group("Over 2.5 goals", 20, 14, 6.0, 9, 4)
    html = cards.loss_rows([worse, L.Group("Draw", 2, 0, None, 0)])
    assert "14 of 20 lost" in html and "6 expected · broke 9 slips (4 alone)" in html and "More than expected" in html
    assert "width:70%" in html and "left:30%" in html and "0 of 2 lost" in html and html.count("<i ") == 1


def test_the_card_of_the_week():
    monday = B.monday(NOW)
    html = cards.week_limit(B.Week(monday, 100, 40, 2))
    assert "GHS 40.00 of 100.00" in html and "GHS 60.00 left until Sunday night." in html and "width:40%" in html
    assert "edge-chip" not in html
    html = cards.week_limit(B.Week(monday, 100, 85.5, 2, 1, 70))
    assert "Almost there" in html and "1 slip of this week has no stake yet, so it is not counted." in html
    assert "You raised the limit this week, from GHS 70.00." in html
    assert "2 slips of this week have no stake yet, so they are not counted." in cards.week_limit(B.Week(monday, 100, 0, 0, 2))
    html = cards.week_limit(B.Week(monday, 100, 130))
    assert "You are GHS 30.00 over." in html and "Over your limit" in html and "width:100%" in html
    assert "Limit reached" in cards.week_limit(B.Week(monday, 100, 100)) and "<span style" not in cards.week_limit(B.Week(monday, 100))
