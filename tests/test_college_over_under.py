"""College picks that can be placed on SportyBet (leagues.playable): an Over/Under beside the winner, which SportyBet
often locks. The rule, the phone messages, the cards and the pages. Invented games, chances and prices only."""

from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pytest
from scipy.stats import norm

from nba_edge import accumulator as A
from nba_edge.cloud import notify
from nba_edge.db import get_connection
from nba_edge.leagues import daily, messages, playable, store
from nba_edge.system_operator import knowledge
from nba_edge.ui import cards
from tests.test_accumulator import mem_store  # noqa: F401 - the saved accumulators, in memory
from tests.test_ghana_time import late  # noqa: F401 - 23:59 today in New York
from tests.test_sportybet_names_shown import _all, _open, _own_files, _stored  # noqa: F401

NOW = datetime(2026, 12, 22, 16, 0, tzinfo=UTC)
TIP = datetime(2026, 12, 23, 1, 30, tzinfo=UTC)
AUBURN, LEHIGH = "Auburn Tigers", "Lehigh Mountain Hawks"
NONE = (None, None)
SEARCH = 'On SportyBet: search "Auburn" or "Lehigh", then Over/Under (incl. overtime), then Over 141.5.'


def _put(db, gid="g", home=AUBURN, away=LEHIGH, *, t=TIP, p=.9, pred=(84., 70.), line=148.5, now=..., price=(1.2, 4.6),
         now_price=..., book=("DraftKings", "DraftKings"), score=None, league="ncaab", neutral=0,
         made="2026-12-22T15:00:00+00:00"):
    """A game and its prediction. ``line`` and ``price`` were saved with the prediction; ``now`` and ``now_price`` are
    the bookmaker's latest (the same if left out). ``book``: the bookmaker then and now."""
    now, now_price = line if now is ... else now, price if now_price is ... else now_price
    day = (t - timedelta(hours=5)).date().isoformat()
    hs, as_ = score or NONE
    game = {"league": league, "game_id": gid, "season": 2027, "game_date": day, "tipoff_utc": f"{t:%Y-%m-%dT%H:%M:%SZ}",
            "home_id": f"{gid}h", "home_name": home, "home_abbr": "HOM", "away_id": f"{gid}a", "away_name": away,
            "away_abbr": "AWY", "neutral": neutral}
    store.upsert_games([game | {"status": "final" if score else "scheduled", "home_score": hs, "away_score": as_,
                                "spread_home": -9.5, "total_line": now, "ml_home": now_price[0],
                                "ml_away": now_price[1], "odds_provider": book[1]}], db)
    row = {k: v for k, v in game.items() if k != "season"} | {
        "created_at": made, "model_version": "v1", "home_win_prob": p, "pred_home_pts": pred[0],
        "pred_away_pts": pred[1], "pred_margin": pred[0] - pred[1], "pred_total": sum(pred), "spread_home": -9.5,
        "total_line": line, "ml_home": price[0], "ml_away": price[1], "odds_provider": book[0], "home_score": hs,
        "away_score": as_,
        "correct": int((p >= .5) == (hs > as_)) if score else None, "settled_at": "x" if score else None}
    with get_connection(db) as conn:
        conn.execute(f"INSERT INTO league_predictions({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
                     list(row.values()))


def _rows(db) -> pd.DataFrame:
    return playable.add(daily.load_predictions("ncaab", db), db).set_index("game_id")


# ---------------------------------------------------------------- the pick
@pytest.mark.parametrize(("line", "now", "total", "play", "far", "lean"), [
    (148.5, 148.5, 154, "Over 141.5", 7, 5.5), (148.5, 148.5, 140, "Under 155.5", 7, 8.5),
    (148, 148, 154, "Over 141.5", 6.5, 6), (148, 148, 140, "Under 154.5", 6.5, 8),        # whole lines: never a push
    (None, 150.5, 154, "Over 143.5", 7, 3.5),                          # the line came out after the prediction
    (148.5, None, 140, "Under 155.5", 7, 8.5),
    (148.5, 152.5, 150, "Over 145.5", 7, 1.5),                         # it moved past the app's total: the side stays
    (148.5, 145.5, 147, "Under 152.5", 7, 1.5),
    (148.5, 150.5, 148.5, None, None, None), (None, None, 154, None, None, None)])
def test_the_line_is_seven_points_safer(db_path, line, now, total, play, far, lean):
    _put(db_path, line=line, now=now, pred=(total - 70, 70.))
    r = _rows(db_path).loc["g"]
    assert r["play"] == play and pd.isna(r["play_won"])
    if play:
        assert r["play_prob"] == pytest.approx(norm.cdf(far / 16.8)) and r["play_lean"] == pytest.approx(lean)
        assert r["main_line"] == (now or line)
    else:
        assert pd.isna(r["play_prob"]) and pd.isna(r["play_lean"])


def test_won_or_lost_counts_every_point(db_path):
    for gid, total, score in (("o1", 154, (72, 70)), ("o2", 154, (71, 70)), ("u1", 140, (80, 75)), ("u2", 140, (81, 75))):
        _put(db_path, gid, pred=(total - 70, 70.), score=score)
    _put(db_path, "none", line=None, score=(80, 70))
    _put(db_path, "soon")
    r = _rows(db_path)
    assert r.loc[["o1", "o2", "u1", "u2"], "play"].tolist() == ["Over 141.5"] * 2 + ["Under 155.5"] * 2
    assert r.loc[["o1", "o2", "u1", "u2"], "play_won"].tolist() == [1, 0, 1, 0]           # 142, 141, 155 and 156 points
    assert r.loc[["none", "soon"], "play_won"].isna().all()
    assert playable.tally(r) == {"picks": 5, "graded": 4, "wins": 2, "losses": 2, "hit_rate": .5}
    assert playable.tally(r.loc[["none"]]) == {"picks": 0, "graded": 0, "wins": 0, "losses": 0, "hit_rate": None}


@pytest.mark.parametrize(("p", "price", "now_price", "win_price", "is_open"), [
    (.9, (1.2, 4.6), (1.05, 9.), 1.05, True), (.9, (1.2, 4.6), (1.04, 9.), 1.04, False),   # the latest price counts
    (.9, (1.2, 4.6), NONE, 1.2, True), (.9, NONE, (1.3, 3.5), 1.3, True),
    (.9, NONE, (None, 63.), None, False), (.9, NONE, NONE, None, False),
    (.2, (4.6, 1.2), (5., 1.1), 1.1, True), (.2, (4.6, 1.2), (20., 1.01), 1.01, False)])    # the pick is the away team
def test_a_winner_without_a_real_price_is_probably_locked(db_path, p, price, now_price, win_price, is_open):
    _put(db_path, p=p, price=price, now_price=now_price)
    r = _rows(db_path).loc["g"]
    assert bool(r["win_open"]) is is_open and (pd.isna(r["win_price"]) if win_price is None else r["win_price"] == win_price)


def test_whose_line_and_prices_they_are(db_path):
    """Never SportyBet's: those are not stored."""
    for gid, book in (("latest", ("Old Book", "New Book")), ("saved", ("Old Book", None)), ("unknown", NONE)):
        _put(db_path, gid, book=book)
    assert _rows(db_path)["book"].to_dict() == {"latest": "New Book", "saved": "Old Book", "unknown": "the bookmaker"}


def test_the_words_to_search(db_path):
    teams = ["North Carolina Tar Heels", "South Carolina Gamecocks", "East Carolina Pirates", "Western Carolina Catamounts",
             "Miami Hurricanes", "Miami (OH) RedHawks", "LSU Tigers", "Memphis Tigers", "Clemson Tigers", "San José State Spartans"]
    for i, name in enumerate(teams):
        _put(db_path, f"g{i}", home=name, away=teams[i - 1], price=NONE)
    _put(db_path, "auburn")
    _put(db_path, "codes", home=None, away=None)
    words = _rows(db_path)["words"]
    assert words["auburn"] == ("Auburn", "Lehigh")
    assert words["g1"] == ("Gamecocks", "Heels")                       # four teams are called Carolina
    assert words["g5"] == ("Miami",)                                   # one word finds the game
    assert words["g6"] == ("LSU", "Miami") and words["g7"] == ("Memphis", "LSU")          # and four are Tigers
    assert words["g9"] == ("Jose", "Clemson")                          # as typed on a phone, without the accent
    assert words["codes"] == ("HOM", "AWY")
    assert playable._word("Carolina Tigers", {"carolina": 9, "tigers": 5}) == "Tigers"       # the rarer of two common words
    assert playable._word("A&M", {}) == "A&M"


def test_nothing_stored_is_no_problem(db_path):
    p = playable.add(daily.load_predictions("ncaab", db_path), db_path)
    assert p.empty and set(playable.COLUMNS) <= set(p.columns) and playable.tally(p)["picks"] == 0
    assert messages.picks_message("ncaab", db_path, NOW) is None
    assert playable.shut(A.pool(2, NOW, db_path), db_path).empty and playable.shut(pd.DataFrame(), db_path).empty


# ---------------------------------------------------------------- phone messages
def _evening(db):
    """Fourteen games, each with a clearer side than the one before, that start in another order. The app's four surest
    winners have no real price."""
    for i in range(14):
        latest = [NONE, (1.01, 30.), (1.04, 12.), (None, 63.)][i] if i < 4 else (1.05 + i / 100, 8.)
        _put(db, f"g{i:02}", f"Home{i:02} Town", f"Away{i:02} City", t=TIP + timedelta(minutes=15 * (5 * i % 14)),
             p=.99 - i / 50, price=NONE, now_price=latest,
             pred=((152 + i) - 70., 70.) if i % 2 else ((145 - i) - 70., 70.))


def test_the_message_leads_with_the_clearest_over_unders(db_path):
    _evening(db_path)
    title, body = messages.picks_message("ncaab", db_path, NOW)
    assert title == "NCAAB: 14 game(s) today, 14 Over/Under picks"
    ou, winners, foot = body.split("\n\n")
    head, chance, *rows, more = ou.split("\n")
    assert (head, more) == ("**🎯 Over / Under**", "…and 2 more in the app.")
    assert chance == "Each has about a 66% chance. On SportyBet: Over/Under (incl. overtime)."
    assert rows[0] == "**Home03 Town vs Away03 City** Wed 01:45 - Over 141.5"
    assert rows[1] == "**Home06 Town vs Away06 City** Wed 02:00 - Under 155.5"
    assert " ".join(r[6:8] for r in rows) == "03 06 09 12 04 07 10 13 02 05 08 11"        # by start, without the two closest
    head, *rows = winners.split("\n")
    assert head == "**🏆 Winners SportyBet should have open**" and len(rows) == 8
    assert rows[0] == "**Home04 Town vs Away04 City** Wed 03:00 - Home04 Town 91% @ 1.09, pred 71-70"
    assert [r[6:8] for r in rows] == [f"{i:02}" for i in range(4, 12)]                   # likeliest first, no locked one
    assert foot.startswith("_Lines and prices come from DraftKings, not SportyBet. Each line is 7 points safer")
    assert "take the nearest" in foot and "at least 1.05 are left out" in foot
    assert "Times are Ghana time." in foot and "no edge is claimed" in foot
    assert len(notify.parts(body)) == 1


def test_only_what_is_known_is_in_the_message(db_path):
    _put(db_path, "locked", price=(1.01, 30.))
    _put(db_path, "early", home="Duke Blue Devils", line=None, now=None, price=NONE)
    title, body = messages.picks_message("ncaab", db_path, NOW)
    assert title == "NCAAB: 2 game(s) today, 1 Over/Under picks"
    assert body.count(" vs ") == 1 and "Winners SportyBet" not in body and "more in the app" not in body
    assert messages.picks_message("ncaab", db_path, TIP) is None                         # both have started


def test_without_any_line_the_message_stays_as_it_was(db_path):
    _put(db_path, line=None)
    title, body = messages.picks_message("ncaab", db_path, NOW)
    assert title == "NCAAB: 1 game(s) today, 1 with odds (tracking)"
    assert body.startswith(f"**{AUBURN} vs {LEHIGH}** Wed 01:30 - {AUBURN} 90% @ 1.20, pred 84-70\n\n_Times are Ghana")
    assert "Tracking mode" in body and "Over / Under" not in body and "SportyBet" not in body


def test_the_other_leagues_keep_their_message(db_path):
    _put(db_path, league="nfl", home="Green Bay Packers", away="Chicago Bears", pred=(27., 20.), line=43.5)
    title, body = messages.picks_message("nfl", db_path, NOW)
    assert title == "NFL: 1 game(s) today, 1 with odds (tracking)" and "Tracking mode" in body
    assert "\n**🎯 Over / Under**\n**Green Bay Packers vs Chicago Bears** Over 43.5 (" in body and "· model 47" in body
    _put(db_path, "over", league="nfl", score=(30, 20), pred=(27., 20.), line=43.5)
    line = messages.results_line("nfl", db_path, date(2026, 12, 22))
    assert line.startswith("_NFL picks yesterday 1-0 (100%) · to date 1-0 (100%) · ") and line.endswith(" · O/U 1-0 (tracking)._")


def test_the_record_counts_the_same_picks(db_path):
    _put(db_path, "a", score=(80, 70))                                                    # Over 141.5 and the winner: right
    _put(db_path, "b", score=(60, 70))                                                    # both wrong
    _put(db_path, "c", score=(90, 70), t=TIP - timedelta(days=1))
    _put(db_path, "d", score=(90, 70), t=TIP - timedelta(days=1), line=None)              # no Over/Under pick
    _put(db_path, "e")                                                                    # not played yet
    line = messages.results_line("ncaab", db_path, date(2026, 12, 22))
    assert line.startswith("_NCAAB Over/Under yesterday 1-1 (50%) · to date 2-1 (67%) · winners yesterday 1-1 (50%) · "
                           "to date 3-1 (75%) · flat ")
    assert "O/U" not in line and line.endswith(" (tracking)._")
    assert messages.results_line("ncaab", db_path, date(2026, 12, 1)).startswith("_NCAAB Over/Under to date 2-1 (67%) · winners")


# ---------------------------------------------------------------- the card
def _card(db, **kw) -> str:
    _put(db, **kw)
    [r] = playable.add(daily.load_predictions("ncaab", db), db).to_dict("records")
    return cards.playable_card(r)


def test_the_card_of_a_game_to_come(db_path):
    soon = _card(db_path, t=datetime.now(UTC) + timedelta(hours=3), price=(1.09, 7.), neutral=1)
    assert f'{AUBURN}<span class="at">vs</span>{LEHIGH}' in soon and " · neutral</div>" in soon
    assert '<div class="k">Over / Under</div><div class="v">Over 141.5</div><div class="edge-meta">66% likely</div>' in soon
    assert f'<div class="v">{AUBURN}</div><div class="edge-meta">90% likely · price 1.09 at DraftKings</div>' in soon
    assert f"Pred 84–70 · At DraftKings: {AUBURN} -9.5, O/U 148.5</div>" in soon
    assert SEARCH.replace('"', "&quot;") in soon or SEARCH in soon
    assert "Won" not in soon and "Lost" not in soon and "locks" not in soon


@pytest.mark.parametrize("price", [NONE, (1.02, 20.)])
def test_the_card_says_when_the_winner_is_probably_locked(db_path, price):
    soon = _card(db_path, t=datetime.now(UTC) + timedelta(hours=3), price=price)
    assert "90% likely · SportyBet probably locks it</div>" in soon and "price" not in soon


def test_the_card_after_the_start_and_after_the_end(db_path):
    assert "On SportyBet" not in _card(db_path, t=datetime.now(UTC) - timedelta(hours=1))
    [r] = playable.add(daily.load_predictions("ncaab", db_path), db_path).to_dict("records")
    over = cards.playable_card(r | {"home_score": 60, "away_score": 90, "correct": 0, "play_won": 1.})
    assert '66% likely <span class="edge-chip green">Won</span>' in over
    assert '90% likely <span class="edge-chip red">Lost</span>' in over
    assert "Final <b>60–90</b> (150 points)" in over and "On SportyBet" not in over and "price" not in over


def test_the_card_without_a_line_and_with_odd_names(db_path):
    plain = _card(db_path, line=None)
    assert "Over / Under" not in plain and f"Pick <b>{AUBURN}</b>" in plain                # the card of the other leagues
    _put(db_path, "x", home="<b>Q</b>", away=None, book=(None, "<b>Q</b>"))
    r = _rows(db_path).reset_index().set_index("game_id", drop=False).loc["x"].to_dict()
    odd = cards.playable_card(r | {"tipoff_utc": f"{datetime.now(UTC) + timedelta(hours=1):%Y-%m-%dT%H:%M:%SZ}"})
    assert "<b>Q</b>" not in odd and "&lt;b&gt;Q&lt;/b&gt;" in odd and 'vs</span>AWY' in odd


# ---------------------------------------------------------------- the pages
@pytest.fixture
def db(db_path, late):  # noqa: F811 - the imported fixture
    """Tonight: a locked winner with a clear side, an open one with a closer side, and a game without a line."""
    before = late - timedelta(days=3)
    _put(db_path, "locked", t=late, p=.99, price=(None, 63.), pred=(90., 70.))
    _put(db_path, "open", "Memphis Tigers", "Rice Owls", t=late, p=.8, price=(1.25, 4.), pred=(70., 75.))
    _put(db_path, "bare", "Duke Blue Devils", "Army Black Knights", t=late, p=.97, line=None, price=NONE)
    _put(db_path, "won", "Yale Bulldogs", "Troy Trojans", t=before, pred=(90., 70.), score=(80, 62))
    _put(db_path, "lost", "Ohio Bobcats", "Iowa Hawkeyes", t=before, pred=(90., 70.), score=(70, 60))
    return db_path


def _cards(at) -> str:
    return "".join(h.proto.body for h in at.get("html") if "edge-teams" in h.proto.body)


def test_today_shows_the_clearest_over_unders_first(db):
    stored, at = _stored(db), _open("today")
    shown = _cards(at)
    assert shown.index("Over 141.5") < shown.index("Under 155.5") < shown.index("Duke Blue Devils")
    assert "SportyBet probably locks it" in shown and "price 1.25 at DraftKings" in shown
    assert any("7 points safer than that line. About 2 out of 3 land. If SportyBet doesn't list the line, take the "
               "nearest." in c.value for c in at.caption)
    assert _stored(db) == stored


def test_today_counts_the_games_it_leaves_out(db, late):  # noqa: F811 - the imported fixture
    for i in range(6):
        _put(db, f"m{i}", f"Team{i} One", f"Team{i} Two", t=late, pred=(80. + i, 70.))
    at = _open("today")
    assert _cards(at).count('class="edge-teams"') == 6 and "Duke Blue Devils" not in _cards(at)
    assert any(c.value == "The 6 clearest of 9 games. Tap College basketball at the top to see them all."
               for c in at.caption)
    at.pills(key="td_show").set_value("College basketball").run()                          # 8 at first, then the rest
    assert _cards(at).count('class="edge-teams"') == 8 and "Duke Blue Devils" not in _cards(at)
    at.button(key="ncaab_more").click().run()
    assert _cards(at).count('class="edge-teams"') == 9 and "Duke Blue Devils" in _cards(at) and not at.exception


def test_more_leagues_shows_the_picks_and_their_record(db):
    at = _open("leagues", lg_league="ncaab")
    shown = _cards(at)
    assert "Over 141.5" in shown and "Under 155.5" in shown and "Pick <b>Duke Blue Devils</b>" in shown
    numbers = {m.label: m.value for m in at.metric}
    assert (numbers["O/U picks"], numbers["O/U record"], numbers["O/U hit rate"]) == ("4", "1-1", "50.0%")
    table = at.dataframe[-1].value.set_index("Game")
    assert table.loc["Auburn Tigers vs Lehigh Mountain Hawks", ["Pick", "Chance", "Bookmaker's line", "Model total"]
                     ].tolist() == ["Over 141.5", .66, 148.5, 160]
    assert "Prob." not in table and "Duke Blue Devils vs Army Black Knights" not in table.index
    at.toggle(key="lg_odds").set_value(True).run()
    assert not at.exception and "Duke Blue Devils" not in _cards(at)
    assert "Auburn Tigers" in _cards(at)                               # it has a line, though the winner has no price


def test_more_leagues_on_a_day_that_is_over(db, late):  # noqa: F811 - the imported fixture
    day = (late - timedelta(days=3, hours=5)).date().isoformat()
    at = _open("leagues", lg_league="ncaab", lg_day_ncaab=day)
    shown = _cards(at)
    assert shown.count("Won</span>") == 3 and shown.count("Lost</span>") == 1              # both winners, one Over
    table = at.dataframe[-1].value.set_index("Game")
    assert table["Final total"].tolist() == [142, 130] and table["Correct"].tolist() == ["✅", "❌"]


def test_the_other_leagues_keep_their_page(db, late):  # noqa: F811 - the imported fixture
    _put(db, "nfl", "Green Bay Packers", "Chicago Bears", t=late, league="nfl", pred=(27., 20.), line=43.5)
    at = _open("leagues", lg_league="nfl")
    assert {"Lean", "Prob.", "Model - line"} <= set(at.dataframe[-1].value) and "SportyBet locks" not in _all(at)


# ---------------------------------------------------------------- locked winners elsewhere
def test_which_selections_are_probably_locked(db_path):
    _put(db_path, "none", price=NONE)
    _put(db_path, "short", price=(1.04, 12.))
    _put(db_path, "real", price=(1.05, 9.))
    _put(db_path, "moved", price=(1.2, 4.6), now_price=(1.02, 20.))
    _put(db_path, "gone", price=(1.2, 4.6), now_price=NONE)
    _put(db_path, "away", p=.1, price=(20., 1.02))
    _put(db_path, "nfl", league="nfl", price=NONE)
    pool = A.pool(2, NOW, db_path)
    shut = pool.assign(shut=playable.shut(pool, db_path)).set_index("key")["shut"].to_dict()
    winners = {k.removesuffix(":pick"): v for k, v in shut.items() if k.endswith(":pick")}
    assert winners == {"ncaab:none": True, "ncaab:short": True, "ncaab:real": False, "ncaab:moved": True,
                       "ncaab:gone": False, "ncaab:away": True, "nfl:nfl": False}
    assert sorted(set(shut) - {f"{k}:pick" for k in winners}) == [f"ncaab:{g}:points" for g in (
        "away", "gone", "moved", "none", "real", "short")] and not any(v for k, v in shut.items() if "points" in k)
    pd.testing.assert_frame_equal(A.pool(2, NOW, db_path), pool)                          # the pool itself is unchanged


def test_homes_summary_leaves_locked_winners_out(db_path):
    noon = datetime(2026, 12, 23, 0, 5, tzinfo=UTC)
    _put(db_path, "none", price=NONE, p=.99, line=None)
    left_out = "Left out: {} college basketball winner(s) that SportyBet probably locks (no price, or one under 1.05)."
    a = knowledge.briefing(db_path=db_path, now=noon, include_slips=False)
    assert a.lines[0].endswith("no other selections kick off.") and a.lines[1].startswith(left_out.format(1))
    _put(db_path, "lined", "Yale Bulldogs", "Troy Trojans", price=NONE, p=.99)               # its Over/Under stays
    a = knowledge.briefing(db_path=db_path, now=noon, include_slips=False)
    assert a.lines[0].endswith("1 selections from 1 matches (1 NCAAB). Strongest at odds of 1.25 or more, one per match:")
    assert a.lines[1] == "  Yale Bulldogs vs Troy Trojans - Over 141.5 points: 66.2%"
    assert a.lines[2].startswith(left_out.format(2)) and "the Accumulator Builder have an Over/Under pick" in a.lines[2]
    _put(db_path, "real", "Memphis Tigers", "Rice Owls", price=(1.25, 4.), p=.8)
    a = knowledge.briefing(db_path=db_path, now=noon, include_slips=False)
    text = "\n".join(a.lines)
    assert "Memphis Tigers to win: 80.0%, price 1.25" in text and AUBURN not in text and left_out.format(2) in text
    assert a.table["Match"].tolist() == ["Memphis Tigers vs Rice Owls", "Yale Bulldogs vs Troy Trojans"]


def test_a_day_without_locked_winners_says_nothing_about_them(db_path):
    a = knowledge.briefing(db_path=db_path, now=NOW, include_slips=False)
    assert a.lines[0].endswith("): no selections kick off.") and "Left out" not in "\n".join(a.lines)


def test_the_builder_marks_them_and_still_takes_them(db):
    stored = _stored(db)
    at = _open("accumulator", acc_legs=["ncaab:locked:pick"], acc_odds=0, acc_by_name=True)
    mark = " · SportyBet probably locks this winner"
    rows = [m.value for m in at.markdown if 'class="edge-leg"' in m.value]
    # the open winner first, the locked ones after it, and the picked leg under "Your legs"
    assert [("Memphis" in r, "Auburn" in r, mark in r) for r in rows] == [
        (True, False, False), (False, True, True), (False, False, True), (False, True, True)]
    options = at.multiselect(key="acc_legs")
    assert options.value == ["ncaab:locked:pick"] and any("Auburn" in o and mark in o for o in options.options)
    assert _stored(db) == stored
