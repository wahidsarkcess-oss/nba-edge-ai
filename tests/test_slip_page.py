"""The page Check a Slip (a pasted slip, one long slip or several short ones, what the saved slips lost on) and the weekly betting limit on
My Slips, in the whole app. Invented games, chances and slips only; no test uses the network."""
# ruff: noqa: F811 - the fixtures come from other test files

from __future__ import annotations

import json
import socket
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from nba_edge import accumulator as A
from nba_edge import betting_limit as B
from nba_edge import linked_legs
from nba_edge import mixed_slip as M
from nba_edge import mixed_slip_store as S
from nba_edge.db import get_connection
from tests.test_accumulator import mem_store  # noqa: F401 - the saved accumulators, in memory
from tests.test_linked_legs import GRID
from tests.test_mixed_slip_page import _login, gated  # noqa: F401 - the app behind its passwords
from tests.test_navigation import _app, _bar, _captions, _go, _leg, _links, _use
from tests.test_sportybet_names_shown import (  # noqa: F401
    ESPN,
    KEY,
    SPORTY,
    _own_files,
    _stored,
    db,
)

PAGE, SLIPS = "slip_check", "mixed_slip"
CHECK, SPLIT, LOSSES = "Check a slip", "Long or short", "Lost slips"
SLIP = "Bilbao vs Barca - Over 2.5 @1.50\nAl Ahly vs Zamalek - 1X @1.40"


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("the network was used")
    monkeypatch.setattr(socket.socket, "connect", refuse)


def _html(at) -> str:
    return "\n".join(h.proto.body for h in at.main.get("html"))


def _said(at) -> str:
    return "\n".join(x.value for kind in ("markdown", "caption", "info", "warning", "error", "success") for x in getattr(at, kind))


def _metrics(at) -> dict[str, str]:
    return {m.label: m.value for m in at.metric}


def _tap(at, label: str):
    [button] = [b for b in at.button if b.label == label]
    button.click().run()
    assert not at.exception, at.exception
    return at


def _paste(at, text: str):
    at.text_area(key="sc_text").set_value(text)
    return _tap(at, "Check this slip")


def _part(at, name: str):
    at.segmented_control(key="sc_view").set_value(name).run()
    assert not at.exception, at.exception
    return at


# ---------------------------------------------------------------- a slip from anywhere
def test_a_pasted_slip_gets_the_apps_own_chances(db):
    at = _go(_app(), PAGE)
    assert "Informational only - not betting advice." in _captions(at) and not at.metric and not at.warning
    before = _stored(db)
    _paste(at, SLIP)
    pool = A.pool(30).set_index("key")
    over, html = float(pool.loc[f"{KEY}:o25", "prob"]), _html(at)
    assert f"{SPORTY} vs Barcelona" in html and "Over 2.5 goals" in html and f">{over:.0%}<" in html and ESPN not in html
    assert "Not in the app" in html and "&quot;Al Ahly&quot; and &quot;Zamalek&quot;" in html and "Pays 1.50, fair odds" in html
    metrics = _metrics(at)
    assert metrics["Picks"] == "2" and metrics["All of them win"] == f"at most {over:.0%}" and metrics["Your slip pays"] == "2.10"
    assert "1 of the 2 picks has no number" in _said(at) and "1 without a number" in _said(at)
    assert _stored(db) == before


def test_a_slip_with_a_number_for_every_pick(db):
    at = _paste(_go(_app(), PAGE), "Bilbao vs Barcelona 1X @1.05")
    chance = float(A.pool(30).set_index("key").loc[f"{KEY}:dc1x", "prob"])
    assert _metrics(at) == {"Picks": "1", "All of them win": f"{chance:.0%}", "Your slip pays": "1.05", "Fair odds": f"{1 / chance:.2f}"}
    assert f"100 on such a slip brings back about {chance * 105:.0f}" in _said(at)


@pytest.mark.parametrize(("text", "says"), [
    ("hello, any tips for today?", "No pick was found in this text."), ("Bilbao", "No pick was found"), ("...", "No pick was found")])
def test_a_text_without_a_pick(db, text, says):
    at = _paste(_go(_app(), PAGE), text)
    assert says in _said(at) and not at.metric


def test_nothing_happens_without_a_text(db):
    at = _tap(_go(_app(), PAGE), "Check this slip")
    assert not at.metric and not at.warning and not at.error
    assert not _paste(at, "  \n ").warning


def test_a_booking_code_alone_leads_to_sportybet(db):
    at = _paste(_go(_app(), PAGE), "Sportybet code: 7B9A2F")
    assert "That is the booking code 7B9A2F. The app can't look into a code." in _said(at) and not at.metric
    [link] = [e.proto for e in at.get("link_button") if "shareCode" in e.proto.url]
    assert link.url == "https://www.sportybet.com/gh/?shareCode=7B9A2F"


def test_the_text_stays_for_this_visit_and_is_kept_nowhere(db, mem_store, tmp_path):
    before, files = _stored(db), sorted(p.name for p in tmp_path.iterdir())
    at = _paste(_go(_app(), PAGE), SLIP)
    _go(_go(at, "today"), PAGE)
    assert at.text_area(key="sc_text").value == SLIP and _metrics(at)["Picks"] == "2"
    assert _stored(db) == before and mem_store == {} and sorted(p.name for p in tmp_path.iterdir()) == files
    _tap(at, "Clear")
    assert at.text_area(key="sc_text").value == "" and not at.metric
    assert not _go(_go(at, "today"), PAGE).metric
    assert not _go(_app(), PAGE).metric                                                       # and another visitor sees nothing of it


def test_code_in_a_pasted_text_stays_text(db):
    bad = "<img src=x onerror=alert(1)>"
    at = _paste(_go(_app(), PAGE), f"Bilbao vs Barca - {bad} over 2.5\n{bad} vs Barca 1\n{bad}")
    assert "<img" not in _html(at) and "&lt;img src=x" in _html(at)
    assert "<img" not in _said(at)


def test_words_for_other_teams_and_too_many_picks_are_reported(db):
    at = _paste(_go(_app(), PAGE), "Women's football\nBilbao vs Barca over 1.5")
    assert "Your text has \"Women's\"." in _said(at)
    at = _paste(at, "\n".join(["Bilbao vs Barca over 1.5", "Al Ahly vs Zamalek 1X"] * 40))
    assert _metrics(at)["Picks"] == "60" and "so only its first 60 picks were read." in _said(at)
    at = _paste(at, "Bilbao vs Barca over 1.5\n" + "x" * 30_000)                 # the field takes any length, and the page says it
    assert _metrics(at)["Picks"] == "1" and "so only its first pick was read." in _said(at)
    at = _paste(at, "Hello\n" * 2000)
    assert "No pick was found in the first part of this very long text." in _said(at)


def test_lines_that_were_not_used_are_shown(db):
    at = _paste(_go(_app(), PAGE), f"TODAY'S BANKERS\n{SLIP}\nGood luck to all of you")
    [box] = [e for e in at.expander if "not used" in e.label]
    assert box.label == "2 lines of your text not used" and "Good luck to all of you" in box.text[0].value


# ---------------------------------------------------------------- from the slip into the Builder
def test_the_stronger_pick_of_a_match_goes_into_the_builder(db):
    at = _paste(_go(_app(), PAGE), "Bilbao vs Barca - Over 2.5")
    rows = A.pool(30)
    rows = rows[A.worth(rows) >= A.MIN_ODDS].set_index("key")
    best = rows["prob"].idxmax()
    [button] = [b for b in at.button if b.key and b.key.startswith("sc_better_")]
    assert "Stronger in this match" in _html(at)
    button.click().run()
    assert at.session_state["acc_legs"] == [best] and _bar(at)["Builder"] == "Builder :orange-badge[1]"


def test_the_safer_version_and_the_slip_itself(db):
    at = _paste(_go(_app(), PAGE), "Bilbao vs Barca - Over 2.5")
    pool = A.pool(30).set_index("key")
    worth = pool[A.worth(pool) >= A.MIN_ODDS]
    best = worth["prob"].idxmax()
    assert f"1 pick with {float(worth['prob'].max()):.0%}" in _captions(at) and "in place of every weak or risky one" in _captions(at)
    at.segmented_control(key="sc_which").set_value("As on the slip").run()
    assert f"1 pick with {float(pool.loc[f'{KEY}:o25', 'prob']):.0%}" in _captions(at)
    at.segmented_control(key="sc_which").set_value("Safer version").run()
    _tap(at, next(b.label for b in at.button if b.label.startswith("Put this pick") or b.label.startswith("Put these")))
    assert at.session_state["acc_legs"] == [best]


def test_two_picks_of_one_match_are_not_multiplied(db, monkeypatch):
    """Over 2.5 and both teams to score depend on each other: the app's score model knows their chance together."""
    monkeypatch.setattr(linked_legs.GridSource, "__call__", lambda self, key: GRID)
    at = _paste(_go(_app(), PAGE), "Bilbao vs Barca - Over 2.5\nBilbao vs Barca - GG")
    rows = A.pool(30).set_index("key", drop=False).loc[[f"{KEY}:o25", f"{KEY}:btts"]]
    linked, times = A.combine(rows, lambda key: GRID)["prob"], float(rows["prob"].prod())
    assert f"{linked:.0%}" != f"{times:.0%}" and _metrics(at)["All of them win"] == f"{linked:.0%}"
    if "sc_which" in [x.key for x in at.segmented_control]:
        at.segmented_control(key="sc_which").set_value("As on the slip").run()
    assert f"2 picks that all win {linked:.0%} of the time" in _captions(at)


def test_a_database_without_matches(db_path, mem_store):
    """The first start, or a morning on which nothing was read yet: every part opens and says that there is nothing."""
    at = _paste(_go(_app(), PAGE), "Arsenal vs Everton - Over 1.5\nCeltics vs Lakers - Celtics to win")
    assert _metrics(at) == {"Picks": "2"} and "None of the picks has a number." in _said(at)
    html = _html(at)
    assert html.count("Not in the app") == 2 and "know &quot;Arsenal&quot; and &quot;Everton&quot;" in html
    assert "The app has no match of Celtics and Lakers in the coming month." in html
    assert "This needs picks from two matches or more" in _said(_part(at, SPLIT))
    assert "No saved slip is over yet." in _said(_part(at, LOSSES))


def test_a_slip_that_the_app_has_nothing_for_offers_no_builder(db):
    at = _paste(_go(_app(), PAGE), "Al Ahly vs Zamalek - 1X")
    assert "Take it further" not in [s.value for s in at.subheader] and "None of the picks has a number." in _said(at)


# ---------------------------------------------------------------- one long slip or several short ones
def test_the_split_needs_picks(db):
    at = _part(_go(_app(), PAGE), SPLIT)
    assert "Check a slip first, or pick some legs in the Accumulator Builder." in _said(at) and not at.number_input
    _part(_paste(_part(at, CHECK), SLIP), SPLIT)
    assert "This needs picks from two matches or more, each with a chance. The slip I checked: 1 pick with one." in _said(at)


def _six(monkeypatch, price=1.3):
    rows = [_leg(f"epl:{i}:o15", .80, price=price, match=f"Home {i} vs Away {i}") for i in range(6)]
    _use(monkeypatch, *rows)
    return [r["key"] for r in rows]


def test_the_picks_of_the_builder_are_split(monkeypatch, db_path):
    at = _part(_go(_app(acc_legs=_six(monkeypatch)), PAGE), SPLIT)
    html = _html(at)
    assert [x for x in ("1 slip of 6 picks", "2 slips of 3 picks", "3 slips of 2 picks", "6 slips of 1 pick") if x not in html] == []
    assert "**1 slip of 6 picks** wins 26% of the time and then pays 48.27. With **3 slips of 2 picks**, at least one wins 95%" in _said(at)
    assert "which can be less than the 10.00 for all of them." in _said(at) and "other bookmakers' stored odds" in _captions(at)
    at.number_input(key="sc_stake").set_value(60.0).run()
    assert "GHS 60.00<" in _html(at) and "GHS 20.00 on each" in _html(at) and "then pays 289.61" in _said(at)
    at.selectbox(key="sc_way").set_value("2 slips of 3 picks").run()
    lists = [m.value for m in at.markdown if m.value.startswith("**Slip ")]
    assert len(lists) == 2 and sum(x.count("Market o15 (Home ") for x in lists) == 6 and "**Slip 1**, 51%" in lists[0]
    assert at.session_state["acc_legs"] == [f"epl:{i}:o15" for i in range(6)]                    # nothing changes in the Builder


def test_without_odds_the_payouts_are_fair_ones(monkeypatch, db_path):
    at = _part(_go(_app(acc_legs=_six(monkeypatch, float("nan"))), PAGE), SPLIT)
    assert "The payouts use fair odds" in _captions(at) and "come back" not in _html(at)


def test_a_checked_slip_and_the_builder_can_both_be_split(monkeypatch, db_path):
    keys = _six(monkeypatch)
    now = f"{datetime.now(UTC) + timedelta(hours=5):%Y-%m-%dT%H:%MZ}"
    with get_connection(db_path) as c:
        for i, (home, away) in enumerate((("Arsenal", "Everton"), ("Chelsea", "Fulham"), ("Liverpool", "Brentford"))):
            c.execute("INSERT INTO league_games(league, game_id, season, game_date, tipoff_utc, home_id, home_name, away_id, away_name, "
                      "status, updated_at) VALUES ('epl', ?, 2026, '2026-12-28', ?, 1, ?, 2, ?, 'scheduled', 'x')",
                      (str(i), now, home, away))
    at = _paste(_go(_app(acc_legs=keys), PAGE), "Arsenal vs Everton over 1.5 @1.40\nChelsea vs Fulham over 1.5 @1.40\nLiverpool win @1.40")
    _part(at, SPLIT)
    assert "**1 slip of 2 picks** wins 64% of the time and then pays 19.60" in _said(at) and "The payouts use the odds of your" in _said(at)
    assert "1 pick left out: no chance is known, or the match has started." in _captions(at)
    at.segmented_control(key="sc_source").set_value(SPLIT).run()
    assert "**1 slip of 6 picks**" in _said(at) and "left out" not in _captions(at)


# ---------------------------------------------------------------- what the saved slips lost on
def _finished(n: int, lost: int, key: str = "epl") -> dict:
    """A saved accumulator of ``n`` picks, the first ``lost`` of them lost, with the matches that decide it."""
    with get_connection() as c:
        for i in range(n):
            score = (0, 0) if i < lost else (2, 1)
            c.execute("INSERT OR REPLACE INTO league_games(league, game_id, season, game_date, tipoff_utc, home_id, home_name, away_id, "
                      "away_name, status, home_score, away_score, updated_at) VALUES (?, ?, 2026, '2026-12-01', '2026-12-01T15:00Z', 1, "
                      "'Arsenal', 2, 'Everton', 'final', ?, ?, 'x')", (key, f"{n}.{i}", *score))
    legs = [{"key": f"{key}:{n}.{i}:o15", "match_key": f"{key}:{n}.{i}", "sport": "Soccer", "competition": "Premier League",
             "match": "Arsenal vs Everton", "t": "2026-12-01T15:00:00+00:00", "market": "Over 1.5 goals", "side": "o15", "prob": .8,
             "price": None} for i in range(n)]
    return {"id": f"s{n}", "name": f"{n} legs", "created_at": "2026-12-01T10:00:00+00:00", "prob": .8 ** n, "price": None,
            "linked_matches": 0, "legs": legs}


def test_no_finished_slip_yet(db, mem_store):
    at = _part(_go(_app(), PAGE), LOSSES)
    assert "No saved slip is over yet." in _said(at) and not at.metric


def test_what_the_saved_slips_lost_on(db, mem_store):
    mem_store[A.SLIPS_ASSET] = [_finished(8, 1), _finished(7, 2), _finished(9, 3), _finished(2, 0)]
    at = _part(_go(_app(), PAGE), LOSSES)
    assert _metrics(at) == {"Finished slips": "4", "Lost": "3", "Lost by one pick": "1"}
    said, html = _said(at), _html(at)
    assert "**Over 1.5 goals** broke the most slips: 3 of 3. 3 slips would have won without such picks." in said
    assert "None of your 3 slips with 7 picks or more has won." in said and "With only 4 finished slips this can still be chance." in said
    assert "6 of 26 lost" in html and "England - Premier League" in html and "80% and more" in html and "1 of 1 won" in html
    assert [s.value for s in at.subheader] == ["By kind of pick", "By competition", "By the app's chance", "By length of the slip"]


def test_a_store_that_cannot_be_read_is_named(db, monkeypatch):
    from nba_edge import slip_live
    monkeypatch.setattr(slip_live, "saved", lambda *a, **k: ([], ["Your saved accumulators can't be read right now."]))
    at = _part(_go(_app(), PAGE), LOSSES)
    assert "can't be read right now" in _said(at) and "No saved slip is over yet" not in _said(at)


# ---------------------------------------------------------------- how to get there
@pytest.mark.parametrize(("part", "opens"), [("losses", LOSSES), ("split", SPLIT), ("other", CHECK), (None, CHECK)])
def test_a_link_can_open_a_part(db, mem_store, part, opens):
    at = _app()
    if part:
        at.query_params["part"] = part
    assert _go(at, PAGE).segmented_control(key="sc_view").value == opens


def test_the_builder_and_my_slips_lead_there(monkeypatch, db_path, mem_store):
    at = _go(_app(acc_legs=_six(monkeypatch)[:3]), "accumulator")
    assert ("slip_check", "One long slip or several short ones?") not in _links(at)              # nothing to split yet
    at.session_state["acc_legs"] = _six(monkeypatch)
    at.run()
    assert ("slip_check", "One long slip or several short ones?") in _links(at)


def test_only_the_owner_sees_the_page(gated):
    """A viewer with the Pro password has no such page, and the file alone shows them nothing."""
    assert "sc_view" in [x.key for x in _go(_login("owner-pass-1"), PAGE).segmented_control]
    with pytest.raises(ValueError, match="Could not find a navigation page"):
        _login("pro-pass-2").switch_page(f"app_pages/{PAGE}.py")
    source = (Path(__file__).resolve().parent.parent / "app_pages" / f"{PAGE}.py").read_text(encoding="utf-8")
    assert source.index('access.require("internal_pages")') < source.index("fresh.reloaded")


# ---------------------------------------------------------------- the weekly limit on My Slips
def _record(code: str, stake: float | None = None, days: int = 0) -> dict:
    t = pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=30)
    row = {**_leg("epl:1:o15", .8, match="Arsenal vs Everton"), "market": "Over 1.5 goals", "t": t}
    slip, missing = M.build([row["key"]], pd.DataFrame([row], columns=A.COLS))
    assert not missing
    r = M.new_record(M.validate(slip, {row["key"]: "1.30"}), code, stake)
    return r | {"created_at": (datetime.now(UTC) - timedelta(days=days)).isoformat(timespec="seconds")}


def _limit_box(at):
    return at.number_input(key="mix_limit")


def _card(at) -> str:
    return "\n".join(h.proto.body for h in at.main.get("html") if '"edge-card edge-limit"' in h.proto.body)


def test_the_limit_is_set_counted_and_turned_off(db):
    old = _record("K4M8QT", 500, days=9)
    for r in (_record("7B9A2F", 20), _record("3XW6ZD"), old):
        S.save(r)
    at = _go(_app(), SLIPS)
    assert not _card(at) and _limit_box(at).value is None
    _tap(at, "Save limit")
    assert "Type an amount first." in _said(at) and B.load() == []
    _limit_box(at).set_value(25.0)
    _tap(at, "Save limit")
    assert "Your weekly limit is GHS 25.00." in _said(at) and "GHS 20.00 of 25.00" in _card(at) and "Almost there" in _card(at)
    assert "1 slip of this week has no stake yet" in _card(at)
    mine = next(r for r in S.load() if r["booking_code"] == "3XW6ZD")["id"]
    at.number_input(key=f"mix_stake_{mine}").set_value(8.0).run()
    assert "This stake takes you GHS 3.00 over your weekly limit of GHS 25.00." in _said(at)
    at.button(key=f"mix_stake_save_{mine}").click().run()                                       # it warns, and saves all the same
    assert "GHS 28.00 of 25.00" in _card(at) and "Over your limit" in _card(at) and "This stake takes you" not in _said(at)
    assert {r["booking_code"]: r["stake"] for r in S.load()} == {"7B9A2F": 20, "3XW6ZD": 8, "K4M8QT": 500}
    at.number_input(key=f"mix_stake_{old['id']}").set_value(900.0).run()
    assert "This stake takes you" not in _said(at)                                              # a slip of another week
    _limit_box(at).set_value(60.0)
    _tap(at, "Save limit")
    assert "GHS 28.00 of 60.00" in _card(at) and "You raised the limit this week, from GHS 25.00." in _card(at)
    _tap(at, "Turn off")
    assert "The weekly limit is off." in _said(at) and not _card(at) and [r["amount"] for r in B.load()] == [25, 60, None]
    assert not _card(_go(_app(), SLIPS))


def test_a_new_slip_that_goes_over_the_limit_can_still_be_saved(monkeypatch, db_path):
    B.save(10)
    row = _leg("epl:1:o15", .8, price=1.3, hours=30, match="Arsenal vs Everton") | {"market": "Over 1.5 goals"}
    _use(monkeypatch, row)
    at = _go(_app(acc_legs=[row["key"]]), SLIPS)
    at.text_input(key=f"mix_odds_{row['key']}").input("1.30").run()
    at.text_input(key="mix_booking_code").input("7B9A2F").run()
    at.number_input(key="mix_stake").set_value(12.0).run()
    assert "This stake takes you GHS 2.00 over your weekly limit of GHS 10.00." in _said(at)
    at.button(key="mix_save").click().run()
    assert not at.exception and [r["stake"] for r in S.load()] == [12.0] and "GHS 12.00 of 10.00" in _card(at.run())


def test_a_limit_that_cannot_be_read_or_saved_stops_nothing(db, tmp_path, monkeypatch):
    path = Path(tmp_path / "betting_limit.json")
    S.save(_record("7B9A2F", 20))
    path.write_text("[broken")
    at = _go(_app(), SLIPS)
    assert not _card(at) and not at.error and "7B9A2F" in [c.value for c in at.code] and path.read_text() == "[broken"
    assert "Your weekly betting limit can't be read right now, so no stake is checked against it." in _captions(at)
    assert not [n for n in at.number_input if n.key == "mix_limit"]                             # nothing to change what can't be read
    path.write_text(json.dumps([{"amount": 25, "set_at": "2026-12-01T10:00:00+00:00"}]))
    at = _go(_app(), SLIPS)
    assert "of 25.00" in _card(at) and "can't be read right now" not in _captions(at)

    def fail(*a, **k):
        raise S.StoreError("The data store can't be reached.")
    monkeypatch.setattr(S, "_replace", fail)
    _limit_box(at).set_value(60.0)
    _tap(at, "Save limit")
    assert "The weekly limit was not saved. The data store can't be reached." in _said(at) and "of 25.00" in _card(at)


def test_without_the_right_to_save_the_limit_is_only_shown(db, monkeypatch):
    B.save(25)
    monkeypatch.setattr(S, "can_save", lambda: False)
    at = _go(_app(), SLIPS)
    assert "of 25.00" in _card(at) and _limit_box(at).disabled
    assert all(b.disabled for b in at.button if b.label in ("Save limit", "Turn off"))
