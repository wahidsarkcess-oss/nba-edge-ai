"""From a finished code to the bet: the button that opens SportyBet with the slip, "Save in My Slips", so that the slip can be followed
live, and "WhatsApp" (nba_edge/share.py, the end of nba_edge/booking/workflow.py, app_pages/booking_codes.py and mixed_slip.py).

The app opens none of these addresses: the owner's own phone does, after a tap. Whether SportyBet fills its betslip from the address can't
be tried from here. The provider and GitHub are the stand-ins of test_booking_codes, the codes are invented: no test uses the network."""
# ruff: noqa: F811 - the fixtures come from other test files

from __future__ import annotations

import ast
import copy
import itertools
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import pytest
import streamlit as st

from nba_edge import mixed_slip as M
from nba_edge import mixed_slip_store as S
from nba_edge import share
from nba_edge.booking import ledger as L
from nba_edge.booking import workflow as W
from nba_edge.ui import slip
from tests.test_accumulator import mem_store  # noqa: F401 - the saved accumulators, in memory
from tests.test_booking_browser import ARSENAL, BOOKING, BUILDER, MIXED, SLIPS, _app, _go
from tests.test_booking_codes import (BOOK, EPL, KEY, NBA, NOW, REPO, SPORTY, TOKEN, Answer, _pool, _row, _yes, desk, new_desk,  # noqa: F401
                                      new_ledger, provider)
from tests.test_booking_page import EPL as SOON_EPL
from tests.test_booking_page import NBA as SOON_NBA
from tests.test_booking_page import SOON, _button, _open, _restart, _session, _started_anew, _text, _tick, fixtures  # noqa: F401
from tests.test_booking_sportybet import _review

ROOT = Path(__file__).resolve().parent.parent
LIVE = "app_pages/live_slips.py"
AT = "https://www.sportybet.com/gh/?shareCode="
OPEN, SEND, SAVE = "Open on SportyBet", "WhatsApp", "Save in My Slips"
TWO = [SOON_EPL, SOON_NBA]
PICKS = ["Over 2.5 · Arsenal vs Everton", "Boston Celtics to win · Boston Celtics vs New York Knicks"]


def _links(at) -> dict[str, list]:
    """The buttons that open an address, by what stands on them, from the top."""
    out = {}
    for e in at.get("link_button"):
        out.setdefault(e.proto.label, []).append(e.proto)
    return out


def _message(url: str) -> str:
    """What stands ready to be sent in WhatsApp for this address, which must be the one that WhatsApp documents."""
    where = urlsplit(url)
    assert (where.scheme, where.netloc, where.path, where.fragment) == ("https", "wa.me", "/", "")
    asked = parse_qs(where.query, strict_parsing=True, keep_blank_values=True)
    assert list(asked) == ["text"]                            # no phone number: WhatsApp asks for the chat
    return asked["text"][0]


# ---------------------------------------------------------------- the message for WhatsApp
@pytest.mark.parametrize("text", [
    "one line", "two\nlines & more", "100% #1 a+b=c?d/e;f", "Atlético Madrid · Göteborg \u2013 Şampiyon \u201cx\u201d", "🧾 2 picks",
    "+233 and text=x&phone=1"])
def test_the_address_carries_the_whole_text_and_nothing_else(text):
    assert _message(share.whatsapp(text)) == text
    assert not set(share.whatsapp(text).partition("?text=")[2]) & set("&#+ \n?/=\"'<>")


def test_a_broken_sign_does_not_break_the_page():
    assert _message(share.whatsapp("Real \ud83d Madrid")) == "Real ? Madrid"


def test_the_message_for_a_code():
    said = share.code("SportyBet Ghana", "AB12CD", PICKS, "3.61", AT + "AB12CD")
    assert said == (f"SportyBet Ghana booking code: AB12CD\n{AT}AB12CD\n\n1. {PICKS[0]}\n2. {PICKS[1]}\n\n"
                    "Combined odds 3.61 when it was made. Compare every pick and price before you use it.")
    said = share.code("1xBet Ghana", "9XK2M", PICKS[:1])
    assert said == f"1xBet Ghana booking code: 9XK2M\n\n1. {PICKS[0]}\n\nCompare every pick and price before you use it."


def test_the_message_for_picks_without_a_code():
    said = share.picks([(PICKS[0], "Sat Dec 26 15:00"), (PICKS[1], "Sun Dec 27 1:00")], .4649)
    assert said == (f"My 2 picks\n\n1. {PICKS[0]}\n   Sat Dec 26 15:00\n2. {PICKS[1]}\n   Sun Dec 27 1:00\n\n"
                    "Kick-offs in Ghana time. Chance that all of them win: 46.5%, by the app's own estimate. "
                    "Informational only, not betting advice.")
    assert share.picks([(PICKS[0], "Sat Dec 26 15:00")], .7).startswith("My pick\n\n1. ")
    assert "Chance that it wins: 70.0%" in share.picks([(PICKS[0], "Sat Dec 26 15:00")], .7)


def test_the_module_sends_nothing_and_knows_nothing():
    tree = ast.parse((ROOT / "nba_edge/share.py").read_text(encoding="utf-8"))
    modules = {(n.module or "") if isinstance(n, ast.ImportFrom) else a.name for n in ast.walk(tree)
               if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    assert modules == {"__future__", "collections.abc", "urllib.parse"}


# ---------------------------------------------------------------- which codes can be passed on
def _made(desk, *rows) -> L.Record:
    review = _review(desk, *(rows or (EPL, NBA)))
    return desk.generate(review, _yes(review), review.fingerprint)


def test_only_a_verified_code_without_a_warning_is_sound(desk, provider):
    done = _made(desk)
    assert done.verified is True and done.warnings == () and W.sound(done)
    for change in ({"verified": False}, {"verified": None}, {"verified": "yes"}, {"warnings": ("anything",)}, {"code": ""}, {"code": "<b>"},
                   {"code": "AB 12"}, {"code": "A" * 33}, *({"status": x} for x in (L.UNKNOWN, L.SENDING, L.FAILED, L.CLEARED))):
        assert not W.sound(replace(done, **change)), change


@pytest.mark.parametrize("change", [
    {"verified": False}, {"verified": None}, {"verified": "true"}, {"total_odds": "3.20"}, {"failures": [{"index": 0}]}, {"picks": [{}]},
    {"bookmaker": {"key": "onexbet"}}, {"code": "<img src=x>"}])
def test_a_code_that_does_not_fit_the_review_is_not_sound(desk, provider, change):
    provider.answers["/book"] = lambda body: Answer(201, provider.book(body, **change))
    done = _made(desk)
    assert done.status == L.CREATED and not W.sound(done)


# ---------------------------------------------------------------- the picks behind a code
def test_the_picks_of_a_code_are_found_again_in_the_pool(desk):
    done = _made(desk, NBA, EPL)
    pairs = ((NBA["key"], "home"), (EPL["key"], "o25"))
    assert done.picks == (PICKS[1], PICKS[0]) and W.again(done, W.words(_pool(EPL, NBA)), NOW) == pairs
    others = [{**EPL, "key": "epl:2:u45", "side": "u45", "market": "Under 4.5"},
              {**NBA, "key": "nba:9:pick", "match": "Miami Heat @ Boston Celtics"}]
    assert W.again(done, W.words(_pool(*others, NBA, *others, EPL)), NOW) == pairs


def test_every_kind_of_pick_is_found_again():
    """The words of the record are made by the paid step, those of the pool by the function under test: they must be the same."""
    college = _row("ncaab:7:pick", "NCAAB", "Duke Blue Devils @ Kansas Jayhawks", "Duke Blue Devils to win", "away", .61, t=SOON,
                   competition="NCAAB")
    rows = [*(r for r in MIXED if r["key"] in ("epl:1:o25", "ligue1:2:o15", "laliga:3:o15", "nba:4:pick")), college]
    named = W.words(_pool(*MIXED, college))
    legs, problems = W.legs_from_pool([r["key"] for r in rows], _pool(*rows))
    assert problems == [] and {x.sport for x in legs} == {"football", "basketball"} and len(legs) == 5
    assert "Over 1.5 · Atletico Madrid vs Real Betis" in named and "Duke Blue Devils to win · Kansas Jayhawks vs Duke Blue Devils" in named
    for leg in legs:
        assert named[W._words_for(leg)] == [(leg.key, leg.side, leg.t)]
    record = L.Record(W.fingerprint(SPORTY, [(x.key, x.side) for x in legs]), 1, SPORTY, tuple(map(W._words_for, legs)), "9.99", NOW)
    assert W.again(record, named, pd.Timestamp.now(tz="UTC")) == tuple((x.key, x.side) for x in legs)


@pytest.mark.parametrize("now", [
    [EPL], [], [EPL, {**NBA, "side": "away", "market": "New York Knicks to win"}], [EPL, {**NBA, "side": "away"}],
    [EPL, {**NBA, "key": "nba:77:pick"}], [EPL, {**NBA, "match": "New York Knicks @ Chicago Bulls"}]])
def test_a_pick_that_is_gone_or_another_one_now_is_never_taken_for_it(desk, now):
    """One has started, all have, the side has switched (also if the words had stayed), another game of these teams, another match."""
    assert W.again(_made(desk), W.words(_pool(*now)), NOW) == ()


def test_a_code_is_only_for_its_own_picks_and_bookmaker(desk):
    done, named = _made(desk), W.words(_pool(EPL, NBA))
    assert W.again(done, named, NOW) and not W.again(replace(done, bookmaker=BOOK), named, NOW)
    assert not W.again(replace(done, picks=done.picks[:1]), named, NOW) and not W.again(replace(done, picks=()), named, NOW)
    assert not W.again(replace(done, booking="0" * 24), named, NOW)


def test_of_two_with_the_same_words_the_fingerprint_knows_which_one_it_was(desk):
    """The same teams can meet twice in a month, and a match can be in the pool twice."""
    done, second = _made(desk), [{**EPL, "key": "facup:8:o25", "match_key": "facup:8"}, {**NBA, "key": "nba:8:pick", "match_key": "nba:8"}]
    for rows in itertools.permutations([EPL, NBA, *second]):
        assert W.again(done, W.words(_pool(*rows)), NOW) == ((EPL["key"], "o25"), (NBA["key"], "home"))


def test_a_search_that_would_be_endless_is_given_up():
    """20 picks that are in the pool twice each would be a million possibilities. No code is worth that: the button is not there then."""
    rows = [{**EPL, "key": f"epl:{i}:{x}", "match": f"Home {i} vs Away {i}"} for i in range(20) for x in "ab"]
    record = L.Record("0" * 24, 1, SPORTY, tuple(f"Over 2.5 · Home {i} vs Away {i}" for i in range(20)), "9.99", NOW)
    tried, named = [], W.words(_pool(*rows))
    assert all(len(named[x]) == 2 for x in record.picks)
    real = W.fingerprint
    try:
        W.fingerprint = lambda *a: tried.append(1) or real(*a)
        assert W.again(record, named, NOW) == ()
    finally:
        W.fingerprint = real
    assert len(tried) <= 1024


# ---------------------------------------------------------------- the buttons under a code
def _to_a_code(monkeypatch, fixtures, bookmaker=None, **change):
    at = _open(monkeypatch, bookmaker=bookmaker)
    return _generate(at, fixtures, **change)


def _generate(at, fixtures, **change):
    if change:
        fixtures.answers["/book"] = lambda body: Answer(201, fixtures.book(body, **change))
    at.button(key="bc_check").click().run()
    _tick(at, "bc_yes_").check().run()
    if again := next((c for c in at.checkbox if c.key.startswith("bc_another_")), None):
        again.check().run()
    _button(at, "bc_generate_").click().run()
    assert not at.exception
    return at


def test_a_sportybet_code_opens_sportybet_with_the_slip(monkeypatch, fixtures):
    at = _to_a_code(monkeypatch, fixtures)
    [link] = _links(at)[OPEN]
    assert link.url == AT + "TEST5" and link.type == "primary"
    assert [c.value for c in at.code] == ["TEST5"]                                # it can still be copied
    text = _text(at)
    assert "If the betslip stays empty, paste the code there" in text and "Load the code in your SportyBet Ghana app" in text
    asked = len(fixtures.calls), len(fixtures.github.calls)
    at.run()
    assert _links(at)[OPEN][0].url == AT + "TEST5" and fixtures.paths().count("/book") == 1
    assert (len(fixtures.calls), len(fixtures.github.calls)) == asked             # an address on the page: the app itself opens nothing


def test_a_code_goes_to_whatsapp_with_its_picks(monkeypatch, fixtures):
    at = _to_a_code(monkeypatch, fixtures)
    [link] = _links(at)[SEND]
    assert _message(link.url) == share.code("SportyBet Ghana", "TEST5", PICKS, "3.61", AT + "TEST5")
    [record] = new_ledger().records()
    for private in (KEY, TOKEN, REPO, record.booking, record.request_id, record.idempotency_key, "credit"):
        assert not private or private not in _message(link.url)


def test_a_1xbet_code_can_be_sent_but_no_address_is_made_up_for_it(monkeypatch, fixtures):
    at = _to_a_code(monkeypatch, fixtures, bookmaker=BOOK)
    links = _links(at)
    assert list(links) == [SEND] and _message(links[SEND][0].url) == share.code("1xBet Ghana", "TEST5", PICKS, "3.61")
    assert "http" not in _message(links[SEND][0].url) and _button(at, "bc_save_") is None
    assert "sportybet.com" not in _text(at) and "betslip stays empty" not in _text(at)
    at = _to_a_code(monkeypatch, fixtures, bookmaker=None, code="TEST6")          # nor if a SportyBet code of the same picks is beside it
    assert [x.url for x in _links(at)[OPEN]] == [AT + "TEST6"] and len(_links(at)[SEND]) == 2
    assert len([b for b in at.button if (b.key or "").startswith("bc_save_")]) == 1


@pytest.mark.parametrize("change", [{"verified": False}, {"verified": None}, {"failures": [{"index": 0}]}, {"total_odds": "3.20"}])
def test_a_code_with_a_doubt_can_only_be_compared(monkeypatch, fixtures, change):
    """SportyBet's own page is where the owner sees what is in it. It is not sent to anybody and not followed as if it held these picks."""
    at = _to_a_code(monkeypatch, fixtures, **change)
    links = _links(at)
    assert list(links) == [OPEN] and links[OPEN][0].type == "secondary" and _button(at, "bc_save_") is None
    assert "Only a verified code without a warning can be sent or saved from here." in _text(at)


@pytest.mark.parametrize("code", ["<img src=x>", "A" * 40, "AB-12", "x"])
def test_what_does_not_look_like_a_code_gets_no_button(monkeypatch, fixtures, code):
    at = _to_a_code(monkeypatch, fixtures, code=code)
    assert not _links(at) and _button(at, "bc_save_") is None and [c.value for c in at.code] == [code]


def test_an_address_is_made_of_a_code_only():
    """My Slips also holds codes that were typed by hand."""
    assert slip.address("AB12CD") == slip.address(" AB12CD\n") == AT + "AB12CD"
    for text in ("", " ", "AB 12", "AB\u200b12", "A" * 65, None):
        assert slip.address(text) == ""


def test_without_a_code_there_is_no_button(monkeypatch, fixtures):
    import requests
    fixtures.answers["/book"] = requests.ReadTimeout("x")
    at = _open(monkeypatch, bookmaker=None)
    at.button(key="bc_check").click().run()
    assert not _links(at)
    _tick(at, "bc_yes_").check().run()
    _button(at, "bc_generate_").click().run()
    assert "Outcome unknown" in _text(at) and not _links(at) and _button(at, "bc_save_") is None


def test_only_the_newest_code_has_the_gold_button(monkeypatch, fixtures):
    at = _to_a_code(monkeypatch, fixtures)
    at.button(key=f"bc_drop_{SOON_NBA['key']}").click().run()
    _generate(at, fixtures, code="TEST6", picks=[{}], total_odds="1.9")
    links = _links(at)
    assert [(x.url, x.type) for x in links[OPEN]] == [(AT + "TEST6", "primary"), (AT + "TEST5", "secondary")] and len(links[SEND]) == 2
    assert [b.label for b in at.button if (b.key or "").startswith("bc_save_")] == [SAVE, SAVE]


def test_nothing_of_it_is_shown_without_the_password(monkeypatch, fixtures):
    _to_a_code(monkeypatch, fixtures)
    at = _open(monkeypatch, password=None)
    assert not _links(at) and "TEST5" not in _text(at)


# ---------------------------------------------------------------- "Save in My Slips"
@pytest.fixture
def slips(tmp_path, monkeypatch, db_path, mem_store):
    """Saved slips in a file of their own, and an empty database. Saving needs no token then."""
    for name in ("NBA_EDGE_STORAGE_REPO", "NBA_EDGE_STORAGE_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / "mixed_slips.json"
    monkeypatch.setenv("NBA_EDGE_MIXED_SLIPS_PATH", str(path))
    return path


def _with_a_code(monkeypatch, fixtures, rows=TWO, legs=None, **change):
    at = _app(monkeypatch, legs if legs is not None else [r["key"] for r in rows], rows=rows)
    return _generate(at, fixtures, **change)


def _save(at, button=None):
    """Tap "Save in My Slips". The app goes to that page by itself; a test that goes on there has to be told where it is."""
    (button or _button(at, "bc_save_")).click().run()
    assert not at.exception, at.exception
    return at.switch_page(SLIPS)


def test_one_tap_saves_the_slip_of_a_new_code(monkeypatch, fixtures, slips):
    at = _with_a_code(monkeypatch, fixtures)
    before = copy.deepcopy(fixtures.calls), fixtures.github.text, len(fixtures.github.versions)
    assert S.load() == []                                                         # not by itself
    _save(at)
    [r] = S.load()
    assert (r["booking_code"], r["bookmaker"], r["made_by"]) == ("TEST5", "SportyBet Ghana", "Booking Codes")
    assert r["stake"] is None and r["actual_return"] is None
    assert [(x["key"], x["side"], x["sportybet_odds"]) for x in r["legs"]] == [(EPL["key"], "o25", 1.9), (NBA["key"], "home", 1.9)]
    assert r["sportybet_odds"] == 3.61 and [x["reference_price"] for x in r["legs"]] == [1.8, 1.45]
    assert [pd.Timestamp(x["t"]) for x in r["legs"]] == [SOON, SOON] and r["booking_code_verified"] is False
    text = _text(at)
    assert "Saved booking code TEST5." in text and "Live Slips" in text and "TEST5" in [c.value for c in at.code]
    assert "Made on Booking Codes, verified by the provider. Saved" in text and "Not checked with SportyBet." not in text
    assert "SportyBet odds (of the code)" in [m.label for m in at.metric] and "you entered" not in repr([m.label for m in at.metric])
    assert at.session_state["acc_legs"] == [EPL["key"], NBA["key"]]               # the Builder's picks are as they were
    assert (fixtures.calls, fixtures.github.text, len(fixtures.github.versions)) == before      # nobody was asked, nothing booked
    for page in (SLIPS, LIVE, SLIPS, BOOKING, SLIPS):                             # and no other visit saves anything
        _go(at, page)
    assert S.load() == [r]


def _order(at, *beginnings) -> list[str]:
    """Which of these fields and buttons the page has, by the beginning of their keys, from the top."""
    keys = [str(getattr(e, "key", None)) for e in at.main]
    return [next(b for b in beginnings if k.startswith(b)) for k in keys if k.startswith(beginnings)]


def test_the_new_slip_comes_first_until_the_page_is_left(monkeypatch, fixtures, slips):
    """My Slips otherwise begins with the Builder's legs, as a slip to make by hand. For these legs nothing is left to do by hand."""
    third = {**ARSENAL, "key": "epl:9:o25", "match_key": "epl:9", "match": "Chelsea vs Fulham", "t": SOON}
    at = _save(_with_a_code(monkeypatch, fixtures, rows=[*TWO, third], legs=[EPL["key"], NBA["key"]]))
    [r] = S.load()
    mine, by_hand = f"mix_stake_{r['id']}", "mix_odds_"
    assert _order(at, mine, by_hand) == [mine] and not at.error and "Your new slip" in _text(at)
    assert "saved here as booking code TEST5" in _text(at) and "No saved slips yet" not in _text(at)
    assert [b.key for b in at.button if (b.key or "").startswith("mix_remove_")] == [f"mix_remove_{r['id']}"]
    [link], [send] = _links(at)[OPEN], _links(at)[SEND]
    assert link.url == AT + "TEST5" and _message(send.url) == share.code("SportyBet Ghana", "TEST5", PICKS, "3.61", AT + "TEST5")
    at.session_state["acc_legs"] = ["epl:9:o25"]                                  # another slip, by hand: below it for now
    assert _order(at.run(), mine, by_hand) == [mine, by_hand] and "saved here as" not in _text(at)
    _go(at, LIVE)
    assert "Booking code TEST5" in "\n".join(h.proto.body for h in at.get("html"))
    _go(at, SLIPS)
    assert _order(at, mine, by_hand) == [by_hand, mine] and "Your new slip" not in _text(at)


def test_the_new_slip_is_there_at_once_also_after_an_earlier_visit(monkeypatch, fixtures, slips):
    """My Slips keeps the list of the saved slips for a while."""
    at = _go(_app(monkeypatch, [r["key"] for r in TWO], rows=TWO), SLIPS)
    assert "No saved slips yet" in _text(at)
    at = _save(_generate(_go(at, BOOKING), fixtures))
    assert "Your new slip" in _text(at) and "TEST5" in [c.value for c in at.code]


def test_the_stake_is_typed_in_once_the_bet_is_placed(monkeypatch, fixtures, slips):
    at = _save(_with_a_code(monkeypatch, fixtures))
    [before] = S.load()
    field, save = f"mix_stake_{before['id']}", f"mix_stake_save_{before['id']}"
    at.number_input(key=field).set_value(20)
    at.button(key=save).click().run()
    assert "Saved a stake of 20.00 for booking code TEST5." in _text(at) and S.load() == [{**before, "stake": 20.0}]
    assert _order(at, field) == [field] and "Your new slip" in _text(at)          # it stays where it was
    at.button(key=f"mix_stake_clear_{before['id']}").click().run()
    assert "Cleared the stake for booking code TEST5." in _text(at) and S.load() == [before]
    at.button(key=save).click().run()
    assert "Type the amount you staked first." in _text(at) and S.load() == [before]
    at.number_input(key=field).set_value(0)
    at.button(key=save).click().run()
    assert "The stake must be a positive amount." in _text(at) and S.load() == [before]


def test_when_a_pick_switches_sides_my_slips_shows_it_again(monkeypatch, fixtures, slips):
    """The same key, but the app picks the other team now: that is no longer what the code holds."""
    at = _save(_with_a_code(monkeypatch, fixtures))
    switched = _pool(SOON_EPL, {**SOON_NBA, "side": "away", "market": "New York Knicks to win"})
    monkeypatch.setattr("nba_edge.accumulator.pool", lambda *a, **k: switched)
    st.cache_data.clear()
    at.run()
    assert "saved here as booking code" not in _text(at) and _order(at, "mix_odds_") == ["mix_odds_"] * 2


def test_a_second_tap_saves_nothing_twice(monkeypatch, fixtures, slips):
    at = _save(_with_a_code(monkeypatch, fixtures))
    before = slips.read_bytes()
    _save(_go(at, BOOKING))
    assert "Booking code TEST5 is in My Slips already." in _text(at) and slips.read_bytes() == before and not at.error
    assert "Nothing was saved" not in _text(at)


def test_a_code_of_an_earlier_visit_can_still_be_saved(monkeypatch, fixtures, slips):
    """After opening SportyBet, a phone often loads the page anew when the owner comes back. The visit and its prices are gone then, but
    the booking record knows the picks."""
    _with_a_code(monkeypatch, fixtures)
    _restart()
    at = _save(_app(monkeypatch, [], rows=TWO))
    [r] = S.load()
    assert [(x["key"], x["side"], x["sportybet_odds"]) for x in r["legs"]] == [(EPL["key"], "o25", None), (NBA["key"], "home", None)]
    assert r["sportybet_odds"] == 3.61 and r["booking_code"] == "TEST5" and "Saved booking code TEST5." in _text(at)
    table = next(d.value for d in at.dataframe if "App result (provisional)" in d.value.columns)
    assert not [c for c in table.columns if "SportyBet odds" in c]                # no price is made up, and no empty column is shown


def test_the_prices_of_another_code_are_never_used(monkeypatch, fixtures, slips):
    """Two codes for the same picks can have been made at different prices."""
    at = _with_a_code(monkeypatch, fixtures)
    fixtures.odds.update({"ev-Arsenal": "2.10", "ev-Boston Celtics": "1.50"})
    _generate(at, fixtures, code="TEST6", total_odds="3.15")
    _save(at, [b for b in at.button if (b.key or "").startswith("bc_save_")][1])      # the older one first
    _save(_go(at, BOOKING))
    odds = {r["booking_code"]: ([x["sportybet_odds"] for x in r["legs"]], r["sportybet_odds"]) for r in S.load()}
    assert odds == {"TEST5": ([1.9, 1.9], 3.61), "TEST6": ([2.1, 1.5], 3.15)}


def test_when_a_match_has_started_the_slip_cannot_be_saved_any_more(monkeypatch, fixtures, slips):
    _with_a_code(monkeypatch, fixtures)
    _restart()
    at = _app(monkeypatch, [], rows=[SOON_EPL])
    assert _button(at, "bc_save_") is None and len(_links(at)[OPEN]) == len(_links(at)[SEND]) == 1
    assert "can't be saved in My Slips any more: a match has started, or a pick is off the app's list." in _text(at)
    _restart()
    late = {**SOON_NBA, "t": pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=3)}      # the app's list is up to ten minutes old
    assert _button(_app(monkeypatch, [], rows=[SOON_EPL, late]), "bc_save_") is None


def test_a_doubtful_code_beside_a_sound_one_can_only_be_compared(monkeypatch, fixtures, slips):
    """Both hold the same picks. Only the sound one can be sent and saved."""
    at = _with_a_code(monkeypatch, fixtures)
    _generate(at, fixtures, code="TEST6", verified=False)
    links = _links(at)
    assert [(x.url, x.type) for x in links[OPEN]] == [(AT + "TEST6", "secondary"), (AT + "TEST5", "secondary")]
    assert [_message(x.url).splitlines()[0] for x in links[SEND]] == ["SportyBet Ghana booking code: TEST5"]
    [button] = [b for b in at.button if (b.key or "").startswith("bc_save_")]
    _save(at, button)
    assert [r["booking_code"] for r in S.load()] == ["TEST5"]


@pytest.mark.parametrize(("told", "counts"), [("3.62", "3.62"), (None, "3.61")])
def test_the_odds_are_those_of_the_code(monkeypatch, fixtures, slips, told, counts):
    """The provider's total can differ a little from the one that was confirmed. If it tells none, the confirmed one counts."""
    at = _with_a_code(monkeypatch, fixtures, total_odds=told)
    assert f"Combined odds {counts} when it was made." in _message(_links(at)[SEND][0].url)
    _save(at)
    assert [r["sportybet_odds"] for r in S.load()] == [float(counts)]


@pytest.mark.parametrize("change", [{"side": "away", "market": "New York Knicks to win"}, {"t": pd.Timestamp("2026-01-01T00:00Z")}, None])
def test_a_pick_that_changes_after_the_tap_is_not_saved(monkeypatch, fixtures, slips, change):
    """My Slips takes the picks from the app's list at the moment of saving. What is not the same any more is refused, and it says so."""
    at = _with_a_code(monkeypatch, fixtures)
    order = {"code": "TEST5", "legs": [(EPL["key"], "o25"), (NBA["key"], "home")], "odds": "3.61", "prices": {}}
    monkeypatch.setattr("nba_edge.accumulator.pool", lambda *a, **k: _pool(SOON_EPL, *([{**SOON_NBA, **change}] if change else [])))
    st.cache_data.clear()
    at.session_state[slip.NEW_CODE] = order
    _go(at, SLIPS)
    assert "Booking code TEST5 was not saved." in _text(at) and S.load() == [] and not slips.exists()
    _go(at, LIVE, SLIPS)
    assert "was not saved" not in _text(at)                                       # said once, and not tried again by itself


def test_a_failed_save_says_so_and_can_be_repeated(monkeypatch, fixtures, slips):
    at, real = _with_a_code(monkeypatch, fixtures), S.save

    def fails(record):
        raise S.StoreError("The data store can't be reached.")
    monkeypatch.setattr(S, "save", fails)
    _save(at)
    assert "Booking code TEST5 was not saved. The data store can't be reached." in _text(at) and S.load() == []
    monkeypatch.setattr(S, "save", real)
    _go(at, LIVE, SLIPS)
    assert S.load() == []
    _save(_go(at, BOOKING))
    assert [r["booking_code"] for r in S.load()] == ["TEST5"]


def test_booking_codes_itself_saves_nothing(monkeypatch, fixtures, slips):
    """It only leaves word for My Slips (see also test_nothing_is_predicted_and_the_apps_data_is_not_touched)."""
    at = _open(monkeypatch, bookmaker=None, legs=(EPL["key"], NBA["key"]))
    _generate(at, fixtures)
    gone = []
    monkeypatch.setattr(st, "switch_page", lambda page: gone.append(page))
    _button(at, "bc_save_").click().run()
    assert gone == [slip.SPORTYBET] and not slips.exists()
    assert at.session_state[slip.NEW_CODE] == {"code": "TEST5", "legs": ((EPL["key"], "o25"), (NBA["key"], "home")), "odds": "3.61",
                                               "prices": {EPL["key"]: "1.90", NBA["key"]: "1.90"}}


def test_signing_out_forgets_the_prices_and_the_code_goes_to_nobody(monkeypatch, fixtures):
    at = _to_a_code(monkeypatch, fixtures)
    [record] = new_ledger().records()
    assert record.booking in repr(_session(at))
    at.button(key="bc_logout").click().run()
    left = repr(_session(at))
    assert not [k for k in _session(at) if k.startswith("bc_")] and "TEST5" not in left and record.booking not in left and not _links(at)


def test_the_picks_are_looked_up_once_for_all_codes(monkeypatch, fixtures):
    """The app's list has thousands of picks, and the page shows up to ten codes."""
    at = _to_a_code(monkeypatch, fixtures)
    at.button(key=f"bc_drop_{SOON_NBA['key']}").click().run()
    _generate(at, fixtures, code="TEST6", picks=[{}], total_odds="1.9")
    asked, real = [], W.words
    monkeypatch.setattr(W, "words", lambda pool: asked.append(len(pool)) or real(pool))
    st.cache_data.clear()
    assert len([b for b in at.run().button if (b.key or "").startswith("bc_save_")]) == 2 and len(asked) == 1
    at.run()
    assert len(asked) == 1


def test_when_the_apps_list_cannot_be_read_nothing_is_said_about_the_matches(monkeypatch, fixtures):
    _to_a_code(monkeypatch, fixtures)
    _restart()
    at = _open(monkeypatch, bookmaker=None, rows=())
    assert _button(at, "bc_save_") is None and OPEN in _links(at) and "can't be saved in My Slips any more" not in _text(at)


# ---------------------------------------------------------------- the record of the slip
@pytest.mark.parametrize(("sport", "side"), sorted(W.MARKETS))
def test_every_market_that_can_be_booked_can_be_saved(sport, side):
    """Over 2.5, a winner, the first half and so on: My Slips must know them all, or a tap would only end in a refusal."""
    key, match = ("epl:2:x", "Arsenal vs Everton") if sport == "Soccer" else ("nba:1:x", "New York Knicks @ Boston Celtics")
    row = _row(key, sport, match, f"the {side} pick", side, .6)
    built, missing = M.build([row["key"]], _pool(row))
    assert missing == [] and M.new_record(M.validate(built, {}, now=NOW), "AB12CD", now=NOW, combined="1.90")["legs"][0]["side"] == side


def test_a_slip_of_a_code_needs_no_single_prices_but_every_other_check_holds():
    built, _ = M.build([EPL["key"], NBA["key"]], _pool(EPL, NBA))
    unpriced = M.validate(built, {}, now=NOW)
    with pytest.raises(ValueError, match="Enter SportyBet's odds for every leg"):
        M.new_record(unpriced, "AB12CD", now=NOW)                                 # a slip made by hand is as strict as before
    r = M.new_record(unpriced, "AB12CD", now=NOW, combined="3.61")
    assert r["sportybet_odds"] == 3.61 and r["made_by"] == "Booking Codes" and "Booking Codes" in r["booking_code_note"]
    assert M.loads_records(M.dumps_records([r])) == [r]
    by_hand = M.new_record(M.validate(built, {EPL["key"]: 1.9, NBA["key"]: 1.9}, now=NOW), "AB12CD", now=NOW)
    assert "made_by" not in by_hand and set(r) - set(by_hand) == {"made_by"}      # and its record looks as before
    with pytest.raises(ValueError, match="Fix or remove"):
        M.new_record(M.validate(built, {}, now=NOW + timedelta(days=3000)), "AB12CD", combined="3.61")
    for bad in ("", "x", "1", "0", "-2", "nan", "inf", True):
        with pytest.raises(ValueError, match="combined odds"):
            M.new_record(unpriced, "AB12CD", now=NOW, combined=bad)


def _slip(odds="3.61", stake=None, prices=None) -> dict:
    built, _ = M.build([EPL["key"], NBA["key"]], _pool(EPL, NBA))
    return M.new_record(M.validate(built, prices or {}, now=NOW), "AB12CD", stake, now=NOW, combined=odds)


def test_the_result_and_the_return_come_from_the_odds_of_the_code(monkeypatch):
    """The slip pays at the odds of the code, whether the single prices are known or not."""
    monkeypatch.setattr("nba_edge.accumulator.grade", lambda slips, *a, **k: [
        {**s, "status": "won", "legs": [{**x, "status": "won"} for x in s["legs"]], "legs_won": 2} for s in slips])
    for prices in ({}, {EPL["key"]: "1.90", NBA["key"]: "1.90"}):
        [done] = M.settle([_slip(stake=10, prices=prices)])
        assert (done["status"], done["return"], done["profit"]) == ("won", 36.1, 26.1)


def test_the_operator_does_not_say_that_the_owner_typed_these_odds():
    from nba_edge.system_operator import saved
    lines = saved.walkthrough("mixed", _slip(prices={EPL["key"]: "1.90"}))
    assert "SportyBet odds when the code was made 1.90" in lines[0] and "SportyBet odds" not in lines[1]
    assert "SportyBet odds you entered 1.90" in saved.walkthrough("mixed", {**_slip(prices={EPL["key"]: "1.90"}), "made_by": None})[0]


# ---------------------------------------------------------------- the Builder
def test_the_builder_sends_the_picked_legs(monkeypatch, fixtures, slips):
    at = _go(_app(monkeypatch, ["epl:1:o25", "nba:4:pick"], rows=MIXED), BUILDER)
    [link] = _links(at)[SEND]
    said = _message(link.url)
    assert said.splitlines()[:2] == ["My 2 picks", ""] and f"1. {PICKS[0]}\n   {M.kickoff_gh(SOON)}" in said
    assert f"2. {PICKS[1]}\n" in said and f"Chance that all of them win: {.58 * .71:.1%}" in said and "sportybet.com" not in said
    assert OPEN not in _links(at)
    at.session_state["acc_legs"] = []
    assert SEND not in _links(at.run()) and not at.exception


def test_the_longest_slip_still_fits_in_an_address(monkeypatch, fixtures, slips):
    """20 legs with long names, and their kick-offs. More of them are sent without these: see test_booking_long_codes.py."""
    rows = [{**ARSENAL, "key": f"epl:{i}:dc1x", "match_key": f"epl:{i}", "t": SOON, "prob": .8, "side": "dc1x",
             "match": f"Wolverhampton Wanderers {i} vs Brighton & Hove Albion {i}",
             "market": f"Wolverhampton Wanderers {i} or draw (1X)"} for i in range(20)]
    at = _go(_app(monkeypatch, [r["key"] for r in rows], rows=rows), BUILDER)
    [link] = _links(at)[SEND]
    assert _message(link.url).count("Brighton") == 20 and len(link.url) < 8000
