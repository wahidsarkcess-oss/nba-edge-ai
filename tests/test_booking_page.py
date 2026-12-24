"""The Booking Codes page (app_pages/booking_codes.py): closed to everyone but the owner, and nothing is spent without the
tick and the tap. The provider is the mock of test_booking_codes; no test uses the network."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

from nba_edge import accumulator as A
from nba_edge.booking import client as C
from nba_edge.booking import owner as O
from tests.test_booking_codes import AUTH, BOOK, IDENTITY, KEY, OWNER, Answer, _refusal, _row, provider  # noqa: F401

ROOT = Path(__file__).resolve().parent.parent
PAGE = str(ROOT / "app_pages" / "booking_codes.py")
APP = str(ROOT / "streamlit_app.py")
SOON = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=30)).floor("h")
EPL = _row("epl:2:o25", "Soccer", "Arsenal vs Everton", "Over 2.5", "o25", price=1.80, t=SOON, competition="Premier League")
NBA = _row("nba:1:pick", "NBA", "New York Knicks @ Boston Celtics", "Boston Celtics to win", "home", price=1.45, t=SOON,
           competition="NBA")
NHL = _row("nhl:4:pick", "NHL", "Rangers @ Bruins", "Bruins to win", "home", t=SOON, competition="NHL")
SECRETS = {O.OWNER_SECRET: OWNER, "MBC_API_KEY": KEY, "auth": AUTH}


@pytest.fixture(autouse=True)
def _clear_cache():
    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


@pytest.fixture
def fixtures(provider):  # noqa: F811 - the imported fixture
    """The provider with today's times: its matches start when the app's do, and its plans last ten minutes."""
    normal = provider.event
    provider.event = lambda q, **k: normal(q, **{"kickoff": SOON.isoformat(), **k})
    provider.expires = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(minutes=10)).isoformat()
    return provider


def _open(monkeypatch, who=IDENTITY, secrets=SECRETS, rows=(EPL, NBA, NHL), legs=(EPL["key"], NBA["key"])) -> AppTest:
    monkeypatch.setattr(O, "_claims", lambda: dict(who))
    pools = []
    monkeypatch.setattr(A, "pool", lambda *a, **k: pools.append(1) or pd.DataFrame(list(rows), columns=A.COLS))
    at = AppTest.from_file(PAGE, default_timeout=60)
    for k, v in secrets.items():
        at.secrets[k] = v
    at.session_state["acc_legs"] = list(legs)
    at.run()
    assert not at.exception, at.exception
    at.pools = pools
    return at


def _text(at) -> str:
    return "\n".join(str(getattr(e, "proto", "")) for e in at.main)


def _button(at, start):
    return next((b for b in at.button if (b.key or "").startswith(start)), None)


def _tick(at, start):
    return next(c for c in at.checkbox if c.key.startswith(start))


@pytest.mark.parametrize(("who", "words", "button"), [
    ({}, "Sign in with the owner", "Sign in with Google"), ({**IDENTITY, "email": "x@example.com"}, "not the owner", "Use another account"),
    ({**IDENTITY, "email_verified": False}, "not verified", "Use another account")])
def test_others_see_a_closed_door_and_nothing_else(monkeypatch, fixtures, who, words, button):
    at = _open(monkeypatch, who=who)
    text = _text(at)
    assert words in text and [b.label for b in at.button] == [button]
    assert not at.multiselect and not at.selectbox and not at.checkbox and not at.subheader
    assert OWNER not in text and KEY not in text and "Arsenal" not in text
    assert at.pools == [] and fixtures.calls == []


@pytest.mark.parametrize("gone", [O.OWNER_SECRET, "auth"])
def test_missing_settings_close_the_page_even_for_the_owner(monkeypatch, fixtures, gone):
    at = _open(monkeypatch, secrets={k: v for k, v in SECRETS.items() if k != gone})
    assert "Booking codes are switched off" in _text(at) and not at.button and not at.multiselect
    assert at.pools == [] and fixtures.calls == []


@pytest.mark.parametrize("key", [None, "", "has a space"])
def test_a_missing_api_key_is_said_and_nothing_works(monkeypatch, fixtures, key):
    at = _open(monkeypatch, secrets={k: v for k, v in {**SECRETS, "MBC_API_KEY": key}.items() if v is not None})
    assert "Add MBC_API_KEY in Streamlit Secrets" in at.error[0].value
    assert not at.multiselect and _button(at, "bc_check") is None and fixtures.calls == []


def test_the_owner_goes_from_picks_to_a_code(monkeypatch, fixtures):
    at = _open(monkeypatch)
    assert at.multiselect(key="bc_picks").value == [EPL["key"], NBA["key"]]      # the Builder's picks
    assert at.selectbox(key="bc_bookmaker").options == ["1xBet Ghana"]
    assert fixtures.calls == [] and _button(at, "bc_generate_") is None           # opening the page asks for nothing
    at.button(key="bc_check").click().run()
    assert not at.exception and "/book" not in fixtures.paths()
    text = _text(at)
    for words in ("Arsenal vs Everton", "Boston Celtics vs New York Knicks", "Over 2.5", "3.61", "spends 2 Manage Bet Codes credits",
                  "Ghana time", "Test the first code there"):
        assert words in text, words
    assert _button(at, "bc_generate_").disabled                                   # not without the tick
    _tick(at, "bc_yes_").check().run()
    assert "/book" not in fixtures.paths()                                        # the tick alone spends nothing
    _button(at, "bc_generate_").click().run()
    assert not at.exception and fixtures.paths().count("/book") == 1
    assert [c.value for c in at.code] == ["TEST5"]
    text = _text(at)
    assert "Verified by the provider" in text and "not that it works in the 1xBet Ghana app" in text
    assert _button(at, "bc_generate_") is None                                    # a new code needs a new check
    at.run()
    assert fixtures.paths().count("/book") == 1 and [c.value for c in at.code] == ["TEST5"]
    assert at.session_state["acc_legs"] == [EPL["key"], NBA["key"]]               # the Builder's picks are unchanged
    assert KEY not in text


def test_a_code_is_there_in_a_second_tab_and_is_not_asked_for_twice(monkeypatch, fixtures):
    at = _open(monkeypatch)
    at.button(key="bc_check").click().run()
    _tick(at, "bc_yes_").check().run()
    _button(at, "bc_generate_").click().run()
    other = _open(monkeypatch)
    assert [c.value for c in other.code] == ["TEST5"]
    other.button(key="bc_check").click().run()
    assert "You already have a code for these picks: TEST5" in _text(other)
    assert fixtures.paths().count("/book") == 1


def test_a_pick_that_is_refused_is_named_and_no_code_is_offered(monkeypatch, fixtures):
    at = _open(monkeypatch, legs=(EPL["key"], NHL["key"]))
    at.button(key="bc_check").click().run()
    assert "1 pick did not pass" in at.error[0].value and "Bruins vs Rangers" in _text(at)
    assert _button(at, "bc_generate_") is None and fixtures.calls == []


def test_an_ambiguous_fixture_is_refused_on_the_page(monkeypatch, fixtures):
    fixtures.answers["/events/search"] = lambda body: Answer(200, {"results": [
        {"query": "x", "has_more": False, "events": [fixtures.event(q, event_id="a"), fixtures.event(q, event_id="b")]}
        for q in body["queries"]]})
    at = _open(monkeypatch, legs=[EPL["key"]])
    at.button(key="bc_check").click().run()
    assert "Ambiguous" in _text(at) and _button(at, "bc_generate_") is None


def test_changing_the_picks_closes_the_review(monkeypatch, fixtures):
    at = _open(monkeypatch)
    at.button(key="bc_check").click().run()
    _tick(at, "bc_yes_").check().run()
    at.multiselect(key="bc_picks").set_value([EPL["key"]]).run()
    assert "Your picks have changed" in _text(at) and _button(at, "bc_generate_") is None
    assert "/book" not in fixtures.paths()


def test_a_prediction_that_switches_team_closes_the_review(monkeypatch, fixtures):
    at = _open(monkeypatch)
    at.button(key="bc_check").click().run()
    monkeypatch.setattr(A, "pool", lambda *a, **k: pd.DataFrame([EPL, {**NBA, "side": "away", "market": "New York Knicks to win"}],
                                                                columns=A.COLS))
    st.cache_data.clear()
    at.run()
    assert "Your picks have changed" in _text(at) and _button(at, "bc_generate_") is None


def test_changed_odds_give_a_clear_message_and_no_code(monkeypatch, fixtures):
    at = _open(monkeypatch)
    at.button(key="bc_check").click().run()
    _tick(at, "bc_yes_").check().run()
    fixtures.odds["ev-Arsenal"] = "1.70"
    _button(at, "bc_generate_").click().run()
    assert "odds have changed" in _text(at) and not at.code and "/book" not in fixtures.paths()


def test_a_time_out_is_shown_as_unknown_and_blocks_a_blind_second_request(monkeypatch, fixtures):
    at = _open(monkeypatch)
    at.button(key="bc_check").click().run()
    _tick(at, "bc_yes_").check().run()
    fixtures.answers["/book"] = requests.ReadTimeout("x")
    _button(at, "bc_generate_").click().run()
    text = _text(at)
    assert "Outcome unknown" in text and "may or may not have been created" in text and not at.code
    assert "dashboard" in text and _button(at, "bc_look_") is None                # no number to look it up by
    at.button(key="bc_check").click().run()
    _tick(at, "bc_yes_").check().run()
    assert _button(at, "bc_generate_").disabled                                   # the second box is missing
    assert fixtures.paths().count("/book") == 1


def test_an_unknown_request_with_a_number_can_be_looked_up(monkeypatch, fixtures):
    at = _open(monkeypatch)
    at.button(key="bc_check").click().run()
    _tick(at, "bc_yes_").check().run()
    fixtures.answers["/book"] = _refusal(504, "outcome_unknown", operation_id="op_7")
    _button(at, "bc_generate_").click().run()
    fixtures.answers["/operations/op_7"] = Answer(200, {"operation_id": "op_7", "action": "book", "status": "succeeded",
                                                        "destination_code": "TEST5", "credits": 2})
    _button(at, "bc_look_").click().run()
    assert not at.exception and [c.value for c in at.code] == ["TEST5"]
    assert "Verification not reported" in _text(at) and fixtures.paths().count("/book") == 1


def test_a_provider_error_is_shown_in_plain_words(monkeypatch, fixtures):
    fixtures.answers["/resolve"] = _refusal(403, "free_trial_exhausted")
    at = _open(monkeypatch)
    at.button(key="bc_check").click().run()
    assert "free data trial is used up" in at.error[0].value and "raw provider text" not in _text(at)


def test_names_from_the_provider_are_shown_as_text(monkeypatch, fixtures):
    normal = fixtures.event
    fixtures.event = lambda q, **k: normal(q, **{"league": "<script>alert(1)</script>", **k})
    at = _open(monkeypatch)
    at.button(key="bc_check").click().run()
    assert "&lt;script&gt;" in _text(at) and "<script>alert" not in _text(at)


def test_an_owner_who_signed_out_elsewhere_can_do_nothing(monkeypatch, fixtures):
    at = _open(monkeypatch)
    at.button(key="bc_check").click().run()
    _tick(at, "bc_yes_").check().run()
    monkeypatch.setattr(O, "_claims", dict)
    _button(at, "bc_generate_").click().run()
    assert "Sign in with the owner" in _text(at) and "/book" not in fixtures.paths()


def test_the_search_finds_other_picks_of_the_pool(monkeypatch, fixtures):
    at = _open(monkeypatch, legs=())
    assert at.button(key="bc_check").disabled
    at.text_input(key="bc_find").set_value("everton").run()
    box = at.multiselect(key="bc_picks")
    assert len(box.options) == 1 and "Arsenal vs Everton" in box.options[0]
    box.select(EPL["key"]).run()
    at.text_input(key="bc_find").set_value("celtics").run()
    assert at.multiselect(key="bc_picks").value == [EPL["key"]]                   # a choice stays while searching on
    assert not at.button(key="bc_check").disabled


def test_new_builder_picks_replace_those_of_the_last_visit(monkeypatch, fixtures):
    def visit(legs, kept):
        monkeypatch.setattr(O, "_claims", lambda: dict(IDENTITY))
        monkeypatch.setattr(A, "pool", lambda *a, **k: pd.DataFrame([EPL, NBA], columns=A.COLS))
        at = AppTest.from_file(PAGE, default_timeout=60)
        for k, v in SECRETS.items():
            at.secrets[k] = v
        at.session_state["acc_legs"], at.session_state["bc_kept_picks"] = legs, kept
        return at.run().multiselect(key="bc_picks").value
    kept = {"builder": [EPL["key"]], "picks": [EPL["key"], NBA["key"]]}
    assert visit([EPL["key"]], kept) == [EPL["key"], NBA["key"]]                  # added here on the last visit
    assert visit([NBA["key"]], kept) == [NBA["key"]]                              # the Builder has other picks now


# ---------------------------------------------------------------- the rest of the app stays as it is
def test_the_app_stays_open_without_google_and_only_this_page_is_closed(monkeypatch, db_path, fixtures):
    monkeypatch.setattr(O, "_claims", dict)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception and "Sign in with Google" not in _text(at)
    for name in ("accumulator", "mixed_slip", "terminal_predictions"):
        at.switch_page(f"app_pages/{name}.py").run()
        assert not at.exception and "Google" not in _text(at)
    at.switch_page("app_pages/booking_codes.py").run()
    assert not at.exception and "Booking codes are switched off" in _text(at)
    assert fixtures.calls == []


def test_pro_viewers_do_not_have_the_page(monkeypatch):
    from nba_edge import access
    assert not access.page_allowed("booking_codes", access.PRO) and access.page_allowed("booking_codes", access.PERSONAL)
    monkeypatch.setattr(access, "current_role", lambda: access.PRO)
    at = _open(monkeypatch)
    assert "personal workspace" in at.error[0].value and not at.multiselect


def test_the_sign_in_is_used_by_this_page_only():
    for path in [ROOT / "streamlit_app.py", *(ROOT / "nba_edge").rglob("*.py"), *(ROOT / "app_pages").glob("*.py")]:
        src = path.read_text(encoding="utf-8")
        if path.name != "booking_codes.py":
            assert "st.login" not in src and "st.logout" not in src, path
        if path.name not in ("booking_codes.py", "owner.py"):
            assert "st.user" not in src, path
    assert BOOK == "onexbet_gh" and C.CREDITS_PER_CODE == 2
