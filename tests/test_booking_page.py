"""The Booking Codes page (app_pages/booking_codes.py): closed until the owner's password is entered, and nothing is spent
without the tick and the tap. The provider is the mock of test_booking_codes; no test uses the network."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

from nba_edge import accumulator as A
from nba_edge.booking import client as C
from nba_edge.booking import ledger as L
from nba_edge.booking import owner as O
from tests.test_booking_codes import (BOOK, KEY, OWNER, REPO, TOKEN, Answer, _refusal, _row, new_ledger,
                                      provider)  # noqa: F401
from tests.test_booking_owner import HASH, PASSWORD, TAIL

ROOT = Path(__file__).resolve().parent.parent
PAGE = str(ROOT / "app_pages" / "booking_codes.py")
APP = str(ROOT / "streamlit_app.py")
SOON = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=30)).floor("h")
EPL = _row("epl:2:o25", "Soccer", "Arsenal vs Everton", "Over 2.5", "o25", price=1.80, t=SOON, competition="Premier League")
NBA = _row("nba:1:pick", "NBA", "New York Knicks @ Boston Celtics", "Boston Celtics to win", "home", price=1.45, t=SOON,
           competition="NBA")
NHL = _row("nhl:4:pick", "NHL", "Rangers @ Bruins", "Bruins to win", "home", t=SOON, competition="NHL")
SECRETS = {O.HASH_SECRET: HASH, "MBC_API_KEY": KEY, L.REPO_SECRET: REPO, L.TOKEN_SECRET: TOKEN}


@pytest.fixture(autouse=True)
def _started_anew(monkeypatch):
    """Nothing kept, and nobody has tried a password yet."""
    monkeypatch.setattr(O, "_DOOR", O._Door())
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


def _enter(at, text=PASSWORD) -> AppTest:
    """Type into the one field of the closed page and send it."""
    [field], [button] = at.text_input, at.button
    field.set_value(text)
    button.click().run()
    assert not at.exception, at.exception
    return at


def _open(monkeypatch, password=PASSWORD, secrets=SECRETS, rows=(EPL, NBA, NHL), legs=(EPL["key"], NBA["key"])) -> AppTest:
    """The page in a new session, after the password was entered. ``password=None``: as it opens."""
    pools = []
    monkeypatch.setattr(A, "pool", lambda *a, **k: pools.append(1) or pd.DataFrame(list(rows), columns=A.COLS))
    at = AppTest.from_file(PAGE, default_timeout=60)
    for k, v in secrets.items():
        at.secrets[k] = v
    at.session_state["acc_legs"] = list(legs)
    at.run()
    assert not at.exception, at.exception
    at.pools = pools
    return at if password is None else _enter(at, password)


def _text(at) -> str:
    return "\n".join(str(getattr(e, "proto", "")) for e in at.main).replace("\\'", "'")


def _session(at) -> dict:
    """Everything a page can read in ``st.session_state``."""
    return dict(at.session_state._state.filtered_state)


def _button(at, start):
    return next((b for b in at.button if (b.key or "").startswith(start)), None)


def _tick(at, start):
    return next(c for c in at.checkbox if c.key.startswith(start))


# ---------------------------------------------------------------- the closed door
def _closed(at, fixtures) -> str:
    """Only the panel is there, and nobody was asked for anything; returns the text of the page."""
    text = _text(at)
    assert "Owner only" in text and not (at.multiselect or at.selectbox or at.checkbox or at.subheader or at.code or at.expander)
    for hidden in (KEY, TOKEN, REPO, HASH, TAIL, PASSWORD, "Arsenal", "onexbet", "1xBet", "credit"):
        assert hidden not in text, hidden
    assert at.pools == [] and fixtures.calls == [] and fixtures.github.calls == []
    return text


def test_without_the_password_there_is_a_door_and_nothing_else(monkeypatch, fixtures):
    at = _open(monkeypatch, password=None)
    assert "Only the owner can create booking codes" in _closed(at, fixtures)
    assert [b.label for b in at.button] == ["Sign in"] and [t.label for t in at.text_input] == ["Owner's password"]
    field = at.text_input[0].proto
    assert field.type == field.PASSWORD and field.autocomplete == "current-password"      # dots, and the phone may fill it in
    for wrong in ("wrong", "personal", OWNER, HASH):
        assert "not the owner's password" in _closed(_enter(at, wrong), fixtures)
        assert [b.label for b in at.button] == ["Sign in"] and [t.value for t in at.text_input] == [""]      # the field is empty again
    at.run()
    assert "not the owner's password" not in _closed(at, fixtures)                # said once
    assert "Type the owner's password first" in _closed(_enter(at, ""), fixtures)
    assert O.SESSION not in at.session_state


def test_the_password_opens_the_page_and_asks_for_no_code(monkeypatch, fixtures):
    at = _open(monkeypatch)
    text = _text(at)
    assert "Signed in as the owner" in text and _button(at, "bc_logout") is not None and at.multiselect and "Owner only" not in text
    assert fixtures.calls == [] and {m for m, *_ in fixtures.github.calls} == {"GET"}      # it reads the record, as on every visit
    kept = repr(_session(at))
    for secret in (PASSWORD, HASH, TAIL):
        assert secret not in text and secret not in kept
    other = _open(monkeypatch, password=None)                                     # nobody else is let in by it
    assert [b.label for b in other.button] == ["Sign in"] and not other.multiselect


def test_what_is_typed_never_stands_in_the_session(monkeypatch, fixtures):
    """Not even in the run that checks it."""
    seen, normal = [], O.sign_in
    monkeypatch.setattr(O, "sign_in", lambda entered: seen.append(repr(dict(st.session_state))) or normal(entered))
    at = _open(monkeypatch, password="a wrong password")
    _enter(at)
    seen.append(repr(_session(at)))
    assert len(seen) == 3 and "acc_legs" in seen[0]
    assert not [x for x in seen if "a wrong password" in x or PASSWORD in x]


def test_too_many_wrong_passwords_make_every_session_wait(monkeypatch, fixtures):
    for _ in range(5):
        assert "not the owner's password" in _text(_open(monkeypatch, password="wrong"))
    at = _open(monkeypatch)                                                       # the right one, in yet another session
    assert "Too many wrong passwords. Try again in 1 minute." in _closed(at, fixtures)


def test_signing_out_closes_the_page_and_forgets_what_it_kept(monkeypatch, fixtures):
    at = _open(monkeypatch)
    at.button(key="bc_check").click().run()
    _tick(at, "bc_yes_").check().run()
    assert at.session_state["bc_prepared"]["done"].review
    before = (list(fixtures.calls), len(fixtures.github.calls))
    at.button(key="bc_logout").click().run()
    assert not at.exception and [b.label for b in at.button] == ["Sign in"] and not at.multiselect and "Arsenal" not in _text(at)
    assert (list(fixtures.calls), len(fixtures.github.calls)) == before
    kept = _session(at)
    assert O.SESSION not in kept and not [k for k in kept if k.startswith("bc_")]
    assert kept["acc_legs"] == [EPL["key"], NBA["key"]]                           # the Builder's picks are not this page's
    at.run()
    assert not at.multiselect
    assert _button(_enter(at), "bc_generate_") is None and at.multiselect(key="bc_picks").value == [EPL["key"], NBA["key"]]
    assert "/book" not in fixtures.paths()


@pytest.mark.parametrize("value", [None, "", PASSWORD, HASH[:-1], HASH.replace("m=19456", "m=8")])
def test_a_missing_or_malformed_hash_closes_the_page_even_for_the_owner(monkeypatch, fixtures, value):
    at = _open(monkeypatch, password=None, secrets={k: v for k, v in {**SECRETS, O.HASH_SECRET: value}.items() if v is not None})
    text = _closed(at, fixtures)
    assert "Booking codes are switched off" in text and O.HASH_SECRET in text and not at.button and not at.text_input


def test_the_old_google_settings_neither_help_nor_hurt(monkeypatch, fixtures):
    old = {"BOOKING_OWNER_EMAIL": OWNER, "auth": {"redirect_uri": "https://app.example/oauth2callback", "cookie_secret": "x" * 40,
                                                  "client_id": "id-1", "client_secret": "s"}}
    assert "switched off" in _closed(_open(monkeypatch, password=None, secrets={**SECRETS, O.HASH_SECRET: "", **old}), fixtures)
    at = _open(monkeypatch, password=None, secrets={**SECRETS, **old})
    assert OWNER not in _closed(_enter(at, OWNER), fixtures)
    assert _enter(at).multiselect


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


def _restart():
    """What a restart of the app takes away: every cache and every session."""
    st.cache_data.clear()
    st.cache_resource.clear()


def test_a_code_is_there_after_a_restart_and_another_one_needs_its_own_tick(monkeypatch, fixtures):
    at = _open(monkeypatch)
    at.button(key="bc_check").click().run()
    _tick(at, "bc_yes_").check().run()
    _button(at, "bc_generate_").click().run()
    _restart()
    other = _open(monkeypatch)
    assert [c.value for c in other.code] == ["TEST5"]
    other.button(key="bc_check").click().run()
    assert "You already have a code for these picks: TEST5" in _text(other)
    _tick(other, "bc_yes_").check().run()
    assert _button(other, "bc_generate_").disabled                                # one tick is not enough here
    assert fixtures.paths().count("/book") == 1
    _tick(other, "bc_another_").check().run()
    _button(other, "bc_generate_").click().run()
    assert not other.exception and fixtures.paths().count("/book") == 2 and len(other.code) == 2


def test_a_confirmation_from_an_old_tab_is_refused(monkeypatch, fixtures):
    old, new = _open(monkeypatch), _open(monkeypatch)
    for at in (old, new):
        at.button(key="bc_check").click().run()
        _tick(at, "bc_yes_").check().run()
    _button(new, "bc_generate_").click().run()
    if button := _button(old, "bc_generate_"):
        button.click().run()
    assert not old.exception and fixtures.paths().count("/book") == 1


# ---------------------------------------------------------------- the private record
@pytest.mark.parametrize(("change", "words"), [
    ({L.REPO_SECRET: None}, "add BOOKING_LEDGER_REPO"), ({L.TOKEN_SECRET: None}, "add BOOKING_LEDGER_TOKEN"),
    ({L.REPO_SECRET: "nonsense"}, "name/repository")])
def test_without_the_private_record_the_page_stops(monkeypatch, fixtures, change, words):
    at = _open(monkeypatch, secrets={k: v for k, v in {**SECRETS, **change}.items() if v is not None})
    assert "No code can be made right now" in at.error[0].value and words in at.error[0].value
    assert not at.multiselect and _button(at, "bc_check") is None and fixtures.calls == [] and TOKEN not in _text(at)


def test_a_public_or_unreachable_record_stops_the_page_until_it_is_back(monkeypatch, fixtures):
    fixtures.github.private = False
    at = _open(monkeypatch)
    assert "is not private" in at.error[0].value and not at.multiselect
    fixtures.github.private = True
    at.button(key="bc_retry").click().run()
    assert not at.error and at.multiselect


def test_the_record_is_made_only_on_the_owners_word(monkeypatch, fixtures):
    fixtures.github.versions.clear()
    at = _open(monkeypatch)
    assert "Your private booking record" in _text(at) and not at.multiselect
    assert at.button(key="bc_make").disabled and fixtures.github.versions == []
    at.checkbox(key="bc_first").check().run()
    at.button(key="bc_make").click().run()
    assert not at.exception and "Your booking record is ready" in _text(at) and at.multiselect
    assert new_ledger().records() == []


def test_a_claim_that_can_not_be_saved_pays_nothing(monkeypatch, fixtures):
    at = _open(monkeypatch)
    at.button(key="bc_check").click().run()
    _tick(at, "bc_yes_").check().run()
    fixtures.github.answers["PUT"] = [requests.ConnectionError("x")] * 9
    _button(at, "bc_generate_").click().run()
    assert not at.exception and "no code was requested" in at.error[0].value and "/book" not in fixtures.paths()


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


def _lost(monkeypatch, fixtures, problem=None) -> AppTest:
    at = _open(monkeypatch)
    at.button(key="bc_check").click().run()
    _tick(at, "bc_yes_").check().run()
    fixtures.answers["/book"] = problem or requests.ReadTimeout("x")
    _button(at, "bc_generate_").click().run()
    fixtures.answers.clear()
    return at


def test_a_time_out_blocks_these_picks_also_after_a_restart(monkeypatch, fixtures):
    at = _lost(monkeypatch, fixtures)
    for _ in range(2):
        text = _text(at)
        assert "Outcome unknown" in text and "may or may not have been created" in text and not at.code
        assert "These picks are blocked" in text and at.button(key="bc_check").disabled
        assert _button(at, "bc_generate_") is None and _button(at, "bc_look_") is not None
        _restart()
        at = _open(monkeypatch)
    at.multiselect(key="bc_picks").set_value([EPL["key"]]).run()                  # other picks are another booking
    assert "These picks are blocked" not in _text(at) and "Outcome unknown" in _text(at)
    assert fixtures.paths().count("/book") == 1


def _long_ago(monkeypatch, fixtures):
    """The same record, as if the request had been made half an hour earlier."""
    import json
    data = json.loads(fixtures.github.text)
    at = pd.Timestamp(data["records"][0]["at"]) - pd.Timedelta(minutes=30)
    data["records"][0]["at"] = at.isoformat()
    fixtures.github.versions.append(json.dumps(data).encode())
    _restart()
    return at


def test_a_lost_request_can_be_looked_up_after_a_restart(monkeypatch, fixtures):
    _lost(monkeypatch, fixtures)
    sent = _long_ago(monkeypatch, fixtures)
    at = _open(monkeypatch)
    row = {"operation_id": "op_7", "action": "book", "status": "outcome_unknown", "target": {"key": BOOK}, "destination_code": None,
           "credits": 2, "created_at": sent.isoformat()}
    fixtures.answers["/operations"] = Answer(200, {"items": [row]})
    _button(at, "bc_look_").click().run()
    assert "stay blocked" in _text(at) and not at.code
    fixtures.answers["/operations/op_7"] = Answer(200, {**row, "status": "succeeded", "destination_code": "TEST5"})
    _button(at, "bc_look_").click().run()                                         # by the number it has learned
    assert not at.exception and [c.value for c in at.code] == ["TEST5"]
    assert "Verification not reported" in _text(at) and fixtures.paths().count("/book") == 1


def test_ending_a_block_needs_the_tick_and_states_the_risk(monkeypatch, fixtures):
    at = _lost(monkeypatch, fixtures)
    assert "asking again pays a second time" in _text(at) and _button(at, "bc_clear_").disabled
    _tick(at, "bc_risk_").check().run()
    _button(at, "bc_clear_").click().run()
    assert "10 minutes after the request" in _text(at) and new_ledger().records()[0].status == L.UNKNOWN
    _long_ago(monkeypatch, fixtures)
    at = _open(monkeypatch)
    fixtures.answers["/operations"] = Answer(200, {"items": []})
    _tick(at, "bc_risk_").check().run()
    _button(at, "bc_clear_").click().run()
    assert not at.exception and "Block ended by you" in _text(at) and not at.button(key="bc_check").disabled
    assert fixtures.paths().count("/book") == 1                                   # ending a block asks for nothing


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


@pytest.mark.parametrize("ends", ["a new hash", "a restart"])
def test_a_session_that_has_ended_meanwhile_can_do_nothing(monkeypatch, fixtures, ends):
    at = _open(monkeypatch)
    at.button(key="bc_check").click().run()
    _tick(at, "bc_yes_").check().run()
    if ends == "a restart":
        monkeypatch.setattr(O, "_STAMP_KEY", b"another process")
    else:
        at.secrets[O.HASH_SECRET] = HASH.replace(TAIL, "A" * 43)
    _button(at, "bc_generate_").click().run()
    assert "Only the owner can create booking codes" in _text(at) and not at.multiselect and "/book" not in fixtures.paths()
    assert not [k for k in _session(at) if k.startswith("bc_")]                   # and nothing of it waits for the next one


def test_a_session_that_ends_between_the_tap_and_the_request_pays_nothing(monkeypatch, fixtures):
    """The page is open and the tap was accepted: the booking steps ask once more themselves."""
    at = _open(monkeypatch)
    at.button(key="bc_check").click().run()
    _tick(at, "bc_yes_").check().run()
    normal, asked = O.check, []
    monkeypatch.setattr(O, "check", lambda: asked.append(1) or (normal() if len(asked) == 1 else O.Access(O.SIGNED_OUT, "closed")))
    _button(at, "bc_generate_").click().run()
    assert not at.exception and len(asked) > 1 and "/book" not in fixtures.paths()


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
        monkeypatch.setattr(A, "pool", lambda *a, **k: pd.DataFrame([EPL, NBA], columns=A.COLS))
        at = AppTest.from_file(PAGE, default_timeout=60)
        for k, v in SECRETS.items():
            at.secrets[k] = v
        at.session_state["acc_legs"], at.session_state["bc_kept_picks"] = legs, kept
        at.session_state[O.SESSION] = O._stamp(HASH)                              # signed in, and back from another page
        return at.run().multiselect(key="bc_picks").value
    kept = {"builder": [EPL["key"]], "picks": [EPL["key"], NBA["key"]]}
    assert visit([EPL["key"]], kept) == [EPL["key"], NBA["key"]]                  # added here on the last visit
    assert visit([NBA["key"]], kept) == [NBA["key"]]                              # the Builder has other picks now


# ---------------------------------------------------------------- the rest of the app stays as it is
def test_the_app_stays_open_without_the_setting_and_only_this_page_is_closed(monkeypatch, db_path, fixtures):
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception and "Owner's password" not in _text(at)
    for name in ("accumulator", "mixed_slip", "terminal_predictions"):
        at.switch_page(f"app_pages/{name}.py").run()
        assert not at.exception and "Owner's password" not in _text(at)
    at.switch_page("app_pages/booking_codes.py").run()
    assert not at.exception and "Booking codes are switched off" in _text(at)
    assert fixtures.calls == []


def test_pro_viewers_do_not_have_the_page(monkeypatch):
    from nba_edge import access
    assert not access.page_allowed("booking_codes", access.PRO) and access.page_allowed("booking_codes", access.PERSONAL)
    monkeypatch.setattr(access, "current_role", lambda: access.PRO)
    at = _open(monkeypatch, password=None)
    assert "personal workspace" in at.error[0].value and not at.multiselect


def test_the_password_is_used_by_this_page_only_and_google_is_gone():
    for path in [ROOT / "streamlit_app.py", *(ROOT / "nba_edge").rglob("*.py"), *(ROOT / "app_pages").glob("*.py")]:
        src = path.read_text(encoding="utf-8")
        assert not any(x in src for x in ("st.login", "st.logout", "st.user", "accounts.google.com", "BOOKING_OWNER_EMAIL")), path
        if path.name not in ("booking_codes.py", "owner.py"):
            assert O.HASH_SECRET not in src and "booking import owner" not in src, path
    needed = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "argon2-cffi==" in needed and "authlib" not in needed and "httpx" not in needed
    assert BOOK == "onexbet_gh" and C.CREDITS_PER_CODE == 2
