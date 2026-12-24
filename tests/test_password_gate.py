"""Password gate for the public cloud deployment (headless Streamlit AppTest)."""

import pickle
import re
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import streamlit as st
from streamlit.proto.WidgetStates_pb2 import WidgetStates
from streamlit.runtime.forward_msg_queue import ForwardMsgQueue
from streamlit.runtime.scriptrunner import get_script_run_ctx
from streamlit.runtime.state import SessionState
from streamlit.testing.v1 import AppTest

from nba_edge import access
from nba_edge.booking import owner
from nba_edge.ui import password_gate
from tests.test_booking_owner import HASH, PASSWORD
from tests.test_booking_page import (
    _after,
    _again,
    _holds,
    _message,
    _session,
    _Tab,
    _text,
)

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "streamlit_app.py")
RIGHT, PRO, WRONG = "s3cret-pass", "pro-pass-2", "a wrong password"
ROLES = {RIGHT: access.PERSONAL, PRO: access.PRO, WRONG: None}


@pytest.fixture
def clock(monkeypatch):
    """The clock of the box stands still until a test moves it."""
    now = SimpleNamespace(t=1000.0, slept=[])
    monkeypatch.setattr(password_gate, "time", SimpleNamespace(monotonic=lambda: now.t, sleep=now.slept.append))
    return now


@pytest.fixture
def passwords(monkeypatch):
    monkeypatch.setenv(password_gate.SECRET, RIGHT)
    monkeypatch.setenv(access.PRO_SECRET, PRO)


@pytest.fixture
def compared(monkeypatch):
    """What was compared with the passwords, in order."""
    return _spied(monkeypatch, lambda entered: entered)


def _spied(monkeypatch, look) -> list:
    """What ``look`` finds each time the box compares what was typed with the passwords."""
    out, compare = [], access.PasswordAdapter.role_for_secret
    monkeypatch.setattr(access.PasswordAdapter, "role_for_secret",
                        lambda self, entered: out.append(look(entered)) or compare(self, entered))
    return out


def _run():
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    return at


def test_no_password_configured_shows_app(db_path, monkeypatch):
    monkeypatch.delenv(password_gate.SECRET, raising=False)
    at = _run()
    assert not any(t.label == "Password" for t in at.text_input)


def test_gate_blocks_until_correct_password(db_path, monkeypatch, clock):
    monkeypatch.setenv(password_gate.SECRET, "s3cret-pass")
    at = _run()
    assert [t.label for t in at.text_input] == ["Password"]
    assert not at.sidebar.children or not at.sidebar.markdown  # nothing of the app renders

    at.text_input[0].input("wrong")
    at.button[0].click().run()
    assert not at.exception and [e.value for e in at.error] == ["Incorrect password."]
    assert [t.label for t in at.text_input] == ["Password"]

    clock.t += 2
    at.text_input[0].input("s3cret-pass")
    at.button[0].click().run()
    assert not at.exception
    assert not any(t.label == "Password" for t in at.text_input)
    assert at.session_state["_gate_ok"] is True


# ---------------------------------------------------------------- what happens to the text that was typed
# Most of this doesn't need the app: behind the box is a page of two lines, which ends with st.stop() like many of the app's.
# Streamlit drops the text of a field that is gone at the end of a run, but not after st.stop(). So these tests look into
# Streamlit's own data (_holds), where a page can't look, and not only at st.session_state.
OPEN = "\nst.write('the app is open')\n"
BOX = "import streamlit as st\nfrom nba_edge.ui.password_gate import require_password\nrequire_password()" + OPEN
OLD_BOX = '''
import time

import streamlit as st

from nba_edge import access

_OK, _FAILS = "_gate_ok", "_gate_fails"


def _check() -> None:
    entered = st.session_state.get("_gate_input", "")
    role = access.ADAPTER.role_for_secret(entered)    # constant-time comparison against each password
    if role is not None:
        st.session_state[_OK] = True
        st.session_state[_FAILS] = 0
        access.set_role(role)
    else:
        st.session_state[_FAILS] = st.session_state.get(_FAILS, 0) + 1
        time.sleep(min(2 ** st.session_state[_FAILS], 30))  # slow down guessing
    st.session_state["_gate_input"] = ""


if not (st.session_state.get(_OK) and st.session_state.get(access.ROLE_KEY) in access.ROLES):
    st.session_state[_OK] = False
    with st.form("password_gate", border=True):
        st.text_input("Password", type="password", key="_gate_input")
        st.form_submit_button("Enter", type="primary", on_click=_check, width="stretch")
    if st.session_state.get(_FAILS):
        st.error("Incorrect password.", icon=":material/lock:")
    st.stop()
''' + OPEN        # the box as it was until December 2026, but for its title and its link to a page

any_text = pytest.mark.parametrize("text", [RIGHT, PRO, WRONG], ids=["the password", "the Pro password", "a wrong one"])


def _box(end="st.stop()", script=BOX) -> AppTest:
    at = AppTest.from_string(script + end, default_timeout=30).run()
    assert not at.exception and [t.label for t in at.text_input] == ["Password"] and "the app is open" not in _text(at)
    return at


def _enter(at, text) -> AppTest:
    at.text_input[0].input(text)
    at.button[0].click().run()
    assert not at.exception, at.exception
    return at


def _opened(at) -> bool:
    """Open, with a role and without the box; or closed, with the box and nothing else."""
    is_open = "the app is open" in _text(at)
    assert [t.label for t in at.text_input if t.label == "Password"] == ([] if is_open else ["Password"])
    assert bool(at.session_state["_gate_ok"]) == is_open == (access.ROLE_KEY in at.session_state)
    return is_open


def _faults(monkeypatch, script, text) -> set[str]:
    """What is wrong with a password box: one look, for the old one and for the one of today."""
    out, sleep = set(), time.sleep

    def pause(seconds):
        if seconds >= 1 and _holds(text):
            out.add("kept during the pause")
        elif seconds < 1:                                                         # Streamlit's own, in the test
            sleep(seconds)
    with monkeypatch.context() as m:
        m.setattr(time, "sleep", pause)
        seen, at = _spied(m, lambda entered: _holds(text)), _box(script=script)
        if "clear_on_submit: true" not in _text(at):
            out.add("left in the browser's field")
        message = _message(at, text)
        at._run(message)
        assert _opened(at) == (text != WRONG) and len(seen) == 1
        if "st.session_state" in seen[0]:
            out.add("in st.session_state while it is compared")
        if _after(at, text):
            out.add("left in the session")
        at._run(_again(message, emptied=False, tap=True))
        if len(seen) > 1:
            out.add("compared again for a second tap")
    return out


@any_text
def test_the_faults_of_the_old_box_are_found_there_and_not_here(monkeypatch, passwords, text):
    faults = {"left in the browser's field", "in st.session_state while it is compared", "left in the session",
              "compared again for a second tap"}
    assert _faults(monkeypatch, OLD_BOX, text) == faults | ({"kept during the pause"} if text == WRONG else set())
    assert _faults(monkeypatch, BOX, text) == set()


@any_text
def test_what_was_typed_goes_nowhere_else(db_path, tmp_path, monkeypatch, passwords, capfd, caplog, text):
    """The whole app: the session, what the browser gets, the address, the logs, and every file, the database among them."""
    caplog.set_level(0)
    sent, enqueue = [], ForwardMsgQueue.enqueue
    monkeypatch.setattr(ForwardMsgQueue, "enqueue", lambda self, msg: sent.append(repr(msg)) or enqueue(self, msg))
    seen, at = _spied(monkeypatch, lambda entered: _holds(text)), _run()
    message, arrived = _message(at, text), SessionState()
    arrived.set_widgets_from_proto(message)
    assert _holds(text, arrived) == ["fields"]                                    # the look finds it where Streamlit puts it first
    at._run(message)
    assert not at.exception and at.session_state["_gate_ok"] == (text != WRONG)
    assert seen == [["the browser's message"]]                                    # that one is Streamlit's, until the run is over
    assert _after(at, text) == [] and pickle.dumps(_session(at))                  # plain data: Streamlit can be set to insist on it
    written = capfd.readouterr()
    assert "Password" in "".join(sent) and any(p.suffix == ".db" for p in tmp_path.rglob("*"))
    for where in ("".join(sent), repr(_session(at)), repr(at.query_params), written.out, written.err, caplog.text):
        assert text not in where
    assert [p for p in tmp_path.rglob("*") if p.is_file() and text.encode() in p.read_bytes()] == []


@pytest.mark.parametrize(("emptied", "tap"), [(True, True), (False, True), (False, False)],
                         ids=["a double tap", "a double tap with the text again", "another tap with the text again"])
@pytest.mark.parametrize("when", ["during the comparison", "after the answer"])
@any_text
def test_a_second_message_changes_nothing(monkeypatch, passwords, clock, text, when, emptied, tap):
    """It ends the run before it, if that is still going, at the next access to the session. The first tap counts, once."""
    def look(entered):
        if when == "during the comparison":                                       # what Streamlit does when the next message comes
            get_script_run_ctx().script_requests.request_stop()
        return entered
    compared, at = _spied(monkeypatch, look), _box()
    message = _message(at, text)
    at._run(message)
    assert _after(at, text) == [] and bool(at.text_input or at.markdown) == (when == "after the answer")      # it shows nothing
    at._run(_again(message, emptied, tap))
    assert not at.exception and _after(at, text) == [] and compared == [text]
    assert _opened(at) == (text != WRONG) and _session(at).get(access.ROLE_KEY) == ROLES[text]
    box = at.session_state["_gate_box"]
    assert box["wrong"] == (text == WRONG) and box["role"] is None
    assert [e.value for e in at.error] == ["Incorrect password."] * box["wrong"]


def test_a_password_that_was_accepted_always_opens(passwords):
    """Two taps can come so close together that the run of the second one finds the box half done by the first."""
    at = _box()
    at.session_state["_gate_box"].update(role=access.PRO, came=False)
    assert _opened(at.run()) and at.session_state[access.ROLE_KEY] == access.PRO


@pytest.mark.parametrize("text", [RIGHT, WRONG])
def test_a_second_tap_waits_for_the_answer_to_the_first(monkeypatch, passwords, text):
    """Streamlit doesn't wait: it answers the second tap in another thread while the first one is still being compared."""
    at = _box()
    behind = at._session_state._state._new_widget_state.widget_metadata[at.button[0].proto.id]    # the function of "Enter"
    [name, box], tab, compare = behind.callback_args, _Tab(), access.PasswordAdapter.role_for_secret
    monkeypatch.setattr(st, "session_state", tab)

    def tap(typed) -> threading.Thread:
        tab.data[name] = typed                                                    # Streamlit puts it there, then calls the function
        thread = threading.Thread(target=behind.callback, args=(name, box))
        thread.start()
        return thread

    def slow(self, entered):
        compared.append(entered)
        tab.ended = threading.current_thread()
        others.append(tap(entered))
        others[0].join(0.4)                                                       # it can't finish before this one has its answer
        waited.append(others[0].is_alive())
        return compare(self, entered)
    compared, others, waited = [], [], []
    monkeypatch.setattr(access.PasswordAdapter, "role_for_secret", slow)
    tap(text).join(30)
    others[0].join(30)
    assert waited == [True] and not others[0].is_alive() and compared == [text]
    assert tab.data == {} and text not in repr(box)
    assert box["role"] == ROLES[text] and box["wrong"] == (text == WRONG)


@pytest.mark.parametrize("text", [RIGHT, WRONG])
def test_the_run_that_brought_the_text_ends_before_anything_is_shown(monkeypatch, passwords, text):
    """Streamlit keeps the browser's message until its run is over, and the first page can take a while."""
    at, seen = _box(), []

    def look(real):
        def shown(*args, **kwargs):
            frame, messages = sys._getframe(), []
            while frame:
                messages += [v.widget_states for v in frame.f_locals.values() if type(v).__name__ == "RerunData"]
                frame = frame.f_back
            seen.append((len(messages) > 0, text in repr(messages)))
            return real(*args, **kwargs)
        return shown
    monkeypatch.setattr(st, "write", look(st.write))                              # the page
    monkeypatch.setattr(st, "error", look(st.error))                              # "Incorrect password."
    assert _opened(_enter(at, text)) == (text != WRONG) and seen and set(seen) == {(True, False)}


def test_an_error_while_comparing_opens_nothing_and_shows_nothing(monkeypatch, passwords, capfd, caplog):
    caplog.set_level(0)
    at = _box()

    def broken(self, entered):
        raise RuntimeError("something broke")
    with monkeypatch.context() as m:
        m.setattr(access.PasswordAdapter, "role_for_secret", broken)
        at.text_input[0].input(RIGHT)
        at.button[0].click().run()
    written = capfd.readouterr()
    assert at.exception[0].message == "something broke" and "something broke" in written.out + written.err + caplog.text
    for where in (_text(at), repr(at.exception), repr(_session(at)), written.out, written.err, caplog.text):
        assert RIGHT not in where
    assert _after(at, RIGHT) == [] and not _opened(at.run()) and _opened(_enter(at, RIGHT))


# ---------------------------------------------------------------- the browser sends the text once more
# It does when something else is tapped, or the connection is lost, before the answer is on the screen.
@pytest.mark.parametrize("end", ["", "st.stop()", "raise ValueError('a page with an error')"], ids=["complete", "st.stop", "error"])
def test_a_copy_goes_however_the_page_ends(passwords, end):
    at = _box("st.text_input('Team', key='team')\n" + end)
    first = _message(at, RIGHT)
    at._run(first)
    at.text_input(key="team").input("Celtics")
    second = at._tree.get_widget_states()
    second.widgets.extend(w for w in first.widgets if w.HasField("string_value"))
    assert RIGHT in repr(second)
    at._run(second)
    assert _after(at, RIGHT) == [] and _opened(at) and at.session_state["team"] == "Celtics"    # what other fields hold stays


def test_a_copy_goes_whose_run_was_ended_before_it_could(monkeypatch, passwords):
    """By yet another message: Streamlit then keeps the text with what it had before."""
    at = _box("st.button('Reload')\nst.stop()")
    first = _message(at, RIGHT)
    at._run(first)
    with monkeypatch.context() as m:
        m.setattr(password_gate, "_drop_copies", lambda: None)
        at._run(_again(first, emptied=False, tap=False))
    assert _after(at, RIGHT) == ["fields"]
    at._run(WidgetStates())
    assert _after(at, RIGHT) == [] and _opened(at)


@pytest.mark.parametrize("name", ["the same", "_gate_input_7", "_booking_typed_0", "_gate_input"])
def test_a_copy_goes_that_comes_to_a_new_session(passwords, compared, name):
    """After a restart of the app. ("_gate_input": the old box was on the screen when the update came.)"""
    before = _box()
    message = _message(before, RIGHT)
    if name != "the same":
        message = WidgetStates()
        message.widgets.add(id=f"$$ID-{'0' * 32}-{name}", string_value=RIGHT)
    at = AppTest.from_file(before._script_path)
    at._run(message)
    assert not at.exception and _after(at, RIGHT) == [] and compared == [] and not _opened(at)
    assert at.text_input[0].value == "" and RIGHT not in _text(at)
    assert _opened(_enter(at, RIGHT))


@pytest.mark.parametrize("locked", [False, True], ids=["without the box", "with the box"])
def test_a_copy_of_the_booking_password_goes_too(db_path, monkeypatch, locked):
    """In a new session: without an app password that shows the Booking Codes page itself, with a field of the same name."""
    monkeypatch.delenv(password_gate.SECRET, raising=False)
    monkeypatch.delenv(access.PRO_SECRET, raising=False)
    before = _run()
    before.secrets[owner.HASH_SECRET] = HASH
    before.switch_page("app_pages/booking_codes.py").run()
    [field] = [t for t in before.text_input if t.proto.type == t.proto.PASSWORD]
    assert field.key.startswith(password_gate.FIELDS)
    message = WidgetStates()
    message.widgets.add(id=field.proto.id, string_value=PASSWORD)
    if locked:
        monkeypatch.setenv(password_gate.SECRET, RIGHT)
    at = AppTest.from_file(APP, default_timeout=30)
    at.secrets[owner.HASH_SECRET] = HASH
    at._page_hash = before._page_hash
    at._run(message)
    [again] = [t for t in at.text_input if t.proto.type == t.proto.PASSWORD]
    assert not at.exception and (again.proto.id == field.proto.id) == (not locked) and again.value == ""
    assert _after(at, PASSWORD) == [] and PASSWORD not in _text(at)


def test_every_password_field_of_the_app_is_one_whose_copies_go():
    files = [*ROOT.glob("*.py"), *ROOT.glob("app_pages/**/*.py"), *ROOT.glob("nba_edge/**/*.py")]
    found = {p.name: len(re.findall(r"""type\s*=\s*["']password""", p.read_text(encoding="utf-8"))) for p in files}
    assert {name: n for name, n in found.items() if n} == {"booking_codes.py": 1, "password_gate.py": 1}
    assert password_gate._field({"sent": 3}).startswith(password_gate.FIELDS)     # the other one: see the test above


def test_the_app_opens_even_if_streamlit_keeps_its_data_elsewhere(monkeypatch, passwords, caplog):
    at = _box()
    monkeypatch.setattr(password_gate, "get_script_run_ctx", lambda: SimpleNamespace(session_state=SimpleNamespace()))
    assert _opened(_enter(at, RIGHT))
    assert "Copies of a typed password could not be deleted: AttributeError" in caplog.text


# ---------------------------------------------------------------- tries
def test_a_wrong_password_means_waiting_and_holds_nothing_up(passwords, clock, compared):
    at = _box()
    for n, wait in enumerate((2, 4, 8, 16, 30, 30), 1):
        assert not _opened(_enter(at, WRONG)) and compared == [WRONG] * n
        assert [e.value for e in at.error] == ["Incorrect password."]
        assert [m.value for m in at.markdown] == [f"Wait {wait} seconds before the next try."]
        clock.t += wait - 0.5
        assert not _opened(_enter(at, RIGHT)) and compared == [WRONG] * n and _after(at, RIGHT) == []
        assert [e.value for e in at.error] == [password_gate.EARLY] and "not checked" in password_gate.EARLY
        assert [m.value for m in at.markdown] == ["Wait 1 second before the next try."]
        clock.t += 0.5
        assert not at.run().markdown
    assert _opened(_enter(at, RIGHT)) and compared == [WRONG] * 6 + [RIGHT] and clock.slept == []


def test_waiting_is_for_one_session_only(passwords, clock):
    """A limit of this box, and its description says so: nobody can lock the owner out, but guessing can go on in new sessions."""
    _enter(_box(), WRONG)
    assert _opened(_enter(_box(), RIGHT))


def test_nothing_typed_is_no_try(passwords, clock, compared):
    at = _box()
    assert not _opened(_enter(at, "")) and [e.value for e in at.error] == ["Type the password first."]
    _enter(at, WRONG)
    assert not _opened(_enter(at, "")) and [e.value for e in at.error] == ["Incorrect password."]    # a second tap: it stays
    assert compared == [WRONG] and at.session_state["_gate_box"]["wrong"] == 1


def test_every_password_that_is_sent_gets_a_new_and_empty_field(passwords, clock):
    at = _box()
    names = [at.text_input[0].proto.id]
    for text in (WRONG, "another wrong one"):
        [field] = _enter(at, text).text_input
        assert field.value == "" and field.proto.type == field.proto.PASSWORD and not field.proto.set_value
        assert "clear_on_submit: true" in _text(at)                               # and the browser empties the old one by itself
        names.append(field.proto.id)
        clock.t += 60
    assert len(set(names)) == 3


def test_who_was_signed_in_when_the_update_came_stays_signed_in(passwords):
    at = AppTest.from_string(BOX)
    at.session_state["_gate_ok"], at.session_state["_gate_fails"], at.session_state[access.ROLE_KEY] = True, 0, access.PERSONAL
    assert _opened(at.run())
