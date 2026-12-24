"""The owner's password of the Booking Codes page: nba_edge/booking/owner.py and scripts/booking_password_hash.py.

The password and the hashes are made up here, and the hash is worked out anew in every run, so none stands in the repository. The
code provider and GitHub are the stand-ins of test_booking_codes: no test uses the network, and signing in must not even ask them.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
import threading
import tomllib
from pathlib import Path

import pytest
from argon2 import PasswordHasher, Type
from argon2.exceptions import InvalidHashError, VerificationError

from nba_edge.booking import ledger as L
from nba_edge.booking import owner as O
from tests import test_booking_codes as B
from tests.test_booking_codes import BOOK, EPL, NOW, new_desk, provider  # noqa: F401

ROOT = Path(__file__).resolve().parent.parent
PASSWORD = "wooden river seven candles"
CHEAP = {"time_cost": 2, "memory_cost": 19_456, "parallelism": 1}      # the least the app accepts, so that the tests are quick
HASH = PasswordHasher(**CHEAP).hash(PASSWORD)
SALT, TAIL = HASH.split("$")[4:]


NOTHING = {O.SESSION: b""}                 # what a session holds after a try that failed: an empty place for the stamp


class Clock:
    now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture(autouse=True)
def clock(monkeypatch) -> Clock:
    """A freshly started app: nobody has tried a password, and time stands still."""
    clock = Clock()
    monkeypatch.setattr(O, "_DOOR", O._Door(clock))
    return clock


def visit(monkeypatch, secrets=None, state=None) -> dict:
    """One browser session with the app's settings; returns its session state."""
    state = {} if state is None else state
    monkeypatch.setattr(O.st, "secrets", {O.HASH_SECRET: HASH} if secrets is None else secrets)
    monkeypatch.setattr(O.st, "session_state", state)
    return state


# ---------------------------------------------------------------- 1. the right password
def test_the_right_password_signs_in_this_session_and_no_other(monkeypatch):
    mine = visit(monkeypatch)
    assert O.check().state == O.SIGNED_OUT
    assert O.sign_in(PASSWORD).ok and O.check().ok
    O.require()
    visit(monkeypatch)                                                    # another tab, another device or another person
    assert O.check().state == O.SIGNED_OUT
    with pytest.raises(O.NotOwner):
        O.require()
    visit(monkeypatch, state=mine)
    assert O.check().ok


def test_a_hash_as_the_maker_script_makes_it_is_accepted(monkeypatch):
    visit(monkeypatch, {O.HASH_SECRET: f"  {PasswordHasher().hash(PASSWORD)}\n"})      # the library's usual strength, pasted with a blank
    assert O.sign_in(PASSWORD).ok and O.check().ok


# ---------------------------------------------------------------- 2. every other text
@pytest.mark.parametrize("text", [
    PASSWORD.upper(), PASSWORD + " ", " " + PASSWORD, PASSWORD[:-1], PASSWORD.replace(" ", ""), HASH, TAIL, "owner@example.com",
    "personal", "admin", "\x00", "ключ", PASSWORD * 100])
def test_another_text_is_refused(monkeypatch, text):
    state = visit(monkeypatch)
    said = O.sign_in(text)
    assert (said.state, said.ok) == (O.WRONG, False) and state == NOTHING and O.check().state == O.SIGNED_OUT


def test_an_endless_text_is_refused_without_working_on_it(monkeypatch):
    visit(monkeypatch)
    monkeypatch.setattr(PasswordHasher, "verify", _never)
    assert O.sign_in("x" * (O.LONGEST + 1)).state == O.WRONG


def test_an_empty_field_is_no_try(monkeypatch):
    visit(monkeypatch)
    for _ in range(20):
        assert O.sign_in("").state == O.SIGNED_OUT and not O.check().ok
    assert O.sign_in(PASSWORD).ok


def test_an_address_or_another_password_of_the_app_opens_nothing(monkeypatch):
    """BOOKING_OWNER_EMAIL may still stand in Secrets: it proves nothing. The Personal / Pro passwords know nothing of the
    owner, and the owner's check nothing of them."""
    from nba_edge import access
    monkeypatch.setenv("NBA_EDGE_APP_PASSWORD", "personal")
    settings = {O.HASH_SECRET: HASH, "BOOKING_OWNER_EMAIL": "owner@example.com", "NBA_EDGE_APP_PASSWORD": "personal"}
    visit(monkeypatch, settings, {access.ROLE_KEY: access.PERSONAL, "_gate_ok": True, "email": "owner@example.com"})
    assert O.check().state == O.SIGNED_OUT
    assert not O.sign_in("owner@example.com").ok and not O.sign_in("personal").ok and not O.check().ok
    src = (ROOT / "nba_edge/booking/owner.py").read_text(encoding="utf-8")
    assert "BOOKING_OWNER_EMAIL" not in src and "nba_edge import" not in src and "environ" not in src and "query_params" not in src
    assert "booking" not in (ROOT / "nba_edge/access.py").read_text(encoding="utf-8").lower()


# ---------------------------------------------------------------- 3. and 4. a missing or malformed hash
def _never(*a, **k):
    raise AssertionError("the library was asked although the setting is unusable")


@pytest.mark.parametrize("value", [None, "", "   ", 12345, True, ["a"], {"hash": HASH}])
def test_without_a_hash_the_page_is_closed_even_for_the_owner(monkeypatch, value):
    monkeypatch.setattr(PasswordHasher, "verify", _never)
    state = visit(monkeypatch, {} if value is None else {O.HASH_SECRET: value})
    for said in (O.check(), O.sign_in(PASSWORD), O.sign_in(""), O.check()):
        assert said.state == O.NOT_CONFIGURED and "BOOKING_OWNER_PASSWORD_HASH is not set" in said.message
    assert state == {}


OTHER = {t: PasswordHasher(**CHEAP, type=t).hash(PASSWORD) for t in (Type.I, Type.D)}


@pytest.mark.parametrize("value", [
    PASSWORD, "letmein-2030", HASH[:-1], HASH + "A", HASH + "\n" + HASH, HASH[1:], HASH.replace("$", "$$", 1), f"x{HASH}",
    f'{O.HASH_SECRET} = "{HASH}"', HASH.replace("v=19", "v=16"), HASH.replace("argon2id", "argon2"), OTHER[Type.I], OTHER[Type.D],
    HASH.replace(SALT, SALT[:-2]), HASH.replace(TAIL, "*" * 43), HASH.replace(TAIL, ""),
    HASH.replace("t=2", "t=\u0662"), HASH.replace("p=1", "p=01"), HASH.replace("m=19456", "m=019456"),
    HASH.replace("m=19456", "m=8"), HASH.replace("m=19456", "m=19455"), HASH.replace("t=2", "t=1"), HASH.replace("p=1", "p=0"),    # weak
    HASH.replace("m=19456", "m=4194304"), HASH.replace("m=19456", "m=262145"), HASH.replace("t=2", "t=99"), HASH.replace("p=1", "p=99"),
    "$2b$12$abcdefghijklmnopqrstuuABCDEFGHIJKLMNOPQRSTUVWXYZ01234", "5e884898da28047151d0e56f8dc6292773603d0d6aabbdd62a11ef721d1542d8"])
def test_a_malformed_hash_closes_the_page_and_is_not_repeated(monkeypatch, value):
    monkeypatch.setattr(PasswordHasher, "verify", _never)
    state = visit(monkeypatch, {O.HASH_SECRET: value})
    for said in (O.check(), O.sign_in(PASSWORD), O.sign_in(value)):
        assert said.state == O.NOT_CONFIGURED and "not a hash the app accepts" in said.message
        assert value not in said.message and TAIL not in said.message
    assert state == {}


def test_a_damaged_hash_that_still_looks_right_lets_nobody_in(monkeypatch):
    state = visit(monkeypatch, {O.HASH_SECRET: HASH[:-1] + "B"})          # no 32 bytes end like that: the library can't read it
    said = O.sign_in(PASSWORD)
    assert said.state == O.NOT_CONFIGURED and O.MAKER in said.message and state == NOTHING and not O.check().ok


def test_unreadable_secrets_or_a_missing_package_close_the_page(monkeypatch):
    class Broken:
        def get(self, *_):
            raise FileNotFoundError("no secrets")
    visit(monkeypatch, Broken())
    assert O.check().state == O.sign_in(PASSWORD).state == O.NOT_CONFIGURED
    visit(monkeypatch)
    monkeypatch.setattr(O.importlib.util, "find_spec", lambda name: None)
    assert "argon2-cffi" in O.check().message and O.sign_in(PASSWORD).state == O.NOT_CONFIGURED


@pytest.mark.parametrize("problem", [InvalidHashError("x"), VerificationError("Decoding failed"), MemoryError(), ValueError(HASH), OSError(PASSWORD)])
def test_a_check_that_can_not_be_done_lets_nobody_in(monkeypatch, problem):
    def fails(*a):
        raise problem
    monkeypatch.setattr(PasswordHasher, "verify", fails)
    state = visit(monkeypatch)
    for _ in range(9):                                                    # nobody guessed wrong, so nobody has to wait for it
        said = O.sign_in(PASSWORD)
        assert said.state == O.NOT_CONFIGURED and "can't be checked right now" in said.message
        assert HASH not in said.message and PASSWORD not in said.message
    assert state == NOTHING and not O.check().ok


@pytest.mark.parametrize("answer", [None, 1, "yes", False])
def test_only_a_clear_yes_of_the_library_counts(monkeypatch, answer):
    monkeypatch.setattr(PasswordHasher, "verify", lambda *a: answer)
    state = visit(monkeypatch)
    assert not O.sign_in(PASSWORD).ok and state == NOTHING and not O.check().ok


def test_a_password_that_was_compared_counts_even_if_the_run_ends_then(monkeypatch):
    """Streamlit may end a run at every access to the session, for a second tap. So there is none after the comparison."""
    state, compare = visit(monkeypatch), O._matches

    def then_ended(stored, entered):
        monkeypatch.setattr(O.st, "session_state", None)
        return compare(stored, entered)
    monkeypatch.setattr(O, "_matches", then_ended)
    assert O.sign_in(PASSWORD).ok
    visit(monkeypatch, state=state)
    assert O.check().ok and O.sign_in("a wrong password").state == O.WRONG
    visit(monkeypatch, state=state)
    assert state == NOTHING and O.check().state == O.SIGNED_OUT           # one session has one answer: the last


def test_there_is_no_default_password_and_no_hash_in_the_repository():
    files = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True, check=False).stdout.split("\n")
    texts = [ROOT / f for f in files if f.endswith((".py", ".md", ".toml", ".yml", ".txt", ".example"))] or [*ROOT.rglob("*.py"), *ROOT.rglob("*.md")]
    assert len(texts) > 100
    for path in texts:
        if path.is_file():
            assert not re.search(r"\$argon2\w+\$v=\d+\$[^$\s\"']+\$[A-Za-z0-9+/]{11,}\$[A-Za-z0-9+/]{16,}", path.read_text(encoding="utf-8")), path


# ---------------------------------------------------------------- 5. nothing of it in a text, a log or the session
def test_the_password_and_the_hash_are_in_no_text_log_or_session(monkeypatch, capfd, caplog):
    caplog.set_level(0)
    seen, state = [], visit(monkeypatch)
    for text in (PASSWORD + "x", PASSWORD):
        for said in (O.sign_in(text), O.check()):
            seen.append(repr(said))
    assert O.check().ok
    seen += [repr(state), repr(O._DOOR), repr(vars(O._DOOR))]
    for value in state.values():                                          # one stamp, and it is made of neither
        assert isinstance(value, bytearray) and len(value) == 32
    for value in (HASH[:-1], PASSWORD):                                   # also when the password itself was put in Secrets
        visit(monkeypatch, {O.HASH_SECRET: value})
        with pytest.raises(O.NotOwner) as e:
            O.require()
        seen += [str(e.value), repr(e.value)]
    out = capfd.readouterr()
    everything = "\n".join([*seen, out.out, out.err, caplog.text])
    for secret in (PASSWORD, HASH, TAIL, SALT):
        assert secret not in everything
    assert out.out + out.err + caplog.text == ""


@pytest.mark.parametrize("value", [None, True, 1, "ok", "owner", HASH, PASSWORD, b"", b"x" * 32, bytearray(), bytearray(b"x" * 32),
                                   bytearray(HASH.encode()), [1], object()])
def test_nothing_but_the_stamp_counts_in_the_session(monkeypatch, value):
    visit(monkeypatch, state={O.SESSION: value})
    assert O.check().state == O.SIGNED_OUT


# ---------------------------------------------------------------- 6. the end of a session
def test_signing_out_ends_it_and_only_the_password_opens_it_again(monkeypatch):
    state = visit(monkeypatch)
    O.sign_in(PASSWORD)
    O.sign_out()
    assert state == {} and O.check().state == O.SIGNED_OUT
    O.sign_out()                                                          # twice does no harm
    assert not O.sign_in(PASSWORD + "x").ok and O.sign_in(PASSWORD).ok


def test_a_new_hash_a_restart_or_an_update_signs_everybody_out(monkeypatch):
    state = visit(monkeypatch)
    O.sign_in(PASSWORD)
    new = PasswordHasher(**CHEAP).hash("another password altogether")
    visit(monkeypatch, {O.HASH_SECRET: new}, state)
    assert O.check().state == O.SIGNED_OUT and O.sign_in(PASSWORD).state == O.WRONG
    assert O.sign_in("another password altogether").ok
    visit(monkeypatch, {O.HASH_SECRET: PasswordHasher(**CHEAP).hash("another password altogether")}, state)
    assert O.check().state == O.SIGNED_OUT                                # the same password under a new hash: once more, please
    visit(monkeypatch, {}, state)
    assert O.check().state == O.NOT_CONFIGURED
    visit(monkeypatch, {O.HASH_SECRET: new}, state)
    assert O.check().ok
    again = importlib.util.module_from_spec(importlib.util.spec_from_file_location("owner_again", O.__file__))
    monkeypatch.setitem(sys.modules, "owner_again", again)
    again.__spec__.loader.exec_module(again)                              # as a restarted or updated app loads it
    assert again.check().state == O.SIGNED_OUT and O.check().ok
    assert len(again._STAMP_KEY) == 32 and again._STAMP_KEY != O._STAMP_KEY


# ---------------------------------------------------------------- repeated tries
def _tries(clock, answer=lambda: O.sign_in("a wrong password")):
    """(state, minutes said) of a try now."""
    said = answer()
    found = re.search(r"(\d+) minute", said.message)
    return said.state, int(found[1]) if found else 0


def test_after_five_wrong_passwords_everybody_waits_longer_each_time(monkeypatch, clock):
    visit(monkeypatch)
    for n in range(5):
        assert _tries(clock) == (O.WRONG, 0), n
        visit(monkeypatch)                                                # a new session each time: it doesn't help
    for minutes in (1, 2, 4, 8, 15, 15, 15):
        assert _tries(clock) == (O.WAIT, minutes)
        assert _tries(clock, lambda: O.sign_in(PASSWORD)) == (O.WAIT, minutes) and not O.check().ok       # not even the right one
        clock.now += minutes * 60 - 1
        assert _tries(clock)[0] == O.WAIT
        clock.now += 1
        assert _tries(clock) == (O.WRONG, 0)
        visit(monkeypatch)
    clock.now += 900
    mine = visit(monkeypatch)
    assert O.sign_in(PASSWORD).ok
    visit(monkeypatch)
    for _ in range(4):                                                    # the right one ends the series
        assert _tries(clock) == (O.WRONG, 0)
    visit(monkeypatch, state=mine)
    assert O.check().ok                                                   # and nobody who is signed in is thrown out by it


def test_the_wait_is_said_in_full_minutes(monkeypatch, clock):
    visit(monkeypatch)
    for passed in (0, 0, 0, 0, 0, 60):                                    # the sixth wrong one: two minutes
        clock.now += passed
        O.sign_in("a wrong password")
    for passed, minutes in ((0, 2), (59, 2), (1, 1), (59, 1)):
        clock.now += passed
        assert _tries(clock) == (O.WAIT, minutes)
    clock.now += 1
    assert _tries(clock) == (O.WRONG, 0)


def test_a_wait_is_not_made_longer_by_trying_during_it(monkeypatch, clock):
    visit(monkeypatch)
    for _ in range(5):
        O.sign_in("a wrong password")
    monkeypatch.setattr(PasswordHasher, "verify", _never)                 # nothing is compared meanwhile
    for _ in range(50):
        assert _tries(clock) == (O.WAIT, 1)
    monkeypatch.undo()
    monkeypatch.setattr(O, "_DOOR", O._DOOR)


def test_guesses_at_the_same_moment_do_not_slip_past_the_count(monkeypatch):
    visit(monkeypatch)
    compared, normal, busy = [], PasswordHasher.verify, threading.Lock()

    def verify(self, stored, entered):
        assert busy.acquire(blocking=False), "two checks at once"
        try:
            compared.append(entered)
            return normal(self, stored, entered)
        finally:
            busy.release()
    monkeypatch.setattr(PasswordHasher, "verify", verify)
    start, said = threading.Barrier(24), []

    def guess(n):
        start.wait(30)
        said.append(O.sign_in(f"a wrong password {n}").state)
    threads = [threading.Thread(target=guess, args=(n,)) for n in range(24)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert len(compared) == 5 and sorted(said) == sorted([O.WRONG] * 5 + [O.WAIT] * 19)


def test_a_very_long_series_does_not_break_the_count(clock):
    door = O._Door(clock)
    for _ in range(5000):
        door.count(False)
    assert door.wait() == 900
    door.count(True)
    clock.now += 900
    assert door.wait() == 0


# ---------------------------------------------------------------- 7. to 10. the booking steps behind it
def test_no_step_of_a_booking_works_without_the_password(monkeypatch, provider):  # noqa: F811
    review = B._review(new_desk())
    provider.calls.clear()
    provider.github.calls.clear()
    visit(monkeypatch)
    desk = new_desk(O.require)
    lost = L.Record(review.fingerprint, 1, BOOK, ("a",), "3.61", NOW, "n", L.UNKNOWN, operation_id="op_1")
    steps = (lambda: desk.prepare([EPL["key"]], B._pool(EPL), BOOK), lambda: desk.check_bookmaker(BOOK),
             lambda: desk.generate(review, B._yes(review), review.fingerprint), lambda: desk.look_up(lost), lambda: desk.clear(lost, True))
    for before in (lambda: None, lambda: O.sign_in("a wrong password"), lambda: (O.sign_in(PASSWORD), O.sign_out())):
        before()
        for step in steps:
            with pytest.raises(O.NotOwner):
                step()
    assert provider.calls == [] and provider.github.calls == []


def test_signing_in_asks_nobody_and_the_owner_then_books_as_before(monkeypatch, provider):  # noqa: F811
    visit(monkeypatch)
    assert O.sign_in(PASSWORD).ok
    assert provider.calls == [] and provider.github.calls == []           # neither the provider nor the record
    desk = new_desk(O.require)
    review = B._review(desk)
    assert "/book" not in provider.paths()
    assert desk.generate(review, B._yes(review), review.fingerprint).status == L.CREATED
    assert provider.paths().count("/book") == 1


# ---------------------------------------------------------------- the script that makes the hash
@pytest.fixture
def maker(monkeypatch):
    spec = importlib.util.spec_from_file_location("booking_password_hash", ROOT / O.MAKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.typed, module.copied = [], []
    monkeypatch.setattr(module, "getpass", lambda prompt: module.typed.pop(0))
    monkeypatch.setattr(module.shutil, "which", lambda name: name)
    monkeypatch.setattr(module.subprocess, "run", lambda command, input, **k: module.copied.append((command, input)))
    return module


def test_the_script_copies_a_line_that_opens_the_page(monkeypatch, maker, capsys):
    for platform, program in (("win32", "clip"), ("darwin", "pbcopy"), ("linux", "wl-copy")):
        monkeypatch.setattr(maker.sys, "platform", platform)
        maker.typed[:] = [PASSWORD, PASSWORD]
        assert maker.main([]) == 0
        command, text = maker.copied.pop()
        assert command == [program] and "\n" not in text
        settings = tomllib.loads(text)                                    # as Streamlit Secrets reads it
        assert list(settings) == [O.HASH_SECRET]
        visit(monkeypatch, settings)
        assert O.sign_in(PASSWORD).ok and O.check().ok
        out = capsys.readouterr()
        assert PASSWORD not in out.out + out.err and "$argon2" not in out.out + out.err      # neither is shown


@pytest.mark.parametrize("trouble", ["no program", "it fails"])
def test_without_a_clipboard_the_script_says_so_and_shows_nothing(monkeypatch, maker, capsys, trouble):
    def fails(command, **k):
        raise subprocess.CalledProcessError(1, command)
    if trouble == "no program":
        monkeypatch.setattr(maker.shutil, "which", lambda name: None)
    else:
        monkeypatch.setattr(maker.subprocess, "run", fails)
    maker.typed[:] = [PASSWORD, PASSWORD]
    assert maker.main([]) == 1 and maker.copied == []
    out = capsys.readouterr()
    assert "could not be put on the clipboard" in out.out and "$argon2" not in out.out + out.err and PASSWORD not in out.out + out.err


def test_every_run_of_the_script_gives_another_hash(maker):
    assert maker.line(PASSWORD) != maker.line(PASSWORD)


@pytest.mark.parametrize(("typed", "words"), [
    (["fourteen chars"], "too short"), ([""], "too short"), (["  " + PASSWORD], "space"), ([PASSWORD + " "], "space"),
    (["\x16"], "invisible"), ([PASSWORD + "\t"], "invisible"), ([PASSWORD.replace(" ", "\xa0")], "invisible"),
    (["ababababababababab"], "same few"), (["x y z " * 200 + "abc"], "too long"), ([PASSWORD, PASSWORD.title()], "not the same")])
def test_the_script_refuses_a_password_that_would_not_do(maker, capsys, typed, words):
    maker.typed[:] = typed
    assert maker.main([]) == 1 and maker.copied == []
    out = capsys.readouterr().out
    assert words in out and "$argon2" not in out and PASSWORD not in out


def test_the_script_takes_no_password_from_the_command_line(maker, capsys):
    assert maker.main([PASSWORD]) == 2 and maker.main(["--password", PASSWORD]) == 2
    out = capsys.readouterr().out
    assert "Never type the password there" in out and PASSWORD not in out and maker.copied == []
