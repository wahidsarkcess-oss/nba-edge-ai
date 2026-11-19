"""Password gate for the public cloud deployment (headless Streamlit AppTest)."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from nba_edge.ui import password_gate

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


@pytest.fixture
def no_sleep(monkeypatch):
    monkeypatch.setattr(password_gate, "time", SimpleNamespace(sleep=lambda s: None))


def _run():
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    return at


def test_no_password_configured_shows_app(db_path, monkeypatch):
    monkeypatch.delenv(password_gate.SECRET, raising=False)
    at = _run()
    assert not any(t.label == "Password" for t in at.text_input)


def test_gate_blocks_until_correct_password(db_path, monkeypatch, no_sleep):
    monkeypatch.setenv(password_gate.SECRET, "s3cret-pass")
    at = _run()
    assert [t.label for t in at.text_input] == ["Password"]
    assert not at.sidebar.children or not at.sidebar.markdown  # nothing of the app renders

    at.text_input[0].input("wrong")
    at.button[0].click().run()
    assert not at.exception and [e.value for e in at.error] == ["Incorrect password."]
    assert [t.label for t in at.text_input] == ["Password"]

    at.text_input[0].input("s3cret-pass")
    at.button[0].click().run()
    assert not at.exception
    assert not any(t.label == "Password" for t in at.text_input)
    assert at.session_state["_gate_ok"] is True
