"""The home page's "Today at a glance" (the AI System Operator's daily briefing on Overview) and saved operator
requests (one-tap buttons, only the request text kept, in the data store beside the saved accumulators). Synthetic
data only; the data store is replaced by an in-memory stand-in."""

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from nba_edge import saved_requests as SR
from nba_edge.cloud import storage
from nba_edge.system_operator import knowledge as K
from tests.test_operator_knowledge import NOW, _fresh, _today_pool
from tests.test_system_operator import (
    PAGE,
    _page_env,  # noqa: F401 - page fixture
    _page_text,
)
from tests.test_terminal import _app


@pytest.fixture(autouse=True)
def _clear_cache():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


@pytest.fixture
def store(monkeypatch):
    """An in-memory data store with the write token set; ``box`` holds the stored JSON files."""
    box, tokens = {}, []
    monkeypatch.setenv("NBA_EDGE_STORAGE_REPO", "owner/data-store")
    monkeypatch.setenv("NBA_EDGE_STORAGE_WRITE_TOKEN", "write-token")
    monkeypatch.setattr(storage, "read_json", lambda name, token=None: box.get(name))

    def write(name, obj, token=None):
        tokens.append(token)
        box[name] = obj
    monkeypatch.setattr(storage, "write_json", write)
    box["_tokens"] = tokens
    return box


# ---------------------------------------------------------------- saved requests: storage
def test_saved_requests_keep_only_the_text_once_each(store):
    a = SR.save("Give me 6 legs for tomorrow:  2 over 1.5, 2 BTTS and 2 double chance")
    assert a["text"] == "Give me 6 legs for tomorrow: 2 over 1.5, 2 BTTS and 2 double chance"
    assert SR.save("give me 6 legs for tomorrow: 2 over 1.5,  2 btts and 2 double chance") == a   # same request
    b = SR.save("help")
    assert [x["text"] for x in SR.load()] == [a["text"], "help"]
    assert set(store[SR.ASSET][0]) == {"id", "text", "created_at"}          # nothing but the text and when
    assert store["_tokens"] == ["write-token", "write-token"]              # saved with the app's write token
    assert SR.remove(a["id"]) and [x["id"] for x in SR.load()] == [b["id"]]
    assert not SR.remove("no-such-id")


def test_saving_is_refused_plainly(store, monkeypatch):
    with pytest.raises(ValueError, match="no request"):
        SR.save("   ")
    with pytest.raises(ValueError, match="at most 300 characters"):
        SR.save("x" * 301)
    for i in range(SR.MAX_REQUESTS):
        SR.save(f"Give me {i + 1} legs")
    with pytest.raises(ValueError, match="already have 20 saved requests"):
        SR.save("Give me 6 NBA legs")
    monkeypatch.delenv("NBA_EDGE_STORAGE_WRITE_TOKEN")
    assert SR.available() and not SR.can_save()
    with pytest.raises(ValueError, match="write token"):
        SR.save("help")


def test_without_a_data_store_there_are_no_saved_requests(monkeypatch):
    monkeypatch.delenv("NBA_EDGE_STORAGE_REPO", raising=False)
    monkeypatch.setattr(storage, "read_json", lambda *a, **k: pytest.fail("the data store was read"))
    assert SR.load() == [] and not SR.available() and not SR.can_save()


def test_damaged_entries_are_ignored(store):
    store[SR.ASSET] = [{"id": "a1", "text": "help"}, {"text": "no id"}, {"id": "b2", "text": "  "}, "junk",
                       {"id": "c3", "text": 5}]
    assert SR.load() == [{"id": "a1", "text": "help", "created_at": ""}]
    store[SR.ASSET] = {"not": "a list"}
    assert SR.load() == []


# ---------------------------------------------------------------- saved requests: the operator page
def _page():
    at = AppTest.from_file(PAGE, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def _button(at, label):
    return next(b for b in at.button if b.label == label)


def test_a_saved_request_runs_with_one_tap_and_can_be_removed(_page_env, store):  # noqa: F811 - the imported fixture
    store[SR.ASSET] = [{"id": "r1", "text": "help", "created_at": "2026-12-18T09:00:00+00:00"},
                       {"id": "r2", "text": "Which models are active?", "created_at": "2026-12-18T09:05:00+00:00"}]
    at = _page()
    assert "Saved requests" in _page_text(at) and {"help", "Which models are active?"} <= {b.label for b in at.button}
    _button(at, "help").click().run()
    assert not at.exception, at.exception
    assert "What you can ask" in _page_text(at) and at.text_area(key="op_text").value == "help"
    _button(at, "Remove from saved requests").click().run()
    assert not at.exception, at.exception
    assert [x["id"] for x in store[SR.ASSET]] == ["r2"]
    assert "help" not in {b.label for b in at.button if b.key and b.key.startswith("op_sr_")}


def test_a_request_is_saved_from_the_page(_page_env, store):  # noqa: F811 - the imported fixture
    at = _page()
    assert "tap **Save request**" in _page_text(at)
    at.text_area(key="op_text").input("What can you do?")
    at.button[0].click().run()
    _button(at, "Save request").click().run()
    assert not at.exception, at.exception
    assert [x["text"] for x in store[SR.ASSET]] == ["What can you do?"]
    assert "What can you do?" in {b.label for b in at.button}


def test_without_the_write_token_nothing_can_be_saved(_page_env, store, monkeypatch):  # noqa: F811 - the imported fixture
    monkeypatch.delenv("NBA_EDGE_STORAGE_WRITE_TOKEN")
    store[SR.ASSET] = [{"id": "r1", "text": "help", "created_at": ""}]
    at = _page()
    _button(at, "help").click().run()
    labels = {b.label for b in at.button}
    assert "help" in labels and "Save request" not in labels and "Remove from saved requests" not in labels


def test_an_unreadable_store_leaves_the_operator_working(_page_env, store, monkeypatch):  # noqa: F811 - the imported fixture
    def broken(name, token=None):
        raise storage.StorageError("network error: offline")
    monkeypatch.setattr(storage, "read_json", broken)
    at = _page()
    assert any("Saved requests could not be read" in w.value for w in at.warning)
    at.text_area(key="op_text").input("help")
    at.button[0].click().run()
    assert "What you can ask" in _page_text(at) and "Save request" not in {b.label for b in at.button}


# ---------------------------------------------------------------- today at a glance (home page)
def test_the_briefing_can_leave_out_saved_slips(db_path, monkeypatch):
    from nba_edge import terminal as T
    monkeypatch.setattr(T, "freshness", lambda db=None, now=None: _fresh(stale=False))
    a = K.briefing(now=NOW, db_path=db_path, pool_fn=_today_pool, include_slips=False,
                   saved_loaders={"load_accumulators": lambda: pytest.fail("slips were read"), "load_mixed": list})
    assert a.topic == "briefing" and not any(x.startswith(("Slips:", "Saved slips")) for x in a.lines)
    assert a.lines[0].startswith("Today (") and "Data: All 1 data sources are fresh." in a.lines


def _md(at) -> str:
    return "\n".join(str(m.value) for m in at.markdown) + "\n".join(str(c.value) for c in at.caption)


def test_the_home_page_opens_with_today_at_a_glance(db_path):
    at = _app()
    assert at.title[0].value == "Overview"
    text = _md(at)
    assert "**Today at a glance**" in text and "Yesterday:" in text and "Data:" in text
    assert "Slips:" not in text                                          # no data store here: no slips line
    assert "nothing is predicted or saved here" in text


def test_the_home_page_still_opens_when_the_summary_fails(db_path, monkeypatch):
    def broken(**kw):
        raise RuntimeError("summary offline")
    monkeypatch.setattr(K, "briefing", broken)
    at = _app()
    assert at.title[0].value == "Overview" and "Today at a glance could not be shown (RuntimeError: summary " \
        "offline)" in _md(at)
    assert any("No NBA or football fixtures" in str(i.value) for i in at.info)   # the rest of the page is there
