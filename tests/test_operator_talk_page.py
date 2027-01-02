"""AI System Operator, the page: ready requests as buttons, and a list that is changed by words or with a tap. Made-up matches that
start some hours after the real clock, because the page runs on it."""

import html
import json
import re
import sqlite3

import pandas as pd
import pytest

from nba_edge.system_operator import engine as E
from nba_edge.ui import slip
from tests.test_home_and_saved_requests import store  # noqa: F401 - the fixture
from tests.test_system_operator import (  # noqa: F401 - the fixture
    PAGE,
    _page_env,
    _page_run,
    _page_text,
    _seed_fixtures,
    _snapshot,
)

# ruff: noqa: F811

GAMES = [  # league, hours from now, home, away, chance of a home win (stored at 1.40)
    ("laliga", 7, "Barcelona", "Getafe", 0.78), ("laliga", 9, "Real Madrid", "Sevilla", 0.77), ("belgium", 6, "Club Brugge", "Racing Genk", 0.76),
    ("serie_a", 8, "Internazionale", "Torino", 0.75), ("epl", 5, "Everton", "Burnley", 0.74), ("belgium", 6, "Anderlecht", "KAA Gent", 0.73),
    ("epl", 5, "Arsenal", "Fulham", 0.72), ("serie_a", 8, "Napoli", "Lecce", 0.715)]
ASK = "Give me 5 football legs"
WORD = {"Barcelona": "Barcelona", "Real Madrid": "Madrid", "Club Brugge": "Brugge", "Inter": "Inter", "Everton": "Everton", "RSC Anderlecht": "Anderlecht",
        "Arsenal": "Arsenal", "Napoli": "Napoli", "Boston Celtics": "Boston"}
START = "Barcelona Madrid Brugge Inter Everton"


@pytest.fixture
def page(_page_env):
    """The page's database with these matches, and one NBA game."""
    now = pd.Timestamp.now(tz="UTC").floor("min")
    _seed_fixtures(_page_env, [(900 + i, league, f"{900 + i}", (now + pd.Timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%SZ"), home, away, p, 0.15)
                               for i, (league, h, home, away, p) in enumerate(GAMES)])
    return _page_env


def _picks(at) -> str:
    """The picks on the page in order, in one word each."""
    body = "".join(h.proto.body for h in at.get("html") if "edge-legs" in h.proto.body)
    rows = [html.unescape(re.sub(r"<[^>]+>", " ", x)) for x in body.split('<div class="edge-leg">')[1:]]
    return " ".join(next(word for name, word in WORD.items() if re.search(rf"\b{re.escape(name)} (?:to win|or draw)", " ".join(r.split()))) for r in rows)


def _marked(at) -> int:
    """How many picks are marked as new."""
    return sum(h.proto.body.count(">New<") for h in at.get("html"))


def _labels(at, kind: str) -> list[str]:
    return [b.label for b in at.button if b.key and b.key.startswith(kind)]


def _tap(at, label: str):
    next(b for b in at.button if b.label == label).click().run()
    assert not at.exception, at.exception
    return at


def _say(at, text: str):
    at.chat_input(key="op_change").set_value(text).run()
    assert not at.exception, at.exception
    return at


def _ideas(at):
    return next(e for e in at.expander if e.label == "Ready requests and examples")


def _unescaped(text: str) -> str:
    return re.sub(r"\\(.)", r"\1", text)


def test_a_ready_request_runs_with_one_tap(page):
    at = _page_run()
    offers = _labels(at, "op_ready")
    assert _ideas(at).proto.expanded and "Read-only" in _page_text(at) and not at.dataframe
    assert any(re.fullmatch(r"[2-5] football legs(?: today| tomorrow)?", x) for x in offers)
    assert offers[-2:] == ["What's today looking like?", "How did my accumulators do?"]
    football = next(x for x in offers if "football" in x)
    _tap(at, football)
    assert at.text_area(key="op_text").value == f"Give me {football}"                      # as if it had been typed
    assert len(_picks(at).split()) == int(football[0]) and not _ideas(at).proto.expanded
    assert not any("save" in b.label.lower() for b in at.button)


def test_a_list_is_changed_with_taps_and_taken_back(page):
    at = _page_run(ASK)
    assert _picks(at) == START
    assert _labels(at, "op_say") == ["2 more", "1 fewer", "Safer", "Higher odds", "Other picks"] and not _labels(at, "op_undo")
    _tap(at, "2 more")
    assert (_picks(at), _marked(at)) == (START + " Anderlecht Arsenal", 2)
    assert [_unescaped(s.value) for s in at.success if "New" in s.value] == [
        "New: RSC Anderlecht vs KAA Gent, RSC Anderlecht to win; Arsenal vs Fulham, Arsenal to win."]
    assert at.text_area(key="op_text").value == ASK                                       # the request stays in its box
    assert f"{ASK} → *2 more*" in _page_text(at)
    _tap(at, "1 fewer")
    assert (_picks(at), _marked(at)) == (START + " Anderlecht", 0)
    at.run()                                                                              # a tap on anything else: the change is not made again
    assert _picks(at) == START + " Anderlecht" and len(at.session_state["op_talk"]["history"]) == 2
    _tap(at, "Undo")
    assert _picks(at) == START + " Anderlecht Arsenal"
    _tap(at, "Undo")
    assert _picks(at) == START and not _labels(at, "op_undo")


def test_a_match_that_sportybet_has_closed_is_replaced(page):
    """The page says how: "number 3 is locked", under the list or in the box at the top."""
    at = _page_run(ASK)
    assert "*number 3 is locked*" in _page_text(at)
    _say(at, "number 3 is locked")
    assert (_picks(at), _marked(at)) == ("Barcelona Madrid Inter Everton Anderlecht", 1)
    at.text_area(key="op_text").set_value("SportyBet doesn\u2019t have number 1")          # the apostrophe of a phone
    at.button[0].click().run()
    assert not at.exception and (_picks(at), _marked(at)) == ("Madrid Inter Everton Anderlecht Arsenal", 1)
    assert at.text_area(key="op_text").value == ASK and len(at.session_state["op_talk"]["history"]) == 2


def test_a_list_is_changed_by_words(page):
    at = _page_run(ASK)
    assert at.chat_input(key="op_change").placeholder == "without Belgium, 2 more ..."
    _say(at, "without Belgium")
    assert _picks(at) == "Barcelona Madrid Inter Everton Arsenal"
    _say(at, "replace number 2")                                                         # the number on the page now
    assert _picks(at) == "Barcelona Inter Everton Arsenal Napoli"
    at.run()                                                                              # another run of the page changes nothing more
    assert _picks(at) == "Barcelona Inter Everton Arsenal Napoli" and len(at.session_state["op_talk"]["history"]) == 2
    _say(at, "add Boston Celtics")                                                       # 82% without a stored price: not with a smallest odds
    assert any("No other Boston Celtics (NBA) pick qualifies, so the list stays as it was." in _unescaped(w.value) for w in at.warning)
    _say(at, "any odds and add Boston Celtics")
    assert "Boston" in _picks(at) and len(at.session_state["op_talk"]["history"]) == 3


def test_a_question_comes_with_its_answers_as_buttons(page):
    at = _say(_page_run(ASK), "Barcelona")
    assert any("is number 1 of this list. What do you want to do with it?" in w.value for w in at.warning)
    assert _labels(at, "op_say") == ["Replace number 1", "Remove number 1", "Only Barcelona"]
    assert at.chat_input(key="op_change").placeholder == "Your answer" and _picks(at) == START
    _tap(at, "Remove number 1")
    assert _picks(at) == "Madrid Brugge Inter Everton" and not [w for w in at.warning if "What do you want" in w.value]
    _say(at, "more")
    assert _labels(at, "op_say") == ["1", "2", "3"]
    _say(at, "2")
    assert _picks(at) == "Madrid Brugge Inter Everton Anderlecht Arsenal"


def test_the_box_at_the_top_takes_changes_and_new_requests(page):
    at = _page_run(ASK)
    at.text_area(key="op_text").input("without Belgium")
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert _picks(at) == "Barcelona Madrid Inter Everton Arsenal" and at.text_area(key="op_text").value == ASK
    at.button[0].click().run()                                                            # the same request again: a new list
    assert _picks(at) == START and at.session_state["op_talk"]["history"] == []
    _say(at, "2 more")
    at.text_area(key="op_text").input("Give me 3 football legs")
    at.button[0].click().run()
    assert _picks(at) == "Barcelona Madrid Brugge" and at.session_state["op_talk"]["history"] == []
    at.text_area(key="op_text").input("help")                                             # a question ends the list
    at.button[0].click().run()
    assert "op_talk" not in at.session_state or at.session_state["op_talk"] is None or "What you can ask" in _page_text(at)
    assert not at.chat_input


def test_what_cannot_be_read_leaves_the_list_and_shows_the_words_as_typed(page):
    """Words with signs that Markdown or a page would use are shown as they are."""
    at = _page_run(ASK)
    for text in ("add [a](http://b.example) *x* $y$", "<b>bold</b> :red[z] `k` ~~s~~", "add {0} {x}", "#1 |a| \\d"):
        _say(at, text)
        assert _picks(at) == START and at.session_state["op_talk"]["history"] == []
        for shown in [w.value for w in at.warning]:
            assert not re.search(r"(?<!\\)[\[\]*$<>`~{}|#]", shown), shown


def test_a_changed_list_goes_to_the_builder(page):
    at = _say(_page_run(ASK), "without Belgium")
    put = next(b for b in at.button if b.key == "op_put_add")
    assert put.label == "Put these 5 picks in the Builder"
    put.click().run()
    assert not at.exception, at.exception
    assert list(at.session_state["acc_legs"]) == [r["key"] for r in at.session_state["op_talk"]["rows"]]
    assert len(at.session_state[slip.STARTS]) == 5


def test_an_error_is_shown_once_and_the_list_is_still_there(page, monkeypatch):
    at = _say(_page_run(ASK), "without Belgium")
    changed = "Barcelona Madrid Inter Everton Arsenal"
    real = E.change

    def broken(*_a, **_kw):
        raise RuntimeError("made up")
    monkeypatch.setattr(E, "change", broken)
    at.chat_input(key="op_change").set_value("2 more").run()
    assert at.exception and "made up" in at.exception[0].value
    monkeypatch.setattr(E, "change", real)
    at.run()
    assert not at.exception and _picks(at) == changed                                     # as it was, with the change before
    _say(at, "1 more")
    assert _picks(at) == changed + " Napoli"


def test_only_a_request_can_be_saved_and_not_what_became_of_it(page, store):
    at = _page_run(ASK)
    assert _labels(at, "op_save") == ["Save request"]
    _tap(at, "2 more")
    assert not _labels(at, "op_save")
    _tap(at, "Undo")
    assert _labels(at, "op_save") == ["Save request"]


def test_a_list_from_before_an_update_of_the_app(page):
    """What the page kept is from another version: the list is there as it was first asked for."""
    at = _say(_page_run(ASK), "2 more")
    kept = at.session_state["op_talk"]
    at.session_state["op_talk"] = {**kept, "constraints": {**kept["constraints"], "sports": ["Curling"]}}
    at.run()
    assert not at.exception and _picks(at) == START and at.session_state["op_talk"]["history"] == []


def test_only_the_request_of_an_older_visit_is_enough(page):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(PAGE, default_timeout=60)
    at.session_state["op_last"] = ASK
    at.run()
    assert not at.exception and _picks(at) == START


def test_a_conversation_writes_nothing(page):
    """Read-only, also while the list is changed: the stored records, and no button to save when nothing can be saved."""
    before = _snapshot(page)
    at = _page_run(ASK)
    for text in ("without Belgium", "2 more", "save it", "book it", "undo", "safer", "tomorrow"):
        _say(at, text)
        assert not any("save" in b.label.lower() for b in at.button)
    assert _snapshot(page) == before
    with sqlite3.connect(page) as con:
        names = [n for n, in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        assert not [n for n in names if re.search(r"slip|accumulator|booking", n) and con.execute(f"SELECT COUNT(*) FROM {n}").fetchone()[0]]
    assert json.loads(json.dumps(at.session_state["op_talk"]["constraints"])) == at.session_state["op_talk"]["constraints"]
