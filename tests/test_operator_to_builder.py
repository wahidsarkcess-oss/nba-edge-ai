"""One tap puts the AI System Operator's picks in the Accumulator Builder (``slip.put_all``): what goes in, what stays out
and why, the legs from before, and the undo. Invented matches, chances and prices only."""

from dataclasses import replace

import pandas as pd
from streamlit.testing.v1 import AppTest

from nba_edge import accumulator as A
from nba_edge.system_operator import engine as E
from nba_edge.ui import slip
from tests.test_accumulator import mem_store  # noqa: F401 - the saved accumulators, in memory
from tests.test_navigation import _app, _captions, _go, _leg
from tests.test_sportybet_names_shown import (  # noqa: F401
    ESPN,
    KEY,
    SPORTY,
    _open,
    _own_files,
    _stored,
    db,
)

ASK = "Show me football predictions for the next 2 days"        # an open search shows every pick of the stored match: 3


def _page():
    import pandas as pd
    import streamlit as st

    from nba_edge.ui import slip
    s = st.session_state
    slip.put_all(pd.DataFrame(s["rows"]), s["get"], "x")


def _put(rows, pool=(), **session) -> AppTest:
    """A page with these picks; the pool holds them and the rows of ``pool``."""
    at = AppTest.from_function(_page, default_timeout=30)
    at.session_state["rows"] = rows
    at.session_state["get"] = lambda: pd.DataFrame([*rows, *pool], columns=A.COLS)
    for k, v in session.items():
        at.session_state[k] = v
    at.run()
    assert not at.exception, at.exception
    return at


def _tap(at, key) -> AppTest:
    at.button(key=key).click().run()
    assert not at.exception, at.exception
    return at


def _labels(at) -> dict[str, str]:
    return {b.key.removeprefix("x_put_").removeprefix("op_put_"): b.label for b in at.button if "_put_" in b.key}


def _legs(at) -> list[str]:
    return list(at.session_state["acc_legs"]) if "acc_legs" in at.session_state else []


PICKS = [_leg("epl:1:o15", .8, match="A vs B"), _leg("epl:2:home", .75, match="C vs D"), _leg("nba:3:pick", .7, "NBA")]
OLD = [_leg("nhl:8:pick", .6, "NHL"), _leg("nhl:9:pick", .6, "NHL")]


def test_one_tap_puts_every_pick_in_the_builder_and_undo_takes_them_out():
    at = _put(PICKS)
    assert _labels(at) == {"add": "Put these 3 picks in the Builder"} and not at.success and not _legs(at)
    assert _captions(at) == "This does not save anything. In the Builder you can change the legs and save them."
    _tap(at, "x_put_add")
    assert _legs(at) == ["epl:1:o15", "epl:2:home", "nba:3:pick"]                          # the system's own order
    assert at.session_state[slip.STARTS] == {k: int(PICKS[0]["t"].timestamp() // 60) for k in _legs(at)}
    assert [s.value for s in at.success] == ["These 3 picks are in the Builder."]
    assert _labels(at) == {"open": "Open the Builder", "undo": "Undo"}
    _tap(at, "x_put_undo")
    assert _legs(at) == [] and _labels(at) == {"add": "Put these 3 picks in the Builder"}


def test_one_pick_is_named_as_one():
    at = _put(PICKS[:1])
    assert _labels(at) == {"add": "Put this pick in the Builder"}
    assert [s.value for s in _tap(at, "x_put_add").success] == ["This pick is in the Builder."]


def test_legs_from_before_stay_unless_the_user_chooses_otherwise():
    old = [r["key"] for r in OLD]
    at = _put(PICKS, OLD, acc_legs=old)
    assert _labels(at) == {"add": "Add these 3 picks to my 2 legs", "only": "Use only these 3 picks"}
    assert 'The Builder has 2 legs from before. "Use only" takes them out.' in _captions(at)
    _tap(at, "x_put_add")
    assert _legs(at) == [*old, "epl:1:o15", "epl:2:home", "nba:3:pick"]
    assert at.success[0].value == "These 3 picks are in the Builder, with 2 legs from before."
    assert _legs(_tap(at, "x_put_undo")) == old
    _tap(at, "x_put_only")
    assert _legs(at) == ["epl:1:o15", "epl:2:home", "nba:3:pick"] and at.success[0].value.endswith("in the Builder.")
    assert _legs(_tap(at, "x_put_undo")) == old
    one = _put(PICKS, OLD, acc_legs=old[:1])
    assert _labels(one)["add"] == "Add these 3 picks to my 1 leg"
    assert 'The Builder has 1 leg from before. "Use only" takes it out.' in _captions(one)


def test_the_undo_is_for_this_tap_only():
    at = _tap(_put(PICKS, OLD, acc_legs=["nhl:8:pick"]), "x_put_add")
    at.session_state["acc_legs"] = ["nhl:8:pick", "epl:2:home"]                            # changed in the Builder since
    at.run()
    assert at.success[0].value == "1 of these 3 picks is in the Builder, with 1 leg from before."
    assert _labels(at) == {"add": "Add 2 more", "open": "Open the Builder", "only": "Use only these 3 picks"}
    assert _legs(_tap(at, "x_put_add")) == ["nhl:8:pick", "epl:2:home", "epl:1:o15", "nba:3:pick"]
    at.session_state["rows"] = OLD                                                         # another request's picks
    at.run()
    assert "undo" not in _labels(at) and _labels(at)["add"] == "Add 1 more"


def test_what_cannot_go_in_stays_out_with_the_reason():
    same, twice = _leg("epl:8:home", .9, match="E vs F"), _leg("epl:1:home", .7, match="A vs B")
    started, low = _leg("epl:4:home", .8, hours=-9, match="G vs H"), _leg("epl:5:home", .49, match="I vs J")
    gone, renamed = _leg("epl:6:home", .8, match="K vs L"), _leg("laliga:7:home", .8, match=f"{ESPN} vs Barcelona")
    rows = [same, started, PICKS[0], low, twice, gone, renamed]
    at = _put(rows, acc_legs=["epl:8:o15", "epl:99:home"])                                 # the second is off the list
    at.session_state["get"] = lambda: pd.DataFrame([r for r in rows if r is not gone] + [_leg("epl:8:o15", .8)], columns=A.COLS)
    at.run()
    assert _labels(at) == {"add": "Add 2 of these 7 picks to my 1 leg", "only": "Use only 3 of these 7 picks"}
    said = _captions(at).splitlines()
    assert "Left out, because only one pick per match is added: E vs F, A vs B." in said
    assert "Left out, because the game has started or is off the list: G vs H, K vs L." in said
    assert "Left out, because its chance is under 50%: I vs J." in said and ESPN not in _captions(at)
    assert _legs(_tap(at, "x_put_add")) == ["epl:8:o15", "epl:1:o15", "laliga:7:home"]
    assert at.success[0].value == "2 of these 7 picks are in the Builder, with 1 leg from before."
    at = _tap(_tap(at, "x_put_undo"), "x_put_only")
    assert _legs(at) == ["epl:8:home", "epl:1:o15", "laliga:7:home"]
    names = _put([_leg("laliga:7:o15", .8, match=f"{ESPN} vs Barcelona"), renamed])        # said as on SportyBet
    assert f"only one pick per match is added: {SPORTY} vs Barcelona." in _captions(names)


def test_the_builder_never_gets_more_than_its_twenty_legs():
    full = [_leg(f"nhl:{i}:pick", .6, "NHL") for i in range(slip.MAX_LEGS)]
    rows = [_leg(f"epl:{i}:home", .8, match=f"Home {i} vs Away {i}") for i in range(6)]
    at = _put(rows, full, acc_legs=[r["key"] for r in full[:-1]])
    assert _labels(at) == {"add": "Add 1 of these 6 picks to my 19 legs", "only": "Use only these 6 picks"}
    assert "Left out, because the Builder takes 20 legs at most: 5 picks." in _captions(at)
    assert len(_legs(_tap(at, "x_put_add"))) == slip.MAX_LEGS and _legs(at)[-1] == "epl:0:home"
    at = _put(rows, full, acc_legs=[r["key"] for r in full])
    assert _labels(at) == {"only": "Use only these 6 picks"} and not at.success
    assert _legs(_tap(at, "x_put_only")) == [r["key"] for r in rows]


def test_a_game_that_starts_while_the_page_is_open_is_not_added(monkeypatch):
    monkeypatch.setattr(slip.st, "session_state", state := {"acc_legs": ["nhl:8:pick"]})
    now = pd.Timestamp.now(tz="UTC")
    slip._put([("epl:1:o15", now - pd.Timedelta(minutes=1)), ("epl:2:home", now + pd.Timedelta(hours=1))], ["nhl:8:pick"], ())
    assert state["acc_legs"] == ["nhl:8:pick", "epl:2:home"] and list(state[slip.STARTS]) == ["epl:2:home"]


def test_nothing_to_add_and_a_pool_that_cannot_be_read():
    at = _put([_leg("epl:4:home", .8, hours=-9, match="G vs H")])
    assert _labels(at) == {} and _captions(at) == "Left out, because the game has started or is off the list: G vs H."

    def broken():
        raise OSError("pool offline")
    at = AppTest.from_function(_page, default_timeout=30)
    at.session_state["rows"], at.session_state["get"] = PICKS, broken
    at.run()
    assert not at.exception and not at.button
    assert _captions(at) == "The button for the Builder could not be shown (OSError: pool offline)."


def test_from_the_operator_to_the_builder(db, mem_store):  # noqa: F811
    before = _stored(db)
    at = _go(_app(op_last=ASK), "ai_operator")
    assert _labels(at) == {"add": "Put 1 of these 3 picks in the Builder"}                 # several markets of one match
    assert f"only one pick per match is added: {SPORTY} vs Barcelona." in _captions(at)
    _tap(at, "op_put_add")
    [leg] = _legs(at)
    assert leg == E.run(ASK, db_path=db).proposal.selected["key"].iloc[0] and leg.startswith(f"{KEY}:")
    _tap(at, "op_put_open")
    assert at.button(key=f"acc_drop_{leg}") and "**1 leg picked**" in _captions(at)        # this is the Builder now
    assert _stored(db) == before and not A.load_slips()                                    # nothing was saved


def test_no_button_for_what_failed_a_check_and_a_hint_for_a_long_search(db, monkeypatch):  # noqa: F811
    real = E.run

    def changed(picks=3, **new):
        def run(text, **k):
            r = real(text, **k)
            sel = pd.concat([r.proposal.selected] * 7, ignore_index=True).head(picks)
            return replace(r, proposal=replace(r.proposal, selected=sel, **new))
        monkeypatch.setattr(E, "run", run)
        return _open("ai_operator", op_last=ASK)
    hint = "To put picks in the Accumulator Builder with one tap, ask for a number of them, up to 20."
    assert _labels(at := changed(status="failed")) == {} and hint not in _captions(at)
    assert _labels(at := changed(20)) and hint not in _captions(at)
    assert _labels(at := changed(21)) == {} and hint in _captions(at)
    monkeypatch.setattr(E, "run", real)
    assert _labels(_open("ai_operator", op_last="Give me 2 NBA legs")) == {}               # nothing found
    assert any("Accumulator Builder: one tap" in x for x in E.run("help", db_path=db).answer.lines)
