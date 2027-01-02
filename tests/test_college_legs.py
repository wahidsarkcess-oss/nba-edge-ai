"""College Over/Unders as legs of an accumulator: offered, combined, saved, graded at the line they were saved with, and
put on SportyBet. Invented games, chances and prices only."""

import os
import re
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nba_edge import acc_quality as Q
from nba_edge import accumulator as A
from nba_edge import mixed_slip as M
from nba_edge import slip_live as L
from nba_edge.db import get_connection
from nba_edge.leagues import playable, store
from nba_edge.system_operator import engine
from nba_edge.ui import cards, fresh, slip
from tests.test_accumulator import mem_store  # noqa: F401 - the saved accumulators, in memory
from tests.test_college_over_under import AUBURN, LEHIGH, NONE, NOW, TIP, _put, db  # noqa: F401
from tests.test_ghana_time import late  # noqa: F401 - 23:59 today in New York
from tests.test_sportybet_names_shown import _all, _open, _own_files, _stored  # noqa: F401

ROOT = Path(__file__).resolve().parent.parent
KEY, WINNER = "ncaab:g:points", "ncaab:g:pick"


def _pool(path) -> pd.DataFrame:
    return A.pool(2, NOW, path).set_index("key", drop=False)


def _final(path, gid, home, away, status="final"):
    store.upsert_games([{"league": "ncaab", "game_id": gid, "season": 2027, "game_date": "2026-12-22",
                         "tipoff_utc": f"{TIP:%Y-%m-%dT%H:%M:%SZ}", "home_id": f"{gid}h", "home_name": AUBURN,
                         "home_abbr": "HOM", "away_id": f"{gid}a", "away_name": LEHIGH, "away_abbr": "AWY", "neutral": 0,
                         "status": status, "home_score": home, "away_score": away}], path)


# ---------------------------------------------------------------- the pool
def test_the_pool_offers_the_over_under_beside_the_winner(db_path):
    _put(db_path)
    p = _pool(db_path)
    leg = p.loc[KEY]
    assert (leg["market"], leg["side"], leg["sport"], leg["source"]) == ("Over 141.5 points", "over141.5", "NCAAB", "model")
    assert (leg["match"], leg["competition"], leg["match_key"]) == (f"{LEHIGH} @ {AUBURN}", "College basketball", "ncaab:g")
    assert leg["prob"] == pytest.approx(.6615, abs=1e-4) and pd.isna(leg["price"]) and leg["t"] == pd.Timestamp(TIP)
    win = p.loc[WINNER]                                                                  # as before
    assert (win["market"], win["side"], win["prob"], win["price"]) == (f"{AUBURN} to win", "home", .9, 1.2)
    assert A.label(leg.to_dict()) == f"Wed Dec 23 1:30 · {LEHIGH} @ {AUBURN} · Over 141.5 points (66%)"


@pytest.mark.parametrize(("change", "market"), [
    ({"pred": (75., 65.)}, "Under 155.5 points"), ({"now": 150.5}, "Over 143.5 points"),
    ({"line": 148., "now": 148.}, "Over 141.5 points"), ({"line": None}, None), ({"pred": (78.5, 70.)}, None),
    ({"league": "nfl"}, None), ({"score": (80, 70)}, None), ({"t": NOW - timedelta(minutes=1)}, None)])
def test_only_a_game_with_a_line_and_a_side_has_one(db_path, change, market):
    _put(db_path, **change)
    p = _pool(db_path)
    got = p[p["key"].str.endswith(":points")]["market"].tolist()
    assert got == ([market] if market else [])
    assert len(p) == (0 if "score" in change or "t" in change else 1 + len(got))


def test_the_other_legs_stay_as_they_were(db_path):
    """Without the new legs the pool is the one of before: same rows, same order, same values."""
    for i in range(6):
        _put(db_path, f"g{i}", p=.95 - i / 10, line=None if i == 2 else 148.5)
    _put(db_path, "nfl", league="nfl")
    p = A.pool(2, NOW, db_path)
    old = p[~p["key"].str.endswith(":points")]
    assert len(p) - len(old) == 5 and p["prob"].is_monotonic_decreasing
    # exactly the stored chances of the picked sides, likeliest first
    assert old["prob"].round(2).tolist() == sorted([.95, .85, .75, .65, .55, .55, .9], reverse=True)
    assert set(old["side"]) == {"home", "away"} and list(p.columns) == [*A.COLS, *A.NBA_EXTRA, *A.COLLEGE_EXTRA]


@pytest.mark.parametrize(("side", "want"), [
    ("over141.5", ("over", 141.5)), ("under155", ("under", 155.)), ("home", None), ("o25", None), ("over", None),
    ("over141.5x", None), ("Over141.5", None), ("over-3", None), ("xover141.5", None), (None, None), (np.nan, None), (3, None)])
def test_the_side_holds_the_line(side, want):
    assert A.points_line(side) == want


def test_one_leg_per_game(db_path):
    _put(db_path)
    _put(db_path, "h")
    p = _pool(db_path)
    with pytest.raises(ValueError, match="one leg per match"):
        A.combine(p.loc[[KEY, WINNER]])
    c = A.combine(p.loc[[KEY, "ncaab:h:points"]])
    assert c["prob"] == pytest.approx(.6615 ** 2, abs=1e-3) and c["price"] is None and c["priced_legs"] == 0


# ---------------------------------------------------------------- saved and settled
@pytest.mark.parametrize(("side", "home", "away", "status", "want"), [
    ("over141.5", 72, 70, "final", "won"), ("over141.5", 71, 70, "final", "lost"),
    ("under155.5", 80, 75, "final", "won"), ("under155.5", 81, 75, "final", "lost"),
    ("over142", 72, 70, "final", "void"), ("under142", 72, 70, "final", "void"),            # exactly the line
    ("over141.5", 60, 90, "final", "won"),                                               # who won the game is no matter
    ("over141.5", None, None, "postponed", "void"), ("over141.5", None, None, "cancelled", "void"),
    ("over141.5", None, None, "scheduled", "pending"), ("over141.5", 40, 30, "live", "pending"),
    ("home", 60, 90, "final", "lost"), ("away", 60, 90, "final", "won")])
def test_the_final_score_settles_the_leg(db_path, side, home, away, status, want):
    _final(db_path, "g", home, away, status)
    [graded] = A.grade([{"legs": [{"key": KEY, "side": side}]}], db_path)
    assert graded["status"] == graded["legs"][0]["status"] == want


def test_a_saved_leg_keeps_its_line(db_path, mem_store):  # noqa: F811 - the imported fixture
    _put(db_path)
    _put(db_path, "h", pred=(75., 65.))
    A.save_slip("Night", _pool(db_path).loc[[KEY, "ncaab:h:points"]])
    saved = A.load_slips()[0]
    assert [(x["market"], x["side"], x["price"]) for x in saved["legs"]] == [
        ("Over 141.5 points", "over141.5", None), ("Under 155.5 points", "under155.5", None)]
    assert A.grade(A.load_slips(), db_path)[0]["status"] == "pending" and A.settled_messages(db_path) == []
    with get_connection(db_path) as conn:                                                # the bookmaker's line moves
        conn.execute("UPDATE league_games SET total_line = 170.5")
    assert _pool(db_path).loc[KEY, "market"] == "Over 163.5 points"
    _final(db_path, "g", 72, 70)                                                         # 142 points: over 141.5
    _final(db_path, "h", 80, 75)
    assert A.grade(A.load_slips(), db_path)[0]["status"] == "won"
    [(title, body, _)] = A.settled_messages(db_path)
    assert "'Night' WON (2/2 legs)" in title
    assert "Over 141.5 points" in body and f"{AUBURN} vs {LEHIGH}" in body


# ---------------------------------------------------------------- the checks beside a leg
def test_the_checks_know_the_leg(db_path):
    for i in range(4):
        _put(db_path, f"p{i}", t=TIP - timedelta(days=2), score=(80, 62 + i))           # 142 to 145 points: all over
    _put(db_path, "lost", t=TIP - timedelta(days=2), score=(70, 60))
    _put(db_path, "bare", t=TIP - timedelta(days=2), score=(70, 60), line=None)
    _put(db_path)
    kinds = Q._league_rows(db_path, "2026-12-23").groupby(["sport", "kind"])["y"].agg(["size", "sum"])
    assert kinds.loc[("NCAAB", "over/under")].tolist() == [5, 4] and kinds.loc[("NCAAB", "winner")].tolist() == [6, 6]
    assert Q.calibration_group("NCAAB", "over141.5", "model") == ("NCAAB", "over/under")
    assert Q.calibration_group("NCAAB", "home", "model") == ("NCAAB", "winner") == Q.calibration_group("NCAAB", "pick", "model")
    leg = _pool(db_path).loc[[KEY]].reset_index(drop=True)
    assert Q._source({k: v for k, v in leg.iloc[0].items() if k != "source"}) == "model"
    checked, pairs = Q.check_legs(leg, now=NOW, db_path=db_path, calibration={})
    r = checked.iloc[0]
    assert (r["fixture"], r["start_time"], r["settlement"], r["prediction_freshness"]) == ("pass",) * 4 and not pairs
    assert r["market_availability"] == "warn" and r["market_availability_note"] == "No free feed in the app prices this leg."


@pytest.mark.parametrize(("sport", "side", "note"), [
    ("NCAAB", "home", ""), ("NFL", "home", "NBA, college basketball and football only"),
    ("NBA", "over220.5", "no description for this market"), ("Soccer", "o25", ""), ("NCAAB", "x", "no description")])
def test_what_the_slip_supports(sport, side, note):
    status, said = Q.market_availability_check({"sport": sport, "side": side, "price": 1.5})
    assert (status == "pass") == (not note) and note in said


# ---------------------------------------------------------------- My Slips
def test_sportybets_words_for_college_legs(db_path):
    _put(db_path)
    legs, missing = M.build([KEY], A.pool(2, NOW, db_path))
    [r] = legs.to_dict("records")
    assert not missing and r["sportybet_sport"] == "Basketball" and r["supported"]
    assert (r["slip_market"], r["slip_outcome"]) == ("Total points over/under 141.5, including overtime", "Over 141.5")
    assert (r["sb_match"], r["sb_where"], r["sb_market"], r["sb_pick"]) == (
        f"{AUBURN} vs {LEHIGH}", "Basketball > USA - NCAA, Regular Season", "Over/Under (incl. overtime)", "Over 141.5")
    v = M.validate(legs, {KEY: "1.39"}, now=NOW)
    assert v["status"].tolist() == ["ok"] and M.summary(v)["ready"]
    assert "Over/Under (incl. overtime)" in M.checklist_text(v) and "Over 141.5" in M.checklist_text(v)
    win, _ = M.build([WINNER], A.pool(2, NOW, db_path))
    assert win.iloc[0][["sb_market", "sb_pick"]].tolist() == ["Winner (incl. overtime)", f"Home ({AUBURN})"]
    rec = M.new_record(v, "BC123", 5.)
    _final(db_path, "g", 72, 70)
    assert M.settle([rec], db_path)[0]["status"] == "won"


def test_a_winner_on_a_neutral_court_is_named_by_team(db_path):
    """SportyBet can have the two teams the other way round there (New Mexico vs Boise State, Dec 23 2026), and its
    winner buttons only say Home and Away: the app's own side would lead to the wrong team."""
    _put(db_path, neutral=1)
    _put(db_path, "away", p=.2, neutral=1)
    _put(db_path, "home court", p=.2)
    p = A.pool(2, NOW, db_path)
    assert p.set_index("key")["neutral"].to_dict() == {
        WINNER: True, KEY: True, "ncaab:away:pick": True, "ncaab:away:points": True, "ncaab:home court:pick": False,
        "ncaab:home court:points": False}
    legs, _ = M.build([WINNER, "ncaab:away:pick", "ncaab:home court:pick", KEY], p)
    check = " (neutral court: Home if SportyBet lists them first, else Away)"
    assert legs["sb_pick"].tolist() == [AUBURN + check, LEHIGH + check, f"Away ({LEHIGH})", "Over 141.5"]
    assert legs["slip_outcome"].tolist() == [AUBURN, LEHIGH, f"Away: {LEHIGH}", "Over 141.5"]
    assert legs["side"].tolist() == ["home", "away", "away", "over141.5"] and legs["supported"].all()
    two, _ = M.build(["ncaab:away:pick"], p)
    assert f"Winner (incl. overtime): {LEHIGH}{check} @ 2.25" in M.checklist_text(
        M.validate(two, {"ncaab:away:pick": "2.25"}, now=NOW))
    _final(db_path, "away", 70, 72)                                             # the leg itself is the app's, as before
    assert M.settle([M.new_record(M.validate(two, {"ncaab:away:pick": "2.25"}, now=NOW), "BC123", 5.)],
                    db_path)[0]["status"] == "won"


@pytest.mark.parametrize("neutral", [None, np.nan, 0, False, ""])
def test_only_a_known_neutral_court_changes_the_words(neutral):
    leg = {"key": "ncaab:g:pick", "match_key": "ncaab:g", "sport": "NCAAB", "competition": "College basketball",
           "match": f"{LEHIGH} @ {AUBURN}", "t": pd.Timestamp(TIP), "market": f"{AUBURN} to win", "side": "home",
           "prob": .8, "price": 1.2, "source": "model"}
    for r in (leg, leg | {"neutral": neutral}):
        [got] = M.build([leg["key"]], pd.DataFrame([r]))[0].to_dict("records")
        assert (got["sb_pick"], got["slip_outcome"]) == (f"Home ({AUBURN})", f"Home: {AUBURN}")


def test_a_neutral_court_matters_for_college_only(db_path):
    """The NFL has official home teams there too, and is not on My Slips."""
    _put(db_path, league="nfl", neutral=1)
    assert A.pool(2, NOW, db_path)["neutral"].tolist() == [False]


def test_other_sports_points_stay_unsupported():
    assert M.describe("NBA", "over220.5", "B @ A") == (None, None, "unsupported_market")
    assert M.sportybet_wording("NBA", "over220.5", "B @ A") == (None, None, None)
    assert M.describe("NFL", "home", "B @ A")[2] == "unsupported_sport"
    assert M.sportybet_wording("NCAAB", "over141.5", None) == (None, None, None)


def test_my_slips_shows_the_leg(db):  # noqa: F811 - the imported fixture
    at = _open("mixed_slip", acc_legs=["ncaab:locked:points"])
    text = _all(at)
    assert "Over/Under (incl. overtime)" in text and "USA - NCAA, Regular Season" in text and "Blocked" not in text
    at.text_input(key="mix_odds_ncaab:locked:points").set_value("1.39").run()
    assert not at.exception and any("Every picked leg passed" in s.value for s in at.success)
    nearest = "If SportyBet doesn't list a college Over/Under line, take the nearest one."
    assert any(c.value.startswith(nearest) for c in at.caption)
    winner = _open("mixed_slip", acc_legs=["ncaab:open:pick"])
    assert "Home (Memphis Tigers)" in _all(winner) and not any(c.value.startswith(nearest) for c in winner.caption)
    empty = _open("mixed_slip")
    assert any("No legs picked yet." in i.value for i in empty.info)


def test_my_slips_on_a_neutral_court(db, late):  # noqa: F811 - the imported fixtures
    _put(db, "vegas", "Boise State Broncos", "New Mexico Lobos", t=late, p=.45, price=(2.25, 1.6), neutral=1)
    text = _all(_open("mixed_slip", acc_legs=["ncaab:vegas:pick"]))
    assert "New Mexico Lobos (neutral court: Home if SportyBet lists them first, else Away)" in text
    assert "Away (New" not in text and "Away: New" not in text and "Blocked" not in text


# ---------------------------------------------------------------- the Builder
def _rows(at) -> list[str]:
    """The texts of the add list, in order, without their HTML."""
    mine = len(at.session_state["acc_legs"])
    rows = [re.sub(r"<[^>]+>", " ", m.value) for m in at.markdown if 'class="edge-leg"' in m.value]
    return rows[:len(rows) - mine] if mine else rows


def _add(at, key):
    return at.button(key=f"acc_add_{key}")


def test_the_builder_says_where_they_are(db):  # noqa: F811 - the imported fixture
    at = _open("accumulator", acc_odds=0)                        # with the winners that pay next to nothing
    kind = at.pills(key="acc_kind")
    assert list(kind.options)[:2] == ["All", A.COLLEGE_POINTS] and "NBA" not in kind.options
    assert at.slider(key="acc_min").value == .70 and not any("points" in r for r in _rows(at))
    assert any("2 college Over/Unders are about 66% likely each: tap College Over/Under to see them." in c.value
               for c in at.caption)
    rows = _rows(at)
    assert "Duke" not in rows[0] and "locks this winner" in rows[-1] and "locks this winner" not in rows[0]
    assert any("College winners that SportyBet probably locks (2) are at the end." in c.value for c in at.caption)


def test_one_tap_shows_them_and_the_next_puts_the_chance_back(db):  # noqa: F811 - the imported fixture
    at = _open("accumulator")
    for usual in (.70, .85):
        at.slider(key="acc_min").set_value(usual).run()
        at.session_state["acc_show"] = 30
        at.pills(key="acc_kind").set_value(A.COLLEGE_POINTS).run()
        assert at.slider(key="acc_min").value == .65 and "acc_show" not in at.session_state
        rows = _rows(at)
        assert len(rows) == 2 and "Over 141.5 points" in rows[0] + rows[1] and "Under 155.5 points" in rows[0] + rows[1]
        assert any("Each line is 7 points safer" in c.value and "three together win about 3 times in 10" in c.value
                   for c in at.caption)
        assert any("65% or more" in e.label for e in at.expander)
        at.pills(key="acc_kind").set_value("All").run()
        assert at.slider(key="acc_min").value == usual and not any("points" in r for r in _rows(at))


def test_a_lower_chance_stays_when_they_are_chosen(db):  # noqa: F811 - the imported fixture
    at = _open("accumulator", acc_min=.55)
    at.pills(key="acc_kind").set_value(A.COLLEGE_POINTS).run()
    assert at.slider(key="acc_min").value == .55


def test_opening_the_page_again_starts_the_slider_afresh(db):  # noqa: F811 - the imported fixture
    at = _open("accumulator", acc_min_usual=.90)                 # left behind by an earlier visit
    assert "acc_min_usual" not in at.session_state and at.slider(key="acc_min").value == .70


def test_the_history_check_is_for_football_legs_only(db, monkeypatch):  # noqa: F811 - the imported fixture
    """It replays the strongest football goals picks, so it says nothing about a slip without football."""
    monkeypatch.setattr(A, "history_check", lambda df, n, since: {"wins": n, "days": 9, "win_rate": n / 9,
                                                                 "avg_estimate": .5})
    base = A.pool(2).set_index("key", drop=False)
    goal = base.loc["ncaab:open:points"].to_dict() | {"key": "eng:1:o15", "match_key": "eng:1", "sport": "Soccer",
                                                      "side": "o15", "market": "Over 1.5 goals", "prob": .8}
    monkeypatch.setattr(A, "pool", lambda *a, **k: pd.concat([base, pd.DataFrame([goal])], ignore_index=True))
    at = _open("accumulator", acc_legs=["ncaab:open:points", "ncaab:locked:points"])
    assert not at.exception and "History check" not in _all(at)
    at = _open("accumulator", acc_legs=["ncaab:open:points", "eng:1:o15"])
    assert not at.exception and "won **2 of 9 days (22%)**, against 50% estimated" in _all(at)


def test_tap_to_add_and_tap_again_to_remove(db, mem_store):  # noqa: F811 - the imported fixtures
    stored = _stored(db)
    at = _open("accumulator", acc_min=.60, acc_odds=0)
    _add(at, "ncaab:locked:points").click().run()
    _add(at, "ncaab:open:points").click().run()
    assert at.session_state["acc_legs"] == ["ncaab:locked:points", "ncaab:open:points"]
    assert _add(at, "ncaab:open:points").label == "Added" and not _add(at, "ncaab:open:points").disabled
    assert _add(at, "ncaab:locked:pick").disabled                                          # one leg per game
    assert any("you have a leg from this game" in r for r in _rows(at) if "Auburn Tigers to win" in r)
    assert any(m.label == "Combined probability" and m.value == "43.8%" for m in at.metric)
    _add(at, "ncaab:locked:points").click().run()
    assert at.session_state["acc_legs"] == ["ncaab:open:points"] and not _add(at, "ncaab:locked:pick").disabled
    at.button(key="acc_drop_ncaab:open:points").click().run()
    assert at.session_state["acc_legs"] == [] and at.info
    for k in ("ncaab:locked:points", "ncaab:open:points"):
        _add(at, k).click().run()
    next(b for b in at.button if b.label == "Save accumulator").click().run()
    assert not at.exception and at.success
    assert [x["side"] for x in A.load_slips()[0]["legs"]] == ["over141.5", "under155.5"]
    at.button(key="acc_clear").click().run()
    assert at.session_state["acc_legs"] == [] and not at.exception and _stored(db) == stored


def test_the_quick_filter_groups():
    got = [A.kind(*x) for x in (("NCAAB", "over141.5"), ("Soccer", "o25"), ("Soccer", "btts"), ("Soccer", "dcx2"),
                                ("Soccer", "draw"), ("NBA", "home"), ("NCAAB", "away"), ("NFL", "home"), ("NHL", "away"),
                                ("Tennis", "home"))]
    assert got == ["College Over/Under", "Football goals", "Football goals", "Football results", "Football results", "NBA",
                   "College winners", "NFL", "NHL", "Tennis"] and set(got) == set(A.KINDS)
    assert A.kind("EPL", None) == "EPL"                                                    # football without a draw chance


def test_the_row_of_a_leg():
    row = cards.leg_row({"market": "<b>Q</b> to win", "prob": .664, "price": 1.5, "match": "A & B vs C", "competition": "X",
                         "t": pd.Timestamp(TIP)}, " · <i>note</i>")
    assert "&lt;b&gt;Q&lt;/b&gt; to win <b>66%</b> @ 1.50" in row and "A &amp; B vs C" in row and "<i>" not in row
    assert "Wed Dec 23 1:30 · X · &lt;i&gt;note" in row
    assert " @ " not in cards.leg_row({"market": "M", "prob": .6, "price": np.nan, "match": "A vs B", "competition": "X", "t": TIP})


def test_the_picked_legs(monkeypatch):
    state = {}
    monkeypatch.setattr(slip.st, "session_state", state)
    assert slip.legs() == []
    for k in ("a", "b", "a", "c"):
        slip.toggle(k)
    assert slip.legs() == ["b", "c"]
    for i in range(60):
        slip.toggle(f"k{i}")
    assert len(slip.legs()) == slip.MAX_LEGS == 50
    slip.toggle("b")                                                                       # a full slip can still lose one
    assert len(slip.legs()) == 49 and "b" not in slip.legs()
    slip.clear()
    assert slip.legs() == []


# ---------------------------------------------------------------- the rest of the app
def test_the_operator_leaves_them_out_unless_college_is_named(db_path):
    """A request that names no sport stays with the NBA and football; tests/test_operator_college.py has the others."""
    _put(db_path, p=.95)
    said = engine.run("Show me all predictions today", now=NOW, db_path=db_path)
    got = said.proposal
    assert got is None or not any(":points" in k for k in got.selected.get("key", []))
    if got is not None and len(got.excluded):
        assert set(got.excluded["reason_code"]) == {"sport_not_requested"}


def test_an_update_reaches_a_running_app(monkeypatch):
    """The rules stamp themselves: loaded again once after their file changed, and never without a change."""
    for m in (playable, A, M, L, Q):
        assert m._edge_source_mtime == os.path.getmtime(m.__file__)
        monkeypatch.setattr(m, "_marker", 1, raising=False)
        assert fresh.reloaded(m) is m and m._marker == 1
    done = []
    monkeypatch.setattr(fresh.importlib, "reload", lambda m: done.append(m) or m)
    monkeypatch.setattr(A, "_edge_source_mtime", 0)                                       # an old copy
    fresh.reloaded(A)
    fresh.reloaded(A)
    assert done == [A]
    main = (ROOT / "streamlit_app.py").read_text(encoding="utf-8")
    assert "for _rules in (playable, accumulator, mixed_slip, slip_live, acc_quality, picked, view):" in main


def test_the_phones_tab_bar_is_not_caught_in_a_moving_box():
    """In Safari (every browser on an iPhone) an element with a transform, a filter or an animation of one is what a
    fixed child is fixed to, so the tab bar ended up at the end of the page."""
    css = re.sub(r"/\*.*?\*/", "", (ROOT / "nba_edge/ui/assets/edge.css").read_text(encoding="utf-8"), flags=re.DOTALL)
    trap = r"(?<![\w-])(transform|filter|backdrop-filter|perspective|will-change|contain|translate|rotate|scale)\s*:"
    around = ("stApp", "stAppViewContainer", "stMain", "stMainBlockContainer", "stVerticalBlock", "stLayoutWrapper")
    checked = 0
    for selectors, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
        for one in selectors.split(","):
            if not re.search(rf'\[data-testid="({"|".join(around)})"\]\s*$', one) or "data-glass" in one:
                continue
            checked += 1
            assert not re.search(trap, body), one
            for name in re.findall(r"animation:\s*([\w-]+)", body):
                frames = re.search(rf"@keyframes {name}\s*\{{((?:[^{{}}]*\{{[^{{}}]*\}})*)\s*\}}", css)[1]
                assert "opacity" in frames and not re.search(trap, frames), (one, name)
    assert checked >= 3 and "edge-enter" in css
