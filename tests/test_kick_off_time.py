"""Only morning, afternoon, evening or night matches in the Accumulator Builder's list. Invented games and chances only."""

import numpy as np
import pandas as pd
import pytest

from nba_edge import accumulator as A
from tests.test_navigation import _captions, _fill, _use
from tests.test_sportybet_names_shown import _open, _own_files  # noqa: F401 - no storage, no kept caches

DAY = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=2)).normalize()


def _at(gid, start, prob, sport="Soccer", day=0, **more):
    key = f"{'nba' if sport == 'NBA' else 'epl'}:{gid}:{'pick' if sport == 'NBA' else 'o15'}"
    return {"key": key, "match_key": key.rpartition(":")[0], "sport": sport, "competition": sport,
            "match": f"Reds {gid} vs Blues", "t": DAY + pd.Timedelta(days=day) + pd.Timedelta(start + ":00"),
            "market": "Over 1.5", "side": "home" if sport == "NBA" else "o15", "prob": prob, "price": np.nan,
            "source": "model"} | more


GAMES = [_at(1, "05:59", .79, "NBA"), _at(2, "06:00", .78), _at(3, "11:59", .77), _at(4, "12:00", .76), _at(5, "17:59", .75),
         _at(6, "18:00", .74), _at(7, "23:59", .73, day=1), _at(8, "00:00", .72, "NBA", day=2)]
KEYS = {r["key"].split(":")[1]: r["key"] for r in GAMES}


def _listed(at) -> str:
    return "".join(b.key.split(":")[1] for b in at.button if (b.key or "").startswith("acc_add_"))


def _filters(at) -> str:
    return next(e.label for e in at.expander if e.label.startswith("Filters"))


def test_the_part_of_the_day_is_the_starts_hour_in_ghana():
    times = pd.Series([r["t"] for r in GAMES], index=list("abcdefgh"))
    assert A.day_part(times).to_dict() == dict(zip("abcdefgh", ["Night", "Morning", "Morning", "Afternoon", "Afternoon",
                                                                "Evening", "Evening", "Night"], strict=True))
    assert sorted(h for a, b in A.DAY_PARTS.values() for h in range(a, b)) == list(range(24))      # every hour once
    abroad = pd.Series([pd.Timestamp("2026-12-29 19:30", tz="America/New_York")])                   # 00:30 in Ghana
    assert A.day_part(abroad).tolist() == ["Night"] and A.day_part(pd.Series([], dtype=object)).empty


@pytest.mark.parametrize(("chosen", "games", "title"), [
    ([], "12345678", ""), (["Morning"], "23", ", morning starts"), (["Afternoon"], "45", ", afternoon starts"),
    (["Evening"], "67", ", evening starts"), (["Night"], "18", ", night starts"),
    (["Night", "Evening"], "1678", ", evening or night starts"),
    (["Morning", "Afternoon", "Evening"], "234567", ", morning, afternoon or evening starts"),
    (list(A.DAY_PARTS), "12345678", "")])
def test_only_matches_that_start_then_are_listed(db_path, monkeypatch, chosen, games, title):
    _use(monkeypatch, *GAMES)
    at = _open("accumulator")
    assert at.pills(key="acc_starts").value == [] and _listed(at) == "12345678"
    at.pills(key="acc_starts").set_value(chosen).run()
    assert not at.exception and _listed(at) == games and _filters(at) == "Filters: next month, 70% or more" + title
    assert f"{len(games)} selections, most likely first." in _captions(at)


def test_the_choices_say_their_hours(db_path, monkeypatch):
    _use(monkeypatch, *GAMES)
    starts = _open("accumulator").pills(key="acc_starts")
    assert starts.label == "Kick-off, Ghana time"
    assert starts.options == ["Morning 6-12", "Afternoon 12-18", "Evening 18-24", "Night 0-6"]


def test_filling_the_slip_takes_only_those_and_picked_legs_stay(db_path, monkeypatch):
    _use(monkeypatch, *GAMES)
    at = _open("accumulator", acc_legs=[KEYS["1"]], acc_starts=["Evening"])
    _fill(at, 5).click().run()
    assert at.session_state["acc_legs"] == [KEYS["1"], KEYS["6"], KEYS["7"]] and _fill(at, 10).disabled
    assert "Only 3 instead of 5" in _captions(at) and "or choose another kind or start time for more." in _captions(at)
    at.pills(key="acc_starts").set_value([]).run()
    _fill(at, 10).click().run()
    assert len(at.session_state["acc_legs"]) == 8 and "or choose another kind for more." in _captions(at)


def test_nothing_starts_then(db_path, monkeypatch):
    _use(monkeypatch, *GAMES[1:3])
    at = _open("accumulator", acc_starts=["Night"])
    assert not at.exception and _listed(at) == "" and "No selection matches these filters." in _captions(at)
