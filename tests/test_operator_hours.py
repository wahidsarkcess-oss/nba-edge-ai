"""AI System Operator: the time of day ("tonight", "after 6pm", "between 3pm and 6pm"), always in Ghana time.

Invented games and prices only (the ones of tests/test_system_operator.py: 18 December 2026, 10:00).
"""

# ruff: noqa: F811 - the imported fixture is an argument of the tests

from datetime import UTC, datetime

import pandas as pd
import pytest

from nba_edge import accumulator as A
from nba_edge.system_operator import constraints as C
from nba_edge.system_operator import engine as E
from nba_edge.system_operator import hours as H
from nba_edge.system_operator import parser as P
from nba_edge.system_operator import proposal as PR
from nba_edge.system_operator import retrieval as R
from tests.test_system_operator import (  # noqa: F401 - the games
    EVENING4,
    NEW20,
    NOW,
    OLD4,
    _pool_fn,
    _run,
    _saved,
    db,
)


def at(day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, day, hour, minute, tzinfo=UTC)


def _hm(text: str) -> int:
    h, m = map(int, text.split(":"))
    return h * 60 + m


# ---------------------------------------------------------------- reading a time
@pytest.mark.parametrize("text, clock", [
    ("5 legs after 6pm", "18:00-06:00"), ("5 legs after 18:00", "18:00-06:00"), ("5 legs from 6:30 pm", "18:30-06:00"),
    ("5 legs after 6.30pm", "18:30-06:00"), ("5 legs from 8 p.m. onwards", "20:00-06:00"), ("5 legs since 7pm", "19:00-06:00"),
    ("5 legs not before 7pm", "19:00-06:00"), ("5 legs no earlier than 7pm", "19:00-06:00"),
    ("5 legs before 3pm", "00:00-15:00"), ("5 legs until 21:00", "00:00-21:00"), ("5 legs by 9pm", "00:00-21:00"),
    ("5 legs kicking off no later than 9pm", "00:00-21:00"), ("5 legs not after 9pm", "00:00-21:00"),
    ("5 legs before 2am", "06:00-02:00"),
    ("5 legs between 3pm and 6pm", "15:00-18:00"), ("5 legs from 15:00 to 18:00", "15:00-18:00"),
    ("5 legs 6-9pm", "18:00-21:00"), ("5 legs between 6 and 9pm", "18:00-21:00"), ("5 legs 11am to 2pm", "11:00-14:00"),
    ("5 legs from 10pm to 2am", "22:00-02:00"), ("5 legs between 10 and 2am", "22:00-02:00"),
    ("5 legs after 3pm and before 6pm", "15:00-18:00"),
    ("5 legs at 8pm", "20:00-21:00"), ("5 legs at 20:00", "20:00-21:00"), ("5 legs @ 8pm", "20:00-21:00"),
    ("5 legs around 8pm", "19:00-21:00"), ("5 legs at about 8pm", "19:00-21:00"), ("5 legs at midnight", "00:00-01:00"),
    ("5 legs at noon", "12:00-13:00"), ("5 legs after midnight", "00:00-06:00"), ("5 legs before midnight", "00:00-24:00"),
    ("5 legs tonight", "18:00-06:00"), ("5 legs for the night", "18:00-06:00"), ("5 legs this evening", "18:00-24:00"),
    ("5 legs in the evening", "18:00-24:00"), ("5 legs this afternoon", "12:00-18:00"), ("5 legs this morning", "06:00-12:00"),
    ("5 late night legs", "00:00-06:00"), ("5 legs in the early hours", "00:00-06:00"), ("5 daytime legs", "06:00-18:00"),
    ("5 legs this afternoon and evening", "12:00-24:00"), ("5 legs this evening after 8pm", "20:00-24:00"),
    ("5 legs this evening before 8pm", "18:00-20:00"), ("5 legs tonight before 9pm", "18:00-21:00"),
    ("5 legs after 6pm Ghana time", "18:00-06:00"), ("5 legs after 18:00 GMT", "18:00-06:00"),
    # with the day named, the day ends at midnight
    ("5 legs today after 6pm", "18:00-24:00"), ("5 legs tomorrow from 6pm", "18:00-24:00"),
    ("5 legs tomorrow after midnight", "00:00-06:00"), ("5 legs tomorrow night", "18:00-06:00"),
    ("5 legs", None), ("Good evening, give me 5 legs", None), ("Good morning! 5 legs please", None),
    ("Morning boss, 5 legs please", None), ("5 legs any time", None), ("5 legs all day", None),
    ("5 legs morning, afternoon, evening and night", None),
])
def test_a_time_of_day_is_read(text, clock):
    r = P.parse(text)
    assert r.ok, r.clarification
    want = None if clock is None else tuple(map(_hm, clock.split("-")))
    assert r.constraints.clock == want and r.constraints.count == 5


@pytest.mark.parametrize("text, ask", [
    ("5 legs at 25:00", "'25:00' is not a valid time"), ("5 legs after 13pm", "'13pm' is not a valid time"),
    ("5 legs after 6pm UK time", "Times are read as Ghana time (GMT)"), ("5 legs after 7pm est", "Times are read as Ghana time"),
    ("5 legs at 3pm and at 8pm", "Please give one time of day"), ("5 legs in the morning and in the evening", "one time of day"),
    ("5 legs this morning after 6pm", "Those times do not fit together"),
    ("5 legs between 6pm and 6pm", "begins and ends at the same time"),
    ("5 legs after 6", "If it is a time, write it as 6pm or 18:00."), ("5 legs at 8", "write it as 6pm or 18:00"),
    ("5 legs between 3 and 6", "If it is the time of day, write it as 3pm or 15:00."),
    ("5 legs tonight and tomorrow", "Did you mean today or tomorrow?"),
])
def test_an_unclear_time_is_asked_about(text, ask):
    r = P.parse(text)
    assert not r.ok and ask in r.clarification


@pytest.mark.parametrize("text", ["5 legs 7", "5 selections, maximum individual odds"])
def test_the_hint_about_times_comes_only_after_a_word_for_one(text):
    assert "write it as 6pm" not in (P.parse(text).clarification or "")


@pytest.mark.parametrize("text, scope, said", [
    ("5 legs after 6pm", "today", True), ("5 legs at 20:00", "today", True), ("5 legs before 3pm", "today", True),
    ("5 legs in the evening", "today", True), ("5 legs tonight", "today", False), ("5 legs this afternoon", "today", False),
    ("5 legs today after 6pm", "today", False), ("5 legs tomorrow at 20:00", "tomorrow", False),
    ("5 legs after 6pm in the next 3 days", "window", False),
])
def test_a_time_without_a_day_is_for_today(text, scope, said):
    r = P.parse(text)
    assert r.constraints.scope == scope
    assert any("so this is for today" in n for n in r.notes) == said
    assert r.constraints.days == (3 if scope == "window" else 5)


def test_the_time_a_slip_was_saved_is_no_time_of_day(db):
    res = _run(db, "Show me the accumulator saved at 18:20", saved_loaders=_saved([OLD4, EVENING4, NEW20]))
    assert res.kind == "saved" and res.saved_status == "match" and res.proposal is None
    assert P.parse("Show me the accumulator saved at 18:20").constraints.clock is None


def test_a_request_with_a_time_shows_how_it_was_read():
    lines = C.describe(P.parse("5 legs tonight").constraints)
    assert "Kick-off: 18:00 to 05:59 Ghana time" in lines and "Dates: today in Africa/Accra time, to the next morning" in lines
    lines = C.describe(P.parse("5 legs after midnight").constraints)
    assert "Dates: today in Africa/Accra time, or the coming night if that time has passed" in lines
    assert "Dates: today in Africa/Accra time only" in C.describe(P.parse("5 legs this evening").constraints)
    assert not any(x.startswith("Kick-off") for x in C.describe(P.parse("5 legs today").constraints))


@pytest.mark.parametrize("clock", [(0, 1440), (1080, 360), (0, 1), (1439, 1440)])
def test_a_valid_time_of_day(clock):
    assert H.valid(clock) and C.validate(C.Constraints(count=5, clock=clock)).clock == clock


@pytest.mark.parametrize("clock", [(0, 0), (5, 5), (-1, 10), (10, 1441), (1440, 10), (1.0, 5), (True, 5), (5,), [1, 2], "18", (0, None)])
def test_an_invalid_time_of_day_is_refused(clock):
    with pytest.raises(C.ConstraintError, match="time of day"):
        C.validate(C.Constraints(count=5, clock=clock))


def test_a_minute_belongs_to_the_time_or_not():
    night = (1080, 360)
    assert [H.contains(night, m) for m in (1079, 1080, 1439, 0, 359, 360)] == [False, True, True, True, True, False]
    assert [H.contains((900, 1080), m) for m in (899, 900, 1079, 1080)] == [False, True, True, False]
    assert H.contains(None, 5)
    assert H.text(night) == "18:00 to 05:59" and H.text((0, 1440)) == "00:00 to 23:59" and H.text((1200, 1230)) == "20:00 to 20:29"


# ---------------------------------------------------------------- the window
def _window(text: str, now: datetime) -> tuple[str, str, str]:
    w = R.window(P.parse(text).constraints, now)
    return f"{w.start:%d %H:%M}", f"{w.end:%d %H:%M}", w.label


@pytest.mark.parametrize("text, now, start, end, label", [
    ("5 legs tonight", at(18, 10), "18 10:00", "19 06:00", "today, 18:00 to 05:59 (Fri 18 Dec, Africa/Accra time)"),
    ("5 legs tonight", at(18, 22), "18 22:00", "19 06:00", "today, 18:00 to 05:59 (Fri 18 Dec, Africa/Accra time)"),
    # at two in the morning "tonight" is what is left of this night, and the night to come
    ("5 legs tonight", at(19, 2), "19 02:00", "20 06:00", "today, 18:00 to 05:59 (Sat 19 Dec, Africa/Accra time)"),
    ("5 legs this evening", at(18, 10), "18 18:00", "19 00:00", "today, 18:00 to 23:59 (Fri 18 Dec, Africa/Accra time)"),
    ("5 legs this evening", at(18, 19, 30), "18 19:30", "19 00:00", "today, 18:00 to 23:59 (Fri 18 Dec, Africa/Accra time)"),
    ("5 legs tomorrow evening", at(18, 10), "19 18:00", "20 00:00", "tomorrow, 18:00 to 23:59 (Sat 19 Dec, Africa/Accra time)"),
    ("5 legs tomorrow night", at(18, 10), "19 18:00", "20 06:00", "tomorrow, 18:00 to 05:59 (Sat 19 Dec, Africa/Accra time)"),
    ("5 legs after midnight", at(18, 10), "19 00:00", "19 06:00", "the coming night, 00:00 to 05:59 (Sat 19 Dec, Africa/Accra time)"),
    ("5 legs after midnight", at(19, 1), "19 01:00", "19 06:00", "today, 00:00 to 05:59 (Sat 19 Dec, Africa/Accra time)"),
    ("5 legs at 1am", at(18, 21), "19 01:00", "19 02:00", "the coming night, 01:00 to 01:59 (Sat 19 Dec, Africa/Accra time)"),
    ("5 legs tomorrow at 1am", at(18, 10), "19 01:00", "19 02:00", "tomorrow, 01:00 to 01:59 (Sat 19 Dec, Africa/Accra time)"),
    ("5 legs in the evening in the next 3 days", at(18, 10), "18 10:00", "21 10:00", "the next 3 day(s) from now, 18:00 to 23:59"),
    ("5 legs today", at(18, 10), "18 10:00", "19 00:00", "today (Fri 18 Dec, Africa/Accra time)"),
])
def test_the_window_of_a_time(text, now, start, end, label):
    assert _window(text, now) == (start, end, label)


def test_the_window_reaches_far_enough_into_the_pool():
    w = R.window(P.parse("5 legs tomorrow night").constraints, at(18, 1))      # ends 53 hours from now
    assert w.pool_days == 3 and f"{w.end:%d %H:%M}" == "20 06:00"


# ---------------------------------------------------------------- the lists
def _keys(p) -> set:
    return set(p.selected["match_key"])


def test_tonight_holds_the_nba_games_after_midnight(db):
    p = _run(db, "5 NBA picks tonight").proposal
    assert _keys(p) == {"nba:0022600101", "nba:0022600102"}                     # 20:00, and 00:30 the next day
    assert set(p.selected["t"].dt.strftime("%d %H:%M")) == {"18 20:00", "19 00:30"}
    today = _run(db, "5 NBA picks today").proposal                               # the calendar day, as before
    assert _keys(today) == {"nba:0022600101"}


@pytest.mark.parametrize("text, matches", [
    ("Show me football picks this afternoon", {"epl:501", "epl:502"}), ("Show me football picks at 3pm", {"epl:501"}),
    ("Show me football picks between 5pm and 8pm today", {"epl:502", "epl:504"}),
    ("Show me football picks after 6pm", {"epl:504"}), ("Show me football picks before 4pm", {"epl:501"}),
    ("Show me football picks in the afternoon in the next 3 days", {"epl:501", "epl:502", "epl:503"}),
])
def test_only_matches_of_that_time(db, text, matches):
    p = _run(db, text).proposal
    assert _keys(p) == matches and p.status != "failed"
    late = p.excluded[p.excluded["reason_code"] == "outside_hours"]
    assert {k.rpartition(":")[0] for k in late["key"]} >= {"epl:501", "epl:502", "epl:504"} - matches
    assert late["reason"].str.fullmatch(r"Kicks off at \d\d:\d\d, not within \d\d:\d\d to \d\d:\d\d \(Ghana time\)\.").all()
    check = [ch for ch in p.checks if ch["check"] == "Within the time of day"]
    assert len(check) == 1 and check[0]["status"] == "pass" and "Ghana time" in check[0]["note"]


def test_every_kick_off_is_checked_again(db, monkeypatch):
    """The last check looks at every kick-off itself: a match that slipped through the filter fails the list."""
    c = P.parse("Show me football picks after 6pm").constraints
    real, asked = R.on_time, []

    def once(c_, t, tz=None):
        asked.append(t)
        return True if len(asked) <= len(A.pool(1, now=NOW, db_path=db)) else real(c_, t, tz)
    monkeypatch.setattr(R, "on_time", once)
    p = PR.build(c, NOW, db, _pool_fn(db))
    assert [ch["status"] for ch in p.checks if ch["check"] == "Within the time of day"] == ["fail"] and p.status == "failed"


def test_no_check_and_no_reason_about_hours_without_a_time(db):
    p = _run(db, "Show me football picks today").proposal
    assert "Within the time of day" not in {ch["check"] for ch in p.checks}
    assert "outside_hours" not in set(p.excluded["reason_code"])


def test_a_time_that_has_passed_says_so(db):
    res = E.run("5 legs this morning", now=at(18, 13), db_path=db)
    p = res.proposal
    assert p.selected.empty and "That time has passed for today. Say 'tomorrow' or give another time." in p.unmet
    assert E.headline(p) == ("No selection qualifies for today, 06:00 to 11:59 (Fri 18 Dec, Africa/Accra time). Nothing was "
                             "invented to fill the gap.")


def test_no_match_at_that_time_names_the_nearest(db):
    p = _run(db, "5 legs tomorrow evening").proposal
    said = [u for u in p.unmet if u.startswith("The app has no prediction yet for a match that starts then.")]
    assert len(said) == 1 and "Los Angeles Lakers vs Miami Heat" in said[0] and "0:30 (Ghana time)" in said[0]
    # a match at that time whose picks do not qualify is no gap in the fixtures
    p = _run(db, "5 legs at 5pm at least 95%").proposal
    assert p.selected.empty and not any("no prediction yet for a match" in u for u in p.unmet)
    assert set(p.excluded.loc[p.excluded["key"].str.startswith("epl:502"), "reason_code"]) == {"below_min_prob"}


def test_a_named_team_at_another_time_says_when_it_plays(db):
    p = _run(db, "Show me Arsenal picks this evening").proposal
    assert p.selected.empty
    assert any("no match at 18:00 to 23:59. The next one is Arsenal vs Fulham" in u for u in p.unmet), p.unmet


def test_the_time_is_ghana_time_whatever_the_clock_of_the_server(db):
    c = P.parse("5 legs tonight").constraints
    assert c.timezone == "Africa/Accra"
    assert R.on_time(c, pd.Timestamp("2026-12-18T18:00", tz="UTC")) and not R.on_time(c, pd.Timestamp("2026-12-18T17:59", tz="UTC"))
    assert R.on_time(c, pd.Timestamp("2026-12-18T13:00", tz="America/New_York"))       # 18:00 in Ghana


def test_a_time_survives_saving_the_request():
    c = P.parse("5 NBA legs tonight").constraints
    assert C.from_dict(c.to_dict()) == c and c.to_dict()["clock"] == [1080, 360]
    for bad in ("18-24", [1, 1], [1, 2, 3], 5, ["a", "b"]):
        with pytest.raises(C.ConstraintError):
            C.from_dict(c.to_dict() | {"clock": bad})
