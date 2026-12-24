"""Quiet hours: late-night phone alerts that go stale are skipped, ones that stay useful are held until morning,
and job-failure alerts always go straight through."""
from pathlib import Path

import pytest

from nba_edge.cloud import job as cloud_job
from nba_edge.cloud import notify, storage

# 2026-12-08 in US Eastern (UTC-5): 03:59 UTC = 22:59 ET, 04:00 UTC = 23:00 ET, 13:00 UTC = 08:00 ET
BEFORE, START, LATE, END = ("2026-12-08T03:59:00Z", "2026-12-08T04:00:00Z", "2026-12-08T09:30:00Z",
                            "2026-12-08T13:00:00Z")


@pytest.mark.parametrize("raw, want", [("", (23, 8)), ("23-8", (23, 8)), (" 22-7 ", (22, 7)), ("1-5", (1, 5)),
                                       ("off", None), ("0", None), ("OFF", None), ("junk", (23, 8)),
                                       ("25-8", (23, 8)), ("8-8", (23, 8)), ("-3", (23, 8))])
def test_window_parsing(monkeypatch, raw, want):
    monkeypatch.setenv("NBA_EDGE_QUIET_HOURS", raw)
    assert notify.quiet_hours() == want


def test_default_window_edges(monkeypatch):
    monkeypatch.setenv("NBA_EDGE_QUIET_HOURS", "")
    assert [notify.quiet_now(t) for t in (BEFORE, START, LATE, END)] == [False, True, True, False]
    assert notify.quiet_now("2026-12-08T12:59:00Z")          # 07:59 ET


def test_same_day_window_and_off(monkeypatch):
    monkeypatch.setenv("NBA_EDGE_QUIET_HOURS", "1-5")       # 01:00-05:00 ET, no midnight wrap
    assert [notify.quiet_now(t) for t in (START, "2026-12-08T06:00:00Z", LATE, "2026-12-08T10:00:00Z")] \
        == [False, True, True, False]
    monkeypatch.setenv("NBA_EDGE_QUIET_HOURS", "off")
    assert not notify.quiet_now(LATE)


@pytest.fixture
def pipeline(monkeypatch):
    """The cycle job's notification step with every alert source stubbed; returns what was sent and marked."""
    from nba_edge import accumulator
    from nba_edge.cloud import line_alerts
    from nba_edge.leagues import health
    monkeypatch.setenv("NBA_EDGE_NTFY_TOPIC", "t")
    out = {"sent": [], "marked": []}
    monkeypatch.setattr(notify, "send", lambda title, msg, **k: out["sent"].append(title) or True)
    monkeypatch.setattr(notify, "pregame_message", lambda since: ("pregame", "b"))
    monkeypatch.setattr(line_alerts, "line_move_message", lambda: ("line move", "b", ["k1"]))
    monkeypatch.setattr(line_alerts, "mark_sent", lambda keys: out["marked"].append(("line", keys)))
    monkeypatch.setattr(accumulator, "settled_messages", lambda: [("acca won", "b", "acc:1")])
    from nba_edge import mixed_slip, mixed_slip_store
    out["loads"] = 0

    def fake_load():
        out["loads"] += 1
        return [{"id": "1"}]
    monkeypatch.setattr(mixed_slip_store, "load", fake_load)
    monkeypatch.setattr(mixed_slip, "settled_messages",
                        lambda records: [("mixed slip won", "b", f"mixed_slip:{r['id']}") for r in records])
    from nba_edge import slip_reminders
    monkeypatch.setattr(slip_reminders, "messages", lambda: [("slip close", "b", "slip_close:accumulator:1:1")])
    monkeypatch.setattr(health, "mark_sent", lambda keys: out["marked"].append(("health", keys)))
    monkeypatch.setattr(storage, "push", lambda *a, **k: {})
    return out


def test_quiet_hours_skip_and_hold(monkeypatch, pipeline):
    monkeypatch.setattr(notify, "quiet_now", lambda now=None: True)
    cloud_job._notify("cycle", ("monitor",), {}, True, "2026-12-08T09:00:00Z")
    assert pipeline == {"sent": [], "marked": [], "loads": 0}   # nothing sent or marked -> held, not lost


def test_failures_still_sent_in_quiet_hours(monkeypatch, pipeline):
    monkeypatch.setattr(notify, "quiet_now", lambda now=None: True)
    cloud_job._notify("cycle", ("monitor",), {"monitor": 1}, False, "2026-12-08T09:00:00Z")
    assert pipeline["sent"] == ["NBA EDGE: cycle job failed"]


def test_outside_quiet_hours_everything_goes(monkeypatch, pipeline):
    monkeypatch.setattr(notify, "quiet_now", lambda now=None: False)
    cloud_job._notify("cycle", ("monitor",), {}, True, "2026-12-08T14:00:00Z")
    assert pipeline["sent"] == ["pregame", "line move", "acca won", "mixed slip won", "slip close"]
    assert pipeline["marked"] == [("line", ["k1"]), ("health", ["acc:1"]), ("health", ["mixed_slip:1"]),
                                  ("health", ["slip_close:accumulator:1:1"])]


def test_each_message_opens_its_page(monkeypatch, pipeline):
    opened = {}
    monkeypatch.setattr(notify, "quiet_now", lambda now=None: False)
    monkeypatch.setattr(notify, "send", lambda title, msg, **k: opened.update({title: k.get("page")}) or True)
    cloud_job._notify("cycle", ("monitor",), {}, True, "2026-12-08T14:00:00Z")
    assert opened == {"pregame": "match_centre", "line move": "market_movement", "acca won": "accumulator",
                      "mixed slip won": "mixed_slip", "slip close": "live_slips"}
    pages = {p.stem for p in (Path(__file__).resolve().parent.parent / "app_pages").glob("*.py")}
    assert set(opened.values()) <= pages


def test_unreadable_mixed_slips_never_break_the_pipeline(monkeypatch, pipeline):
    from nba_edge import mixed_slip_store
    monkeypatch.setattr(notify, "quiet_now", lambda now=None: False)

    def broken():
        raise mixed_slip_store.StoreError("still updating")
    monkeypatch.setattr(mixed_slip_store, "load", broken)
    cloud_job._notify("cycle", ("monitor",), {}, True, "2026-12-08T14:00:00Z")
    assert pipeline["sent"] == ["pregame", "line move", "acca won", "slip close"]
    assert ("health", ["acc:1"]) in pipeline["marked"] and not any("mixed_slip" in str(m) for m in pipeline["marked"])


def test_unsent_mixed_slip_message_is_not_marked(monkeypatch, pipeline):
    monkeypatch.setattr(notify, "quiet_now", lambda now=None: False)
    monkeypatch.setattr(notify, "send", lambda title, msg, **k: pipeline["sent"].append(title) or "mixed" not in title)
    cloud_job._notify("cycle", ("monitor",), {}, True, "2026-12-08T14:00:00Z")
    assert ("health", ["mixed_slip:1"]) not in pipeline["marked"]       # tried again on the next run


def test_league_health_alert_held(monkeypatch):
    from nba_edge.leagues import daily, health
    monkeypatch.setenv("NBA_EDGE_NTFY_TOPIC", "t")
    sent, marked = [], []
    monkeypatch.setattr(daily, "enabled_leagues", lambda: [])
    monkeypatch.setattr(health, "alert_message", lambda leagues, failures: ("health", "b", ["h1"]))
    monkeypatch.setattr(health, "mark_sent", lambda keys: marked.append(keys))
    monkeypatch.setattr(notify, "send", lambda title, msg, **k: sent.append(title) or True)
    monkeypatch.setattr(notify, "quiet_now", lambda now=None: True)
    cloud_job._leagues_cycle()
    assert sent == [] and marked == []
    monkeypatch.setattr(notify, "quiet_now", lambda now=None: False)
    cloud_job._leagues_cycle()
    assert sent == ["health"] and marked == [["h1"]]


def test_unreadable_slips_never_break_the_reminders_step(monkeypatch, pipeline):
    from nba_edge import slip_reminders
    monkeypatch.setattr(notify, "quiet_now", lambda now=None: False)

    def broken():
        raise RuntimeError("store offline")
    monkeypatch.setattr(slip_reminders, "messages", broken)
    cloud_job._notify("cycle", ("monitor",), {}, True, "2026-12-08T14:00:00Z")
    assert pipeline["sent"] == ["pregame", "line move", "acca won", "mixed slip won"]
    assert not any("slip_close" in str(m) for m in pipeline["marked"])
