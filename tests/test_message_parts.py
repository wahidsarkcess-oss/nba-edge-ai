"""Long phone messages go out as numbered parts that an iPhone can show; short ones are sent as before."""

import json
from datetime import timedelta

import pandas as pd
import pytest
import requests

from nba_edge.cloud import notify
from nba_edge.db import get_connection
from nba_edge.markets import lines
from nba_edge.markets.ingest import ingest
from nba_edge.teams import NBA_TEAMS
from tests import test_market_evidence as T
from tests.nba_slate import _insert

edb = T.edb
FULL = notify.PART


class Phone:
    """Takes the messages instead of the server and lists them as a phone does: by the second, the newest on top. In the
    same second it lists them in the wrong order."""

    def __init__(self):
        self.now, self.requests, self.got, self.broken = 0.0, 0, [], {}    # broken: {request number: status or error}

    def sleep(self, seconds):
        self.now += seconds

    def post(self, url, data, timeout, headers):
        answer = self.broken.get(self.requests, 200)
        self.requests += 1
        if isinstance(answer, Exception):
            raise answer
        if answer < 300:
            self.got.append((int(self.now), headers["Title"].decode(), data.decode(), headers))
        return type("R", (), {"status_code": answer})

    list = property(lambda self: [m[1:] for m in sorted(self.got, key=lambda m: -m[0])])
    titles = property(lambda self: [m[0] for m in self.list])
    texts = property(lambda self: [m[1] for m in self.list])


@pytest.fixture
def phone(monkeypatch):
    p = Phone()
    monkeypatch.setenv("NBA_EDGE_NTFY_TOPIC", "test-topic")
    monkeypatch.setenv("NBA_EDGE_APP_URL", "https://a-rather-long-name-for-an-app-address.streamlit.app")
    monkeypatch.setattr(notify.requests, "post", p.post)
    monkeypatch.setattr(notify.time, "sleep", p.sleep)
    return p


def _evening(db, monkeypatch, games=15):
    """The picks message for a night with that many games, each with a value price, a spread and a total."""
    monkeypatch.setattr(T, "ABBR", {1610612700 + i: code for i, code in enumerate(sorted(NBA_TEAMS))})
    made, rows = T.TIP - timedelta(hours=3), []
    for i in range(games):
        gid, home, away = f"00225006{i:02d}", 1610612700 + i, 1610612715 + i
        T._fixture(db, gid, home, away)
        for book, h, a in (("A", "1.90", "1.90"), ("B", "1.91", "1.91"), ("C", "1.92", "1.92"), ("D", "2.15", "1.75")):
            ingest(T.Book(gid, home, away, made - timedelta(minutes=10), h, a, book), db)
        with get_connection(db) as conn:
            pid = _insert(conn, "predictions", game_id=gid, created_at=T._iso(made), model_version="v_test",
                          model_kind="production", game_date="2026-01-09", tipoff_utc=T._iso(T.TIP), home_team_id=home,
                          away_team_id=away, home_team=T.ABBR[home], away_team=T.ABBR[away], home_win_prob=.55,
                          away_win_prob=.45, pred_home_pts=113.4, pred_away_pts=109.2, pred_total=222.6)
        row = {"prediction_id": pid, "game_date": "2026-01-09", "game": f"{T.ABBR[away]} @ {T.ABBR[home]}",
               "bookmaker": "A", "odds_basis": "decision-time", "result": None}
        rows += [row | {"market": "spread", "line": -5.5, "p_model_home": .57, "p_novig_home": .5, "odds_home": 1.91,
                        "odds_away": 1.91},
                 row | {"market": "total", "line": 221.5, "p_model_over": .56, "p_novig_over": .5, "odds_over": 1.91,
                        "odds_under": 1.91}]
    monkeypatch.setattr(lines, "lines_vs_model", lambda db_path=None: pd.DataFrame(rows))
    return notify.predictions_message(T._iso(made - timedelta(minutes=1)), db)


def _iphone_bytes(title, text, headers):
    """Size of the notification an ntfy server hands to Apple, which drops it above 4,096 bytes. The text is in it once,
    with the first 100 bytes again for the lock screen (toFirebaseMessage in ntfy's server/server_firebase.go)."""
    button = json.dumps([{"id": "0123456789", "action": "view", "label": "Open in app", "clear": False,
                          "url": headers["Click"]}])
    return len(json.dumps({"aps": {"mutable-content": 1, "alert": {"title": title, "body": text[:100]}},
                           "id": "0123456789ab", "time": "1767999600", "event": "message", "topic": "t" * 64,
                           "sequence_id": "", "priority": "3", "tags": headers["Tags"], "click": headers["Click"],
                           "icon": "", "title": title, "message": text, "content_type": "text/markdown",
                           "encoding": "", "actions": button}, ensure_ascii=False).encode())


def test_a_night_with_fifteen_games_arrives_as_numbered_messages_in_reading_order(edb, monkeypatch, phone):
    title, body = _evening(edb, monkeypatch)
    assert title == "NBA picks · Fri Jan 9: 15 games" and len(body.encode()) > 7500       # was one attached file
    assert notify.send(title, body, page="match_centre")
    assert phone.titles == [f"({n}/4) {title}" for n in (1, 2, 3, 4)]                      # part 1 on top of the list
    assert "\n\n".join(phone.texts) == body                                                # nothing lost or repeated
    blocks = body.split("\n\n")
    assert sum(b.count("Ghana time") for b in blocks) == 15
    assert all(any(b in text for text in phone.texts) for b in blocks)                     # each game in one piece
    for name, text, headers in phone.list:
        assert len(text.encode()) <= FULL and _iphone_bytes(name, text, headers) < 4096
        assert headers["Click"].endswith("/match_centre") and headers["Actions"].endswith(headers["Click"])
        assert headers["Tags"] == "agent,basketball" and headers["Priority"] == "default" and headers["Markdown"] == "yes"
    last = phone.texts[-1]
    assert last.count("**Over 221.5**") == 15 and "**🎯 Over / Under**" in last             # the heading with its lines


def test_messages_sent_right_after_each_other_do_not_mix(phone):
    for name, blocks in (("before", 1), ("NBA", 3), ("college", 1), ("goals", 2), ("after", 1)):
        assert notify.send(name, "\n\n".join(["x" * 2000] * blocks))
    assert phone.titles == ["after", "(1/2) goals", "(2/2) goals", "college", "(1/3) NBA", "(2/3) NBA", "(3/3) NBA", "before"]


def test_the_largest_part_still_fits_an_iphone_notification():
    headers = {"Click": "https://" + "a" * 60 + ".streamlit.app/performance_record", "Tags": "agent,chart_with_upwards_trend"}
    text = "👉 **Minnesota Timberwolves to win** · 62% likely – 113\n" * 60
    text = text.encode()[:FULL].decode("utf-8", "ignore")
    assert _iphone_bytes("(1/4) NBA picks · Wed Dec 23: 10 value bets in 15 of 15 games", text, headers) < 4096


@pytest.mark.parametrize("body", ["b", "one\n\ntwo\n\n", "", "x" * FULL, "é" * (FULL // 2), "x" * (FULL - 2) + "\n\n"])
def test_a_text_that_fits_is_sent_exactly_as_it_is(phone, body):
    assert notify.send("NBA picks", body, priority="high", tags="warning") is True
    assert [(t, x) for t, x, _ in phone.list] == [("NBA picks", body)] and phone.now == 0                    # no pause
    assert phone.list[0][2] == {"Title": b"NBA picks", "Priority": "high", "Tags": "agent,warning", "Markdown": "yes"}


def test_the_limit_counts_bytes_not_characters():
    assert len(notify.parts("é" * (FULL // 2) + "e")) == 2                # one byte too many, in half as many characters
    assert [len(p) for p in notify.parts("a" * 1000 + "\n\n" + "b" * (FULL - 1001))] == [1000, FULL - 1001]
    assert [len(p) for p in notify.parts("a" * 1000 + "\n\n" + "b" * (FULL - 1002) + "\n\n" + "c" * 2400)] == [FULL, 2400]


def test_a_heading_stays_with_the_lines_below_it():
    game, heading = "g" * 1000, "**🎯 Over / Under** _(tracking only)_"
    rows = "  \n".join(f"Game {i}: Over 221.5" for i in range(70))
    for top in (heading, f"**Record: 41 of 60**\n\n{heading}"):
        rest = f"{top}\n\n{rows}\n\nsmall print"
        assert notify.parts(f"{game}\n\n{rest}") == [game, rest]


def test_the_parts_have_about_the_same_length():
    blocks = [str(i) * 400 for i in range(8)]
    assert notify.parts("\n\n".join(blocks)) == ["\n\n".join(blocks[:4]), "\n\n".join(blocks[4:])]       # not 6 and 2


def test_a_block_that_is_too_long_is_cut_between_lines_then_words_then_letters():
    rows = [f"✅ Boston Celtics 104-98 Miami Heat · picked Celtics {i}" for i in range(60)]
    words, letters = " ".join(f"word{i}" for i in range(600)), "x" + "🔥" * 1000
    for block, seam in (("  \n".join(rows), "  \n"), (words, " "), (letters, "")):
        got = notify.parts(block)
        assert len(got) == 2 and seam.join(got) == block                                   # whole lines, words, letters
        assert all(len(p.encode()) <= FULL for p in got)


def test_blank_lines_never_become_a_message_of_their_own():
    assert notify.parts("a" * FULL + "\n\n") == ["a" * FULL]
    assert notify.parts("a" * FULL + "\n\n\n\n\n\n" + "b" * 10 + "\n\n") == ["a" * FULL, "b" * 10]


@pytest.mark.parametrize("problem", [500, 429, requests.ConnectionError("down")])
def test_a_lost_part_is_reported_and_the_others_still_arrive(phone, problem):
    body = "\n\n".join(c * 1500 for c in "abc")
    phone.broken = {1: problem}
    assert notify.send("t", body) is False                                 # so a message that is repeated will be
    assert phone.titles == ["(1/3) t", "(3/3) t"] and phone.texts == ["a" * 1500, "c" * 1500]


def test_an_endless_error_text_stays_one_message(phone):
    body = "\n\n".join("e" * 2000 for _ in range(7))
    assert notify.send("NBA EDGE: daily job failed", body)
    assert phone.titles == ["NBA EDGE: daily job failed"] and phone.texts == [body]
    assert len(notify.parts(body[:-2002])) == 6


def test_nothing_is_sent_without_a_topic(phone, monkeypatch):
    monkeypatch.delenv("NBA_EDGE_NTFY_TOPIC")
    assert notify.send("t", "x" * 9000) is False and phone.requests == 0 and phone.now == 0
