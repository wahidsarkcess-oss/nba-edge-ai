"""Private booking codes (nba_edge/booking): who may use them, what is sent, what is refused and what is never repeated.

Every HTTP call is mocked: ``provider`` below stands in for ``requests.get``, ``post`` and ``put``, for the code provider and for
GitHub, and a call it does not expect fails the test. No test can reach either, spend a credit or create a code. All names,
keys and addresses are made up. The lasting record has its own tests in test_booking_ledger.py.
"""

from __future__ import annotations

import base64
import copy
import json
import pickle
import threading
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest
import requests

from nba_edge import accumulator as A
from nba_edge.booking import client as C
from nba_edge.booking import ledger as L
from nba_edge.booking import owner as O
from nba_edge.booking import workflow as W

ROOT = Path(__file__).resolve().parent.parent
NOW = datetime(2030, 1, 5, 12, 0, tzinfo=UTC)
T = pd.Timestamp("2030-01-05T20:00:00Z")
KEY = "mbc_test_0123456789abcdef"
OWNER = "owner@example.com"
BOOK = "onexbet_gh"
REPO, TOKEN = "someone/private-record", "github_test_0123456789"


def _row(key, sport, match, market, side, prob=0.7, price=float("nan"), t=T, competition="Some League"):
    league, gid, _ = key.split(":", 2)
    return {"key": key, "match_key": f"{league}:{gid}", "sport": sport, "competition": competition, "match": match, "t": t,
            "market": market, "side": side, "prob": prob, "price": price, "source": "model"}


EPL = _row("epl:2:o25", "Soccer", "Arsenal vs Everton", "Over 2.5", "o25", price=1.80, competition="Premier League")
NBA = _row("nba:1:pick", "NBA", "New York Knicks @ Boston Celtics", "Boston Celtics to win", "home", price=1.45,
           competition="NBA")
NHL = _row("nhl:4:pick", "NHL", "Rangers @ Bruins", "Bruins to win", "home", competition="NHL")


def _pool(*rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=A.COLS)


# ---------------------------------------------------------------- a provider that answers as its documentation says
class Answer:
    def __init__(self, status=200, body=None):
        self.status_code, self._body = status, body

    def json(self):
        if self._body is None:
            raise ValueError("not JSON")
        return copy.deepcopy(self._body)


def _refusal(status, code, **details):
    return Answer(status, {"error": {"code": code, "message": "raw provider text", "docs": "x", "request_id": "req_9",
                                     "details": details}})


class Provider:
    """The documented endpoints. ``calls`` holds (method, path, body, headers); ``answers`` replaces an answer by path."""

    def __init__(self):
        self.calls, self.answers, self.odds, self.plans = [], {}, {}, 0
        self.expires = "2030-01-05T12:10:00Z"

    def paths(self):
        return [p for _, p, *_ in self.calls]

    def sent(self, path):
        return [body for _, p, body, _ in self.calls if p == path]

    def __call__(self, method, url, json=None, headers=None, timeout=None, allow_redirects=True, params=None):
        assert url.startswith(C.API + "/") and timeout and allow_redirects is False
        path = url.removeprefix(C.API)
        self.calls.append((method, path, copy.deepcopy(json or params), dict(headers or {})))
        planned = self.answers.get(path)
        if isinstance(planned, list):
            planned = planned.pop(0) if planned else None
        if isinstance(planned, Exception):
            raise planned
        if planned is not None:
            return planned(json) if callable(planned) else planned
        return Answer(201 if path == "/book" else 200, {
            "/bookmakers": self.bookmakers, "/events/search": self.search, "/resolve": self.resolve,
            "/book": self.book}[path](json))

    def bookmakers(self, _):
        flags = {"supports_book": True, "supports_search": True, "supports_resolve": True, "supports_markets": True}
        return {"count": 2, "bookmakers": [{"key": "sportybet", **flags}, {"key": BOOK, "name": "1xBet Ghana", **flags}]}

    def event(self, q, **changes):
        home, away = q["q"].split(" vs ")
        return {"event_id": f"ev-{home}", "home": home, "away": away, "league": "The League", "kickoff": "2030-01-05T20:00:00Z",
                "live": False, "score": "", "confidence": "exact", "bookable": True, "markets": [], **changes}

    def search(self, body):
        return {"request_id": "req_1", "results": [
            {"query": q["q"], "events": [self.event(q)], "has_more": False, "next_offset": None} for q in body["queries"]]}

    def item(self, i, p, **changes):
        sport, period, stat, kind, subject = p["key"].split(":")
        return {"index": i, "status": "resolved", "requested": f"{p['home_team']} vs {p['away_team']}",
                "event": {"id": p["event_id"], "home": p["home_team"], "away": p["away_team"], "league": p["league"],
                          "kickoff": p["kickoff"]},
                "market": {"key": p["key"], "display": kind, "sport": sport, "period": period, "stat": stat, "kind": kind,
                           "subject": subject, "variant": "plain", "combo": None, "line": p.get("line")},
                "canonical": True, "outcome": {"canonical": p["outcome"], "odds": self.odds.get(p["event_id"], "1.90")},
                "confidence": "exact", "bookable": True, "next_action": "book", **changes}

    def resolve(self, body, **changes):
        self.plans += 1
        return {"plan_id": f"plan_{self.plans}", "expires_at": self.expires, "status": "ready",
                "bookmaker": {"key": body["bookmaker"], "name": "1xBet Ghana"},
                "picks": [self.item(i, p, **changes) for i, p in enumerate(body["picks"])],
                "summary": {"resolved": len(body["picks"]), "ambiguous": 0, "failed": 0},
                "billing": {"action": "resolve", "price": 0}}

    def book(self, body, **changes):
        return {"success": True, "bookmaker": {"key": body["bookmaker"], "name": "1xBet Ghana"}, "code": "TEST5",
                "verified": True, "picks": [{}, {}], "failures": [], "total_odds": "3.61",
                "billing": {"action": "book", "price": 2, "credits_used": 2}, **changes}


class GitHub:
    """A private repository with one file, as GitHub's documentation describes the two endpoints: a file is replaced only by
    a writer that names its current version, and every writer after the first one gets a conflict. ``answers``: what to do
    instead of the next calls of a method (an exception, an ``Answer``, or a function of the usual answer)."""

    def __init__(self, records: str | None = "new", private=True):
        self.lock, self.calls, self.answers = threading.Lock(), [], {"GET": [], "PUT": []}
        self.private, self.versions = private, []            # every version of the file, the newest last
        if records is not None:
            self.versions.append(L._dump([]).encode() if records == "new" else records.encode())

    @property
    def text(self) -> str:
        return self.versions[-1].decode()

    def __call__(self, method, url, json=None, headers=None, timeout=None, allow_redirects=True):
        assert timeout and allow_redirects is False and headers["Authorization"] == f"Bearer {TOKEN}"
        path = url.removeprefix(L.GITHUB)
        file = f"/repos/{REPO}/contents/{L.FILE}"
        assert path in (f"/repos/{REPO}", file)              # nothing else of GitHub, and never the app's own repository
        self.calls.append((method, path, json))
        planned = self.answers[method].pop(0) if path == file and self.answers[method] else None
        if planned is not None and not callable(planned):
            if isinstance(planned, Exception):
                raise planned
            return planned
        answer = self._answer(method, path == file, json)
        if planned is None:
            return answer
        if isinstance(done := planned(answer), Exception):   # it happened, but the answer got lost
            raise done
        return done

    def _answer(self, method, is_file, body):
        with self.lock:
            if not is_file:
                return Answer(200, {"full_name": REPO, "private": self.private})
            now = self.versions[-1] if self.versions else None
            if method == "GET":
                return Answer(404, {}) if now is None else Answer(200, {
                    "type": "file", "encoding": "base64", "sha": L._version(now), "content": base64.encodebytes(now).decode()})
            if body.get("sha") != (L._version(now) if now is not None else None):
                return Answer(409 if "sha" in body else 422, {"message": "does not match"})
            self.versions.append(base64.b64decode(body["content"]))
            return Answer(200 if now is not None else 201, {"content": {"sha": L._version(self.versions[-1])}, "commit": {"sha": "c"}})


def new_ledger() -> L.Ledger:
    """The record as a freshly started process opens it: it knows nothing but the settings."""
    return L.Ledger(L.GitHubFile(REPO, TOKEN), pause=lambda s: None)


@pytest.fixture
def provider(monkeypatch) -> Provider:
    p = Provider()
    p.github = GitHub()

    def send(method):
        return lambda url, **k: (p.github if url.startswith(L.GITHUB) else p)(method, url, **k)
    monkeypatch.setattr(requests, "get", send("GET"))
    monkeypatch.setattr(requests, "post", send("POST"))
    monkeypatch.setattr(requests, "put", send("PUT"))

    def no_network(*a, **k):
        raise AssertionError("a test tried to use the network")
    monkeypatch.setattr(requests.Session, "request", no_network)
    return p


class Clock:
    def __init__(self):
        self.now = NOW

    def __call__(self):
        return self.now


@pytest.fixture
def desk(provider) -> W.BookingDesk:
    return new_desk()


def new_desk(guard=lambda: None, now=NOW) -> W.BookingDesk:
    """Everything a process holds, made anew: what a restarted app starts with."""
    clock = Clock()
    clock.now = now
    return W.BookingDesk(C.ManageBetCodes(KEY), guard, new_ledger(), clock)


def _review(desk, *rows) -> W.Review:
    rows = rows or (EPL, NBA)
    done = desk.prepare([r["key"] for r in rows], _pool(*rows), BOOK)
    assert done.problems == () and done.review
    return done.review


def _yes(review, **k) -> W.Confirmation:
    return W.Confirmation(review.id, accepts_cost=True, **k)


# ---------------------------------------------------------------- who may use it
AUTH = {"redirect_uri": "https://app.example/oauth2callback", "cookie_secret": "x" * 40, "client_id": "id-1",
        "client_secret": "s", "server_metadata_url": O.GOOGLE_METADATA}
IDENTITY = {"is_logged_in": True, "iss": "https://accounts.google.com", "aud": "id-1", "email": OWNER, "email_verified": True}


class _User(dict):
    def to_dict(self):
        return dict(self)


def _session(monkeypatch, secrets=None, who=None):
    monkeypatch.setattr(O.st, "secrets", {O.OWNER_SECRET: OWNER, "auth": AUTH} if secrets is None else secrets)
    monkeypatch.setattr(O.st, "user", _User(IDENTITY if who is None else who))
    return O.check()


def test_the_verified_owner_is_let_in(monkeypatch):
    who = _session(monkeypatch)
    assert who.ok and who.email == OWNER
    O.require()
    assert _session(monkeypatch, who={**IDENTITY, "email": " Owner@Example.COM "}).ok      # capitals don't matter
    assert _session(monkeypatch, who={**IDENTITY, "iss": "accounts.google.com"}).ok


@pytest.mark.parametrize(("change", "state"), [
    ({"is_logged_in": False}, O.SIGNED_OUT), ({"is_logged_in": "true"}, O.SIGNED_OUT),
    ({"email": "someone@example.com"}, O.NOT_OWNER), ({"email": f"x{OWNER}"}, O.NOT_OWNER),
    ({"email_verified": False}, O.UNVERIFIED), ({"email_verified": None}, O.UNVERIFIED),
    ({"email_verified": "true"}, O.UNVERIFIED), ({"email": ""}, O.UNVERIFIED), ({"email": None}, O.UNVERIFIED),
    ({"iss": "https://evil.example"}, O.NOT_OWNER), ({"iss": None}, O.NOT_OWNER), ({"aud": "another-app"}, O.NOT_OWNER)])
def test_everyone_else_is_refused(monkeypatch, change, state):
    who = _session(monkeypatch, who={**IDENTITY, **change})
    assert (who.state, who.ok, who.email) == (state, False, None)
    assert OWNER not in who.message                                       # the owner's address is not given away
    with pytest.raises(O.NotOwner):
        O.require()


def test_nobody_is_signed_in_without_an_identity(monkeypatch):
    assert _session(monkeypatch, who={}).state == O.SIGNED_OUT

    class Broken:
        def to_dict(self):
            raise RuntimeError("no session")
    monkeypatch.setattr(O.st, "user", Broken())
    assert O.check().state == O.SIGNED_OUT


@pytest.mark.parametrize("secrets", [
    {}, {"auth": AUTH}, {O.OWNER_SECRET: "", "auth": AUTH}, {O.OWNER_SECRET: "  ", "auth": AUTH},
    {O.OWNER_SECRET: "not an address", "auth": AUTH}, {O.OWNER_SECRET: f"{OWNER}, b@example.com", "auth": AUTH},
    {O.OWNER_SECRET: ["a@example.com"], "auth": AUTH}, {O.OWNER_SECRET: OWNER}, {O.OWNER_SECRET: OWNER, "auth": "yes"},
    *({O.OWNER_SECRET: OWNER, "auth": {k: v for k, v in AUTH.items() if k != gone}} for gone in AUTH),
    {O.OWNER_SECRET: OWNER, "auth": {**AUTH, "server_metadata_url": "https://login.example/.well-known/openid-configuration"}},
    {O.OWNER_SECRET: OWNER, "auth": {**AUTH, "redirect_uri": "https://app.example/"}},
    {O.OWNER_SECRET: OWNER, "auth": {**AUTH, "cookie_secret": "short"}}])
def test_a_missing_or_wrong_setting_closes_the_door_even_for_the_owner(monkeypatch, secrets):
    who = _session(monkeypatch, secrets)
    assert who.state == O.NOT_CONFIGURED and not who.ok
    assert OWNER not in who.message and AUTH["cookie_secret"] not in who.message


def test_unreadable_secrets_or_a_missing_package_close_the_door(monkeypatch):
    class Broken:
        def get(self, *_):
            raise FileNotFoundError("no secrets")
    assert _session(monkeypatch, Broken()).state == O.NOT_CONFIGURED
    monkeypatch.setattr(O.importlib.util, "find_spec", lambda name: None)
    assert "Authlib" in _session(monkeypatch).message


def test_the_passwords_do_not_open_it(monkeypatch):
    """The Personal / Pro password system knows nothing of the owner, and the owner check nothing of the passwords."""
    from nba_edge import access
    monkeypatch.setenv("NBA_EDGE_APP_PASSWORD", "personal")
    monkeypatch.setattr(access.st, "session_state", {access.ROLE_KEY: access.PERSONAL, "_gate_ok": True})
    assert not _session(monkeypatch, who={"is_logged_in": False}).ok
    src = (ROOT / "nba_edge/booking/owner.py").read_text(encoding="utf-8")
    assert "session_state" not in src and "import access" not in src and "query_params" not in src
    assert "booking" not in (ROOT / "nba_edge/access.py").read_text(encoding="utf-8").lower()


def test_every_step_asks_who_it_is_and_nothing_is_sent_for_others(provider):
    def nobody():
        raise O.NotOwner("no")
    review = _review(new_desk())
    provider.calls.clear()
    provider.github.calls.clear()
    closed = new_desk(nobody)
    lost = L.Record(review.fingerprint, 1, BOOK, ("a",), "3.61", NOW, "n", L.UNKNOWN, operation_id="op_1")
    for step in (lambda: closed.prepare([EPL["key"]], _pool(EPL), BOOK), lambda: closed.check_bookmaker(BOOK),
                 lambda: closed.generate(review, _yes(review), review.fingerprint), lambda: closed.look_up(lost),
                 lambda: closed.clear(lost, True)):
        with pytest.raises(O.NotOwner):
            step()
    assert provider.calls == [] and provider.github.calls == []


def test_an_owner_who_signs_out_half_way_gets_no_code(provider):
    asked = []

    def guard():
        asked.append(1)
        if len(asked) > limit:
            raise O.NotOwner("signed out")
    limit = 99
    desk = new_desk(guard)
    review = _review(desk)
    asked.clear()
    limit = 2                                          # let the start and the last check through, not the request itself
    with pytest.raises(O.NotOwner):
        desk.generate(review, _yes(review), review.fingerprint)
    assert "/book" not in provider.paths() and desk.ledger.records() == []


# ---------------------------------------------------------------- the key
@pytest.mark.parametrize("key", ["", "   ", None, "short", "has a space in it", "line\nbreak-in-the-key", "ключ-ключ-ключ", 12345678])
def test_a_missing_or_unreadable_key_makes_no_client(provider, key):
    with pytest.raises(ValueError) as e:
        C.ManageBetCodes(key)
    assert not key or str(key).strip() == "" or str(key) not in str(e.value)
    assert provider.calls == []


def test_the_key_goes_only_into_the_header_and_never_into_a_text(provider, desk, capsys, caplog):
    review = _review(desk)
    desk.generate(review, _yes(review), review.fingerprint)
    for method, path, body, headers in provider.calls:
        assert KEY not in json.dumps(body) and KEY not in path
        assert headers.get("X-API-Key") == (None if path == "/bookmakers" else KEY)
    assert KEY not in repr(desk.client) + str(desk.client) + repr(desk.ledger.records())
    with pytest.raises(TypeError):
        pickle.dumps(desk.client)
    for problem in (_refusal(401, "invalid_key"), _refusal(500, f"x{KEY}"), requests.ConnectionError(f"header {KEY}"), Answer(200)):
        provider.answers["/resolve"] = problem
        with pytest.raises(C.ApiError) as e:
            desk.client.resolve(BOOK, [])
        assert KEY not in str(e.value) + repr(e.value) and e.value.__cause__ is None and "raw provider text" not in str(e.value)
    out = capsys.readouterr()
    assert KEY not in out.out + out.err + caplog.text


def test_no_key_or_address_is_written_in_the_code():
    import re
    for path in [*sorted((ROOT / "nba_edge/booking").glob("*.py")), ROOT / "app_pages/booking_codes.py", ROOT / "docs/BOOKING_CODES.md"]:
        src = path.read_text(encoding="utf-8")
        assert not re.search(r"mbc_live_\w{8,}|GOCSPX-\w+|\d{6,}-\w+\.apps\.googleusercontent", src), path
        assert not re.search(r"[\w.]+@(gmail|yahoo|outlook)\.", src), path
        assert not re.search(r"\bprint\(", src) and "logging" not in src, path


# ---------------------------------------------------------------- the picks
def test_the_picks_of_the_pool_are_used_as_they_are(desk, provider):
    pool = _pool(EPL, NBA)
    before = pool.copy(deep=True)
    review = _review(desk)
    done = desk.prepare([EPL["key"], NBA["key"]], pool, BOOK)
    pd.testing.assert_frame_equal(pool, before)
    assert [x.leg.key for x in done.review.lines] == [EPL["key"], NBA["key"]] == [x.leg.key for x in review.lines]
    first, second = provider.sent("/resolve")[0]["picks"]
    assert first == {"event_id": "ev-Arsenal", "home_team": "Arsenal", "away_team": "Everton", "league": "The League",
                     "kickoff": "2030-01-05T20:00:00Z", "key": "football:full:goals:total:any", "outcome": "over", "line": "2.5"}
    assert (second["key"], second["outcome"], "line" in second) == ("basketball:full_incl_ot:points:result_2way:any", "home", False)
    assert second["home_team"] == "Boston Celtics"                        # stored as "Away @ Home"
    football, basketball = provider.sent("/events/search")[:2]
    assert football == {"bookmaker": BOOK, "sport": "football", "include_markets": False, "include_unbookable": False,
                        "detail": "agent", "queries": [{"q": "Arsenal vs Everton", "from": "2030-01-04", "to": "2030-01-06",
                                                        "limit": 10}]}
    assert basketball["sport"] == "basketball"
    assert "/book" not in provider.paths()


@pytest.mark.parametrize(("side", "market"), [
    ("home", ("result_3way", "home", None)), ("draw", ("result_3way", "draw", None)), ("away", ("result_3way", "away", None)),
    ("dc1x", ("double_chance", "1X", None)), ("dc12", ("double_chance", "12", None)), ("dcx2", ("double_chance", "X2", None)),
    ("o05", ("total", "over", "0.5")), ("o15", ("total", "over", "1.5")), ("o25", ("total", "over", "2.5")),
    ("u35", ("total", "under", "3.5")), ("u45", ("total", "under", "4.5")), ("u55", ("total", "under", "5.5")),
    ("btts", ("btts", "yes", None))])
def test_every_football_market_of_the_pool_has_its_own_provider_market(side, market):
    [leg], problems = W.legs_from_pool(["epl:2:x"], _pool({**EPL, "key": "epl:2:x", "side": side}), NOW)
    assert not problems
    assert (leg.market_key, leg.outcome, leg.line) == (f"football:full:goals:{market[0]}:any", *market[1:])


def test_half_time_and_college_markets():
    half = _row("epl:2:h1o05", "Soccer", "Arsenal vs Everton", "Over 0.5 first half", "h1o05")
    points = _row("ncaab:7:points", "NCAAB", "Duke Blue Devils @ Kansas Jayhawks", "Under 141.5 points", "under141.5")
    legs, problems = W.legs_from_pool([half["key"], points["key"]], _pool(half, points), NOW)
    assert not problems
    assert [(x.market_key, x.outcome, x.line) for x in legs] == [
        ("football:h1:goals:total:any", "over", "0.5"), ("basketball:full_incl_ot:points:total:any", "under", "141.5")]
    assert legs[1].names[0] == ("Kansas Jayhawks", "Duke Blue Devils")


def test_every_side_the_mixed_slip_knows_is_covered():
    from nba_edge import mixed_slip as M
    assert {s for sport, s in W.MARKETS if sport == "Soccer"} == set(M.SOCCER_MARKETS)
    assert {s for sport, s in W.MARKETS if sport == "NBA"} == set(M.NBA_MARKETS)


@pytest.mark.parametrize(("row", "words"), [
    (NHL, "football, NBA and college"), ({**EPL, "side": "cs10"}, "can't be booked"), ({**EPL, "t": pd.NaT}, "kick-off time"),
    ({**EPL, "t": pd.Timestamp("2030-01-05T11:00:00Z")}, "has started"), ({**EPL, "prob": float("nan")}, "incomplete"),
    ({**EPL, "side": None}, "incomplete"),
    (_row("atp:9:pick", "Tennis", "Ann Example vs Bea Sample", "Ann Example to win", "home"), "football, NBA and college")])
def test_a_pick_that_cannot_be_used_stops_the_slip_before_any_call(desk, provider, row, words):
    done = desk.prepare([row["key"], NBA["key"]], _pool(row, NBA), BOOK)
    assert done.review is None and [p.key for p in done.problems] == [row["key"]]
    assert words in done.problems[0].message
    assert provider.calls == []


def test_two_picks_from_one_match_a_gone_pick_and_too_many(desk, provider):
    other = {**EPL, "key": "epl:2:btts", "side": "btts"}
    assert len(desk.prepare([EPL["key"], other["key"]], _pool(EPL, other), BOOK).problems) == 2
    assert "off the app's list" in desk.prepare(["epl:99:o25"], _pool(EPL), BOOK).problems[0].message
    many = [_row(f"epl:{i}:o25", "Soccer", f"Home {i} vs Away {i}", "Over 2.5", "o25") for i in range(21)]
    assert "20 picks at most" in desk.prepare([r["key"] for r in many], _pool(*many), BOOK).problems[0].message
    empty = desk.prepare([], _pool(EPL), BOOK)
    assert empty.review is None and provider.calls == []


# ---------------------------------------------------------------- the bookmaker's fixtures
def _events(provider, *changes):
    """Every search finds these events, each the right one with some changes."""
    provider.answers["/events/search"] = lambda body: Answer(200, {"results": [
        {"query": q["q"], "has_more": False, "events": [provider.event(q, **c) for c in changes]} for q in body["queries"]]})


@pytest.mark.parametrize(("changes", "words"), [
    ([], "can't find this match"),
    ([{"event_id": "a"}, {"event_id": "b"}], "Ambiguous: the bookmaker lists this match 2 times"),
    ([{"confidence": "fuzzy"}], "similar names"), ([{"confidence": "swapped"}], "similar names"),
    ([{"confidence": None}], "similar names"),
    ([{"kickoff": "2030-01-05T21:00:00Z"}], "another time"), ([{"kickoff": "2030-01-05T20:00:00"}], "another time"),
    ([{"kickoff": "soon"}], "another time"), ([{"live": True}], "Ambiguous"),
    ([{"bookable": False}], "can't take this pick"), ([{"bookable": "yes"}], "can't take this pick"),
    ([{"home": "Everton", "away": "Arsenal"}], "the other way round"),
    ([{"home": "Alpha", "away": "Beta"}], "similar names"),
    ([{"league": "Premier League Women"}], "Ambiguous"), ([{"home": "Arsenal U21"}], "Ambiguous"),
    ([{"home": "Arsenal (W)"}], "Ambiguous"), ([{"league": "Cyber League"}], "Ambiguous"),
    ([{"event_id": None}], "another time")])
def test_a_fixture_that_is_not_certain_is_refused(desk, provider, changes, words):
    _events(provider, *changes)
    done = desk.prepare([EPL["key"]], _pool(EPL), BOOK)
    assert done.review is None and len(done.problems) == 1
    assert words in done.problems[0].message
    assert "/resolve" not in provider.paths() and "/book" not in provider.paths()


def test_the_same_event_twice_is_one_event_and_more_pages_are_ambiguous(desk, provider):
    _events(provider, {}, {})
    assert desk.prepare([EPL["key"]], _pool(EPL), BOOK).review
    provider.answers["/events/search"] = lambda body: Answer(200, {"results": [
        {"query": "x", "has_more": True, "events": [provider.event(body["queries"][0])]}]})
    assert "too many matches" in desk.prepare([EPL["key"]], _pool(EPL), BOOK).problems[0].message


def test_one_unclear_fixture_stops_the_whole_slip(desk, provider):
    normal = provider.search

    def answer(body):
        data = normal(body)
        if body["sport"] == "basketball":
            data["results"][0]["events"] = []
        return Answer(200, data)
    provider.answers["/events/search"] = answer
    done = desk.prepare([EPL["key"], NBA["key"]], _pool(EPL, NBA), BOOK)
    assert done.review is None and [p.key for p in done.problems] == [NBA["key"]]
    assert "/resolve" not in provider.paths()


def test_the_second_spelling_is_tried_only_for_a_match_that_was_not_found(desk, provider):
    man = _row("epl:5:o25", "Soccer", "Manchester United vs Everton", "Over 2.5", "o25")
    normal = provider.search

    def answer(body):
        data = normal(body)
        for q, result in zip(body["queries"], data["results"]):
            if q["q"].startswith("Manchester"):
                result["events"] = []
        return Answer(200, data)
    provider.answers["/events/search"] = answer
    assert desk.prepare([man["key"]], _pool(man), BOOK).review.lines[0].home == "Man Utd"
    assert [b["queries"][0]["q"] for b in provider.sent("/events/search")] == ["Manchester United vs Everton", "Man Utd vs Everton"]
    provider.calls.clear()
    _events(provider, {"event_id": "a"}, {"event_id": "b"})
    assert "2 times" in desk.prepare([man["key"]], _pool(man), BOOK).problems[0].message
    assert len(provider.sent("/events/search")) == 1                      # an ambiguous match is not asked for again


@pytest.mark.parametrize("body", [{"results": []}, {"results": None}, {"other": 1}, {"results": [{}, {}]}])
def test_an_unexpected_search_answer_is_refused(desk, provider, body):
    provider.answers["/events/search"] = Answer(200, body)
    with pytest.raises(C.ApiError):
        desk.prepare([EPL["key"]], _pool(EPL), BOOK)


# ---------------------------------------------------------------- the provider's plan
@pytest.mark.parametrize(("change", "words"), [
    ({"status": "ambiguous"}, "more than one possible match"), ({"status": "not_found"}, "can't find this pick"),
    ({"status": "market_missing"}, "not this market"), ({"status": "odds_changed"}, "odds have changed"),
    ({"status": "not_bookable"}, "can't take this pick"), ({"status": "something new"}, "can't be read"),
    ({"status": None}, "can't be read"), ({"status": ["resolved"]}, "can't be read"), ({"confidence": "fuzzy"}, "Ambiguous"), ({"confidence": None}, "Ambiguous"),
    ({"event": {"id": "another", "home": "Arsenal", "away": "Everton"}}, "another fixture"), ({"event": None}, "another fixture"),
    ({"event": {"id": "ev-Arsenal", "home": "Everton", "away": "Arsenal"}}, "another fixture"),
    ({"market": {"key": "football:h1:goals:total:any", "line": "2.5"}}, "another market"),
    ({"market": {"key": "football:full:goals:total:any", "line": "3.5"}}, "another market"),
    ({"market": {"key": "football:full:goals:total:any", "line": None}}, "another market"),
    ({"outcome": {"canonical": "under", "odds": "1.90"}}, "another market"), ({"bookable": False}, "can't take this pick"),
    ({"outcome": {"canonical": "over", "odds": None}}, "no usable odds"), ({"outcome": {"canonical": "over", "odds": "1.00"}}, "no usable odds"),
    ({"outcome": {"canonical": "over", "odds": "NaN"}}, "no usable odds")])
def test_a_pick_that_did_not_resolve_exactly_is_refused(desk, provider, change, words):
    provider.answers["/resolve"] = lambda body: Answer(200, provider.resolve(body, **change))
    done = desk.prepare([EPL["key"]], _pool(EPL), BOOK)
    assert done.review is None and words in done.problems[0].message
    assert "/book" not in provider.paths()


@pytest.mark.parametrize("change", [
    {"plan_id": None}, {"plan_id": ""}, {"plan_id": 5}, {"status": "partial"}, {"expires_at": None}, {"expires_at": "2030-01-05T12:10:00"},
    {"bookmaker": {"key": "onexbet"}}, {"bookmaker": None}, {"picks": []}, {"picks": None}, {"picks": [{"index": [0]}]},
    {"picks": [{"index": "0"}]}, {"picks": [{"index": 1}]}, {"picks": ["resolved"]}])
def test_an_unexpected_plan_is_refused(desk, provider, change):
    provider.answers["/resolve"] = lambda body: Answer(200, {**provider.resolve(body), **change})
    with pytest.raises(C.ApiError):
        desk.prepare([EPL["key"]], _pool(EPL), BOOK)


def test_the_review_shows_what_the_bookmaker_has(desk, provider):
    provider.odds = {"ev-Arsenal": "1.85", "ev-Boston Celtics": 1.5}
    review = _review(desk)
    assert [(x.home, x.away, x.odds) for x in review.lines] == [
        ("Arsenal", "Everton", Decimal("1.85")), ("Boston Celtics", "New York Knicks", Decimal("1.5"))]
    assert review.combined_odds == Decimal("2.77")                        # 2.775, never rounded up
    assert review.plan_id not in review.id and review.expires_at == pd.Timestamp("2030-01-05T12:10:00Z")


def test_the_bookmaker_must_be_offered_and_listed(desk, provider):
    with pytest.raises(C.ApiError, match="not offered"):
        desk.prepare([EPL["key"]], _pool(EPL), "sportybet")
    assert provider.calls == []
    for flag in W.NEEDS:
        listed = provider.bookmakers(None)
        listed["bookmakers"][1][flag] = False
        provider.answers["/bookmakers"] = Answer(200, listed)
        with pytest.raises(C.ApiError, match="does not list 1xBet Ghana"):
            desk.prepare([EPL["key"]], _pool(EPL), BOOK)
    provider.answers["/bookmakers"] = Answer(200, {"bookmakers": []})
    with pytest.raises(C.ApiError, match="does not list"):
        desk.prepare([EPL["key"]], _pool(EPL), BOOK)
    assert set(provider.paths()) == {"/bookmakers"}


# ---------------------------------------------------------------- the confirmation
def test_no_code_without_the_owners_explicit_yes(desk, provider):
    review = _review(desk)
    provider.calls.clear()
    for said in (None, W.Confirmation(review.id, accepts_cost=False), W.Confirmation("another", accepts_cost=True),
                 W.Confirmation(review.id, accepts_cost=1), W.Confirmation(review.id, accepts_cost="yes")):
        with pytest.raises(W.ConfirmationRequired):
            desk.generate(review, said, review.fingerprint)
    assert provider.calls == [] and desk.ledger.records() == []


def test_a_confirmed_slip_asks_once_strictly_and_shows_the_code(desk, provider):
    review = _review(desk)
    provider.calls.clear()
    done = desk.generate(review, _yes(review), review.fingerprint)
    assert (done.status, done.code, done.verified, done.credits, done.total_odds, done.warnings) == (
        L.CREATED, "TEST5", True, 2, "3.61", ())
    assert provider.paths() == ["/resolve", "/book"]                      # one last look, then one request
    assert provider.sent("/book") == [{"bookmaker": BOOK, "plan_id": "plan_2", "strict": True, "accept_odds_change": False}]
    again = provider.sent("/resolve")[0]
    assert again["strict"] is True and again["accept_odds_change"] is False
    assert [p["odds"] for p in again["picks"]] == ["1.90", "1.90"]         # the odds the owner saw
    assert provider.calls[-1][3]["Idempotency-Key"] == f"nba-edge-{review.fingerprint}-1"      # of the picks, not the check


def test_changed_picks_an_old_check_and_a_started_match_are_refused(desk, provider):
    review = _review(desk)
    provider.calls.clear()
    with pytest.raises(W.ReviewOutdated, match="picks have changed"):
        desk.generate(review, _yes(review), W.fingerprint(BOOK, [(EPL["key"], "o25")]))
    switched = W.fingerprint(BOOK, [(EPL["key"], "o25"), (NBA["key"], "away")])        # the NBA pick moved to the other team
    with pytest.raises(W.ReviewOutdated, match="picks have changed"):
        desk.generate(review, _yes(review), switched)
    desk.now.now = NOW + timedelta(minutes=9, seconds=5)
    with pytest.raises(W.ReviewOutdated, match="10 minutes"):
        desk.generate(review, _yes(review), review.fingerprint)
    provider.expires = "2030-01-05T23:00:00Z"
    desk.now.now = NOW
    late = _review(desk)
    provider.calls.clear()
    desk.now.now = datetime(2030, 1, 5, 20, 0, tzinfo=UTC)
    with pytest.raises(W.ReviewOutdated, match="has started"):
        desk.generate(late, _yes(late), late.fingerprint)
    assert provider.calls == []


# ---------------------------------------------------------------- changed odds
@pytest.mark.parametrize("odds", ["1.91", "1.89", "2.40"])
def test_any_change_of_the_odds_after_the_review_stops_the_code(desk, provider, odds):
    review = _review(desk)
    provider.odds["ev-Arsenal"] = odds                                    # even a move the provider would tolerate
    with pytest.raises(W.ReviewOutdated, match="odds have changed"):
        desk.generate(review, _yes(review), review.fingerprint)
    assert "/book" not in provider.paths() and desk.ledger.records() == []


def test_the_provider_refusing_changed_odds_is_a_plain_no(desk, provider):
    review = _review(desk)
    provider.answers["/resolve"] = lambda body: Answer(200, provider.resolve(body, status="odds_changed"))
    with pytest.raises(W.ReviewOutdated, match="odds have changed"):
        desk.generate(review, _yes(review), review.fingerprint)
    assert "/book" not in provider.paths()
    provider.answers.clear()
    provider.answers["/book"] = _refusal(422, "odds_changed")
    done = desk.generate(review, _yes(review), review.fingerprint)
    assert (done.status, done.code, done.request_id) == (L.FAILED, "", "req_9") and "odds have changed" in done.message


def test_a_moved_kick_off_stops_the_code(desk, provider):
    review = _review(desk)
    provider.answers["/resolve"] = lambda body: Answer(200, provider.resolve(body, event={
        "id": "ev-Arsenal", "home": "Arsenal", "away": "Everton", "kickoff": "2030-01-05T21:30:00Z"}))
    with pytest.raises(W.ReviewOutdated):
        desk.generate(review, _yes(review), review.fingerprint)
    assert "/book" not in provider.paths()


# ---------------------------------------------------------------- API errors
@pytest.mark.parametrize(("status", "code", "words"), [
    (401, "invalid_key", "did not accept the API key"), (403, "free_trial_exhausted", "free data trial"),
    (403, "api_terms_not_accepted", "API terms"), (429, "rate_limited", "Wait a minute"),
    (429, "api_quota_exhausted", "not enough"), (502, "bookmaker_unavailable", "did not answer"),
    (500, "never_heard_of", "never_heard_of"), (503, "<b>x</b>", "HTTP 503")])
def test_errors_while_checking_are_clear_and_not_retried(desk, provider, status, code, words):
    provider.answers["/events/search"] = _refusal(status, code)
    with pytest.raises(C.ApiError) as e:
        desk.prepare([EPL["key"]], _pool(EPL), BOOK)
    assert words in str(e.value) and "raw provider text" not in str(e.value) and "<b>" not in str(e.value)
    assert provider.paths() == ["/bookmakers", "/events/search"]


@pytest.mark.parametrize("problem", [requests.Timeout("x"), requests.ConnectionError("x"), Answer(200), Answer(200, []), Answer(302, {})])
def test_no_answer_while_checking_spends_nothing_and_is_not_retried(desk, provider, problem):
    provider.answers["/resolve"] = problem
    with pytest.raises(C.ApiError):
        desk.prepare([EPL["key"]], _pool(EPL), BOOK)
    assert provider.paths().count("/resolve") == 1 and "/book" not in provider.paths()


@pytest.mark.parametrize(("status", "code"), [(400, "invalid_request"), (401, "invalid_key"), (403, "plan_required"),
                                              (409, "plan_expired"), (422, "games_not_bookable"), (422, "book_failed"),
                                              (429, "api_quota_exhausted"), (429, "rate_limited")])
def test_a_refused_request_makes_no_code_and_is_not_retried(desk, provider, status, code):
    review = _review(desk)
    provider.answers["/book"] = _refusal(status, code)
    done = desk.generate(review, _yes(review), review.fingerprint)
    assert (done.status, done.code) == (L.FAILED, "") and provider.paths().count("/book") == 1
    with pytest.raises(L.AlreadyRequested):                               # the same tick is not good for a second request
        desk.generate(review, _yes(review), review.fingerprint)
    assert provider.paths().count("/book") == 1
    provider.answers.clear()                                              # nothing was charged, so a new yes is enough
    again = desk.generate(review, _yes(review, after_attempt=1), review.fingerprint)
    assert (again.status, again.attempt) == (L.CREATED, 2)


# ---------------------------------------------------------------- an unknown outcome is never repeated
LOST = [requests.ReadTimeout("x"), requests.ConnectTimeout("x"), requests.ConnectionError("x"),
        requests.exceptions.ChunkedEncodingError("x"), _refusal(504, "timeout"),
        _refusal(504, "outcome_unknown", operation_id="op_7"), _refusal(502, "bookmaker_unavailable"),
        _refusal(500, "internal_error"), _refusal(409, "idempotency_conflict"), _refusal(408, ""), Answer(504), Answer(302, {}),
        Answer(200), Answer(201, {}), Answer(201, {"success": True}), Answer(201, {"success": True, "code": " "}),
        Answer(201, {"success": False, "code": "TEST5"}), Answer(201, {"success": True, "code": KEY})]


@pytest.mark.parametrize("problem", LOST)
def test_a_lost_answer_is_unknown_and_never_sent_again(desk, provider, problem):
    review = _review(desk)
    provider.answers["/book"] = problem
    done = desk.generate(review, _yes(review), review.fingerprint)
    assert (done.status, done.code) == (L.UNKNOWN, "") and "may or may not have been created" in done.message
    provider.answers.clear()
    for later in (desk, new_desk(), new_desk(now=NOW + timedelta(minutes=5))):       # this process, and restarted ones
        fresh = _review(later)                                            # a new check has a new plan
        for said in (_yes(fresh), _yes(fresh, after_attempt=1), _yes(fresh, after_attempt=1, another=True)):
            with pytest.raises(L.UnresolvedRequest):
                later.generate(fresh, said, fresh.fingerprint)
    assert provider.paths().count("/book") == 1


def test_the_code_has_no_retry_of_a_paid_request():
    import ast
    for name in ("client.py", "workflow.py"):
        src = (ROOT / "nba_edge/booking" / name).read_text(encoding="utf-8")
        assert not any(isinstance(n, ast.While) for n in ast.walk(ast.parse(src)))
        assert not [x for x in ("Retry(", "HTTPAdapter", "sleep", "Force-Fresh") if x in src]
    src = (ROOT / "nba_edge/booking/workflow.py").read_text(encoding="utf-8")
    assert src.count("client.book(") == 1 and src.index("ledger.claim(") < src.index("client.book(")
    ledger = (ROOT / "nba_edge/booking/ledger.py").read_text(encoding="utf-8")
    assert "client" not in ledger and "managebetcodes" not in ledger      # the part that tries again can't reach the provider


# ---------------------------------------------------------------- what the finished code says
@pytest.mark.parametrize(("change", "verified", "words"), [
    ({"verified": False}, False, None), ({"verified": None}, None, None), ({"verified": "true"}, None, None),
    ({"total_odds": "3.20"}, True, "not the 3.61 you confirmed"), ({"failures": [{"index": 0}]}, True, "not in the code"),
    ({"picks": [{}]}, True, "same number of picks"), ({"bookmaker": {"key": "onexbet"}}, True, "did not confirm the bookmaker"),
    ({"code": "<img src=x>"}, True, "does not look like")])
def test_a_code_that_does_not_fit_the_review_comes_with_a_warning(desk, provider, change, verified, words):
    review = _review(desk)
    provider.answers["/book"] = lambda body: Answer(201, provider.book(body, **change))
    done = desk.generate(review, _yes(review), review.fingerprint)
    assert (done.status, done.verified) == (L.CREATED, verified)          # the credits are spent: the code is always shown
    assert (words is None and done.warnings == ()) or words in " ".join(done.warnings)


# ---------------------------------------------------------------- what the feature can never do
def test_no_bookmaker_login_and_no_way_to_bet():
    """Beside tests/test_no_bet_placement.py, which reads all of the app: this feature's own surface."""
    public = {n for n in dir(C.ManageBetCodes) if not n.startswith("_")}
    assert public == {"bookmakers", "search", "resolve", "book", "operation", "operations"}
    assert {n for n in dir(W.BookingDesk) if not n.startswith("_")} == {"check_bookmaker", "prepare", "generate", "look_up", "clear"}
    import ast
    import re
    for path in [*sorted((ROOT / "nba_edge/booking").glob("*.py")), ROOT / "app_pages/booking_codes.py"]:
        src = path.read_text(encoding="utf-8")
        names = {n.id for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Name)} | \
                {n.attr for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Attribute)}
        assert not [n for n in names if re.search(r"password|stake|deposit|wallet|balance|withdraw", n, re.IGNORECASE)], path
        hosts = set(re.findall(r"https?://([\w.-]+)", src))
        assert hosts <= {"api.managebetcodes.app", "managebetcodes.app", "accounts.google.com", "api.github.com"}, path


def test_nothing_is_predicted_and_the_apps_data_is_not_touched():
    import ast
    for path in [*sorted((ROOT / "nba_edge/booking").glob("*.py")), ROOT / "app_pages/booking_codes.py"]:
        src = path.read_text(encoding="utf-8")
        modules = {f"{n.module}.{a.name}" for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ImportFrom) for a in n.names}
        assert not [m for m in modules if any(x in m for x in (".ml", ".models", "storage", "mixed_slip_store", "predict", ".db"))]
        for word in ("save_slip", "write_json", "INSERT", "UPDATE ", "open(", "to_csv"):
            assert word not in src, (path, word)
