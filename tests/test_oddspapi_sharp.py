"""Pinnacle closing lines from OddsPapi (free plan) and CLV against them. No network: a fake HTTP session."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import pytest

from nba_edge.db import get_connection
from nba_edge.markets import oddspapi, sharp

KEY = "test-key-123"

MARKETS = [
    {"marketId": 2001, "marketName": "Winner (incl. overtime)", "sportId": 11, "playerProp": False,
     "period": "fulltime", "marketType": "12", "handicap": 0,
     "outcomes": [{"outcomeId": 2001, "outcomeName": "1"}, {"outcomeId": 2002, "outcomeName": "2"}]},
    {"marketId": 2010, "marketName": "Handicap (incl. overtime)", "sportId": 11, "playerProp": False,
     "period": "fulltime", "marketType": "handicap", "handicap": 5.5,
     "outcomes": [{"outcomeId": 2010, "outcomeName": "1"}, {"outcomeId": 2011, "outcomeName": "2"}]},
    {"marketId": 2020, "marketName": "Over Under (incl. overtime)", "sportId": 11, "playerProp": False,
     "period": "fulltime", "marketType": "overunder", "handicap": 220.5,
     "outcomes": [{"outcomeId": 2020, "outcomeName": "Over"}, {"outcomeId": 2021, "outcomeName": "Under"}]},
    {"marketId": 2030, "marketName": "1st Quarter Winner", "sportId": 11, "playerProp": False,
     "period": "q1", "marketType": "12", "handicap": 0,
     "outcomes": [{"outcomeId": 2030, "outcomeName": "1"}, {"outcomeId": 2031, "outcomeName": "2"}]},
    {"marketId": 101, "marketName": "Full Time Result", "sportId": 10, "playerProp": False, "period": "fulltime",
     "marketType": "1x2", "handicap": 0,
     "outcomes": [{"outcomeId": 101, "outcomeName": "1"}, {"outcomeId": 102, "outcomeName": "X"},
                  {"outcomeId": 103, "outcomeName": "2"}]},
]

FIXTURE = {"fixtureId": "id1100", "tournamentId": 132, "statusId": 2, "startTime": "2026-12-10T00:00:00.000Z",
           "trueStartTime": "2026-12-10T00:04:00.000Z",
           "participant1Name": "Boston Celtics", "participant2Name": "Detroit Pistons"}   # Boston listed first (away)


def _p(price, at, active=True):
    return {"createdAt": at, "price": price, "active": active, "limit": 1000}


HIST = {"fixtureId": "id1100", "bookmakers": {"pinnacle": {"markets": {
    "2001": {"outcomes": {
        "2001": {"players": {"0": [_p(2.20, "2026-12-09T23:58:00+00:00"), _p(2.10, "2026-12-09T20:00:00+00:00"),
                                   _p(3.50, "2026-12-10T00:30:00+00:00")]}},     # in-play: ignored
        "2002": {"players": {"0": [_p(1.72, "2026-12-09T23:58:00+00:00"), _p(1.80, "2026-12-09T20:00:00+00:00")]}}}},
    "2010": {"outcomes": {                                                          # Boston +5.5 -> DET -5.5
        "2010": {"players": {"0": [_p(1.95, "2026-12-09T23:50:00+00:00")]}},
        "2011": {"players": {"0": [_p(1.91, "2026-12-09T23:50:00+00:00"),
                                   _p(1.50, "2026-12-09T23:55:00+00:00", active=False)]}}}},   # suspended: ignored
    "2020": {"outcomes": {
        "2020": {"players": {"0": [_p(1.90, "2026-12-09T23:40:00+00:00")]}},
        "2021": {"players": {"0": [_p(1.96, "2026-12-09T23:40:00+00:00")]}}}},
    "2030": {"outcomes": {"2030": {"players": {"0": [_p(2.0, "2026-12-09T23:40:00+00:00")]}}}}}}}}


class _Resp:
    def __init__(self, status, payload, text=""):
        self.status_code, self._payload, self.text = status, payload, text

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def get(self, url, params=None, timeout=None, headers=None):
        endpoint = url.rsplit("/", 1)[-1]
        self.calls.append((endpoint, dict(params or {})))
        r = self.routes.get(endpoint)
        return r(params) if callable(r) else r


def _client(routes):
    return oddspapi.OddsPapiClient(key=KEY, session=FakeSession(routes), sleep=lambda s: None)


def _fixture_row(db_path, game_id="G1", home="DET", away="BOS", tip="2026-12-10T00:00:00Z", date="2026-12-09"):
    with get_connection(db_path) as conn:
        conn.execute("""INSERT INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id, away_team_id,
                        home_team, away_team, status, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                     (game_id, "2026-27", date, tip, 1, 2, home, away, "final", "2026-12-10T03:00:00Z"))


def test_classify_keeps_full_game_markets_only():
    c = oddspapi.classify_markets(MARKETS)
    assert set(c) == {2001, 2010, 2020}
    assert c[2001]["market"] == "moneyline" and c[2001]["line"] is None
    assert c[2010] == {"market": "spread", "line": 5.5, "outcomes": {2010: "p1", 2011: "p2"}}
    assert c[2020]["outcomes"] == {2020: "over", 2021: "under"}


def test_closing_price_is_last_active_pre_game_price_and_home_comes_from_our_fixture():
    c = oddspapi.classify_markets(MARKETS)
    cutoff = oddspapi._cutoff(FIXTURE)
    assert cutoff == datetime(2026, 12, 10, tzinfo=UTC)                        # earlier of scheduled / true start
    sides = {(s["market"], s["line"]): s for s in
             oddspapi.pair_sides(oddspapi.closing_prices(HIST, cutoff, c), p1_is_home=False)}
    ml = sides[("moneyline", None)]
    assert (ml["first_odds"], ml["second_odds"]) == (1.72, 2.20)               # home DET first, away BOS second
    sp = sides[("spread", -5.5)]                                               # Boston +5.5 -> home line -5.5
    assert (sp["first_odds"], sp["second_odds"]) == (1.91, 1.95)               # inactive 1.50 ignored
    assert (sides[("total", 220.5)]["first_odds"], sides[("total", 220.5)]["second_odds"]) == (1.90, 1.96)


def test_refresh_stores_closes_once_and_uses_one_quota_request_per_window(db_path, monkeypatch):
    monkeypatch.setenv("NBA_EDGE_ODDSPAPI_BOOKMAKERS", "pinnacle")
    _fixture_row(db_path)
    routes = {"markets": _Resp(200, MARKETS), "fixtures": _Resp(200, [FIXTURE]), "historical-odds": _Resp(200, HIST)}
    client = _client(routes)
    now = datetime(2026, 12, 11, 12, tzinfo=UTC)
    res = oddspapi.refresh(db_path, days=3, client=client, now=now)
    assert res["ok"] == 1 and res["quota_requests"] == 2                       # markets + fixtures; history is free
    closes = oddspapi.load_closes(db_path)
    assert set(closes["market"]) == {"moneyline", "spread", "total"} and set(closes["game_id"]) == {"G1"}
    again = oddspapi.refresh(db_path, days=3, client=_client(routes), now=now)
    assert again["already"] == 1 and again["quota_requests"] == 1               # markets cached; fixture skipped


def test_unmatched_fixture_is_logged_not_guessed(db_path):
    _fixture_row(db_path, home="NYK", away="BOS")                              # different opponent
    routes = {"markets": _Resp(200, MARKETS), "fixtures": _Resp(200, [FIXTURE]), "historical-odds": _Resp(200, HIST)}
    res = oddspapi.refresh(db_path, days=3, client=_client(routes), now=datetime(2026, 12, 11, tzinfo=UTC))
    assert res["unmatched"] == 1 and oddspapi.load_closes(db_path).empty


def test_no_key_does_nothing(db_path, monkeypatch):
    monkeypatch.delenv("NBA_EDGE_ODDSPAPI_KEY", raising=False)
    assert oddspapi.refresh(db_path) == {"skipped": "no NBA_EDGE_ODDSPAPI_KEY"}


def test_errors_never_show_the_key():
    client = _client({"fixtures": _Resp(401, None, text=f"bad apiKey={KEY}")})
    with pytest.raises(oddspapi.OddsPapiError) as e:
        client.fixtures(datetime(2026, 12, 1, tzinfo=UTC), datetime(2026, 12, 2, tzinfo=UTC))
    assert KEY not in str(e.value) and "401" in str(e.value)


def test_rate_limit_waits_and_retries():
    seq = iter([_Resp(429, {"error": {"retryMs": 1000}}), _Resp(200, [])])
    waits = []
    client = oddspapi.OddsPapiClient(key=KEY, session=FakeSession({"fixtures": lambda p: next(seq)}),
                                     sleep=waits.append)
    assert client.fixtures(datetime(2026, 12, 1, tzinfo=UTC), datetime(2026, 12, 2, tzinfo=UTC)) == []
    assert waits and waits[-1] == pytest.approx(1.5)


# ---------------------------------------------------------------- CLV against Pinnacle

def _closes():
    return pd.DataFrame([
        {"game_id": "G1", "market": "moneyline", "line": None, "line_key": "", "bookmaker": "pinnacle",
         "first_odds": 1.72, "second_odds": 2.20},
        {"game_id": "G1", "market": "spread", "line": -5.5, "line_key": "-5.5", "bookmaker": "pinnacle",
         "first_odds": 1.91, "second_odds": 1.95},
        {"game_id": "G1", "market": "total", "line": 220.5, "line_key": "220.5", "bookmaker": "pinnacle",
         "first_odds": 1.90, "second_odds": 1.96}])


def _ledger():
    base = {"source": "legacy", "status": "settled", "game_id": "G1"}
    return pd.DataFrame([
        {**base, "market": "moneyline", "selection": "away", "line": None, "decimal_odds": 2.30, "result": "win",
         "model_prob": 0.48},
        {**base, "market": "spread", "selection": "home", "line": -5.5, "decimal_odds": 1.87, "result": "loss",
         "model_prob": 0.52},
        {**base, "market": "total", "selection": "under", "line": 221.5, "decimal_odds": 1.90, "result": "win",
         "model_prob": 0.53},
        {**base, "status": "pending", "market": "moneyline", "selection": "home", "line": None,
         "decimal_odds": 1.70, "result": None, "model_prob": 0.6}])


def test_sharp_clv_uses_pinnacle_no_vig_at_the_same_line_only():
    out = sharp.attach(_ledger(), _closes())
    pa = (1 / 2.20) / (1 / 1.72 + 1 / 2.20)
    assert out.loc[0, "sharp_clv"] == pytest.approx(2.30 * pa - 1)
    ph = (1 / 1.91) / (1 / 1.91 + 1 / 1.95)
    assert out.loc[1, "sharp_clv"] == pytest.approx(1.87 * ph - 1)
    assert pd.isna(out.loc[2, "sharp_clv"]) and "220.5" in out.loc[2, "sharp_note"]   # other line: not compared
    assert pd.isna(out.loc[3, "sharp_clv"])                                           # pending: not compared


def test_summary_and_verdict():
    s = sharp.summary(sharp.attach(_ledger(), _closes()))
    ml = s[s["market"] == "moneyline"].iloc[0]
    assert ml["compared"] == 1 and ml["model_logloss"] is not None and ml["pinnacle_logloss"] is not None
    v = sharp.verdict(s, min_picks=300)
    assert v["state"] == "too early" and v["compared"] == 2
    assert sharp.verdict(pd.DataFrame())["state"] == "no data"
    passing = pd.DataFrame([{"compared": 400, "sharp_clv_mean": 0.01}])
    assert sharp.verdict(passing)["state"] == "passing"
    assert sharp.verdict(pd.DataFrame([{"compared": 400, "sharp_clv_mean": -0.03}]))["state"] == "failing"
