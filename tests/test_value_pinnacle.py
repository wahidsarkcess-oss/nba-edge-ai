"""Value against Pinnacle, the model-Pinnacle blend, value-only alerts and today's prices from OddsPapi /odds."""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from nba_edge.db import get_connection, read_sql
from nba_edge.markets import oddspapi, value
from tests.test_oddspapi_sharp import MARKETS, FakeSession, _Resp, _fixture_row, KEY

NOW = datetime(2026, 12, 15, 15, tzinfo=UTC)
UPCOMING = {"fixtureId": "id2200", "tournamentId": 132, "statusId": 0, "startTime": "2026-12-16T00:00:00.000Z",
            "participant1Name": "Boston Celtics", "participant2Name": "Detroit Pistons"}   # Boston first (away)


def _o(price):
    return {"players": {"0": {"price": price, "active": True, "changedAt": "2026-12-15T14:00:00Z"}}}


def _book(ml, total):
    return {"bookmakerIsActive": True, "suspended": False, "markets": {
        "2001": {"marketActive": True, "outcomes": {"2001": _o(ml[0]), "2002": _o(ml[1])}},
        "2020": {"marketActive": True, "outcomes": {"2020": _o(total[0]), "2021": _o(total[1])}}}}


ODDS = {"fixtureId": "id2200", "updatedAt": "2026-12-15T14:05:00Z", "bookmakerOdds": {
    "pinnacle": _book((2.20, 1.72), (1.95, 1.91)),                   # BOS 2.20, DET 1.72
    "sportybet": _book((2.45, 1.60), (1.86, 1.86)),                  # BOS 2.45: value
    "betway": {"bookmakerIsActive": False, "markets": {}}}}


def _client(routes):
    return oddspapi.OddsPapiClient(key=KEY, session=FakeSession(routes), sleep=lambda s: None)


def _routes():
    return {"markets": _Resp(200, MARKETS), "fixtures": _Resp(200, [UPCOMING]), "odds": _Resp(200, ODDS)}


def _setup(db_path):
    _fixture_row(db_path, game_id="G2", tip="2026-12-16T00:00:00Z", date="2026-12-15")
    with get_connection(db_path) as conn:
        conn.execute("UPDATE fixtures SET status = 'scheduled' WHERE game_id = 'G2'")


def test_pregame_stores_pinnacle_and_your_books_and_skips_fresh_games(db_path, monkeypatch):
    monkeypatch.setenv("NBA_EDGE_VALUE_BOOKS", "sportybet,betway")
    _setup(db_path)
    res = oddspapi.pregame(db_path, client=_client(_routes()), now=NOW)
    assert res["stored"] == 1 and res["quota_requests"] == 3                  # markets, fixtures, odds
    q = read_sql("SELECT * FROM sharp_quotes ORDER BY bookmaker, market", path=db_path)
    assert set(q["bookmaker"]) == {"pinnacle", "sportybet"}                    # inactive betway dropped
    ml = q[(q["bookmaker"] == "pinnacle") & (q["market"] == "moneyline")].iloc[0]
    assert (ml["first_odds"], ml["second_odds"]) == (1.72, 2.20)               # home DET first
    s = _client(_routes())
    again = oddspapi.pregame(db_path, client=s, now=NOW)
    assert again["fresh"] == 1 and not any(c[0] == "odds" for c in s.session.calls)
    assert oddspapi.quota_used(db_path, NOW) == 3 + again["quota_requests"]


def test_pregame_keeps_within_the_monthly_budget(db_path, monkeypatch):
    _setup(db_path)
    monkeypatch.setenv("NBA_EDGE_ODDSPAPI_MONTHLY_BUDGET", "19")       # 17 kept back for the closes: 2 left
    client = _client(_routes())
    res = oddspapi.pregame(db_path, client=client, now=NOW)
    assert res["budget"] == 1 and res["stored"] == 0                          # markets + fixtures, no game prices
    assert not any(c[0] == "odds" for c in client.session.calls)
    monkeypatch.setenv("NBA_EDGE_ODDSPAPI_MONTHLY_BUDGET", "10")
    client = _client(_routes())
    assert oddspapi.pregame(db_path, client=client, now=NOW)["budget"] == 1 and client.session.calls == []


def test_find_value_against_pinnacle_fair_odds(db_path, monkeypatch):
    monkeypatch.setenv("NBA_EDGE_VALUE_BOOKS", "sportybet")
    _setup(db_path)
    oddspapi.pregame(db_path, client=_client(_routes()), now=NOW)
    v = value.find_value(value.load_quotes(db_path), edge_min=0.02)
    hit = v[v["is_value"]]
    assert list(zip(hit["market"], hit["selection"], hit["bookmaker"])) == [("moneyline", "away", "sportybet")]
    fair = 1 / ((1 / 2.20) / (1 / 2.20 + 1 / 1.72))
    assert hit["sharp_fair_odds"].iloc[0] == round(fair, 2)
    assert hit["edge"].iloc[0] == pytest.approx(2.45 / fair - 1)
    assert not v[(v["market"] == "total")]["is_value"].any()                  # 1.86 both sides: no value


def test_blend_and_weight_fit():
    assert value.blend(0.6, 0.5, 0.0) == pytest.approx(0.5)
    assert value.blend(0.6, 0.5, 1.0) == pytest.approx(0.6)
    assert 0.5 < value.blend(0.6, 0.5, 0.25) < 0.6
    assert value.blend(0.6, None, 0.25) == 0.6
    assert value.fit_weight(pd.DataFrame({"model_prob": [0.6], "sharp_fair_prob": [0.5], "result": ["win"]}))[
        "fitted"] is False
    rng = np.random.default_rng(1)
    ps = rng.uniform(0.3, 0.7, 600)
    y = rng.uniform(size=600) < ps                                             # outcomes follow Pinnacle
    pm = np.clip(ps + rng.normal(0, 0.15, 600), 0.05, 0.95)                    # the model is noise around it
    fit = value.fit_weight(pd.DataFrame({"model_prob": pm, "sharp_fair_prob": ps,
                                         "result": np.where(y, "win", "loss")}))
    assert fit["fitted"] and fit["weight"] <= 0.2


def test_fixed_blend_weight_from_the_environment(monkeypatch):
    monkeypatch.setenv("NBA_EDGE_BLEND_WEIGHT", "0.4")
    assert value.blend_weight(ledger=pd.DataFrame())["weight"] == 0.4


def _predict(db_path, home_prob=0.30):
    with get_connection(db_path) as conn:
        conn.execute("""INSERT INTO predictions(game_id, created_at, model_version, model_kind, game_date, tipoff_utc,
                        home_team_id, away_team_id, home_team, away_team, home_win_prob, away_win_prob)
                        VALUES ('G2','2026-12-15T12:00:00Z','v1','legacy','2026-12-15','2026-12-16T00:00:00Z',1,2,
                        'DET','BOS',?,?)""", (home_prob, 1 - home_prob))


def test_todays_value_adds_the_model_and_blend_and_alerts_once(db_path, monkeypatch):
    monkeypatch.setenv("NBA_EDGE_VALUE_BOOKS", "sportybet")
    monkeypatch.setenv("NBA_EDGE_BLEND_WEIGHT", "0.25")
    _setup(db_path)
    _predict(db_path)
    oddspapi.pregame(db_path, client=_client(_routes()), now=NOW)
    v = value.todays_value(date(2026, 12, 15), db_path)
    top = v.iloc[0]
    assert top["is_value"] and top["pick"] == "Boston Celtics to win" and top["model_agrees"]
    assert top["sharp_prob"] < top["blended_prob"] < top["model_prob"]
    sent = []
    send = lambda title, msg, **kw: sent.append((title, msg)) or True          # noqa: E731
    first = value.send_alerts(date(2026, 12, 15), db_path, send=send)
    second = value.send_alerts(date(2026, 12, 15), db_path, send=send)
    assert first["sent"] == 1 and second["sent"] == 0 and len(sent) == 1
    assert "Boston Celtics to win" in sent[0][1] and "Sportybet 2.45" in sent[0][1]
    monkeypatch.setenv("NBA_EDGE_VALUE_ALERTS", "off")
    assert "skipped" in value.send_alerts(date(2026, 12, 15), db_path, send=send)


def test_alert_skips_value_the_blend_does_not_back(db_path, monkeypatch):
    monkeypatch.setenv("NBA_EDGE_VALUE_BOOKS", "sportybet")
    monkeypatch.setenv("NBA_EDGE_BLEND_WEIGHT", "0.9")
    _setup(db_path)
    _predict(db_path, home_prob=0.80)                                          # model strongly against Boston
    oddspapi.pregame(db_path, client=_client(_routes()), now=NOW)
    sent = []
    res = value.send_alerts(date(2026, 12, 15), db_path, send=lambda *a, **k: sent.append(a) or True)
    assert res["sent"] == 0 and not sent


def test_pinnacle_for_todays_bets(db_path, monkeypatch):
    monkeypatch.setenv("NBA_EDGE_VALUE_BOOKS", "sportybet")
    _setup(db_path)
    oddspapi.pregame(db_path, client=_client(_routes()), now=NOW)
    bets = pd.DataFrame([{"game_id": "G2", "market": "total", "selection": "over", "line": 220.5, "model_prob": 0.6},
                         {"game_id": "G2", "market": "total", "selection": "over", "line": 230.5, "model_prob": 0.6}])
    out = value.pinnacle_for(bets, db_path, weight=0.25)
    assert out["sharp_prob"].iloc[0] == pytest.approx((1 / 1.95) / (1 / 1.95 + 1 / 1.91))
    assert pd.isna(out["sharp_prob"].iloc[1]) and out["blended_prob"].iloc[1] == 0.6     # other line: model only
