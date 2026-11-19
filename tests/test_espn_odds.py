"""ESPN odds provider (game totals) and the multi-provider odds step - synthetic payloads, no network."""

import pytest

from nba_edge.markets.providers import espn
from nba_edge.markets.providers.espn import EspnOddsProvider, american_to_decimal


def side(odds, line=None, link=True):
    cur = {"odds": odds}
    if line is not None:
        cur["line"] = line
    if link:
        cur["link"] = {"href": "https://sportsbook.example/?track=123"}
    return {"close": cur, "open": {"odds": odds}}


def payload(odds=True):
    o = {"provider": {"name": "DraftKings"}, "overUnder": 225.5,
         "moneyline": {"home": side("-243"), "away": side("+200")},
         "pointSpread": {"home": side("-107", "-6.5"), "away": side("-113", "+6.5")},
         "total": {"over": side("-115", "o225.5"), "under": side("EVEN", "u225.5")}}
    return {"events": [{"id": "401910019", "shortName": "GS @ MEM", "date": "2026-11-20T01:00Z",
                        "status": {"type": {"name": "STATUS_SCHEDULED"}},
                        "competitions": [{"competitors": [
                            {"homeAway": "home", "team": {"abbreviation": "MEM"}},
                            {"homeAway": "away", "team": {"abbreviation": "GS"}}],
                            "odds": [o] if odds else []}]}]}


@pytest.mark.parametrize("raw, dec", [("-115", 1.8696), ("+200", 3.0), ("EVEN", 2.0), ("-100", 2.0),
                                      ("abc", None), ("", None), ("50", None)])
def test_american_to_decimal(raw, dec):
    assert american_to_decimal(raw) == dec


def test_espn_events_carry_totals_and_nba_tricodes():
    (ev,) = EspnOddsProvider(payloads=[payload()]).fetch()
    assert ev.provider == "espn" and ev.bookmaker == "DraftKings (ESPN)"
    assert (ev.home_team, ev.away_team) == ("MEM", "GSW")  # ESPN 'GS' -> NBA 'GSW'
    assert ev.commence_time_utc == "2026-11-20T01:00:00Z" and ev.game_id is None
    q = {(x.market_key, x.selection): x for x in ev.quotes}
    assert set(q) == {("moneyline", "home"), ("moneyline", "away"), ("spread", "home"), ("spread", "away"),
                      ("total", "over"), ("total", "under")}
    assert q[("total", "over")].line == 225.5 and q[("total", "over")].decimal_odds == 1.8696
    assert q[("total", "under")].decimal_odds == 2.0 and q[("spread", "home")].line == -6.5
    assert "link" not in repr(ev.raw_payload)  # tracking links would defeat snapshot de-duplication


def test_espn_games_without_odds_are_skipped():
    assert EspnOddsProvider(payloads=[payload(odds=False)]).fetch() == []


def test_espn_bad_response_raises():
    from nba_edge.markets.providers.base import ProviderError
    with pytest.raises(ProviderError):
        EspnOddsProvider(payloads=[{"unexpected": 1}]).fetch()


def test_op_odds_tolerates_one_failing_provider(monkeypatch, db_path):
    from nba_edge import daily_orchestrator as orch
    from nba_edge.markets import ingest

    def fake_refresh(name, db_path=None, enforce_rate_limit=True):
        if name == "espn":
            return {"status": "failed", "error": "ESPN down"}
        return {"status": "success", "error": None, "events_received": 3, "snapshots_inserted": 2,
                "quotes_rejected": 0, "events_unmapped": 0, "refresh_id": 1, "events_mapped": 3,
                "duplicates_skipped": 1, "quotes_inserted": 4}

    monkeypatch.setattr(ingest, "refresh_provider", fake_refresh)
    out = orch.op_odds(db_path)
    assert out["received"] == 3 and out["details"]["failed"] == {"espn": "ESPN down"}

    monkeypatch.setattr(ingest, "refresh_provider", lambda name, *a, **k: {"status": "failed", "error": f"{name} down"})
    with pytest.raises(RuntimeError, match="nba_cdn: nba_cdn down; espn: espn down"):
        orch.op_odds(db_path)
