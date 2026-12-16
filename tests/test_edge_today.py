"""Today's Edge page logic: bets vs passes, prices worth taking, the price check and the record table."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from nba_edge import edge_today as et
from nba_edge.db import get_connection


def test_prices_worth_taking_and_the_price_check(monkeypatch):
    monkeypatch.setenv("NBA_EDGE_MIN_EDGE", "0.03")
    assert et.fair_odds(0.5) == 2.0 and et.fair_odds(0) is None and et.fair_odds(None) is None
    assert et.worth_taking_at(0.5) == 2.06
    assert et.price_check(2.10, 0.5) == {"verdict": "take", "ev": pytest.approx(0.05), "need": 2.06}
    assert et.price_check(2.00, 0.5)["verdict"] == "skip"
    assert et.price_check("abc", 0.5)["verdict"] is None


def test_pick_labels():
    base = {"home_team": "DET", "away_team": "BOS"}
    assert et.pick_label({**base, "market": "spread", "selection": "home", "line": -5.5}) == "Detroit Pistons -5.5"
    assert et.pick_label({**base, "market": "spread", "selection": "away", "line": -5.5}) == "Boston Celtics +5.5"
    assert et.pick_label({**base, "market": "total", "selection": "under", "line": 221.5}) == "Under 221.5"
    assert et.pick_label({**base, "market": "moneyline", "selection": "away", "line": None}) == "Boston Celtics to win"


def _mp(conn, game_id, market, tier, sel, line, prob, created, version="m001"):
    conn.execute("""INSERT INTO market_predictions(game_id, created_at, tipoff_utc, game_date, home_team_id,
                    away_team_id, home_team, away_team, model_version, method_version, market, selection, line,
                    model_prob, tier, bookmaker, decimal_odds) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                 (game_id, created, "2026-12-16T00:30:00Z", "2026-12-15", 1, 2, "DET", "BOS", version, "v1", market,
                  sel, line, prob, tier, "DraftKings", 1.95))


def test_todays_bets_puts_bets_first_and_keeps_latest_model(db_path):
    with get_connection(db_path) as conn:
        _mp(conn, "G1", "total", "LOW", "over", 221.5, 0.52, "2026-12-15T10:00:00Z", "m000")
        _mp(conn, "G1", "total", "MODERATE", "under", 221.5, 0.56, "2026-12-15T11:00:00Z")
        _mp(conn, "G2", "total", "NO BET", None, 230.5, None, "2026-12-15T11:00:00Z")
    b = et.todays_bets(date(2026, 12, 15), db_path)
    assert list(b["game_id"]) == ["G1", "G2"] and list(b["is_bet"]) == [True, False]
    assert b.loc[0, "pick"] == "Under 221.5" and b.loc[0, "fair_odds"] == pytest.approx(1.79)
    assert et.todays_bets(date(2026, 12, 20), db_path).empty


def test_staked_rows_and_record_table():
    lg = pd.DataFrame([
        {"source": "ml_value", "tier": "VALUE PRICE", "active_for_market": True, "market": "moneyline",
         "status": "settled", "result": "win", "units": 0.8, "staked": 1.0, "clv": -0.02, "sharp_clv": 0.01},
        {"source": "legacy", "tier": "LEGACY (every game)", "active_for_market": True, "market": "moneyline",
         "status": "settled", "result": "loss", "units": -1.0, "staked": 1.0, "clv": -0.05, "sharp_clv": None},
        {"source": "v2", "tier": "LOW", "active_for_market": True, "market": "total", "status": "settled",
         "result": "loss", "units": -1.0, "staked": 1.0, "clv": None, "sharp_clv": None},
        {"source": "v2", "tier": "HIGH", "active_for_market": True, "market": "total", "status": "settled",
         "result": "loss", "units": -1.0, "staked": 1.0, "clv": -0.05, "sharp_clv": None},
        {"source": "v2", "tier": "HIGH", "active_for_market": False, "market": "total", "status": "settled",
         "result": "win", "units": 0.9, "staked": 1.0, "clv": 0.02, "sharp_clv": None}])
    rows = et.staked_rows(lg)
    assert len(rows) == 2               # LOW tier, the retired model and the legacy winner lean are left out
    t = et.record_table(rows).set_index("Market")
    assert t.loc["Moneyline", "CLV vs Pinnacle"] == pytest.approx(0.01)
    assert t.loc["Total", "Units"] == -1.0 and pd.isna(t.loc["Total", "CLV vs Pinnacle"])
