"""Phase 4 audit, Phase A: reporting fixes.

D6  missing (NaN) selections are never settled as a pick in the ledger.
D7  every summary column carries its own count (predictions, graded, prob_n, sim_bets, clv_n).
D1  simulated every-game stakes are labelled as such; published (HIGH) bets are counted on their own.
D2  the moneyline price-rule bets are reported from the ledger, settled and pending kept apart.
D12 a running drawdown sits next to the per-period drawdown.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nba_edge import live_performance as LP
from nba_edge import performance as P

V004, M001 = "v004_test", "m001_test"
FINALS = {"G1": (110.0, 100.0)}                 # home wins by 10, total 210


# ------------------------------------------------------------------ D6: NaN selection in the ledger

def _row(**kw):
    base = {"source": "v2", "tier": "NO BET", "prediction_ref": "M1", "game_id": "G1", "market": "total",
            "selection": None, "line": None, "decimal_odds": None, "other_odds": None}
    return {**base, **kw}


@pytest.mark.parametrize("missing", [np.nan, float("nan"), pd.NA, None])
def test_missing_selection_is_never_settled_as_a_win(missing):
    r = P._finish(_row(selection=missing, line=210.5), FINALS)
    assert r["status"] == "unpriced"
    assert "result" not in r or r["result"] is None                          # no invented win


def test_missing_line_on_spread_or_total_gives_no_result():
    r = P._finish(_row(selection="over", line=np.nan), FINALS)
    assert r["status"] == "unpriced" and r.get("result") is None
    assert r["line"] is None                                                 # NaN normalised to missing


def test_real_unpriced_selection_still_settles_for_the_record():
    r = P._finish(_row(selection="over", line=205.5), FINALS)               # 210 > 205.5
    assert r["status"] == "unpriced" and r["result"] == "win"
    r = P._finish(_row(market="moneyline", selection="away", line=np.nan), FINALS)
    assert r["result"] == "loss"                                             # moneyline needs no line


def test_nan_price_is_not_staked():
    r = P._finish(_row(tier="LOW", selection="over", line=205.5, decimal_odds=np.nan), FINALS)
    assert r["status"] == "unpriced" and "units" not in r


def test_priced_selection_unchanged_by_the_fix():
    r = P._finish(_row(tier="LOW", selection="under", line=205.5, decimal_odds=1.91, other_odds=1.91), FINALS)
    assert r["status"] == "settled" and r["result"] == "loss" and r["units"] == -1.0 and r["staked"] == 1.0


@pytest.mark.parametrize("x, want", [(None, False), (np.nan, False), (pd.NA, False), (pd.NaT, False),
                                     ("home", True), (0.0, True), (-3.5, True)])
def test_has_helper(x, want):
    assert P._has(x) is want


# ------------------------------------------------------------------ settlement frames for the summary table

def _frame(rows):
    base = {"settlement_id": 0, "prediction_ref": "P0", "source": "legacy", "status": "settled", "tier": None,
            "market": "moneyline", "model_version": V004, "selection": "home", "line": None, "decimal_odds": None,
            "units": None, "clv": None, "model_prob": 0.6, "predicted_value": None, "actual_value": None,
            "prediction_created_at": "2026-12-01T00:00:00Z"}
    df = pd.DataFrame([{**base, "settlement_id": i, "prediction_ref": f"P{i}", "game_id": f"g{i}", **r}
                       for i, r in enumerate(rows)])
    df["game_date"] = pd.to_datetime(df["game_date"])
    return df


def _bet(date, result, units, clv=None, **kw):
    return {"game_date": date, "result": result, "decimal_odds": 1.9, "units": units, "clv": clv, **kw}


def test_summary_columns_name_each_record_type():
    t = LP.summary_table(LP.records(settlements=_frame([_bet("2026-12-01", "win", 0.9)])))
    for col in ("predictions", "graded", "prob_n", "sim_bets", "sim_units", "sim_roi", "clv_n", "close_coverage",
                "running_max_drawdown", "published_bets", "published_units"):
        assert col in t.columns
    for old in ("settled", "bets", "units", "roi"):                         # the ambiguous names are gone
        assert old not in t.columns
    assert set(LP.COLUMN_NOTES) <= set(t.columns)                            # every note describes a real column


def test_each_column_has_its_own_denominator():
    rows = [_bet("2026-12-01", "win", 0.9, clv=-0.04),                       # graded, priced, closing price
            _bet("2026-12-02", "loss", -1.0),                                # graded, priced, no closing price
            {"game_date": "2026-12-03", "result": "win"},                    # graded, no price
            {"game_date": "2026-12-04", "result": "push", "decimal_odds": 1.9, "units": 0.0},
            {"game_date": "2026-12-05", "result": None, "selection": None, "model_prob": None}]   # no line
    r = LP.summary_table(LP.records(settlements=_frame(rows))).iloc[0]
    assert r["predictions"] == 5 and r["graded"] == 4 and r["no_line"] == 1
    assert r["wins"] == 2 and r["losses"] == 1 and r["pushes"] == 1
    assert r["accuracy"] == pytest.approx(2 / 3)                             # pushes excluded
    assert r["prob_n"] == 3                                                  # decided rows with a probability
    assert r["sim_bets"] == 3 and r["sim_units"] == pytest.approx(-0.1)
    assert r["sim_roi"] == pytest.approx(-0.1 / 3)
    assert r["clv_n"] == 1 and r["close_coverage"] == pytest.approx(1 / 3)
    assert r["graded"] <= r["predictions"] and r["sim_bets"] <= r["graded"]


def test_no_price_rows_are_never_staked_and_no_bet_rows_never_published():
    rows = [_bet("2026-12-01", "win", 0.9, tier="LOW", market="total", model_version=M001, selection="over"),
            {"game_date": "2026-12-02", "result": "win", "tier": "NO BET", "market": "total",
             "model_version": M001, "selection": "under"},
            _bet("2026-12-03", "loss", -1.0, tier="HIGH", market="total", model_version=M001, selection="over")]
    r = LP.summary_table(LP.records(settlements=_frame(rows))).iloc[0]
    assert r["predictions"] == 3 and r["graded"] == 3
    assert r["sim_bets"] == 2                                                # NO BET has no price, never staked
    assert r["published_bets"] == 1 and r["published_units"] == -1.0         # only tier HIGH is published


def test_no_published_bets_reads_zero_not_missing():
    r = LP.summary_table(LP.records(settlements=_frame([_bet("2026-12-01", "win", 0.9)]))).iloc[0]
    assert r["published_bets"] == 0 and pd.isna(r["published_units"])


def test_running_drawdown_does_not_restart_each_week():
    rows = [_bet("2026-11-30", "loss", -1.0), _bet("2026-12-01", "loss", -1.0),   # week 1: -2
            _bet("2026-12-08", "loss", -1.0), _bet("2026-12-09", "win", 0.9)]      # week 2: -1 then +0.9
    t = LP.summary_table(LP.records(settlements=_frame(rows)), "weekly").set_index("period")
    w1, w2 = t.loc["2026-11-30/2026-12-06"], t.loc["2026-12-07/2026-12-13"]
    assert w1["max_drawdown"] == 2.0 and w1["running_max_drawdown"] == 2.0
    assert w2["max_drawdown"] == 1.0                                         # restarts within the week
    assert w2["running_max_drawdown"] == 3.0                                 # from the first game: 0 -> -3
    all_time = LP.summary_table(LP.records(settlements=_frame(rows))).iloc[0]
    assert all_time["running_max_drawdown"] == all_time["max_drawdown"] == 3.0


def test_running_drawdown_is_per_market_and_model():
    rows = [_bet("2026-11-30", "loss", -1.0), _bet("2026-11-30", "loss", -1.0, market="spread", selection="home",
                                                    line=-3.5),
            _bet("2026-12-08", "loss", -1.0)]
    t = LP.summary_table(LP.records(settlements=_frame(rows)), "weekly")
    sp = t[t["market"] == "spread"].iloc[0]
    ml = t[(t["market"] == "moneyline") & (t["period"] == "2026-12-07/2026-12-13")].iloc[0]
    assert sp["running_max_drawdown"] == 1.0 and ml["running_max_drawdown"] == 2.0


def test_summary_table_does_not_modify_records():
    rec = LP.records(settlements=_frame([_bet("2026-12-01", "win", 0.9), _bet("2026-12-09", "loss", -1.0)]))
    before = rec.copy()
    LP.summary_table(rec, "weekly")
    pd.testing.assert_frame_equal(rec, before)


def test_empty_records_give_the_new_columns():
    t = LP.summary_table(pd.DataFrame())
    assert list(t.columns) == ["period", *LP.TABLE_COLS]


# ------------------------------------------------------------------ D2: price-rule bets

def _ledger(rows):
    base = {"source": "ml_value", "tier": "VALUE PRICE", "market": "moneyline", "model_version": V004,
            "status": "settled", "selection": "away", "line": None, "bookmaker": "bk", "decimal_odds": 2.5,
            "other_odds": 1.6, "fair_prob": 0.42, "expected_value": 0.05, "model_prob": 0.4, "closing_odds": None,
            "clv": None, "home_team": "BOS", "away_team": "LAL", "created_at": "2026-12-01T12:00:00Z",
            "tipoff_utc": "2026-12-02T00:00:00Z", "staked": 1.0}
    df = pd.DataFrame([{**base, "prediction_ref": f"V{i}", "game_id": f"g{i}", **r} for i, r in enumerate(rows)])
    df["game_date"] = pd.to_datetime(df["game_date"])
    return df


def test_price_rule_table_counts_settled_bets_and_units():
    lg = _ledger([{"game_date": "2026-12-01", "result": "win", "units": 1.5},
                  {"game_date": "2026-12-02", "result": "loss", "units": -1.0},
                  {"game_date": "2026-12-09", "result": "win", "units": 2.1, "clv": 0.03},
                  {"game_date": "2026-12-17", "status": "pending", "result": None, "units": None}])
    t = LP.price_rule_table(lg).iloc[0]
    assert t["strategy"] == LP.PRICE_RULE_STRATEGY and t["market"] == "moneyline"
    assert t["bets"] == 3 and t["wins"] == 2 and t["losses"] == 1 and t["pending"] == 1
    assert t["units"] == pytest.approx(2.6) and t["roi"] == pytest.approx(2.6 / 3)
    assert t["clv_n"] == 1 and t["close_coverage"] == pytest.approx(1 / 3)


def test_price_rule_table_by_week_and_running_drawdown():
    lg = _ledger([{"game_date": "2026-12-01", "result": "loss", "units": -1.0},
                  {"game_date": "2026-12-09", "result": "loss", "units": -1.0},
                  {"game_date": "2026-12-10", "result": "win", "units": 1.5}])
    t = LP.price_rule_table(lg, "weekly").set_index("period")
    assert list(t.index) == ["2026-12-07/2026-12-13", "2026-11-30/2026-12-06"]    # newest first
    assert t.loc["2026-12-07/2026-12-13", "max_drawdown"] == 1.0
    assert t.loc["2026-12-07/2026-12-13", "running_max_drawdown"] == 2.0


def test_price_rule_ignores_other_ledger_sources():
    lg = pd.concat([_ledger([{"game_date": "2026-12-01", "result": "win", "units": 1.5}]),
                    _ledger([{"game_date": "2026-12-01", "result": "loss", "units": -1.0, "source": "legacy"}])])
    assert LP.price_rule_table(lg).iloc[0]["bets"] == 1
    assert len(LP.price_rule_bets(lg)) == 1


def test_price_rule_bets_list_newest_first_with_pending():
    lg = _ledger([{"game_date": "2026-12-01", "result": "win", "units": 1.5},
                  {"game_date": "2026-12-17", "status": "pending", "result": None, "units": None}])
    b = LP.price_rule_bets(lg)
    assert list(b.columns) == LP.PRICE_RULE_BET_COLS
    assert b.iloc[0]["status"] == "pending" and b.iloc[1]["result"] == "win"


def test_price_rule_with_no_bets():
    assert LP.price_rule_table(pd.DataFrame()).empty
    assert LP.price_rule_bets(pd.DataFrame()).empty
    assert list(LP.price_rule_table(pd.DataFrame()).columns) == LP.PRICE_RULE_COLS


def test_price_rule_ledger_reads_only_the_ml_value_source(monkeypatch):
    seen = {}

    def fake_build(db_path=None, now=None, sources=None, game_ids=None):
        seen["sources"] = sources
        return pd.DataFrame()
    monkeypatch.setattr(P, "build_ledger", fake_build)
    LP.price_rule_ledger()
    assert seen["sources"] == ("ml_value",)
