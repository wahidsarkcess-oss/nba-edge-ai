"""Live performance monitoring: market settlement (idempotent, immutable) and market-specific metrics."""

from __future__ import annotations

import hashlib
import sqlite3

import numpy as np
import pandas as pd
import pytest

from nba_edge import live_performance as LP
from nba_edge import market_settlement as MS
from nba_edge.db import read_sql

NOW = pd.Timestamp("2026-12-10T12:00:00Z")
V004, M001 = "v004_test", "m001_test"


def _fixture(db, gid, status="final", home=110, away=100, date="2026-12-05", tip="2026-12-06T00:00:00Z"):
    with sqlite3.connect(db) as c:
        c.execute("""INSERT OR REPLACE INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id, away_team_id,
                     home_team, away_team, status, home_score, away_score, updated_at)
                     VALUES (?, '2026-27', ?, ?, 1, 2, 'BOS', 'LAL', ?, ?, ?, '2026-12-06T00:00:00Z')""",
                  (gid, date, tip, status, home, away))


def _prediction(db, gid, p_home=0.7, total=215.0, margin=6.0, version=V004, created="2026-12-05T15:00:00+00:00",
                date="2026-12-05"):
    with sqlite3.connect(db) as c:
        return c.execute("""INSERT INTO predictions(game_id, created_at, model_version, model_kind, game_date, tipoff_utc,
                            home_team_id, away_team_id, home_team, away_team, home_win_prob, away_win_prob, pred_total,
                            pred_margin, total_lo, total_hi, margin_lo, margin_hi, interval_level)
                            VALUES (?, ?, ?, 'production', ?, '2026-12-06T00:00:00Z', 1, 2, 'BOS', 'LAL', ?, ?, ?, ?,
                                    ?, ?, ?, ?, 0.8)""",
                         (gid, created, version, date, p_home, 1 - p_home, total, margin, total - 25, total + 25,
                          margin - 16, margin + 16)).lastrowid


def _market_total(db, gid, value, selection, line, odds=1.91, prob=0.6, tier="MODERATE", version=M001,
                  created="2026-12-05T15:01:00+00:00", date="2026-12-05"):
    with sqlite3.connect(db) as c:
        return c.execute("""INSERT INTO market_predictions(game_id, created_at, tipoff_utc, game_date, home_team_id,
                            away_team_id, home_team, away_team, model_version, method_version, market, pred_value,
                            sigma, selection, line, model_prob, bookmaker, decimal_odds, other_odds, tier)
                            VALUES (?, ?, '2026-12-06T00:00:00Z', ?, 1, 2, 'BOS', 'LAL', ?, 'mp-1.0', 'total', ?, 18.0,
                                    ?, ?, ?, 'DK', ?, 1.91, ?)""",
                         (gid, created, date, version, value, selection, line, prob, odds, tier)).lastrowid


def _rows(db):
    return read_sql("SELECT * FROM market_settlements ORDER BY settlement_id", path=db)


def _hash(db, table):
    h = hashlib.sha256()
    with sqlite3.connect(db) as c:
        for r in c.execute(f"SELECT * FROM {table} ORDER BY rowid"):
            h.update(repr(r).encode())
    return h.hexdigest()


# ------------------------------------------------------------------ settlement

def test_moneyline_correct_and_incorrect_with_model_attribution(db_path):
    _fixture(db_path, "G1", home=110, away=100)
    _fixture(db_path, "G2", home=95, away=101)
    p1 = _prediction(db_path, "G1", p_home=0.7)               # home pick, home wins -> correct
    p2 = _prediction(db_path, "G2", p_home=0.62)              # home pick, away wins -> incorrect
    r = MS.settle_markets(db_path, NOW)
    assert r["written"] == 6 and r["pending"] == 0             # 2 predictions x 3 markets
    ml = _rows(db_path).query("market == 'moneyline'").set_index("prediction_ref")
    assert ml.loc[f"P{p1}", "result"] == "win" and ml.loc[f"P{p2}", "result"] == "loss"
    assert ml.loc[f"P{p1}", "model_prob"] == pytest.approx(0.7) and ml.loc[f"P{p2}", "model_prob"] == pytest.approx(0.62)
    assert ml.loc[f"P{p1}", "actual_value"] == 1.0 and ml.loc[f"P{p2}", "actual_value"] == 0.0
    assert set(_rows(db_path)["model_version"]) == {V004} and set(_rows(db_path)["source"]) == {"legacy"}
    # no decision-time line was ever captured: spread/total settle for forecast error but carry no result or price
    sp = _rows(db_path).query("market == 'spread'").set_index("prediction_ref")
    assert sp["result"].isna().all() and sp["decimal_odds"].isna().all()
    assert sp.loc[f"P{p1}", "predicted_value"] == 6.0 and sp.loc[f"P{p1}", "actual_value"] == 10.0


def test_totals_over_under_push_units_and_no_bet(db_path):
    for gid, h, a in (("G1", 112, 108), ("G2", 101, 99), ("G3", 102, 98), ("G4", 120, 110)):
        _fixture(db_path, gid, home=h, away=a)
    m_win = _market_total(db_path, "G1", 225.0, "over", 219.5)               # 220 > 219.5 -> win
    m_push = _market_total(db_path, "G2", 205.0, "over", 200.0)              # 200 == 200 -> push
    m_loss = _market_total(db_path, "G3", 190.0, "under", 199.5)             # 200 > 199.5 -> under loses
    m_nobet = _market_total(db_path, "G4", 231.0, "over", 228.5, tier="NO BET")
    MS.settle_markets(db_path, NOW)
    t = _rows(db_path).set_index("prediction_ref")
    assert t.loc[f"M{m_win}", "result"] == "win" and t.loc[f"M{m_win}", "units"] == pytest.approx(0.91)
    assert t.loc[f"M{m_push}", "result"] == "push" and t.loc[f"M{m_push}", "units"] == 0.0
    assert t.loc[f"M{m_loss}", "result"] == "loss" and t.loc[f"M{m_loss}", "units"] == -1.0
    assert t.loc[f"M{m_nobet}", "result"] == "win"                          # graded for accuracy...
    assert pd.isna(t.loc[f"M{m_nobet}", "decimal_odds"]) and pd.isna(t.loc[f"M{m_nobet}", "units"])  # ...never staked
    assert set(t["model_version"]) == {M001} and set(t["market"]) == {"total"}
    assert t.loc[f"M{m_win}", "predicted_value"] == 225.0 and t.loc[f"M{m_win}", "actual_value"] == 220.0


def test_missing_and_delayed_results_then_settled(db_path):
    _fixture(db_path, "A", status="scheduled", home=None, away=None, tip="2026-12-09T00:00:00Z")   # tip passed
    _fixture(db_path, "B", status="live", home=50, away=48)
    _fixture(db_path, "C", status="final", home=None, away=None)                                 # scores missing
    _fixture(db_path, "D", status="postponed", home=None, away=None)
    _fixture(db_path, "E", status="scheduled", home=None, away=None, tip="2026-12-12T00:00:00Z")  # future
    for g in "ABCDE":
        _prediction(db_path, g)
    r = MS.settle_markets(db_path, NOW)
    assert r["written"] == 0
    reasons = MS.evaluate(db_path, NOW)["pending"].drop_duplicates("game_id").set_index("game_id")["reason"]
    assert reasons.to_dict() == {"A": "awaiting results import", "B": "in progress", "C": "incomplete result",
                                 "D": "postponed", "E": "not started"}
    _fixture(db_path, "A", status="final", home=104, away=99, tip="2026-12-09T00:00:00Z")         # delayed result
    r = MS.settle_markets(db_path, NOW)
    assert r["written"] == 3 and set(_rows(db_path)["game_id"]) == {"A"}


def test_cancelled_is_void_rescheduled_is_settled_and_flagged(db_path):
    _fixture(db_path, "X", status="cancelled", home=None, away=None)
    _fixture(db_path, "Y", status="final", home=100, away=90, date="2026-12-08")   # played on another date
    _prediction(db_path, "X")
    _prediction(db_path, "Y", date="2026-12-05")
    r = MS.settle_markets(db_path, NOW)
    s = _rows(db_path)
    x, y = s[s["game_id"] == "X"], s[s["game_id"] == "Y"]
    assert (x["status"] == "void").all() and x["result"].isna().all() and x["units"].isna().all()
    assert set(x["void_reason"]) == {"cancelled"}
    assert (y["status"] == "settled").all() and y["void_reason"].isna().all()      # settled like the tracker
    assert set(y["game_date"].astype(str).str[:10]) == {"2026-12-05"}              # prediction date kept
    assert r["integrity"]["played_on_different_date"] == ["Y"]                     # reported, not voided
    assert set(LP.records(db_path)["game_id"]) == {"Y"}                            # voids never count as results


def test_tracker_ledger_and_settlements_agree_on_postponed_rescheduled_cancelled(db_path):
    from nba_edge.performance import build_ledger
    from nba_edge.tracker import settle_detailed
    _fixture(db_path, "P", status="postponed", home=None, away=None)
    _fixture(db_path, "R", status="final", home=100, away=90, date="2026-12-08")
    _fixture(db_path, "C", status="cancelled", home=None, away=None)
    ids = {g: _prediction(db_path, g) for g in "PRC"}
    settle_detailed(db_path)
    MS.settle_markets(db_path, NOW)
    tr = read_sql("SELECT prediction_id, correct FROM predictions", path=db_path).set_index("prediction_id")
    led = build_ledger(db_path, now=NOW)
    led = led[led["market"] == "moneyline"].set_index("game_id")
    ms = _rows(db_path)
    ms = ms[ms["market"] == "moneyline"].set_index("game_id")
    # postponed: pending everywhere
    assert pd.isna(tr.loc[ids["P"], "correct"]) and led.loc["P", "status"] in ("pending", "unpriced")
    assert pd.isna(led.loc["P", "result"]) and "P" not in ms.index
    # rescheduled: the same win everywhere
    assert tr.loc[ids["R"], "correct"] == 1
    assert led.loc["R", "result"] == "win" and ms.loc["R", "status"] == "settled" and ms.loc["R", "result"] == "win"
    # cancelled: void everywhere, never graded
    assert pd.isna(tr.loc[ids["C"], "correct"]) and led.loc["C", "status"] == "void"
    assert ms.loc["C", "status"] == "void" and pd.isna(ms.loc["C", "result"])


def test_settlement_is_idempotent_and_duplicates_are_refused(db_path):
    _fixture(db_path, "G1")
    _prediction(db_path, "G1")
    _market_total(db_path, "G1", 214.0, "under", 215.5)
    first = MS.settle_markets(db_path, NOW)
    second = MS.settle_markets(db_path, NOW)
    assert first["written"] == 4 and second["written"] == 0 and second["already_settled"] == 4
    assert second["integrity"]["duplicates"] == 0
    row = _rows(db_path).iloc[0]
    cols = [c for c in MS.COLUMNS]
    with sqlite3.connect(db_path) as c, pytest.raises(sqlite3.IntegrityError):
        c.execute(f"INSERT INTO market_settlements({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                  tuple(None if pd.isna(row[k]) else row[k] for k in cols))
    assert len(_rows(db_path)) == 4


def test_settlements_immutable_and_predictions_untouched(db_path):
    _fixture(db_path, "G1")
    _prediction(db_path, "G1")
    _market_total(db_path, "G1", 214.0, "under", 215.5)
    before = {t: _hash(db_path, t) for t in ("predictions", "market_predictions")}
    MS.settle_markets(db_path, NOW)
    assert {t: _hash(db_path, t) for t in before} == before                     # history never rewritten
    with sqlite3.connect(db_path) as c:
        for stmt in ("UPDATE market_settlements SET result='win'", "DELETE FROM market_settlements"):
            with pytest.raises(sqlite3.DatabaseError, match="settlements"):
                c.execute(stmt)


def test_integrity_reports_a_score_corrected_after_settlement(db_path):
    _fixture(db_path, "G1", home=110, away=100)
    _prediction(db_path, "G1")
    MS.settle_markets(db_path, NOW)
    _fixture(db_path, "G1", home=111, away=100)                                    # official correction later
    i = MS.integrity(db_path)
    assert i["score_changed_after_settlement"] == ["G1"]
    assert _rows(db_path)["home_pts"].eq(110).all()                                # the record is not rewritten


def test_legacy_spread_total_probability_from_interval():
    sigma = MS.interval_sigma(190.0, 240.0, 0.8)
    assert sigma == pytest.approx(50 / (2 * 1.2815516), rel=1e-6)
    from scipy.stats import norm
    assert MS.selection_prob("total", "over", 210.5, 215.0, sigma) == pytest.approx(1 - norm.cdf((210.5 - 215) / sigma))
    assert MS.selection_prob("spread", "home", -4.5, 6.0, 12.0) == pytest.approx(1 - norm.cdf((4.5 - 6.0) / 12.0))
    assert MS.selection_prob("total", "over", None, 215.0, sigma) is None


# ------------------------------------------------------------------ metrics

def _frame(rows):
    base = {"settlement_id": 0, "prediction_ref": "P0", "source": "legacy", "status": "settled", "tier": None,
            "selection": "home", "line": None, "decimal_odds": None, "units": None, "clv": None,
            "predicted_value": None, "actual_value": None, "prediction_created_at": "2026-12-01T00:00:00Z"}
    df = pd.DataFrame([{**base, "settlement_id": i, "prediction_ref": f"P{i}", **r} for i, r in enumerate(rows)])
    df["game_date"] = pd.to_datetime(df["game_date"])
    return df


def test_markets_and_models_are_never_pooled():
    df = _frame([
        {"game_id": "g1", "game_date": "2026-12-01", "market": "moneyline", "model_version": V004, "result": "win", "model_prob": 0.6},
        {"game_id": "g1", "game_date": "2026-12-01", "market": "total", "model_version": V004, "result": "loss", "model_prob": 0.55,
         "selection": "over", "predicted_value": 220, "actual_value": 210},
        {"game_id": "g1", "game_date": "2026-12-01", "market": "total", "model_version": M001, "result": "win", "model_prob": 0.58,
         "selection": "under", "predicted_value": 212, "actual_value": 210},
    ])
    t = LP.summary_table(LP.records(settlements=df))
    assert set(zip(t["market"], t["model_version"])) == {("moneyline", V004), ("total", V004), ("total", M001)}
    assert len(t) == 3                                                        # no pooled row of any kind
    tot = t.set_index("model_version").loc[M001]
    assert tot["market"] == "total" and tot["accuracy"] == 1.0 and tot["mae"] == 2.0


def test_one_record_per_game_market_and_model():
    df = _frame([
        {"game_id": "g1", "game_date": "2026-12-01", "market": "moneyline", "model_version": V004, "result": "win",
         "model_prob": 0.6, "prediction_created_at": "2026-12-01T10:00:00Z"},
        {"game_id": "g1", "game_date": "2026-12-01", "market": "moneyline", "model_version": V004, "result": "loss",
         "model_prob": 0.4, "prediction_created_at": "2026-12-01T12:00:00Z"},   # a later re-prediction
    ])
    r = LP.records(settlements=df)
    assert len(r) == 1 and r.iloc[0]["result"] == "win"                      # the earliest record counts


def test_probability_and_error_metrics_exact():
    p = pd.Series([0.6, 0.7, 0.8, 0.52])
    y = pd.Series([1, 0, 1, 1])
    m = LP.probability_metrics(p, y)
    assert m["brier"] == pytest.approx(np.mean((p - y) ** 2))
    assert m["log_loss"] == pytest.approx(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    e = LP.error_metrics(pd.Series([220.0, 210.0, 200.0]), pd.Series([210.0, 215.0, 200.0]))
    assert e == {"error_n": 3, "mae": pytest.approx(5.0), "rmse": pytest.approx(np.sqrt(125 / 3)), "bias": pytest.approx(5 / 3)}


def test_calibration_buckets_with_sample_sizes():
    df = pd.DataFrame({"model_prob": [0.51, 0.53, 0.57, 0.66, 0.72, 0.77, 0.85, 0.90, 0.45],
                       "won":        [1,    0,    1,    1,    0,    1,    1,    1,    0]})
    cal = LP.calibration_buckets(df).set_index("bucket")
    assert list(cal.index) == ["<50%", "50–55%", "55–60%", "65–70%", "70–75%", "75–80%", "80%+"]
    assert cal.loc["50–55%", "n"] == 2 and cal.loc["50–55%", "hit_rate"] == 0.5
    assert cal.loc["80%+", "n"] == 2 and cal.loc["80%+", "avg_prob"] == pytest.approx(0.875)
    assert cal.loc["50–55%", "gap"] == pytest.approx(0.5 - 0.52)
    m = LP.probability_metrics(df["model_prob"], df["won"])
    assert m["ece"] == pytest.approx((cal["n"] * cal["gap"].abs()).sum() / cal["n"].sum())


def test_roi_units_clv_and_drawdown_use_verified_prices_only():
    df = _frame([
        {"game_id": f"g{i}", "game_date": f"2026-12-0{i + 1}", "market": "spread", "model_version": V004,
         "result": res, "model_prob": 0.55, "decimal_odds": odds, "units": u, "clv": c}
        for i, (res, odds, u, c) in enumerate([("win", 1.9, 0.9, 0.02), ("loss", 2.0, -1.0, -0.01),
                                               ("loss", 1.9, -1.0, None), ("push", 1.9, 0.0, None),
                                               ("win", None, None, None)])])       # last: no verified price
    b = LP.financial(df)
    assert b["bets"] == 4 and b["units"] == pytest.approx(-1.1) and b["roi"] == pytest.approx(-1.1 / 4)
    assert b["avg_odds"] == pytest.approx(1.925) and b["clv_mean"] == pytest.approx(0.005) and b["clv_n"] == 2
    assert b["max_drawdown"] == pytest.approx(2.0)                                # +0.9 -> -1.1
    r = LP.market_report(df, "spread", V004)
    assert r["covers"] == 2 and r["misses"] == 2 and r["pushes"] == 1 and r["accuracy"] == 0.5   # accuracy: all rows


def test_end_to_end_report_from_database(db_path):
    for gid, h, a in (("G1", 112, 108), ("G2", 101, 99), ("G3", 102, 98)):
        _fixture(db_path, gid, home=h, away=a)
        _prediction(db_path, gid, p_home=0.65)
    _market_total(db_path, "G1", 225.0, "over", 219.5)
    _market_total(db_path, "G2", 205.0, "over", 200.0)
    _market_total(db_path, "G3", 190.0, "under", 199.5)
    MS.settle_markets(db_path, NOW)
    rec = LP.records(db_path)
    t = LP.market_report(rec, "total", M001)
    assert (t["wins"], t["losses"], t["pushes"]) == (1, 1, 1)
    assert t["over_n"] == 1 and t["over_accuracy"] == 1.0 and t["under_n"] == 1 and t["under_accuracy"] == 0.0
    assert t["betting"]["bets"] == 3 and t["betting"]["units"] == pytest.approx(0.91 - 1.0)
    assert t["mae"] == pytest.approx(np.mean([5.0, 5.0, 10.0])) and t["bias"] == pytest.approx(0.0)
    ml = LP.market_report(rec, "moneyline", V004)
    assert (ml["wins"], ml["losses"]) == (3, 0) and ml["model_version"] == V004


# ------------------------------------------------------------------ pipeline, CLI, dashboard

def test_pipeline_settle_step_records_market_outcomes_and_isolates_failures(db_path, monkeypatch):
    from nba_edge import daily_orchestrator as O
    _fixture(db_path, "G1")
    _prediction(db_path, "G1")
    r = O.op_settle(db_path, NOW)
    assert r["processed"] == 1 and r["details"]["markets"]["written"] == 3
    assert O.op_settle(db_path, NOW)["details"]["markets"]["written"] == 0         # repeated run: nothing new
    monkeypatch.setattr(MS, "settle_markets", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    _fixture(db_path, "G2")
    _prediction(db_path, "G2")
    r = O.op_settle(db_path, NOW)
    assert r["processed"] == 1 and "boom" in r["details"]["markets"]["error"]      # winner settlement still ran


def test_live_report_cli(db_path, capsys):
    from nba_edge.ml import cli
    _fixture(db_path, "G1")
    _prediction(db_path, "G1")
    MS.settle_markets(db_path, NOW)
    assert cli.main(["live-report"]) == 0
    out = capsys.readouterr().out
    assert "moneyline" in out and V004 in out and "verified decision-time price" in out


def test_dashboard_names_market_and_model(db_path):
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    from pathlib import Path
    for gid in ("G1", "G2"):
        _fixture(db_path, gid)
        _prediction(db_path, gid)
    _market_total(db_path, "G1", 225.0, "over", 205.5)
    MS.settle_markets(db_path, NOW)
    st.cache_data.clear()
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "streamlit_app.py"), default_timeout=240)
    at.run()
    at.switch_page("app_pages/live_performance.py").run()
    assert not at.exception, at.exception
    assert [t.label for t in at.tabs] == ["Overview", "Moneyline", "Spread", "Totals", "Periods", "Model versions",
                                          "Confidence", "Errors", "Price-rule bets"]
    ov = at.dataframe[0].value
    assert list(ov["market"]) == ["Moneyline", "Spread", "Totals"]                 # one row per market
    md = " ".join(m.value for m in at.markdown)
    assert f"Prediction accuracy · Moneyline · {V004.split('_')[0]}" in md
    assert "Simulated bets · Totals" in md                                         # totals tab names its model
    assert "tracking baseline" in md                                               # never read as real bets
    assert "Price-rule bets" in md


def test_dashboard_warns_about_integrity_issues(db_path):
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    from pathlib import Path
    _fixture(db_path, "G1", home=110, away=100)
    _fixture(db_path, "G2", home=100, away=90, date="2026-12-08")
    _prediction(db_path, "G1")
    _prediction(db_path, "G2", date="2026-12-05")
    MS.settle_markets(db_path, NOW)
    _fixture(db_path, "G1", home=111, away=100)                                    # corrected after settlement
    st.cache_data.clear()
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "streamlit_app.py"), default_timeout=240)
    at.run()
    at.switch_page("app_pages/live_performance.py").run()
    assert not at.exception, at.exception
    w = " ".join(x.value for x in at.warning)
    assert "score corrected after settlement" in w and "G1" in w
    assert "played on a different date" in w and "G2" in w
