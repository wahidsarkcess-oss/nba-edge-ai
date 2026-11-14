"""Phase 2 market intelligence: time alignment, EV, no-vig, movement, disagreement, backtest, immutability."""

import hashlib
import sqlite3
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from nba_edge.db import get_connection, read_sql
from nba_edge.fixtures import upsert_fixtures
from nba_edge.markets.ingest import import_csv, ingest
from nba_edge.markets.intelligence import (
    build_alignment,
    classify_disagreement,
    expected_value,
    select_aligned,
    snapshots_by_bookmaker,
    summary_counts,
)
from nba_edge.markets.market_backtest import run_market_backtest
from nba_edge.markets.movement import movement_table
from nba_edge.markets.odds_math import InvalidOdds, market_summary
from nba_edge.markets.providers import NbaCdnOddsProvider

BOS, LAL = 1610612738, 1610612747
GID = "0022600901"
TIP = "2030-01-10T00:00:00Z"
CREATED = "2030-01-09T12:00:00+00:00"
AFTER_TIP = pd.Timestamp("2030-01-11T00:00:00Z")      # "now" once the game has finished
BEFORE_TIP = pd.Timestamp("2030-01-09T18:00:00Z")     # "now" while the game is upcoming


@pytest.fixture
def mi_db(db_path):
    with get_connection(db_path) as conn:
        for tid, ab, name in ((BOS, "BOS", "Boston Celtics"), (LAL, "LAL", "Los Angeles Lakers")):
            conn.execute("INSERT INTO team_games(game_id, team_id, season, team_abbreviation, team_name, game_date, "
                         "is_home, wl, pts, fgm, fga, fg3m, fg3a, ftm, fta, oreb, dreb, reb, ast, stl, blk, tov, pf, "
                         "min, row_hash) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                         (f"seed{tid}", tid, "2029-30", ab, name, "2029-11-01", 1, "W", 110, 40, 85, 12, 33, 18, 22,
                          10, 34, 44, 25, 7, 5, 13, 19, 240, "x"))
    upsert_fixtures(pd.DataFrame([{
        "game_id": GID, "season": "2029-30", "game_date": "2030-01-09", "tipoff_utc": TIP, "home_team_id": BOS,
        "away_team_id": LAL, "home_team": "BOS", "away_team": "LAL", "status": "scheduled", "status_text": "",
        "home_score": None, "away_score": None, "arena": "X", "is_neutral": 0, "game_type": "regular",
        "source": "test", "updated_at": "2030-01-01T00:00:00Z"}]), db_path)
    return db_path


def _prediction(db, p_home=0.62, created=CREATED, settled=None, version="v004_test"):
    with get_connection(db) as conn:
        cur = conn.execute(
            """INSERT INTO predictions(game_id, created_at, model_version, model_kind, game_date, tipoff_utc,
                   home_team_id, away_team_id, home_team, away_team, home_win_prob, away_win_prob,
                   actual_home_pts, actual_away_pts, actual_winner, correct, settled_at, settlement_source)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (GID, created, version, "production", "2030-01-09", TIP, BOS, LAL, "BOS", "LAL", p_home, 1 - p_home,
             *(settled or (None, None, None, None, None, None))))
        return int(cur.lastrowid)


def _odds(db, captured, home="1.80", away="2.10", book="BookA", extra=None):
    rows = [{"game_id": GID, "home_team": "BOS", "away_team": "LAL", "bookmaker": book, "market": "moneyline",
             "selection": "home", "decimal_odds": home, "captured_at_utc": captured},
            {"game_id": GID, "home_team": "BOS", "away_team": "LAL", "bookmaker": book, "market": "moneyline",
             "selection": "away", "decimal_odds": away, "captured_at_utc": captured}]
    rows = [r for r in rows if r["decimal_odds"] is not None] + (extra or [])
    cols = ["event_id", "game_id", "commence_time_utc", "home_team", "away_team", "bookmaker", "market", "selection",
            "line", "decimal_odds", "captured_at_utc", "source"]
    return import_csv(pd.DataFrame(rows, columns=cols, dtype=object).fillna("").to_csv(index=False).encode(),
                      "t.csv", db)


def _avail(res, pid, ctype, book="BookA"):
    av = res["availability"]
    r = av[(av["prediction_id"] == pid) & (av["comparison_type"] == ctype) & (av["bookmaker"] == book)]
    return r.iloc[0]


# ---------------------------------------------------------------- 1-4 time alignment

def test_decision_closing_and_post_prediction_selection(mi_db):
    pid = _prediction(mi_db)
    _odds(mi_db, "2030-01-09T11:30:00Z", "1.80", "2.10")   # decision-time (30 min before prediction)
    _odds(mi_db, "2030-01-09T15:00:00Z", "1.75", "2.20")   # post-prediction
    _odds(mi_db, "2030-01-09T23:40:00Z", "1.70", "2.25")   # closing (20 min before tipoff)
    _odds(mi_db, "2030-01-10T00:30:00Z", "1.20", "4.50")   # in-play: must never be used
    res = build_alignment(mi_db, now=AFTER_TIP)
    d, c, p = (_avail(res, pid, t) for t in ("decision", "closing", "post_prediction"))
    assert d["captured_at_utc"] == "2030-01-09T11:30:00Z"
    assert c["captured_at_utc"] == "2030-01-09T23:40:00Z"
    assert p["captured_at_utc"] == "2030-01-09T23:40:00Z"   # latest after prediction, before tipoff
    a = res["assessments"]
    assert set(a["comparison_type"]) == {"decision", "closing", "post_prediction"}
    assert not (a["decimal_odds"] == 1.20).any()            # post-tipoff price excluded everywhere


def test_odds_after_prediction_never_used_for_decision(mi_db):
    pid = _prediction(mi_db)
    _odds(mi_db, "2030-01-09T12:00:01Z")  # one second after the prediction
    res = build_alignment(mi_db, now=BEFORE_TIP)
    d = _avail(res, pid, "decision")
    assert not d["available"] and d["reason"] == "Decision-time odds unavailable."
    assert (res["assessments"]["comparison_type"] == "post_prediction").all()


def test_no_closing_substitution_and_closing_only_after_tipoff(mi_db):
    pid = _prediction(mi_db)
    _odds(mi_db, "2030-01-09T23:50:00Z")
    upcoming = build_alignment(mi_db, now=BEFORE_TIP)
    assert not _avail(upcoming, pid, "closing")["available"]
    assert "not started" in _avail(upcoming, pid, "closing")["reason"]
    assert not _avail(upcoming, pid, "decision")["available"]  # closing never substitutes for decision


def test_post_tipoff_prices_excluded(mi_db):
    pid = _prediction(mi_db)
    _odds(mi_db, "2030-01-10T00:05:00Z")  # after tipoff only
    res = build_alignment(mi_db, now=AFTER_TIP)
    assert res["assessments"].empty
    assert all(not _avail_any for _avail_any in res["availability"]["available"])
    assert pid in set(res["availability"]["prediction_id"])


def test_stale_odds_excluded(mi_db, monkeypatch):
    pid = _prediction(mi_db)
    _odds(mi_db, "2030-01-09T09:00:00Z")      # 3 h before the prediction
    _odds(mi_db, "2030-01-09T20:00:00Z", "1.7", "2.2")  # 4 h before tipoff
    monkeypatch.setenv("NBA_EDGE_DECISION_MAX_AGE_MINUTES", "60")
    monkeypatch.setenv("NBA_EDGE_CLOSING_MAX_GAP_MINUTES", "60")
    res = build_alignment(mi_db, now=AFTER_TIP)
    assert "stale" in _avail(res, pid, "decision")["reason"]
    assert "before tipoff" in _avail(res, pid, "closing")["reason"]
    monkeypatch.setenv("NBA_EDGE_DECISION_MAX_AGE_MINUTES", "240")
    assert _avail(build_alignment(mi_db, now=AFTER_TIP), pid, "decision")["available"]


def test_missing_odds_handled(mi_db):
    pid = _prediction(mi_db)
    res = build_alignment(mi_db, now=AFTER_TIP)
    assert res["assessments"].empty
    av = res["availability"][res["availability"]["prediction_id"] == pid]
    assert set(av["comparison_type"]) == {"decision", "closing", "post_prediction"} and not av["available"].any()
    assert av.loc[av["comparison_type"] == "decision", "reason"].iloc[0] == "Decision-time odds unavailable."
    c = summary_counts(res)
    assert c["missing_decision_odds"] == 1 and c["ev_calculations"] == 0


# ---------------------------------------------------------------- 5-9 EV, odds, no-vig, orientation

def test_expected_value_formula():
    assert expected_value(0.65, 1.80) == pytest.approx(0.17)
    assert expected_value(0.5, 2.0) == pytest.approx(0.0)
    assert expected_value(0.4, 2.0) == pytest.approx(-0.2)


@pytest.mark.parametrize("odds", [1.0, 0.99, "abc", -3])
def test_invalid_decimal_odds_rejected(odds):
    with pytest.raises(InvalidOdds):
        expected_value(0.6, odds)


def test_no_vig_and_overround():
    s = market_summary("moneyline", {"home": {"decimal_odds": 1.80, "line": None},
                                     "away": {"decimal_odds": 2.10, "line": None}})
    ih, ia = 1 / 1.80, 1 / 2.10
    assert s["overround"] == pytest.approx(ih + ia)
    assert s["no_vig"]["home"] == pytest.approx(ih / (ih + ia)) and s["no_vig"]["away"] == pytest.approx(ia / (ih + ia))


def test_incomplete_market_no_novig_but_price_ev(mi_db):
    pid = _prediction(mi_db)
    _odds(mi_db, "2030-01-09T11:50:00Z", "1.80", None)   # away side missing
    a = build_alignment(mi_db, now=AFTER_TIP)["assessments"]
    d = a[(a["prediction_id"] == pid) & (a["comparison_type"] == "decision")]
    assert list(d["selection"]) == ["home"]                # away not invented
    r = d.iloc[0]
    assert r["market_status"] == "incomplete" and pd.isna(r["no_vig_probability"]) and pd.isna(r["prob_diff_pp"])
    assert r["disagreement_class"] is None
    assert r["expected_value"] == pytest.approx(0.62 * 1.80 - 1)


def test_home_away_probability_mapping(mi_db):
    pid = _prediction(mi_db, p_home=0.30)
    _odds(mi_db, "2030-01-09T11:50:00Z", "3.00", "1.40")
    a = build_alignment(mi_db, now=AFTER_TIP)["assessments"]
    d = a[(a["prediction_id"] == pid) & (a["comparison_type"] == "decision")].set_index("selection")
    assert d.loc["home", "model_probability"] == pytest.approx(0.30)
    assert d.loc["away", "model_probability"] == pytest.approx(0.70)
    assert d.loc["home", "decimal_odds"] == 3.00 and d.loc["away", "decimal_odds"] == 1.40
    assert d.loc["away", "expected_value"] == pytest.approx(0.70 * 1.40 - 1)
    assert d.loc["home", "prob_diff_pp"] == pytest.approx(-d.loc["away", "prob_diff_pp"])


# ---------------------------------------------------------------- 10-11 movement

def test_market_movement_and_separate_bookmakers(mi_db):
    _odds(mi_db, "2030-01-09T10:00:00Z", "1.80", "2.10", book="BookA")
    _odds(mi_db, "2030-01-09T20:00:00Z", "1.60", "2.45", book="BookA")
    _odds(mi_db, "2030-01-09T10:00:00Z", "1.90", "2.00", book="BookB")   # only one snapshot
    mv = movement_table(GID, mi_db).set_index(["bookmaker", "selection"])
    a = mv.loc[("BookA", "home")]
    assert (a["earliest_captured_odds"], a["latest_pregame_odds"], a["snapshots"]) == (1.80, 1.60, 2)
    assert a["price_change"] == pytest.approx(-0.20)
    assert a["price_change_pct"] == pytest.approx((1.60 / 1.80 - 1) * 100)
    assert a["implied_prob_change_pp"] == pytest.approx((1 / 1.60 - 1 / 1.80) * 100)
    nv0 = (1 / 1.80) / (1 / 1.80 + 1 / 2.10)
    nv1 = (1 / 1.60) / (1 / 1.60 + 1 / 2.45)
    assert a["no_vig_change_pp"] == pytest.approx((nv1 - nv0) * 100)
    b = mv.loc[("BookB", "home")]
    assert b["snapshots"] == 1 and pd.isna(b["price_change"])   # not mixed with BookA; no fake "0 movement"
    assert b["earliest_captured_odds"] == 1.90


def test_feed_reported_opening_is_labelled_separately(mi_db):
    payload = {"games": [{"gameId": GID, "homeTeamId": str(BOS), "awayTeamId": str(LAL), "markets": [
        {"name": "2way", "books": [{"name": "Feed", "countryCode": "US", "outcomes": [
            {"type": "home", "odds": "1.70", "opening_odds": "1.55"}, {"type": "away", "odds": "2.20",
                                                                        "opening_odds": "2.50"}]}]}]}]}
    ingest(NbaCdnOddsProvider(payload=payload), mi_db)
    mv = movement_table(GID, mi_db, pre_tipoff_only=False).set_index(["bookmaker", "selection"])
    r = mv.loc[("Feed (US)", "home")]
    assert r["feed_opening_odds"] == 1.55 and r["earliest_captured_odds"] == 1.70


# ---------------------------------------------------------------- 14-15 backtest eligibility

def test_backtest_eligibility_and_exclusions(mi_db):
    _prediction(mi_db)                                                         # no result
    p2 = _prediction(mi_db, settled=(110, 100, "BOS", 1, "2030-01-10T03:00:00Z", "results table"),
                     version="v005_test")  # settled, no odds yet (one prediction per fixture and model version)
    res = run_market_backtest(mi_db, now=AFTER_TIP)
    assert (res["excluded_missing_results"], res["excluded_missing_decision_odds"], res["valid_comparisons"]) == (1, 1, 0)
    _odds(mi_db, "2030-01-09T11:45:00Z", "1.80", "2.10")
    _odds(mi_db, "2030-01-09T23:45:00Z", "1.65", "2.35")
    res = run_market_backtest(mi_db, now=AFTER_TIP)
    assert res["valid_comparisons"] == 1 and res["small_sample"]
    assert res["model"]["n"] == 1 and res["rows"]["prediction_id"].tolist() == [p2]
    expected_mkt = (1 / 1.80) / (1 / 1.80 + 1 / 2.10)
    assert res["rows"]["market_home_prob"].iloc[0] == pytest.approx(expected_mkt)
    cl = res["closing_line"]
    assert cl["pairs"] >= 1  # decision and closing are different snapshots
    assert res["closing_benchmark"]["n"] == 1


# ---------------------------------------------------------------- 16-18 immutability

def _artifact_hashes():
    root = Path(__file__).resolve().parent.parent / "artifacts"
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file()} \
        if root.exists() else {}


def test_predictions_settlements_and_artifacts_untouched(mi_db):
    pid = _prediction(mi_db, settled=(101, 99, "BOS", 1, "2030-01-10T03:00:00Z", "results table"))
    _odds(mi_db, "2030-01-09T11:45:00Z")
    before_pred = read_sql("SELECT * FROM predictions", path=mi_db)
    before_art = _artifact_hashes()
    build_alignment(mi_db, now=AFTER_TIP)
    run_market_backtest(mi_db, now=AFTER_TIP)
    movement_table(GID, mi_db)
    pd.testing.assert_frame_equal(read_sql("SELECT * FROM predictions", path=mi_db), before_pred)
    assert _artifact_hashes() == before_art
    with pytest.raises(sqlite3.IntegrityError):  # settlement outcomes still protected
        with get_connection(mi_db) as conn:
            conn.execute("UPDATE predictions SET correct=0 WHERE prediction_id=?", (pid,))


def test_odds_snapshots_unchanged_by_engine(mi_db):
    _prediction(mi_db)
    _odds(mi_db, "2030-01-09T11:45:00Z")
    snaps = read_sql("SELECT * FROM odds_snapshots", path=mi_db)
    quotes = read_sql("SELECT * FROM market_quotes", path=mi_db)
    build_alignment(mi_db, now=AFTER_TIP)
    pd.testing.assert_frame_equal(read_sql("SELECT * FROM odds_snapshots", path=mi_db), snaps)
    pd.testing.assert_frame_equal(read_sql("SELECT * FROM market_quotes", path=mi_db), quotes)


# ---------------------------------------------------------------- 19-20 disagreement & reproducibility

def test_disagreement_thresholds_configurable(monkeypatch):
    assert [classify_disagreement(x) for x in (2.9, 3.0, 4.99, 5.0, 7.9, 8.0, -9)] == \
        ["small", "moderate", "moderate", "large", "large", "very large", "very large"]
    assert classify_disagreement(None) is None
    monkeypatch.setenv("NBA_EDGE_DISAGREEMENT_PP", "1,2,10")
    assert classify_disagreement(5) == "large"
    monkeypatch.setenv("NBA_EDGE_DISAGREEMENT_PP", "5,3,8")
    with pytest.raises(ValueError):
        classify_disagreement(4)


def test_repeatable_calculations_and_immutable_assessments(mi_db):
    _prediction(mi_db)
    _odds(mi_db, "2030-01-09T11:45:00Z")
    a1 = build_alignment(mi_db, now=AFTER_TIP)["assessments"].sort_values("calc_key").reset_index(drop=True)
    a2 = build_alignment(mi_db, now=AFTER_TIP)["assessments"].sort_values("calc_key").reset_index(drop=True)
    pd.testing.assert_frame_equal(a1, a2)  # identical values AND identical original calculation timestamp
    assert read_sql("SELECT COUNT(*) n FROM market_assessments", path=mi_db)["n"][0] == len(a1)
    for col in ("prediction_id", "model_version", "snapshot_id", "bookmaker", "market_key", "selection",
                "calculated_at_utc", "method_version"):
        assert a1[col].notna().all()
    with pytest.raises(sqlite3.IntegrityError):
        with get_connection(mi_db) as conn:
            conn.execute("UPDATE market_assessments SET expected_value=9")


def test_select_aligned_pure_function():
    snaps = [{"snapshot_id": i, "captured_at_utc": t, "quotes": {}, "summary": {}} for i, t in
             enumerate(["2030-01-09T11:00:00Z", "2030-01-09T11:59:00Z", "2030-01-09T13:00:00Z",
                        "2030-01-10T00:01:00Z"])]
    sel = select_aligned(snaps, CREATED, TIP, now=AFTER_TIP)
    assert sel["decision"]["snapshot"]["snapshot_id"] == 1
    assert sel["post_prediction"]["snapshot"]["snapshot_id"] == 2
    assert sel["closing"]["snapshot"] is None and "before tipoff" in sel["closing"]["reason"]  # 11 h gap


# ---------------------------------------------------------------- UI

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


@pytest.mark.parametrize("page", ["market_intelligence", "ev_explorer", "market_movement", "model_vs_market",
                                  "market_backtesting"])
def test_intelligence_pages(mi_db, page):
    st.cache_data.clear()
    _prediction(mi_db, created="2030-01-09T12:00:00+00:00")
    _odds(mi_db, "2030-01-09T11:45:00Z")
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.switch_page(f"app_pages/{page}.py").run()
    assert not at.exception, at.exception
    if page == "ev_explorer":
        labels = [m.label for m in at.metric]
        assert "Expected value / unit" in labels and "No-vig probability" in labels
        assert "not a betting recommendation" in " ".join(str(w.proto) for w in at.warning)
    st.cache_data.clear()


def test_intelligence_pages_empty(db_path):
    for page in ("market_intelligence", "ev_explorer", "market_movement", "model_vs_market", "market_backtesting"):
        st.cache_data.clear()
        at = AppTest.from_file(APP, default_timeout=120)
        at.run()
        at.switch_page(f"app_pages/{page}.py").run()
        assert not at.exception, (page, at.exception)
