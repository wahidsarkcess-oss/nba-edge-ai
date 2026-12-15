"""Phase 3A: read-only intelligence service, Match Centre data, research notes and page rendering."""

from __future__ import annotations

import hashlib
import sqlite3
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from nba_edge import intelligence as I
from nba_edge import market_settlement as MS
from nba_edge import match_centre as M

NOW = pd.Timestamp("2026-12-10T12:00:00Z")
V004, V003, M001 = "v004_test", "v003_test", "m001_test"
APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")
CHAMPS = {"moneyline": {"version": V004, "engine": "legacy"}, "spread": {"version": V004, "engine": "legacy"},
          "total": {"version": M001, "engine": "market"}}


def _fixture(db, gid, home="BOS", away="LAL", hid=1, aid=2, status="final", hs=110, as_=100, d="2026-12-05",
             tip=None):
    tip = tip or f"{d}T23:00:00Z"
    with sqlite3.connect(db) as c:
        c.execute("""INSERT OR REPLACE INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id, away_team_id,
                     home_team, away_team, status, home_score, away_score, updated_at)
                     VALUES (?, '2026-27', ?, ?, ?, ?, ?, ?, ?, ?, ?, '2026-12-06T00:00:00Z')""",
                  (gid, d, tip, hid, aid, home, away, status, hs, as_))


def _prediction(db, gid, home="BOS", away="LAL", hid=1, aid=2, p_home=0.7, total=215.0, margin=6.0, version=V004,
                d="2026-12-05", elo=0.65, created=None, tip=None):
    created = created or f"{d}T15:00:00+00:00"
    tip = tip or f"{d}T23:00:00Z"
    with sqlite3.connect(db) as c:
        return c.execute("""INSERT INTO predictions(game_id, created_at, model_version, model_kind, game_date,
                            tipoff_utc, home_team_id, away_team_id, home_team, away_team, home_win_prob, away_win_prob,
                            pred_total, pred_margin, total_lo, total_hi, margin_lo, margin_hi, interval_level,
                            elo_home_prob, uncertainty, lineup_complete)
                            VALUES (?, ?, ?, 'production', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0.8, ?, 'lean', 1)""",
                         (gid, created, version, d, tip, hid, aid, home, away, p_home, 1 - p_home, total, margin,
                          total - 25, total + 25, margin - 16, margin + 16, elo)).lastrowid


def _market_total(db, gid, value, selection, line, prob=0.6, d="2026-12-05", home="BOS", away="LAL", hid=1, aid=2):
    with sqlite3.connect(db) as c:
        return c.execute("""INSERT INTO market_predictions(game_id, created_at, tipoff_utc, game_date, home_team_id,
                            away_team_id, home_team, away_team, model_version, method_version, market, pred_value,
                            sigma, selection, line, model_prob, push_prob, bookmaker, decimal_odds, other_odds, tier)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'mp-1.0', 'total', ?, 18.0, ?, ?, ?, 0.0, 'DK', 1.91,
                                    1.91, 'MODERATE')""",
                         (gid, f"{d}T15:01:00+00:00", f"{d}T23:00:00Z", d, hid, aid, home, away, M001, value,
                          selection, line, prob)).lastrowid


def _quotes(db, gid, captured="2026-12-05T20:00:00Z", total_line=214.5):
    with sqlite3.connect(db) as c:
        sid = c.execute("""INSERT INTO odds_snapshots(provider, bookmaker, external_event_id, game_id, captured_at_utc,
                           commence_time_utc, pre_tipoff, raw_payload, payload_hash, import_status, created_at_utc)
                           VALUES ('test', 'BookA', ?, ?, ?, '2026-12-05T23:00:00Z', 1, '{}', ?, 'mapped', ?)""",
                        (f"ev-{gid}", gid, captured, f"h-{gid}-{captured}", captured)).lastrowid
        rows = [("moneyline", "home", None, 1.50), ("moneyline", "away", None, 2.70),
                ("spread", "home", -5.5, 1.91), ("spread", "away", 5.5, 1.91),
                ("total", "over", total_line, 1.91), ("total", "under", total_line, 1.91)]
        for mk, sel, line, odds in rows:
            c.execute("""INSERT INTO market_quotes(snapshot_id, game_id, bookmaker, market_key, market_name, selection,
                         provider_selection, line, decimal_odds, implied_probability, captured_at_utc, source_event_id)
                         VALUES (?, ?, 'BookA', ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                      (sid, gid, mk, mk, sel, sel, line, odds, 1 / odds, captured, f"ev-{gid}"))


def _hash(db, table):
    h = hashlib.sha256()
    with sqlite3.connect(db) as c:
        for r in c.execute(f"SELECT * FROM {table} ORDER BY rowid"):
            h.update(repr(r).encode())
    return h.hexdigest()


@pytest.fixture
def league(db_path):
    """Three settled games, one postponed (pending) and one future game; a v004 and an older v003 record, and m001
    totals on two games."""
    _fixture(db_path, "G1", d="2026-12-01", hs=112, as_=100)                       # BOS by 12, total 212
    _fixture(db_path, "G2", home="LAL", away="BOS", hid=2, aid=1, d="2026-12-02", hs=99, as_=105)  # back-to-back
    _fixture(db_path, "G3", home="NYK", away="BOS", hid=3, aid=1, d="2026-12-05", hs=120, as_=118)
    _fixture(db_path, "G4", status="postponed", hs=None, as_=None, d="2026-12-06")
    _fixture(db_path, "G5", status="scheduled", hs=None, as_=None, d="2026-12-12")
    _prediction(db_path, "G1", d="2026-12-01", p_home=0.70, total=210.0, margin=8.0, elo=0.70)
    _prediction(db_path, "G2", home="LAL", away="BOS", hid=2, aid=1, d="2026-12-02", p_home=0.60, total=240.0,
                margin=4.0, elo=0.35)
    _prediction(db_path, "G3", home="NYK", away="BOS", hid=3, aid=1, d="2026-12-05", p_home=0.40, total=230.0,
                margin=-3.0, elo=0.50)
    _prediction(db_path, "G3", home="NYK", away="BOS", hid=3, aid=1, d="2026-12-05", version=V003, p_home=0.55,
                total=225.0, margin=2.0, elo=0.50)
    _prediction(db_path, "G4", d="2026-12-06")
    _prediction(db_path, "G5", d="2026-12-12")
    _market_total(db_path, "G1", 214.0, "over", 210.5, prob=0.58, d="2026-12-01")
    _market_total(db_path, "G3", 232.0, "over", 236.5, prob=0.40, d="2026-12-05", home="NYK", away="BOS", hid=3,
                  aid=1)
    MS.settle_markets(db_path, NOW)
    return db_path


# ------------------------------------------------------------------ data access, separation, attribution

def test_overview_keeps_markets_and_models_apart(league):
    rec = I.records(league)
    ov = I.overview(rec)
    pairs = set(zip(ov["market"], ov["model_version"]))
    assert pairs == {("moneyline", V004), ("spread", V004), ("total", V004), ("moneyline", V003), ("spread", V003),
                     ("total", V003), ("total", M001)}                               # never pooled
    ml = ov[(ov["market"] == "moneyline") & (ov["model_version"] == V004)].iloc[0]
    assert ml["settled"] == 3 and ml["accuracy_n"] == 3                                # G4 pending, G5 future
    assert ml["accuracy"] == pytest.approx(1 / 3)                                      # G1 won; G2, G3 lost
    assert pd.isna(ml["mae"]) and ml["error_n"] == 0                                   # no error for moneyline
    m1 = ov[ov["model_version"] == M001].iloc[0]
    assert m1["settled"] == 2 and m1["market"] == "total"


def test_missing_data_is_never_shown_as_zero(league):
    ov = I.overview(I.records(league))
    ml = ov[(ov["market"] == "moneyline") & (ov["model_version"] == V004)].iloc[0]
    assert ml["bets"] == 0 and (ml["roi"] is None or pd.isna(ml["roi"]))               # no verified price
    assert I.with_n(None, 0) == "– (n=0)" and I.with_n(float("nan"), 5) == "– (n=5)"
    assert I.with_n(0.5, 12) == "50.0% (n=12)" and I.with_n(1.25, 3, "pts") == "1.2 (n=3)"


def test_date_market_and_model_filters(league):
    rec = I.records(league)
    f = I.apply_filters(rec, I.Filters(start=date(2026, 12, 2), end=date(2026, 12, 4)))
    assert set(f["game_id"]) == {"G2"}
    f = I.apply_filters(rec, I.Filters(markets=("total",), models=(M001,)))
    assert set(f["market"]) == {"total"} and set(f["model_version"]) == {M001} and len(f) == 2
    assert I.model_versions(rec, "total") == [M001, V003, V004]


def test_coverage_counts_pending_and_settled_games(league):
    c = I.coverage(league, NOW)                                                      # fixed clock: G5 stays in the future
    assert c["predicted_games"] == 5 and c["settled_games"] == 3
    assert c["pending_by_reason"] == {"postponed": 1, "not started": 1} and c["pending_games"] == 2
    assert c["coverage"] == 1.0                                                       # every finished game settled


def test_version_comparison_is_history_only(league):
    cv = I.compare_versions(I.records(league), "moneyline")
    assert list(cv["model_version"]) == [V003, V004]
    assert cv.loc[cv["model_version"] == V003, "settled"].item() == 1


# ------------------------------------------------------------------ pre-game context and team analytics

def test_back_to_back_and_strength_come_from_pre_game_information(league):
    ctx = I.game_context(league).set_index("game_id")
    assert ctx.loc["G2", "away_b2b"] == True and ctx.loc["G2", "away_rest"] == 1      # BOS played G1 the day before
    assert ctx.loc["G1", "home_b2b"] is None                                          # first game: unknown schedule
    assert ctx.loc["G2", "elo_home_prob"] == pytest.approx(0.35)
    assert ctx.loc["G1", "projected_total"] == pytest.approx(210.0)
    rec = I.records(league)
    s = I.situations(rec, I.game_context(league), "moneyline", V004, "rest").set_index("group")
    assert s.loc["Both on back-to-back", "n"] == 1                                   # LAL also played G1
    assert s["n"].sum() == 3                                                          # each game once
    st_ = I.situations(rec, I.game_context(league), "moneyline", V004, "strength").set_index("group")
    assert set(st_.index) == {"Home: Favourite (Elo > 60%)", "Home: Underdog (Elo < 40%)", "Home: Even (Elo 40–60%)"}


def test_team_rows_sign_spread_error_from_each_team(league):
    rec, ctx = I.records(league), I.game_context(league)
    tr = I.team_rows(rec, ctx, "spread", V004)
    g1 = tr[tr["game_id"] == "G1"].set_index("venue")
    assert g1.loc["Home", "team_error"] == pytest.approx(8.0 - 12.0)                  # BOS home: predicted 8, won by 12
    assert g1.loc["Away", "team_error"] == pytest.approx(-(8.0 - 12.0))
    assert len(tr) == 2 * 3


def test_small_samples_are_listed_but_never_ranked(league):
    rec, ctx = I.records(league), I.game_context(league)
    tt = I.team_table(I.team_rows(rec, ctx, "total", V004), "total")
    assert tt["rank"].isna().all() and not tt["sample_ok"].any()                       # n < MIN_TEAM_SAMPLE
    assert tt.set_index("team").loc["BOS", "n"] == 3
    ranked = I.team_table(I.team_rows(rec, ctx, "total", V004), "total", min_n=2)
    r = ranked.set_index("team")
    assert r.loc[["BOS", "LAL"], "rank"].notna().all() and pd.isna(r.loc["NYK", "rank"])   # NYK: 1 game


def test_team_splits_and_matchups(league):
    rec, ctx = I.records(league), I.game_context(league)
    tr = I.team_rows(rec, ctx, "moneyline", V004)
    sp = I.team_splits(tr, "BOS", "moneyline")
    venue = sp[sp["split"] == "Venue"].set_index("group")
    assert venue.loc["Home", "n"] == 1 and venue.loc["Away", "n"] == 2
    mm = I.matchups(tr, "moneyline")
    assert mm.set_index("matchup").loc["BOS vs LAL", "n"] == 2


def test_final_total_split_is_separate_from_projected(league):
    rec, ctx = I.records(league), I.game_context(league)
    proj = I.situations(rec, ctx, "total", V004, "projected").set_index("group")
    final = I.situations(rec, ctx, "total", V004, "final").set_index("group")
    assert proj.loc["High (> 235)", "n"] == 1                                         # G2 projected 240
    assert final.loc["High (> 235)", "n"] == 1 and final.loc["Low (< 220)", "n"] == 2   # G3 final 238


def test_public_record_uses_the_active_model_only(league):
    pub = I.public_record(I.records(league), CHAMPS).set_index("market")
    assert pub.loc["total", "model_version"] == M001 and pub.loc["total", "settled"] == 2
    assert pub.loc["moneyline", "settled"] == 3 and pub.loc["moneyline", "record"] == "1-2-0"
    empty = I.public_record(I.records(league).iloc[0:0], CHAMPS)
    assert (empty["settled"] == 0).all() and empty["accuracy"].isna().all()


def test_no_data_states(db_path):
    rec = I.records(db_path)
    assert rec.empty and I.overview(rec).empty and I.model_versions(rec) == []
    assert I.team_table(pd.DataFrame(), "moneyline").empty
    assert I.coverage(db_path)["coverage"] is None


# ------------------------------------------------------------------ Match Centre

def _register_total_champion(monkeypatch):
    from nba_edge.ml import promotion as pr
    pr._save_registry({"champion": None, "versions": [M001], "market_champions": {"total": M001}, "history": []})
    monkeypatch.setattr("nba_edge.active_models.active_champions", lambda *a, **k: CHAMPS)


def test_match_centre_reads_stored_records_and_verified_prices(league, monkeypatch):
    _register_total_champion(monkeypatch)
    _quotes(league, "G3", captured="2026-12-05T20:00:00Z", total_line=236.5)
    before = {t: _hash(league, t) for t in ("predictions", "market_predictions", "market_settlements")}
    games = M.slate(date(2026, 12, 5), league)
    assert {t: _hash(league, t) for t in before} == before                          # nothing written
    g = games[0]
    assert g["game_id"] == "G3" and g["ml_version"] == V004                         # the champion's record, not v003
    assert g["p_home"] == pytest.approx(0.40) and g["winner"] == "BOS"
    assert g["total_version"] == M001 and g["total"] == pytest.approx(232.0)
    assert g["over_under"]["p_over"] == pytest.approx(0.40) and "stored by m001" in g["over_under"]["basis"]
    assert g["prices"]["moneyline"].iloc[0]["home_odds"] == 1.50
    assert g["market_p_home"] == pytest.approx((1 / 1.5) / (1 / 1.5 + 1 / 2.7))
    assert g["disagreement"]["champion_vs_legacy_total_pts"] == pytest.approx(2.0)


def test_match_centre_without_odds_invents_nothing(league):
    g = M.slate(date(2026, 12, 1), league)[0]                                      # no quotes, legacy totals
    assert all(p.empty for p in g["prices"].values())
    assert g["market_p_home"] is None and g["over_under"] is None
    assert g["disagreement"]["model_vs_market_pp"] is None
    assert any("No verified bookmaker price" in x for x in g["limitations"])
    assert M.slate(date(2026, 12, 20), league) == []


def test_quotes_after_tipoff_are_ignored(league):
    _quotes(league, "G3", captured="2026-12-06T02:00:00Z")                          # after the 23:00Z tip
    g = M.slate(date(2026, 12, 5), league)[0]
    assert all(p.empty for p in g["prices"].values())


# ------------------------------------------------------------------ research notes (local storage)

def test_research_notes_local_round_trip(tmp_path, monkeypatch):
    from nba_edge import research_notes as RN
    monkeypatch.delenv("NBA_EDGE_STORAGE_REPO", raising=False)
    monkeypatch.setenv("NBA_EDGE_NOTES_PATH", str(tmp_path / "notes.json"))
    assert RN.can_save() and RN.load() == []
    n = RN.add("Rest effect", "Check back-to-back totals", "rest, totals", "total")
    assert RN.load()[0]["tags"] == ["rest", "totals"]
    RN.delete(n["id"])
    assert RN.load() == [] and len(RN.load(include_deleted=True)) == 1
    with pytest.raises(ValueError):
        RN.add("", "   ")


# ------------------------------------------------------------------ pages

def _app(monkeypatch, tmp_path):
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("NBA_EDGE_NOTES_PATH", str(tmp_path / "notes.json"))
    monkeypatch.setattr("nba_edge.ui.intel.active_champions", lambda *a, **k: CHAMPS)
    monkeypatch.setattr("nba_edge.active_models.active_champions", lambda *a, **k: CHAMPS)
    st.cache_data.clear()
    at = AppTest.from_file(APP, default_timeout=240)
    at.run()
    assert not at.exception, at.exception
    return at


PAGES = ("intelligence", "team_intelligence", "match_centre", "performance_record", "workspace")


def test_pages_render_with_data(league, monkeypatch, tmp_path):
    at = _app(monkeypatch, tmp_path)
    for p in PAGES:
        at.switch_page(f"app_pages/{p}.py").run()
        assert not at.exception, (p, at.exception)
    at.switch_page("app_pages/intelligence.py").run()
    labels = [m.label for m in at.metric]
    assert "Accuracy · n=3" in labels                                               # sample size beside the value
    assert any(m.label.startswith("ROI") and m.value == "–" for m in at.metric)       # no prices: dash, not 0
    at.switch_page("app_pages/performance_record.py").run()
    assert any(m.label == "Record (W-L-P) · n=3" and m.value == "1-2-0" for m in at.metric)


def test_pages_render_without_data(db_path, monkeypatch, tmp_path):
    at = _app(monkeypatch, tmp_path)
    for p in PAGES:
        at.switch_page(f"app_pages/{p}.py").run()
        assert not at.exception, (p, at.exception)


def test_pages_never_write_prediction_or_settlement_records(league, monkeypatch, tmp_path):
    before = {t: _hash(league, t) for t in ("predictions", "market_predictions", "market_settlements")}
    at = _app(monkeypatch, tmp_path)
    for p in PAGES:
        at.switch_page(f"app_pages/{p}.py").run()
    assert {t: _hash(league, t) for t in before} == before
