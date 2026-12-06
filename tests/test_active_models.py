"""UI consistency after a market-specific promotion: one resolver decides which total is shown and names its model.

Covers: market-specific champion selection (same rule as the live predictor), active_total in every state,
read-only behaviour, ledger labelling, historical ledger records unchanged by promotion, and the pages
(Daily Games, Prediction Tracker, Ensemble Predictions, Performance Ledger) plus `markets performance`.
"""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from nba_edge import active_models as am
from nba_edge.db import read_sql
from nba_edge.ml import promotion as pr
from tests.test_market_predict import _fixture

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")
NOW = datetime(2000, 1, 1, tzinfo=UTC)


# ---------------------------------------------------------------- resolver, no models needed

@pytest.fixture
def mdir(tmp_path, monkeypatch):
    monkeypatch.setenv("NBA_EDGE_MARKET_MODELS_DIR", str(tmp_path / "mm"))
    pr._save_registry({"champion": None, "versions": ["m001_x", "m002_y"], "history": []})


def test_banner_and_champions_follow_the_predictor_rule(mdir):
    from nba_edge.market_predict import market_assignments
    for setup in ([], [("total", "m001_x")], [("overall", "m002_y"), ("total", "m001_x")]):
        pr._save_registry({"champion": None, "versions": ["m001_x", "m002_y"], "history": []})
        for mk, v in setup:
            pr.set_champion(v, "t") if mk == "overall" else pr.set_market_champion(mk, v, "t")
        ch = am.active_champions(legacy_version="v004_z")
        assign = market_assignments()
        for mk in ("moneyline", "spread", "total"):
            assert ch[mk]["version"] == assign.get(mk, "v004_z")
            assert ch[mk]["engine"] == ("market" if mk in assign else "legacy")
    pr._save_registry({"champion": None, "versions": ["m001_x"], "history": []})
    pr.set_market_champion("total", "m001_x", "t")
    assert am.champion_banner(am.active_champions(legacy_version="v004_z")) == \
        "TOTALS: m001 · MONEYLINE: v004 · SPREAD: v004"


def _legacy_row(db, gid, total=220.0, version="v004_z"):
    with sqlite3.connect(db) as c:
        c.execute("""INSERT INTO predictions (game_id, created_at, model_version, model_kind, game_date, home_team_id,
                     away_team_id, home_team, away_team, home_win_prob, away_win_prob, pred_total, total_lo, total_hi)
                     VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                  (gid, "2026-01-01T00:00:00+00:00", version, "production", "2026-01-02", 1, 2, "H", "A", 0.6, 0.4,
                   total, total - 20, total + 20))


def _market_row(db, gid, version, value=230.0, sigma=18.0):
    with sqlite3.connect(db) as c:
        c.execute("""INSERT INTO market_predictions (game_id, created_at, game_date, home_team_id, away_team_id,
                     model_version, method_version, market, pred_value, sigma, tier, reasons_json, details_json)
                     VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                  (gid, "2026-01-01T00:00:00+00:00", "2026-01-02", 1, 2, version, "mp-1.0", "total", value, sigma,
                   "NO BET", "[]", "{}"))


def test_active_total_in_every_state(db_path, mdir):
    _legacy_row(db_path, "G1", 220.0)
    _legacy_row(db_path, "G2", 210.0)
    # no totals champion -> legacy record, flagged as the champion's number
    a = am.active_total("G1", db_path)
    assert (a["value"], a["label"], a["source"], a["is_champion"], a["note"]) == (220.0, "v004", "predictions", True, None)
    # totals champion without a prediction for the game -> legacy number, clearly labelled, with the reason
    pr.set_market_champion("total", "m001_x", "t")
    a = am.active_total("G1", db_path)
    assert a["value"] == 220.0 and a["label"] == "v004" and not a["is_champion"] and "m001" in a["note"]
    # champion prediction exists -> that number, 80 % normal interval, champion version
    _market_row(db_path, "G1", "m001_x", 230.0, 18.0)
    _market_row(db_path, "G1", "m002_y", 999.0, 18.0)          # another model's row is never shown
    a = am.active_total("G1", db_path)
    assert a["value"] == 230.0 and a["version"] == "m001_x" and a["is_champion"] and a["note"] is None
    assert a["lo"] == pytest.approx(230.0 - 1.2816 * 18, abs=0.01)
    # vectorised version agrees row by row
    rows = read_sql("SELECT * FROM predictions ORDER BY game_id", path=db_path)
    v = am.active_totals(rows, db_path)
    assert v["active_total"].tolist() == [230.0, 210.0]
    assert v["active_total_model"].tolist() == ["m001_x", "v004_z"]
    assert v["active_total_note"].isna().tolist() == [True, False]
    # rollback -> back to the legacy record
    pr.rollback_market("total")
    assert am.active_total("G1", db_path)["label"] == "v004"


def test_resolver_is_read_only_on_a_database_without_market_table(tmp_path, mdir, monkeypatch):
    db = tmp_path / "bare.db"
    with sqlite3.connect(db) as c:
        c.execute("PRAGMA journal_mode=WAL")                    # as every project database already is
        c.execute("CREATE TABLE predictions (prediction_id INTEGER PRIMARY KEY, game_id TEXT, model_version TEXT, "
                  "pred_total REAL, total_lo REAL, total_hi REAL)")
        c.execute("INSERT INTO predictions (game_id, model_version, pred_total) VALUES ('G', 'v004_z', 215)")
    sqlite3.connect(db).execute("PRAGMA wal_checkpoint(TRUNCATE)").close()
    before = db.read_bytes()
    pr.set_market_champion("total", "m001_x", "t")
    assert am.active_total("G", db)["value"] == 215.0
    assert am.active_totals(read_sql("SELECT * FROM predictions", path=db), db)["active_total"].tolist() == [215.0]
    sqlite3.connect(db).execute("PRAGMA wal_checkpoint(TRUNCATE)").close()
    assert db.read_bytes() == before                           # nothing created, nothing written
    assert sqlite3.connect(db).execute("SELECT name FROM sqlite_master WHERE name='market_predictions'").fetchone() \
        is None


def test_ledger_annotation_and_conflicts():
    lg = pd.DataFrame({"game_id": ["G", "G", "G", "H"], "market": ["total", "total", "moneyline", "total"],
                       "model_version": ["v004_z", "m001_x", "v004_z", "v004_z"],
                       "selection": ["over", "under", "home", "over"]})
    ch = {"total": {"version": "m001_x"}, "moneyline": {"version": "v004_z"}, "spread": {"version": "v004_z"}}
    out = am.annotate_ledger(lg, ch)
    assert out["model"].tolist() == ["v004", "m001", "v004", "v004"]
    assert out["active_for_market"].tolist() == [False, True, True, False]
    assert list(am.conflicting_totals(out).index) == ["G"]
    assert lg.columns.tolist() == ["game_id", "market", "model_version", "selection"]   # input untouched


# ---------------------------------------------------------------- with real models (legacy v + totals champion)

@pytest.fixture
def ui_env(player_db, tmp_path, monkeypatch, fast_cfg):
    monkeypatch.setenv("NBA_EDGE_MIN_GAMES_PER_SEASON", "50")
    monkeypatch.setenv("NBA_EDGE_MARKET_MODELS_DIR", str(tmp_path / "market_models"))
    from nba_edge.daily import predict_fixture
    from nba_edge.features import load_team_games
    from nba_edge.market_predict import predict_markets
    from nba_edge.ml import registry
    from nba_edge.ml.lineup import compute_lineup_table, load_player_rows
    from nba_edge.ml.market_models import MarketConfig, run_production
    from nba_edge.ml.matchups import build_matchups
    from nba_edge.ml.ratings import RatingParams
    from nba_edge.ml.training import train_models
    train_models(player_db, fast_cfg)
    legacy, _ = registry.deployment_version()
    tg = load_team_games(player_db)
    m, _ = build_matchups(tg)
    lt = compute_lineup_table(tg, load_player_rows(player_db))
    v = pr.save_market_version(run_production(
        tg, m, sorted(tg["season"].unique()),
        MarketConfig(rating_params=RatingParams().to_dict(), xgb_n_estimators=20, n_jobs=1), lineup_table=lt))
    fx = _fixture(player_db, tg)
    assert "error" not in predict_fixture(fx, player_db, tg=tg, now=NOW)        # legacy record (all markets)
    fx2 = _fixture(player_db, tg, game_id="0029900003", days=5)
    pr.set_market_champion("total", v, "test")
    r = predict_markets(fx, player_db, tg=tg, lineup_table=lt, now=NOW)        # totals champion record
    assert "error" not in r, r
    return {"db": player_db, "legacy": legacy, "m": v, "fx": fx, "fx2": fx2, "tg": tg,
            "m_total": [x for x in r["markets"] if x["market"] == "total"][0]["pred_value"]}


def _page(name, **state):
    st.cache_data.clear()
    at = AppTest.from_file(APP, default_timeout=240)
    for k, val in state.items():
        at.session_state[k] = val
    at.run()
    at.switch_page(f"app_pages/{name}.py").run()
    assert not at.exception, at.exception
    return at


def _texts(at):
    return " ".join(str(e.value) for kind in ("success", "warning", "error", "info", "caption", "markdown")
                    for e in getattr(at, kind))


def test_promotion_leaves_historical_ledger_records_unchanged(ui_env):
    from nba_edge.performance import build_ledger
    db = ui_env["db"]
    pr.rollback_market("total")
    before = build_ledger(db, now=NOW)
    pr.set_market_champion("total", ui_env["m"], "again")
    after = build_ledger(db, now=NOW)
    pd.testing.assert_frame_equal(before, after)                # promotion changes no recorded row
    leg = after[after["source"] == "legacy"]
    assert set(leg["market"]) == {"moneyline", "spread", "total"} and set(leg["model_version"]) == {ui_env["legacy"]}
    v2 = after[after["source"] == "v2"]
    assert v2["market"].tolist() == ["total"] and v2["model_version"].tolist() == [ui_env["m"]]


def test_daily_games_shows_the_active_total_with_its_model(ui_env):
    from datetime import date
    at = _page("daily_games", dg_date=date.fromisoformat(ui_env["fx"]["game_date"]))
    text = _texts(at)
    m, leg = am.short_version(ui_env["m"]), am.short_version(ui_env["legacy"])
    assert f"TOTALS: {m} · MONEYLINE: {leg} · SPREAD: {leg}" in text
    # game card: the total stat is the active TOTALS model's number and is labelled with it; score and margin
    # name the legacy model that produced them
    assert f'<div class="k">Total · {m}</div><div class="v">{ui_env["m_total"]:.0f}</div>' in text
    assert f'<div class="k">Score · {leg}</div>' in text and f'<div class="k">Margin · {leg}</div>' in text
    assert '<div class="k">Total</div>' not in text                # never an unlabelled total
    legacy_total = read_sql("SELECT pred_total FROM predictions", path=ui_env["db"])["pred_total"].iloc[0]
    if round(legacy_total) != round(ui_env["m_total"]):
        assert f'<div class="v">{legacy_total:.0f}</div>' not in text   # the legacy total is not shown as well


def test_prediction_tracker_labels_every_total(ui_env):
    at = _page("prediction_tracker", tr_layout="Table")     # the table view carries every total column
    df = at.dataframe[0].value
    assert {"pred_total", "active_total", "active_total_model"} <= set(df.columns)
    row = df.iloc[0]
    assert row["active_total_model"] == ui_env["m"] and row["active_total"] == pytest.approx(ui_env["m_total"])
    assert row["model_version"] == ui_env["legacy"]
    assert f"TOTALS: {am.short_version(ui_env['m'])}" in _texts(at)


def test_ensemble_predictions_uses_the_totals_champion(ui_env):
    at = _page("ensemble_predictions")
    at.selectbox(key="pred_home").set_value(int(ui_env["fx"]["home_team_id"])).run()
    at.selectbox(key="pred_away").set_value(int(ui_env["fx"]["away_team_id"])).run()
    at.date_input(key="pred_date").set_value(pd.Timestamp(ui_env["fx"]["game_date"]).date()).run()
    at.button(key="btn_predict").click().run()
    assert not at.exception, at.exception
    metrics = {mt.label: mt for mt in at.metric}
    assert {"Projected score", "Projected total", "Projected margin"} <= set(metrics)
    res = at.session_state["pred_result"]
    assert res["active_total"]["version"] == ui_env["m"]
    assert metrics["Projected total"].value == f"{res['active_total']['value']:.0f}"
    assert f"Projected total: **TOTALS: {am.short_version(ui_env['m'])}**" in _texts(at)
    # same number as the live predictor's recorded total for this matchup and date
    assert res["active_total"]["value"] == pytest.approx(ui_env["m_total"], abs=1e-6)


def test_performance_ledger_and_cli_name_the_model(ui_env, capsys):
    at = _page("performance_ledger")
    assert f"TOTALS: {am.short_version(ui_env['m'])}" in _texts(at)
    from nba_edge.ml.cli import main
    main(["markets", "performance"])
    out = capsys.readouterr().out
    assert f"TOTALS: {am.short_version(ui_env['m'])} · MONEYLINE: {am.short_version(ui_env['legacy'])}" in out


def test_pages_use_the_resolver_not_raw_totals():
    """Static guard: the game pages must get their displayed total from active_models."""
    root = Path(__file__).resolve().parent.parent / "app_pages"
    for page, fn in (("daily_games.py", "active_total("), ("prediction_tracker.py", "active_totals("),
                     ("ensemble_predictions.py", "active_total_for_matchup("),
                     ("performance_ledger.py", "annotate_ledger(")):
        assert fn in (root / page).read_text(encoding="utf-8"), page


def test_other_total_surfaces_name_their_model():
    """Static guard for the surfaces added later: Home spotlight, phone messages and Totals & Spreads."""
    root = Path(__file__).resolve().parent.parent
    for path, fn in (("nba_edge/ui/spotlight.py", "active_totals("), ("nba_edge/cloud/notify.py", "active_totals("),
                     ("app_pages/totals_spreads.py", "champion_banner(")):
        assert fn in (root / path).read_text(encoding="utf-8"), path


def test_phone_message_and_spotlight_show_the_active_total(ui_env):
    from nba_edge.cloud import notify
    from nba_edge.ui import spotlight
    m = am.short_version(ui_env["m"])
    leg_row = read_sql("SELECT pred_total, model_version FROM predictions", path=ui_env["db"]).iloc[0]
    _, body = notify.predictions_message("2000-01-01T00:00:00+00:00", ui_env["db"])
    assert f"Total points: about {ui_env['m_total']:.0f} (model {m})" in body
    if round(leg_row["pred_total"]) != round(ui_env["m_total"]):
        assert f"about {leg_row['pred_total']:.0f}" not in body           # the legacy total is not shown as well
    picks = spotlight.build(ui_env["db"], now=NOW)["picks"]
    assert picks                                                         # the fixture is upcoming relative to NOW
    assert picks[0]["total"] == pytest.approx(ui_env["m_total"]) and picks[0]["total_model"] == ui_env["m"]
    # after a totals rollback the same surfaces fall back to the legacy record, labelled with its version
    pr.rollback_market("total")
    _, body = notify.predictions_message("2000-01-01T00:00:00+00:00", ui_env["db"])
    assert f"Total points: about {leg_row['pred_total']:.0f} (model {am.short_version(leg_row['model_version'])})" in body
