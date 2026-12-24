"""Phase 3 daily orchestrator: ordering, odds-before-prediction, locks, failures, settlement, coverage, scheduler."""

import shutil
import sqlite3
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from nba_edge import collection
from nba_edge import daily_orchestrator as orch
from nba_edge.db import get_connection, read_sql
from nba_edge.fixtures import upsert_fixtures
from nba_edge.markets.ingest import import_csv
from nba_edge.tracker import load_predictions

# the real odds operation, kept before any fixture replaces it, so a test can put back only this one function
REAL_OP_ODDS = orch.op_odds

ROOT = Path(__file__).resolve().parent.parent
TAA, TBB, TCC, TDD = 1700000001, 1700000002, 1700000003, 1700000004


def _iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _fixture(db, gid, home, away, tip, status="scheduled", hs=None, as_=None):
    upsert_fixtures(pd.DataFrame([{
        "game_id": gid, "season": "2020-21", "game_date": pd.Timestamp(tip).tz_convert("America/New_York")
        .strftime("%Y-%m-%d"), "tipoff_utc": _iso(tip), "home_team_id": home, "away_team_id": away,
        "home_team": {TAA: "TAA", TBB: "TBB", TCC: "TCC", TDD: "TDD"}[home],
        "away_team": {TAA: "TAA", TBB: "TBB", TCC: "TCC", TDD: "TDD"}[away], "status": status, "status_text": status,
        "home_score": hs, "away_score": as_, "arena": "T", "is_neutral": 0, "game_type": "regular", "source": "test",
        "updated_at": _iso(datetime.now(UTC))}]), db)


def _odds(db, gid, home, away, captured, h="1.70", a="2.20", book="TestBook"):
    ab = {TAA: "TAA", TBB: "TBB", TCC: "TCC", TDD: "TDD"}
    rows = [{"game_id": gid, "home_team": ab[home], "away_team": ab[away], "bookmaker": book, "market": "moneyline",
             "selection": s, "decimal_odds": o, "captured_at_utc": _iso(captured)} for s, o in (("home", h), ("away", a))]
    cols = ["event_id", "game_id", "commence_time_utc", "home_team", "away_team", "bookmaker", "market", "selection",
            "line", "decimal_odds", "captured_at_utc", "source"]
    return import_csv(pd.DataFrame(rows, columns=cols, dtype=object).fillna("").to_csv(index=False).encode(),
                      "test.csv", db)


@pytest.fixture
def pipe(league_db, fast_cfg, monkeypatch):
    """League with a research model, one upcoming fixture (TAA vs TBB in 3 h) and fake network operations."""
    from nba_edge.ml.training import train_models
    monkeypatch.setenv("NBA_EDGE_PIPELINE_RETRY_DELAY", "0")
    monkeypatch.setenv("NBA_EDGE_ODDS_MIN_INTERVAL", "0")
    train_models(league_db, fast_cfg)
    tip = datetime.now(UTC) + timedelta(hours=3)
    _fixture(league_db, "0099000001", TAA, TBB, tip)
    calls = {"odds": 0}

    def fake_odds(db_path=None, enforce_rate_limit=True):
        calls["odds"] += 1
        r = _odds(db_path, "0099000001", TAA, TBB, datetime.now(UTC) - timedelta(minutes=2),
                  h=f"{1.70 + 0.01 * calls['odds']:.2f}")
        return {"received": r["events_received"], "processed": r["snapshots_inserted"], "rejected": 0, "details": {}}

    ok = {"received": 1, "processed": 1, "rejected": 0, "details": {}}
    for name in ("op_fixtures", "op_results", "op_players", "op_injuries", "op_live_scores"):
        monkeypatch.setattr(orch, name, lambda db_path=None, _ok=ok: dict(_ok))
    monkeypatch.setattr(orch, "op_odds", fake_odds)
    return {"db": league_db, "tip": tip, "calls": calls}


def _ops(res):
    return [o.operation for o in res["operations"]]


# ---------------------------------------------------------------- 1-3 ordering, odds before prediction

def test_daily_run_order_and_odds_before_prediction(pipe):
    res = orch.run_daily("test", pipe["db"])
    ops = _ops(res)
    assert ops == ["database_check", "fixtures", "results", "players", "injuries", "odds", "odds_validation",
                   "predict", "assess_decision_time", "live_scores", "results", "settle", "assess", "monitoring",
                   "evidence_quality"]
    assert ops.index("odds") < ops.index("predict") < ops.index("assess_decision_time")
    assert res["status"] == "success"
    p = load_predictions(pipe["db"])
    assert len(p) == 1 and p["game_id"].iloc[0] == "0099000001"
    snap = read_sql("SELECT MAX(captured_at_utc) t FROM odds_snapshots", path=pipe["db"])["t"].iloc[0]
    assert pd.Timestamp(snap) <= pd.Timestamp(p["created_at"].iloc[0])  # odds existed before the prediction


def test_decision_time_odds_selected_after_pipeline(pipe):
    orch.run_daily("test", pipe["db"])
    t = collection.prediction_status_table(pipe["db"])
    assert t["has_decision_odds"].all() and t["status"].iloc[0] == "Decision-time odds captured"
    a = read_sql("SELECT * FROM market_assessments WHERE comparison_type='decision'", path=pipe["db"])
    assert len(a) == 2 and set(a["selection"]) == {"home", "away"}


# ---------------------------------------------------------------- 4-5 stale / future odds

def test_stale_odds_block_prediction(pipe, monkeypatch):
    monkeypatch.setattr(orch, "op_odds", lambda db_path=None, enforce_rate_limit=True: (_ for _ in ()).throw(
        RuntimeError("feed down")))
    _odds(pipe["db"], "0099000001", TAA, TBB, datetime.now(UTC) - timedelta(hours=2))  # stale
    res = orch.run_daily("test", pipe["db"])
    pred = next(o for o in res["operations"] if o.operation == "predict")
    assert pred.processed == 0 and "odds not ready" in pred.details["fixtures"][0]["reason"]
    assert load_predictions(pipe["db"]).empty


def test_later_odds_never_become_decision_odds(pipe):
    orch.run_daily("test", pipe["db"])
    first = read_sql("SELECT odds_captured_at_utc FROM market_assessments WHERE comparison_type='decision'",
                     path=pipe["db"])["odds_captured_at_utc"].iloc[0]
    _odds(pipe["db"], "0099000001", TAA, TBB, datetime.now(UTC) + timedelta(minutes=30), h="1.50", a="2.70")
    orch.refresh_monitoring("test", pipe["db"])
    dec = read_sql("SELECT DISTINCT odds_captured_at_utc FROM market_assessments WHERE comparison_type='decision'",
                   path=pipe["db"])["odds_captured_at_utc"].tolist()
    assert dec == [first]


# ---------------------------------------------------------------- 6-7 duplicates

def test_duplicate_prediction_prevented(pipe):
    orch.run_daily("test", pipe["db"])
    res = orch.predict("test", pipe["db"])
    pred = next(o for o in res["operations"] if o.operation == "predict")
    assert pred.processed == 0 and "already predicted" in pred.details["fixtures"][0]["reason"]
    assert len(load_predictions(pipe["db"])) == 1


def test_overlapping_jobs_refused_and_expired_lock_taken_over(pipe):
    with orch.job_lock("run", pipe["db"]):
        with pytest.raises(orch.JobLocked):
            orch.predict("test", pipe["db"])
    with get_connection(pipe["db"]) as conn:  # simulate a crashed job that left an expired lock
        conn.execute("INSERT INTO pipeline_locks VALUES ('daily','dead','run','2000-01-01T00:00:00Z',"
                     "'2000-01-01T01:30:00Z')")
    assert orch.predict("test", pipe["db"])["status"] in ("success", "partial")
    assert read_sql("SELECT COUNT(*) n FROM pipeline_locks", path=pipe["db"])["n"][0] == 0  # released


# ---------------------------------------------------------------- 8-9 provider failures

def test_provider_failure_recorded_with_retries_and_other_ops_continue(pipe, monkeypatch):
    monkeypatch.setenv("NBA_EDGE_PIPELINE_RETRIES", "2")

    def boom(db_path=None):
        raise RuntimeError("fixture feed timeout")
    monkeypatch.setattr(orch, "op_fixtures", boom)
    res = orch.run_daily("test", pipe["db"])
    fx = next(o for o in res["operations"] if o.operation == "fixtures")
    assert fx.status == "failed" and fx.attempts == 3 and "timeout" in fx.error
    assert res["status"] == "partial"
    assert "settle" in _ops(res) and next(o for o in res["operations"] if o.operation == "predict").status == "success"
    h = collection.source_health(pipe["db"]).set_index("source")
    assert h.loc["fixtures", "status"].startswith("unavailable") and "timeout" in h.loc["fixtures", "last_error"]


def test_failed_odds_refresh_preserves_existing_odds(pipe, monkeypatch):
    from nba_edge.markets.providers import ProviderError
    orch.run_daily("test", pipe["db"])
    before = read_sql("SELECT * FROM odds_snapshots", path=pipe["db"])
    # put back only the real op_odds (monkeypatch.undo() would also drop conftest's offline settings and the
    # fixture's other fake network operations, and the run would then reach live feeds), then make the provider fail
    monkeypatch.setattr(orch, "op_odds", REAL_OP_ODDS)
    monkeypatch.setattr("nba_edge.markets.providers.nba_cdn.NbaCdnOddsProvider._get",
                        lambda self: (_ for _ in ()).throw(ProviderError("offline")))
    monkeypatch.setattr("nba_edge.markets.providers.espn.EspnOddsProvider._get",
                        lambda self: (_ for _ in ()).throw(ProviderError("offline")))
    res = orch.monitor("test", pipe["db"], force=True)
    assert next(o for o in res["operations"] if o.operation == "odds").status == "failed"
    pd.testing.assert_frame_equal(read_sql("SELECT * FROM odds_snapshots", path=pipe["db"]), before)


# ---------------------------------------------------------------- 10 closing capture

def _games_in(db, *hours):
    """Scheduled games that start in this many hours, and no other scheduled game."""
    now = datetime.now(UTC)
    for i, h in enumerate(hours):
        _fixture(db, f"00990001{i:02d}", *((TAA, TBB) if i % 2 else (TCC, TDD)), now + timedelta(hours=h))
    return now


def test_a_window_without_games_is_empty_and_never_every_game(league_db):
    """A day without NBA games, such as 24 December: the later games used to come back as rows without teams."""
    now = _games_in(league_db, 40, 60, 90)
    none = orch.upcoming_fixtures(league_db, 24, now)
    assert len(none) == 0 and "tip" in none
    assert orch.odds_readiness(league_db, now=now).empty and collection.fixture_readiness_table(league_db, now).empty
    assert orch.op_validate_odds(league_db, now) == {"received": 0, "processed": 0, "rejected": 0,
                                                     "details": {"fixtures": []}}
    due, why = orch.monitor_due(league_db, now)
    assert not due and why.startswith("no scheduled fixture within")
    from nba_edge.markets.evidence import feed_freshness
    assert [feed_freshness(league_db, now, h)["upcoming_fixtures"] for h in (24, 48, 72, 96)] == [0, 1, 2, 3]
    assert collection.coverage(league_db, now)["upcoming_fixtures_48h"] == 1
    # a window with games: only those, complete, the first to start first
    two = orch.upcoming_fixtures(league_db, 72, now)
    assert list(two["game_id"]) == ["0099000100", "0099000101"] and list(two["home_team"]) == ["TCC", "TAA"]
    assert list(two["tip"]) == sorted(two["tip"]) and two["home_team_id"].notna().all()


def test_monitor_gating_and_closing_window(pipe, monkeypatch):
    db = pipe["db"]
    _odds(db, "0099000001", TAA, TBB, datetime.now(UTC) - timedelta(minutes=5))
    due, why = orch.monitor_due(db)
    assert not due and "refreshed" in why  # routine refresh not due yet -> no API call
    res = orch.monitor("test", db)
    assert pipe["calls"]["odds"] == 0 and res["status"] == "skipped"
    soon = datetime.now(UTC) + timedelta(minutes=20)
    _fixture(db, "0099000002", TCC, TDD, soon)
    monkeypatch.setenv("NBA_EDGE_CLOSING_MIN_INTERVAL_MINUTES", "0")
    due, why = orch.monitor_due(db)
    assert due and "closing capture" in why
    orch.monitor("test", db)
    assert pipe["calls"]["odds"] == 1


def test_closing_odds_only_before_tipoff(pipe):
    orch.run_daily("test", pipe["db"])
    tip = pipe["tip"]
    _odds(pipe["db"], "0099000001", TAA, TBB, tip - timedelta(minutes=10), h="1.60", a="2.40")  # closing candidate
    _odds(pipe["db"], "0099000001", TAA, TBB, tip + timedelta(minutes=5), h="1.10", a="7.00")   # in-play
    from nba_edge.markets.intelligence import build_alignment
    res = build_alignment(pipe["db"], now=tip + timedelta(hours=4), persist=False)
    clo = res["assessments"][res["assessments"]["comparison_type"] == "closing"]
    assert len(clo) and set(clo["decimal_odds"]) == {1.60, 2.40}


# ---------------------------------------------------------------- 11-13 settlement

def test_settlement_only_after_verified_final(pipe):
    orch.run_daily("test", pipe["db"])
    _fixture(pipe["db"], "0099000001", TAA, TBB, pipe["tip"], status="live", hs=50, as_=48)
    orch.postgame("test", pipe["db"])
    assert load_predictions(pipe["db"])["settled_at"].isna().all()
    _fixture(pipe["db"], "0099000001", TAA, TBB, pipe["tip"], status="final", hs=110, as_=101)
    res = orch.postgame("test", pipe["db"])
    st_ = next(o for o in res["operations"] if o.operation == "settle")
    assert st_.processed == 1 and load_predictions(pipe["db"])["actual_home_pts"].iloc[0] == 110
    res2 = orch.postgame("test", pipe["db"])  # no duplicate settlement
    assert next(o for o in res2["operations"] if o.operation == "settle").processed == 0


@pytest.mark.parametrize("status", ["postponed", "cancelled"])
def test_postponed_and_cancelled_never_settled(pipe, status):
    orch.run_daily("test", pipe["db"])
    _fixture(pipe["db"], "0099000001", TAA, TBB, pipe["tip"], status=status)
    orch.postgame("test", pipe["db"])
    p = load_predictions(pipe["db"])
    assert p["settled_at"].isna().all() and p["correct"].isna().all()  # not a loss
    t = collection.prediction_status_table(pipe["db"])
    assert t["status"].iloc[0] == f"Data warning: {status}"


def test_postgame_gate(pipe):
    orch.run_daily("test", pipe["db"])
    res = orch.postgame("test", pipe["db"], gate=True)
    assert res["status"] == "skipped" and "underway" in res["operations"][0].details["reason"]


# ---------------------------------------------------------------- 14-15 report & coverage

def test_daily_report_and_coverage(pipe):
    orch.run_daily("test", pipe["db"])
    date = pd.Timestamp(pipe["tip"]).tz_convert("America/New_York").strftime("%Y-%m-%d")
    rep = collection.daily_report(date, pipe["db"])
    assert rep["schedule_and_data"]["games_scheduled"] == 1 and rep["schedule_and_data"]["games_matched_to_odds"] == 1
    assert rep["predictions"] == {"predictions_generated": 1, "with_decision_time_odds": 1,
                                  "missing_decision_time_odds": 0, "closing_price_candidates_captured": 0,
                                  "settled": 0, "pending": 1}
    mvm = rep["model_vs_market (informational, not a recommendation)"]
    assert mvm["decision_time_assessments"] == 2
    c = collection.coverage(pipe["db"])
    assert (c["predictions"], c["predictions_with_decision_odds"], c["pct_decision_odds"]) == (1, 1, 100.0)
    assert c["pct_verified_results"] == 0.0 and c["eligible_observations"] == 0 and c["min_sample"] == 200


def test_coverage_with_missing_decision_odds(pipe):
    # a prediction saved before any odds existed (like the 14 originals)
    with get_connection(pipe["db"]) as conn:
        conn.execute("""INSERT INTO predictions(game_id, created_at, model_version, model_kind, game_date, tipoff_utc,
                         home_team_id, away_team_id, home_team, away_team, home_win_prob, away_win_prob)
                         VALUES ('0099000001', ?, 'v_old', 'research', '2020-01-01', ?, ?, ?, 'TAA', 'TBB', 0.6, 0.4)""",
                     (_iso(datetime.now(UTC) - timedelta(hours=1)), _iso(pipe["tip"]), TAA, TBB))
    _odds(pipe["db"], "0099000001", TAA, TBB, datetime.now(UTC) - timedelta(minutes=1))
    c = collection.coverage(pipe["db"])
    assert c["predictions_without_decision_odds"] == 1 and c["snapshots_after_prediction"] >= 1
    assert c["pct_decision_odds"] == 0.0


# ---------------------------------------------------------------- 16, 18, 20 timestamps, integrity, immutability

def test_utc_timestamps(pipe):
    orch.run_daily("test", pipe["db"])
    for sql in ("SELECT started_at_utc t FROM pipeline_runs", "SELECT completed_at_utc t FROM pipeline_runs",
                "SELECT started_at_utc t FROM pipeline_operations", "SELECT completed_at_utc t FROM pipeline_operations"):
        assert read_sql(sql, path=pipe["db"])["t"].str.endswith("Z").all()
    created = load_predictions(pipe["db"])["created_at"].iloc[0]
    assert pd.Timestamp(created).utcoffset() == timedelta(0)


def test_database_integrity_check(pipe, monkeypatch):
    with get_connection(pipe["db"]) as conn:
        conn.execute("DROP TRIGGER trg_predictions_immutable")
    with pytest.raises(RuntimeError, match="trg_predictions_immutable"):  # the check detects it
        orch.op_database(pipe["db"])
    # every job starts with init_db(), which restores missing protection triggers before running
    orch.refresh_monitoring("test", pipe["db"])
    assert orch.op_database(pipe["db"])["details"]["quick_check"] == "ok"
    # and if the check fails for any reason, no prediction is made
    monkeypatch.setattr(orch, "op_database", lambda db_path=None: (_ for _ in ()).throw(RuntimeError("corrupt")))
    res = orch.predict("test", pipe["db"])
    assert next(o for o in res["operations"] if o.operation == "database_check").status == "failed"
    assert next(o for o in res["operations"] if o.operation == "predict").status == "failed"
    assert load_predictions(pipe["db"]).empty


def test_existing_predictions_and_settlements_untouched(pipe):
    with get_connection(pipe["db"]) as conn:
        conn.execute("""INSERT INTO predictions(game_id, created_at, model_version, model_kind, game_date,
                         home_team_id, away_team_id, home_team, away_team, home_win_prob, away_win_prob,
                         actual_home_pts, actual_away_pts, actual_winner, correct, settled_at, settlement_source)
                         VALUES ('OLD1','2020-01-01T00:00:00Z','v_old','research','2020-01-01',?,?,'TAA','TBB',0.55,
                                 0.45,100,99,'TAA',1,'2020-01-02T00:00:00Z','results table')""", (TAA, TBB))
    before = read_sql("SELECT * FROM predictions WHERE game_id='OLD1'", path=pipe["db"])
    orch.run_daily("test", pipe["db"])
    orch.postgame("test", pipe["db"])
    pd.testing.assert_frame_equal(read_sql("SELECT * FROM predictions WHERE game_id='OLD1'", path=pipe["db"]), before)
    with pytest.raises(sqlite3.IntegrityError):
        with get_connection(pipe["db"]) as conn:
            conn.execute("UPDATE predictions SET home_win_prob=0.9 WHERE game_id='OLD1'")


# ---------------------------------------------------------------- 17 scheduler safety, 19 CLI

def test_windows_scripts_present_and_safe():
    d = ROOT / "scripts" / "windows"
    run, inst, uninst = (d / n for n in ("run_daily_job.ps1", "install_tasks.ps1", "uninstall_tasks.ps1"))
    for f in (run, inst, uninst):
        assert f.exists()
        text = f.read_text(encoding="utf-8").lower()
        assert "api_key" not in text and "password" not in text
    t = inst.read_text(encoding="utf-8")
    assert "MultipleInstances IgnoreNew" in t and "-DryRun" in t
    assert "nba_edge.scheduler_job" in run.read_text(encoding="utf-8") and "pythonw.exe" in t
    from nba_edge.scheduler_job import JOBS
    assert set(JOBS) == {"prepare", "predict", "run", "monitor", "postgame", "status", "report"}


def test_scheduler_job_entry_point_logs(pipe, tmp_path, monkeypatch):
    import nba_edge.scheduler_job as sj
    monkeypatch.setattr(sj, "ROOT", tmp_path)
    assert sj.main(["status"]) in (0, 1)
    assert sj.main(["nonsense"]) == 2
    text = sj.log_path().read_text(encoding="utf-8")
    assert "START daily status" in text and "END daily status exit=" in text and "Data-collection coverage" in text
    import re
    assert re.search(r"\[\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ\] START", text)  # UTC timestamps


@pytest.mark.skipif(shutil.which("powershell.exe") is None, reason="Windows PowerShell not available")
def test_powershell_scripts_parse():
    for name in ("run_daily_job.ps1", "install_tasks.ps1", "uninstall_tasks.ps1"):
        path = ROOT / "scripts" / "windows" / name
        cmd = ("$e=$null; [void][System.Management.Automation.Language.Parser]::ParseFile("
               f"'{path}', [ref]$null, [ref]$e); if ($e.Count) {{ $e | % {{ $_.Message }}; exit 1 }}")
        r = subprocess.run(["powershell.exe", "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, (name, r.stdout, r.stderr)


def test_cli_commands_operational(pipe, capsys):
    from nba_edge.ml.cli import main
    assert main(["daily", "status"]) in (0, 1)
    assert main(["daily", "report"]) == 0
    assert main(["daily", "predict"]) in (0, 4)
    assert main(["settle"]) == 0
    assert main(["odds", "status"]) == 0
    assert main(["odds", "assess"]) == 0
    with orch.job_lock("run", pipe["db"]):
        assert main(["daily", "predict"]) == 6  # locked -> refused, not overlapping
    out = capsys.readouterr().out
    assert "Data-collection coverage" in out and "run #" in out


# ---------------------------------------------------------------- UI

APP = str(ROOT / "streamlit_app.py")


def _page(name):
    st.cache_data.clear()
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    at.switch_page(f"app_pages/{name}.py").run()        # the terminal Overview is the home page (upgrade part 6)
    assert not at.exception, at.exception
    return at


def test_data_collection_page(pipe):
    orch.run_daily("test", pipe["db"])
    at = _page("data_collection")
    labels = {m.label: m.value for m in at.metric}
    assert labels["Valid decision-time odds"] == "1" and labels["Missing decision-time odds"] == "0"
    assert len(at.dataframe) >= 4


def test_data_collection_page_empty(db_path):
    _page("data_collection")


def test_data_collection_page_on_a_day_without_games(league_db):
    _games_in(league_db, 40, 60, 90)
    at = _page("data_collection")
    assert {m.label: m.value for m in at.metric}["Upcoming fixtures (48 h)"] == "1"


def test_dashboard_daily_panel_buttons(pipe):
    at = _page("dashboard")
    assert any("Daily Intelligence Status" in str(h.value) for h in at.subheader)
    at.button(key="btn_daily_run").click().run()
    assert not at.exception, at.exception
    assert any("Run daily pipeline: SUCCESS" in str(s.value) for s in at.success)
    assert len(load_predictions(pipe["db"])) == 1
    at.button(key="btn_daily_predict").click().run()  # second click does not duplicate
    assert len(load_predictions(pipe["db"])) == 1
    with orch.job_lock("run", pipe["db"]):
        at2 = _page("dashboard")
        assert at2.button(key="btn_daily_run").disabled
