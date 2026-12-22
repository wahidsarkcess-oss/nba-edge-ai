"""Pregame re-check of saved predictions with fresh injury reports."""

import json
from datetime import timedelta

import pytest

from nba_edge import pregame as G
from nba_edge.cloud import notify
from nba_edge.db import get_connection, read_sql
from tests.test_market_evidence import BOS, LAL, MIA, NYK, TIP, _fixture, _iso, _predict
from tests.test_market_evidence import edb as _edb_fixture

edb = _edb_fixture
NOW = TIP - timedelta(minutes=60)


@pytest.fixture
def fake_model(monkeypatch):
    """predict_matchup stand-in: home win prob from a dict, with an 'out' list per side."""
    from nba_edge.ml import predict as P
    from nba_edge.ml import registry
    from nba_edge.players import availability
    probs, calls = {}, []

    def fake(home, away, game_date, version=None, db_path=None, tg=None, statuses=None, neutral=False):
        calls.append(version)
        p, outs = probs.get((home, away), (0.6, {}))
        return {"version": version, "home_win_prob": p, "pred_home_pts": 110.0, "pred_away_pts": 104.0,
                "pred_total": 214.0, "pred_margin": 6.0,
                "lineup": {"complete": True, "teams": {s: {"out": outs.get(s, []), "uncertain_rotation_players": []}
                                                       for s in ("home", "away")},
                           "estimated_effect": {"margin": -1.0}, "notes": []}}
    monkeypatch.setattr(P, "predict_matchup", fake)
    monkeypatch.setattr(registry, "load_bundle", lambda v=None: {"ok": 1} if v == "v_test" else None)
    monkeypatch.setattr(registry, "deployment_version", lambda: ("v_new", "production"))
    import nba_edge.features as F
    monkeypatch.setattr(F, "load_team_games", lambda db_path=None: None)
    monkeypatch.setattr(availability, "fetch_espn_injuries", lambda db_path=None: {"matched": 7})
    return probs, calls


ABBR = {BOS: "BOS", LAL: "LAL", NYK: "NYK", MIA: "MIA"}


def _predict_with_outs(db, gid, home, away, p, outs, created=TIP - timedelta(days=1)):
    """A saved prediction that also stores who was out when it was made."""
    with get_connection(db) as conn:
        return int(conn.execute(
            """INSERT INTO predictions(game_id, created_at, model_version, model_kind, game_date, tipoff_utc,
               home_team_id, away_team_id, home_team, away_team, home_win_prob, away_win_prob, pred_margin,
               pred_total, details_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (gid, _iso(created), "v_test", "production", "2026-01-09", _iso(TIP), home, away,
             ABBR[home], ABBR[away],
             p, 1 - p, 4.0, 220.0, json.dumps({"lineup": {"out": outs}}))).lastrowid)


def test_due_window_and_once_only(edb, fake_model):
    _fixture(edb, "0022500401", BOS, LAL)
    pid = _predict(edb, "0022500401", BOS, LAL, TIP - timedelta(days=1), 0.6)
    _predict(edb, "0022500401", BOS, LAL, TIP - timedelta(hours=20), 0.7, version="v_other")  # later: ignored
    assert G.due_predictions(edb, TIP - timedelta(hours=3)).empty            # too early
    assert G.due_predictions(edb, NOW)["prediction_id"].tolist() == [pid]
    r = G.run_updates(edb, NOW)
    assert r["updated"] == 1 and r["injuries"] == "7 matched"
    assert fake_model[1] == ["v_test"]                                         # same model version as the original
    assert G.due_predictions(edb, NOW).empty and G.run_updates(edb, NOW)["due"] == 0
    assert G.due_predictions(edb, TIP + timedelta(minutes=1)).empty            # started


def test_falls_back_to_deployed_model_and_record_is_immutable(edb, fake_model):
    import sqlite3
    _fixture(edb, "0022500402", NYK, MIA)
    _predict(edb, "0022500402", NYK, MIA, TIP - timedelta(days=1), 0.6, version="v_gone")
    G.run_updates(edb, NOW)
    assert fake_model[1] == ["v_new"]
    with pytest.raises(sqlite3.DatabaseError), get_connection(edb) as conn:
        conn.execute("UPDATE pregame_updates SET home_win_prob = 0.1")
    with pytest.raises(sqlite3.DatabaseError), get_connection(edb) as conn:
        conn.execute("DELETE FROM pregame_updates")


def test_original_prediction_untouched(edb, fake_model):
    _fixture(edb, "0022500403", BOS, LAL)
    pid = _predict(edb, "0022500403", BOS, LAL, TIP - timedelta(days=1), 0.6)
    fake_model[0][(BOS, LAL)] = (0.45, {"home": ["Star Player"]})
    G.run_updates(edb, NOW)
    p = read_sql("SELECT home_win_prob FROM predictions WHERE prediction_id=?", (pid,), path=edb)
    assert p["home_win_prob"].iloc[0] == 0.6
    assert read_sql("SELECT COUNT(*) n FROM predictions", path=edb)["n"].iloc[0] == 1


def test_message_flags_flips_moves_and_new_absences(edb, fake_model, monkeypatch):
    monkeypatch.delenv("NBA_EDGE_NTFY_PREGAME_PP", raising=False)
    for gid, h, a in (("0022500404", BOS, LAL), ("0022500405", NYK, MIA)):
        _fixture(edb, gid, h, a)
    _predict_with_outs(edb, "0022500404", BOS, LAL, 0.60, {"home": ["Bench Guy"], "away": []})
    _predict_with_outs(edb, "0022500405", NYK, MIA, 0.70, {"away": ["Returning Guy"]})
    fake_model[0][(BOS, LAL)] = (0.45, {"home": ["Bench Guy", "Star Player"]})   # flip + new absence
    fake_model[0][(NYK, MIA)] = (0.62, {})                       # MIA player back: NYK 70% -> 62%
    G.run_updates(edb, NOW)
    title, body = notify.pregame_message("2000-01-01T00:00:00+00:00", edb)
    assert title == "NBA pre-game update: 2 games changed"
    assert "Back: Returning Guy (Heat)" in body
    assert "New York Knicks to win: 70% → 62% (-8 points), still the pick" in body
    assert "🔄 **Boston Celtics vs Los Angeles Lakers**  \nSat 00:00 Ghana time  \n" in body
    assert "Pick changes to **Los Angeles Lakers**. Boston Celtics to win: 60% → 45% (-15 points)" in body
    assert "Now out: Star Player (Celtics)" in body and "Bench Guy" not in body
    assert "Home margin +4.0 → +6.0 · total points (model " in body and ") 220 → 214" in body   # total names its model
    monkeypatch.setenv("NBA_EDGE_NTFY_PREGAME_PP", "0")
    assert notify.pregame_message("2000-01-01T00:00:00+00:00", edb) is None
    monkeypatch.setenv("NBA_EDGE_NTFY_PREGAME_PP", "")
    assert notify.pregame_threshold_pp() == 3.0


def test_monitor_job_runs_pregame_step(edb, fake_model, monkeypatch):
    from nba_edge import daily_orchestrator as O
    _fixture(edb, "0022500406", BOS, LAL)
    _predict(edb, "0022500406", BOS, LAL, TIP - timedelta(days=1), 0.6)
    monkeypatch.setattr(O, "monitor_due", lambda db_path=None, now=None: (False, "not due"))
    O.monitor(db_path=edb, now=NOW)
    ops = read_sql("SELECT operation, status FROM pipeline_operations", path=edb)
    assert ("pregame_update", "success") in set(map(tuple, ops[["operation", "status"]].to_numpy()))
    O.monitor(db_path=edb, now=NOW)
    ops = read_sql("SELECT operation, status FROM pipeline_operations ORDER BY rowid DESC", path=edb)
    assert ops[ops["operation"] == "pregame_update"]["status"].iloc[0] == "skipped"
