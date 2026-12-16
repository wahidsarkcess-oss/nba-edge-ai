"""Side-by-side monitoring of a challenger NBA model on identical games (nba_edge.shadow), upgrade Phase 4."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from nba_edge import shadow as S
from nba_edge.db import get_connection, read_sql

NOW = datetime(2026, 12, 15, 6, 0, tzinfo=UTC)


def _fx(db_path, gid, hours_from_now, status="scheduled", neutral=0):
    t = NOW + timedelta(hours=hours_from_now)
    with get_connection(db_path) as conn:
        conn.execute("""INSERT INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id, away_team_id,
                        home_team, away_team, status, game_type, is_neutral, updated_at)
                        VALUES (?, '2026-27', ?, ?, 1, 2, 'AAA', 'BBB', ?, 'regular', ?, ?)""",
                     (gid, t.date().isoformat(), t.strftime("%Y-%m-%dT%H:%M:%SZ"), status, neutral, NOW.isoformat()))


def _pred(db_path, gid, day, p=0.6, version="v004", raw=None, result=None):
    hp, ap = (None, None) if result is None else ((110, 100) if result else (100, 110))
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """INSERT INTO predictions(game_id, created_at, model_version, model_kind, game_date, home_team_id,
               away_team_id, home_team, away_team, home_win_prob, away_win_prob, details_json, actual_home_pts,
               actual_away_pts, settled_at) VALUES (?, ?, ?, 'production', ?, 1, 2, 'AAA', 'BBB', ?, ?, ?, ?, ?, ?)""",
            (gid, NOW.isoformat(), version, day, p, 1 - p, json.dumps({"raw_home_win_prob": raw} if raw else {}),
             hp, ap, NOW.isoformat() if result is not None else None))
        return cur.lastrowid


def _shadow(db_path, gid, day, pid, p, version="v005"):
    with get_connection(db_path) as conn:
        conn.execute("INSERT INTO shadow_predictions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                     (gid, version, "v004", pid, NOW.isoformat(), day, 1, 2, p, p, 112.0, 108.0))


def test_no_challenger_means_nothing_happens(db_path, monkeypatch):
    monkeypatch.setattr(S, "challenger_version", lambda: None)
    assert S.predict_shadows(db_path, NOW) == {"challenger": None, "due": 0, "saved": 0, "errors": []}
    assert S.side_by_side(db_path)["verdict"] == "too_few_games"


def test_challenger_predicts_only_upcoming_games_the_live_model_predicted(db_path, monkeypatch):
    pytest.importorskip("joblib")
    import nba_edge.ml.predict as P
    calls = []

    def fake(home, away, day, version=None, db_path=None, tg=None, neutral=False, **_):
        calls.append((day, version, neutral))
        return {"home_win_prob": 0.55, "raw_home_win_prob": 0.6, "pred_home_pts": 112.0, "pred_away_pts": 108.0}
    monkeypatch.setattr(P, "predict_matchup", fake)
    monkeypatch.setattr("nba_edge.features.load_team_games", lambda db_path=None: None)
    _fx(db_path, "up", 5)
    _pred(db_path, "up", (NOW + timedelta(hours=5)).date().isoformat())
    _fx(db_path, "paris", 8, neutral=1)
    _pred(db_path, "paris", (NOW + timedelta(hours=8)).date().isoformat())
    _fx(db_path, "started", -1, status="in_progress")
    _pred(db_path, "started", NOW.date().isoformat())
    _fx(db_path, "nopred", 6)
    res = S.predict_shadows(db_path, NOW, version="v005")
    assert res["saved"] == 2 and not res["errors"]
    assert sorted(c[2] for c in calls) == [False, True] and all(c[1] == "v005" for c in calls)
    rows = read_sql("SELECT * FROM shadow_predictions ORDER BY game_id", path=db_path)
    assert list(rows["game_id"]) == ["paris", "up"] and (rows["champion_version"] == "v004").all()
    assert rows["home_win_prob"].iloc[0] == 0.55 and rows["raw_home_win_prob"].iloc[0] == 0.6
    assert S.predict_shadows(db_path, NOW, version="v005")["due"] == 0          # once per game


def test_side_by_side_scores_both_on_the_same_games(db_path):
    rng = np.random.default_rng(2)
    for i in range(60):
        day = (NOW - timedelta(days=60 - i)).date().isoformat()
        won = bool(rng.random() < 0.6)
        pid = _pred(db_path, f"g{i}", day, p=0.75, raw=0.8, result=won)
        _shadow(db_path, f"g{i}", day, pid, 0.6)
    _pred(db_path, "unpaired", "2026-12-01", p=0.9, result=False)               # never counted
    res = S.side_by_side(db_path, version="v005")
    assert res["games"] == 60 and res["verdict"] == "too_few_games"
    res = S.side_by_side(db_path, version="v005", min_games=20)
    m = res["metrics"]
    assert m["champion"]["n"] == m["challenger"]["n"] == 60
    assert m["champion_raw"]["mean_prob"] == pytest.approx(0.8)
    assert res["verdict"] in ("better", "worse", "no_clear_difference")
    assert res["comparison"]["brier"]["diff"] == pytest.approx(m["challenger"]["brier"] - m["champion"]["brier"])
    t = S.summary_table(res)
    assert list(t["Model"]) == ["Live model (v004)", "Challenger (v005)"]


def test_shadow_rows_are_immutable(db_path):
    import sqlite3
    pid = _pred(db_path, "g", "2026-12-01", result=True)
    _shadow(db_path, "g", "2026-12-01", pid, 0.6)
    with pytest.raises(sqlite3.DatabaseError), get_connection(db_path) as conn:
        conn.execute("UPDATE shadow_predictions SET home_win_prob = 0.9")


def test_set_challenger_never_touches_the_live_model(ml_env):
    pytest.importorskip("joblib")
    from nba_edge.ml import registry
    registry._write_registry({"active": "v004", "active_production": "v004", "versions": ["v004", "v005"]})
    with pytest.raises(ValueError):
        S.set_challenger("v999")
    with pytest.raises(ValueError):
        S.set_challenger("v004")
    S.set_challenger("v005")
    reg = registry._read_registry()
    assert reg["challenger"] == "v005" and reg["active_production"] == "v004"
    assert registry.deployment_version() == ("v004", "production")
    assert S.challenger_version() is None                 # no model file yet
    (registry.models_dir() / "v005").mkdir(parents=True)
    (registry.models_dir() / "v005" / "models.joblib").write_bytes(b"x")
    assert S.challenger_version() == "v005"
    S.set_challenger(None)
    assert registry._read_registry()["challenger"] is None
