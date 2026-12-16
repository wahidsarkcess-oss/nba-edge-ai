"""Football draw calibration: fitted on earlier settled games only, pooled, pulled toward no change."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nba_edge.leagues import draw_calibration as dc


def _record(n, k_true=1.4, start="2026-12-01", seed=3):
    rng = np.random.default_rng(seed)
    h = rng.uniform(0.3, 0.55, n)
    d = rng.uniform(0.2, 0.28, n)
    p = np.c_[h, d, 1 - h - d]
    q = p.copy()
    q[:, 1] *= k_true
    q /= q.sum(1, keepdims=True)
    y = np.array([rng.choice(3, p=row) for row in q])
    dates = pd.date_range(start, periods=n, freq="h").strftime("%Y-%m-%d")
    return pd.DataFrame({"league": "epl", "game_id": [str(i) for i in range(n)], "game_date": dates,
                         "p_home": p[:, 0], "p_draw": p[:, 1], "p_away": p[:, 2], "outcome": y})


def test_scale_draw_keeps_a_proper_three_way():
    h, d, a = dc.scale_draw(0.45, 0.25, 1.4)
    assert h + d + a == pytest.approx(1.0) and d > 0.25 and h < 0.45 and h / a == pytest.approx(0.45 / 0.30)
    assert dc.scale_draw(0.45, 0.25, 1.0) == pytest.approx((0.45, 0.25, 0.30))


def test_fit_recovers_a_draw_shortfall():
    r = _record(4000, k_true=1.4)
    k = dc.fit_k(r[["p_home", "p_draw", "p_away"]].to_numpy(), r["outcome"].to_numpy())
    assert 1.25 < k < 1.55
    r = _record(4000, k_true=1.0, seed=5)
    k = dc.fit_k(r[["p_home", "p_draw", "p_away"]].to_numpy(), r["outcome"].to_numpy())
    assert 0.9 < k < 1.1


def test_needs_enough_games_and_uses_only_earlier_days():
    r = _record(300)
    first_day = r["game_date"].min()
    cal = dc.draw_calibration(first_day, record=r)
    assert cal["games"] == 0 and not cal["active"] and cal["k"] == 1.0
    few = dc.draw_calibration(r["game_date"].iloc[60], record=r)
    assert not few["active"] and few["games"] < dc.MIN_GAMES
    last = r["game_date"].max()
    cal = dc.draw_calibration(last, record=r)
    assert cal["active"] and cal["games"] == int((r["game_date"] < last).sum())
    assert cal["through"] < last and dc.K_RANGE[0] <= cal["k"] <= dc.K_RANGE[1]


def test_load_record_rebuilds_the_models_own_chances(tmp_path):
    pytest.importorskip("scipy")
    import sqlite3

    from nba_edge.db import init_db
    from nba_edge.leagues import model as M
    db = tmp_path / "t.db"
    init_db(db)
    with sqlite3.connect(db) as con:
        con.execute("INSERT INTO league_games(league, game_id, season, game_date, home_id, away_id, status, "
                    "home_score, away_score, updated_at) VALUES ('epl','g1',2026,'2026-12-01','A','B','final',1,1,'2026-12-01')")
        con.execute("INSERT INTO league_predictions(league, game_id, created_at, model_version, game_date, home_id, "
                    "away_id, home_win_prob, pred_home_pts, pred_away_pts, draw_prob) VALUES "
                    "('epl','g1','2026-11-30T10:00:00','epl-goals-v1','2026-12-01','A','B',0.9,1.6,1.1,0.05)")
    rec = dc.load_record(db)
    h, d, a = M.outcome_probs(1.6, 1.1, M.params_for("epl"))
    assert len(rec) == 1 and rec["outcome"].iloc[0] == 1
    assert rec["p_draw"].iloc[0] == pytest.approx(d) and rec["p_home"].iloc[0] == pytest.approx(h)
    assert dc.load_record(db, before="2026-12-01").empty
