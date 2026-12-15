"""Linked accumulator legs: same-match football legs combined through the score model."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from nba_edge import accumulator as A
from nba_edge import linked_legs as L
from nba_edge.leagues import dixon_coles as DC
from tests.test_dixon_coles import _league, _store

GRID = DC.score_grid(1.5, 1.1, -0.08)


def test_joint_chances_follow_the_scoreline():
    together, apart = L.joint(GRID, ["o25", "btts"])
    assert together > apart                                     # goals and both scoring rise together
    assert L.joint(GRID, ["home", "away"])[0] == 0              # can never both win
    m = DC.markets(GRID)
    assert L.joint(GRID, ["o15", "o25"])[0] == pytest.approx(m["over_2.5"])   # one leg contains the other
    assert L.joint(GRID, ["draw", "btts"])[0] == pytest.approx(sum(GRID[k, k] for k in range(1, GRID.shape[0])))


def test_linked_prob_keeps_the_legs_own_chances_and_the_link():
    together, apart = L.joint(GRID, ["o25", "btts"])
    p = L.linked_prob([0.55, 0.60], ["o25", "btts"], GRID)
    assert p == pytest.approx(0.55 * 0.60 * together / apart)
    assert 0.55 * 0.60 < p <= 0.55
    assert L.linked_prob([0.9, 0.6], ["o15", "o25"], GRID) <= 0.6           # never above the smaller leg
    assert L.linked_prob([0.5, 0.3], ["home", "away"], GRID) == 0


def _leg(mk, side, prob, price=np.nan, sport="Soccer"):
    return {"key": f"{mk}:{side}", "match_key": mk, "sport": sport, "competition": "Premier League",
            "match": f"Match {mk}", "t": pd.Timestamp("2030-01-01T15:00Z"), "market": side, "side": side,
            "prob": prob, "price": price}


def test_combine_links_same_match_legs_and_drops_the_combined_price():
    legs = pd.DataFrame([_leg("epl:1", "o25", 0.55, 1.9), _leg("epl:1", "btts", 0.60, 1.8),
                         _leg("epl:2", "u35", 0.70, 1.4)])
    c = A.combine(legs, grid_fn=lambda mk: GRID)
    linked = L.linked_prob([0.55, 0.60], ["o25", "btts"], GRID)
    assert c["prob"] == pytest.approx(linked * 0.70) and c["legs"] == 3
    assert c["price"] is None and c["ev"] is None and c["priced_legs"] == 3
    assert c["linked"] == [{"match_key": "epl:1", "match": "Match epl:1", "legs": 2,
                            "independent": pytest.approx(0.33), "linked": pytest.approx(linked)}]
    assert A.combine(legs.iloc[[0, 2]], grid_fn=lambda mk: GRID)["linked"] == []


def test_combine_refuses_legs_it_cannot_link():
    nba = pd.DataFrame([_leg("nba:1", "home", 0.6, sport="NBA"), _leg("nba:1", "o25", 0.5, sport="NBA")])
    with pytest.raises(ValueError, match="one leg per match"):
        A.combine(nba, grid_fn=lambda mk: GRID)
    half = pd.DataFrame([_leg("epl:1", "h1o05", 0.7), _leg("epl:1", "o25", 0.5)])
    with pytest.raises(ValueError, match="one leg per match"):
        A.combine(half, grid_fn=lambda mk: GRID)
    ok = pd.DataFrame([_leg("epl:1", "o25", 0.55), _leg("epl:1", "btts", 0.6)])
    with pytest.raises(ValueError, match="no rating"):
        A.combine(ok, grid_fn=lambda mk: None)


def test_grid_source_fits_on_earlier_games_only(db_path):
    games = _league(seasons_days=240)
    nxt = games.iloc[-1].to_dict() | {"game_id": "next", "game_date": "2030-01-05", "status": "scheduled",
                                       "home_score": None, "away_score": None, "home_id": "T0", "away_id": "T11"}
    _store(db_path, pd.concat([games, pd.DataFrame([nxt])], ignore_index=True))
    src = L.GridSource(db_path)
    g = src("epl:next")
    assert g is not None and g.sum() == pytest.approx(1.0)
    assert DC.markets(g)["home"] > 0.5                         # strongest team at home to the weakest
    assert src("epl:missing") is None and src("nba:1") is None


def test_linked_experiment_logs_one_entry_per_pair(db_path):
    from nba_edge import experiments as E
    from nba_edge.leagues import linked_experiment as X
    _store(db_path, _league(seasons_days=420))
    now = datetime(2026, 12, 15, tzinfo=UTC)
    assert X.due(db_path, now)
    res = X.run(db_path, leagues=["epl"], now=now, progress=lambda m: None)
    assert set(res) == set(X.PAIRS)
    log = E.load(db_path)
    assert len(log) == 4 and set(log["challenger"]) == {X.CHALLENGER} and set(log["status"]) == {"done"}
    for _, r in res.values():
        assert r["verdict"] in E.VERDICTS and r["n_test"] > 100
    assert not X.due(db_path, now) and X.due(db_path, now + pd.Timedelta(days=28))


def test_same_match_legs_can_be_added_on_the_page(db_path, monkeypatch):
    from pathlib import Path

    import streamlit as st
    from streamlit.testing.v1 import AppTest
    t = pd.Timestamp("2030-01-01T20:00:00Z")
    pool = pd.DataFrame([_leg("epl:1", "o25", 0.55, 1.9) | {"t": t}, _leg("epl:1", "btts", 0.60, 1.8) | {"t": t},
                         _leg("epl:1", "h1o05", 0.75) | {"t": t}])
    monkeypatch.setattr(A, "pool", lambda days=5, **k: pool)
    monkeypatch.setattr(A, "history_check", lambda *a, **k: None)
    monkeypatch.setattr(L.GridSource, "__call__", lambda self, mk: GRID)
    st.cache_data.clear()
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app_pages" / "accumulator.py"),
                           default_timeout=60)
    at.run()
    at.slider(key="acc_min").set_value(0.5).run()
    at.button(key="acc_add_epl:1:o25").click().run()
    assert not at.button(key="acc_add_epl:1:btts").disabled       # linkable with the first leg
    assert at.button(key="acc_add_epl:1:h1o05").disabled          # first-half market: one leg per match
    at.button(key="acc_add_epl:1:btts").click().run()
    assert not at.exception, at.exception
    want = L.linked_prob([0.55, 0.60], ["o25", "btts"], GRID)
    assert any(m.label == "Combined probability" and m.value == f"{want:.1%}" for m in at.metric)
    assert any(m.label == "Combined bookmaker price" and m.value == "-" for m in at.metric)
