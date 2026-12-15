"""Football score model (Dixon-Coles): scoreline grid, markets, fitting without leakage, and the experiment."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from nba_edge.leagues import dixon_coles as DC


def _league(seasons_days=300, n_teams=12, seed=3, rho=-0.1, start="2024-08-01"):
    """Synthetic league with known strengths: team 0 strongest attack, team n-1 weakest."""
    rng = np.random.default_rng(seed)
    att = np.linspace(0.4, -0.4, n_teams)
    dfn = np.linspace(-0.3, 0.3, n_teams)
    mu, home = 0.1, 0.25
    rows, day = [], pd.Timestamp(start)
    gid = 0
    for _ in range(seasons_days // 3):
        order = rng.permutation(n_teams)
        for h, a in zip(order[::2], order[1::2]):
            lh, la = np.exp(mu + home + att[h] + dfn[a]), np.exp(mu + att[a] + dfn[h])
            g = DC.score_grid(lh, la, rho)
            k = rng.choice(g.size, p=g.ravel())
            hs, as_ = divmod(k, g.shape[1])
            rows.append({"league": "epl", "game_id": f"g{gid}", "season": 2025, "game_date": day.date().isoformat(),
                         "tipoff_utc": f"{day.date()}T15:00Z", "home_id": f"T{h}", "away_id": f"T{a}",
                         "home_abbr": f"T{h}", "away_abbr": f"T{a}", "neutral": 0, "status": "final",
                         "home_score": float(hs), "away_score": float(as_)})
            gid += 1
        day += pd.Timedelta(days=3)
    return pd.DataFrame(rows)


def test_grid_is_a_probability_and_rho_zero_is_independent_poisson():
    g = DC.score_grid(1.4, 1.1, 0.0)
    assert g.sum() == pytest.approx(1.0)
    from math import exp, factorial
    p = lambda k, lam: lam ** k * exp(-lam) / factorial(k)
    assert g[2, 1] == pytest.approx(p(2, 1.4) * p(1, 1.1), rel=1e-6)
    lo = DC.score_grid(1.4, 1.1, -0.1)
    assert lo[0, 0] > g[0, 0] and lo[1, 1] > g[1, 1] and lo[1, 0] < g[1, 0]   # negative rho: more low draws


def test_markets_add_up():
    m = DC.markets(DC.score_grid(1.6, 0.9, -0.08))
    assert m["home"] + m["draw"] + m["away"] == pytest.approx(1.0)
    assert m["home_or_draw"] == pytest.approx(m["home"] + m["draw"])
    assert m["over_0.5"] >= m["over_1.5"] >= m["over_2.5"] >= m["over_3.5"]
    assert m["btts_yes"] <= min(m["home_over_0.5"], m["away_over_0.5"])
    assert sum(c["prob"] for c in m["correct_score"]) < 1 and len(m["correct_score"]) == 8
    ah = {a["line"]: a for a in m["asian_handicap"]}
    assert ah[0.0]["push"] == pytest.approx(m["draw"]) and ah[0.0]["win"] == pytest.approx(m["home"])
    assert ah[-0.5]["win"] == pytest.approx(m["home"]) and ah[-0.5]["push"] == 0
    q = ah[-0.25]                                             # half on 0, half on -0.5
    assert q["win"] == pytest.approx(m["home"]) and q["push"] == pytest.approx(m["draw"] / 2)
    for a in ah.values():
        assert a["win"] + a["push"] + a["lose"] == pytest.approx(1.0)
        ev = a["win"] * (a["fair_odds"] - 1) - a["lose"]       # fair odds: zero expected profit
        assert ev == pytest.approx(0.0, abs=1e-9)


def test_fit_recovers_the_league():
    g = _league()
    f = DC.fit(g, "2030-01-01")
    assert f is not None and f.home_adv == pytest.approx(0.25, abs=0.1)
    assert f.attack[f.teams["T0"]] > f.attack[f.teams["T11"]]
    assert f.defence[f.teams["T0"]] < f.defence[f.teams["T11"]]
    assert -0.2 <= f.rho <= 0.05
    lh, la = f.rates("T0", "T11")
    assert lh > la


def test_fit_never_sees_the_day_it_predicts():
    g = _league()
    day = g["game_date"].iloc[len(g) // 2]
    a = DC.predict_day(g, day)
    later = g.copy()
    later.loc[pd.to_datetime(later["game_date"]) >= pd.Timestamp(day), ["home_score", "away_score"]] = 9.0
    b = DC.predict_day(later, day)
    assert len(a) and np.allclose(a["home"], b["home"]) and np.allclose(a["btts_yes"], b["btts_yes"])


def test_unknown_teams_get_average_ratings():
    f = DC.fit(_league(), "2030-01-01")
    lh, la = f.rates("NEW1", "NEW2")
    assert lh > la and not f.known("NEW1")


def test_too_few_games_means_no_fit():
    assert DC.fit(_league().head(10), "2030-01-01") is None


def _store(db, df):
    cols = ["league", "game_id", "season", "game_date", "tipoff_utc", "home_id", "away_id", "home_abbr", "away_abbr",
            "neutral", "status", "home_score", "away_score"]
    with sqlite3.connect(db) as c:
        c.executemany(f"INSERT INTO league_games({', '.join(cols)}, updated_at) VALUES "
                      f"({', '.join('?' * len(cols))}, '2026-12-15T00:00:00Z')",
                      df[cols].itertuples(index=False, name=None))


def test_experiment_logs_one_entry_per_market(db_path):
    from nba_edge import experiments as E
    from nba_edge.leagues import score_experiment as X
    _store(db_path, _league(seasons_days=420))
    now = datetime(2026, 12, 15, tzinfo=UTC)
    assert X.due(db_path, now)
    res = X.run(db_path, leagues=["epl"], now=now, progress=lambda m: None)
    assert set(res) == {"1x2_home", "1x2_draw", "over_2_5", "btts"}
    log = E.load(db_path)
    assert len(log) == 4 and set(log["status"]) == {"done"} and set(log["challenger"]) == {"Dixon-Coles"}
    for eid, r in res.values():
        assert eid.startswith("EXP-20261215-") and r["verdict"] in E.VERDICTS and r["n_test"] > 100
    assert not X.due(db_path, now) and X.due(db_path, now + pd.Timedelta(days=28))


def test_baseline_probabilities_follow_the_current_model():
    from nba_edge.leagues import model as M
    from nba_edge.leagues import score_experiment as X
    p = M.params_for("epl")
    b = X.baseline_probs(1.5, 1.0, p)
    h, d, _ = M.outcome_probs(1.5, 1.0, p)
    assert b["home"] == pytest.approx(h, abs=1e-4) and b["draw"] == pytest.approx(d, abs=1e-4)
    assert 0 < b["btts_yes"] < 1 and 0 < b["over_2.5"] < 1
