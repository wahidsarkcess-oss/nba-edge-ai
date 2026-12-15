"""NBA team points and player points projections, and number forecasts in the research log."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from nba_edge import experiments as E
from nba_edge import points as P
from nba_edge.players import projections as PR

N_TEAMS = 10
ATT = np.linspace(8, -8, N_TEAMS)       # team 0 scores most
DEF = np.linspace(-6, 6, N_TEAMS)       # team 0 allows least
MU, HOME = 112.0, 3.0


def _season(d: pd.Timestamp) -> str:
    y = d.year if d.month >= 8 else d.year - 1
    return f"{y}-{str(y + 1)[2:]}"


def _games(days=330, seed=1, start="2025-10-20") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows, day, gid = [], pd.Timestamp(start), 0
    for _ in range(days // 2):
        order = rng.permutation(N_TEAMS)
        for h, a in zip(order[::2], order[1::2]):
            hp = MU + HOME + ATT[h] + DEF[a] + rng.normal(0, 10)
            ap = MU + ATT[a] + DEF[h] + rng.normal(0, 10)
            rows.append({"game_id": f"g{gid}", "game_date": day.date().isoformat(), "season": _season(day),
                         "home_id": 100 + h, "away_id": 100 + a, "home_pts": round(hp), "away_pts": round(ap)})
            gid += 1
        day += pd.Timedelta(days=2)
    return pd.DataFrame(rows)


def _store_games(db, g: pd.DataFrame, players: bool = False, seed: int = 2):
    """team_games rows (two per game) and, optionally, five players per team with steady scoring rates."""
    rng = np.random.default_rng(seed)
    with sqlite3.connect(db) as c:
        for r in g.itertuples():
            for team, opp, pts, home in ((r.home_id, r.away_id, r.home_pts, 1), (r.away_id, r.home_id, r.away_pts, 0)):
                c.execute("INSERT INTO team_games(game_id, team_id, season, team_abbreviation, game_date, is_home, pts, "
                          "row_hash) VALUES (?, ?, ?, ?, ?, ?, ?, 'x')",
                          (r.game_id, int(team), r.season, f"T{team}", r.game_date, home, float(pts)))
                if not players:
                    continue
                for k in range(5):
                    pid = team * 10 + k
                    rate = 0.30 + 0.1 * k + 0.02 * (team - 100)
                    mins = 34 - 4 * k + rng.normal(0, 2)
                    c.execute("INSERT INTO player_games(game_id, player_id, player_name, team_id, season, game_date, "
                              "min, pts) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                              (r.game_id, int(pid), f"Player {pid}", int(team), r.season, r.game_date, mins,
                               float(max(0, round(rate * mins + rng.normal(0, 3))))))


def test_fit_recovers_the_ratings_and_uses_only_earlier_games():
    g = _games()
    f = P.fit(g, "2026-12-01", xi=0.0)
    assert f.home_adv == pytest.approx(HOME, abs=1.0)
    att = np.array([f.attack[f.teams[100 + i]] for i in range(N_TEAMS)])
    dfn = np.array([f.defence[f.teams[100 + i]] for i in range(N_TEAMS)])
    assert np.corrcoef(att, ATT)[0, 1] > 0.95 and np.corrcoef(dfn, DEF)[0, 1] > 0.95
    assert 8 < f.sd_team < 12 and f.sd_total > f.sd_team
    cut = g["game_date"].iloc[len(g) // 2]
    assert P.fit(g, cut).n_games == int((g["game_date"] < cut).sum())
    hp, ap = f.predict(100, 109)
    assert hp - ap > 20 and f.predict(999, 998) == pytest.approx((f.mu + f.home_adv, f.mu))
    assert P.fit(g.head(20), "2026-12-01") is None


def test_chance_over_a_line():
    assert P.p_over(220, 220, 15) == pytest.approx(0.5)
    assert P.p_over(230, 220, 15) > 0.7 and P.p_over(210, 220, 15) < 0.3


def test_numeric_experiments_score_by_average_miss():
    rng = np.random.default_rng(0)
    y = rng.normal(110, 10, 600)
    oos = pd.DataFrame({"y": y, "p_baseline": np.full(600, 110.0) + rng.normal(0, 8, 600),
                        "p_challenger": y + rng.normal(0, 3, 600), "game_date": "2026-01-01"})
    res = E.score(oos, numeric=True)
    assert res["verdict"] == "better" and res["challenger"]["mae"] < res["baseline"]["mae"]
    assert res["comparison"]["mae"]["ci_high"] < 0


def test_team_points_experiment_and_upcoming_games(db_path):
    g = _games(days=700, start="2024-10-20")
    _store_games(db_path, g)
    now = datetime(2026, 12, 15, tzinfo=UTC)
    assert P.due(db_path, now)
    res = P.run_experiment(db_path, now=now)
    assert set(res) == {"team points", "game total"}
    for _, r in res.values():
        assert r["verdict"] in E.VERDICTS and r["n_test"] > 200
    assert res["team points"][1]["challenger"]["mae"] < res["team points"][1]["baseline"]["mae"]
    log = E.load(db_path)
    assert set(log["metric"]) == {"MAE"} and log["challenger_score"].notna().all() and log["baseline_brier"].isna().all()
    assert not P.due(db_path, now)
    with sqlite3.connect(db_path) as c:
        c.execute("INSERT INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id, away_team_id, home_team, "
                  "away_team, status, updated_at) VALUES ('n1', '2026-27', '2026-12-16', '2026-12-17T00:00:00Z', "
                  "100, 109, 'T0', 'T9', 'scheduled', 'x')")
    u = P.upcoming(db_path, days=3, now=now)
    assert len(u) == 1 and u["home_pts"].iloc[0] > u["away_pts"].iloc[0]
    assert u["total"].iloc[0] == pytest.approx(u["home_pts"].iloc[0] + u["away_pts"].iloc[0])


def test_player_projection_uses_only_earlier_games(db_path):
    g = _games(days=120)
    _store_games(db_path, g, players=True)
    p = PR._player_frame(db_path)
    opp = PR._opponents(db_path)
    a = PR.features(p, opp)
    row = a.index[(a["player_id"] == 1000) & (a["season_games"] > 20)][0]
    gid = a.loc[row, "game_id"]
    p2 = p.copy()
    p2.loc[(p2["player_id"] == 1000) & (p2["game_id"] == gid), "pts"] = 99
    b = PR.features(p2, opp)
    same = b[(b["player_id"] == 1000) & (b["game_id"] == gid)]
    assert same["projection"].iloc[0] == pytest.approx(a.loc[row, "projection"])   # its own score is not used
    assert a["opp_factor"].between(0.85, 1.15).all()


def test_player_upcoming_skips_players_ruled_out(db_path):
    g = _games(days=120)
    _store_games(db_path, g, players=True)
    with sqlite3.connect(db_path) as c:
        c.execute("INSERT INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id, away_team_id, home_team, "
                  "away_team, status, updated_at) VALUES ('n1', '2026-27', '2026-03-01', '2026-03-02T00:00:00Z', "
                  "100, 109, 'AAA', 'BBB', 'scheduled', 'x')")
        c.executemany("INSERT INTO injury_report_entries(report_ts_et, game_date, team, player_name, status) "
                      "VALUES ('2026-03-01 12:00', '2026-03-01', ?, ?, ?)",
                      [("AAA", "1000, Player", "out"), ("BBB", "1091, Player", "questionable")])
    u = PR.upcoming(db_path, days=2, now=datetime(2026, 3, 1, 12, tzinfo=UTC))
    assert set(u["team_id"]) == {100, 109} and 1000 not in set(u["player_id"])
    assert u.loc[u["player_id"] == 1091, "status"].iloc[0] == "questionable"
    assert (u["projection"] > 0).all() and (u["exp_min"] >= PR.MIN_MINUTES).all()
    top = u[u["team_id"] == 109].iloc[0]
    assert top["player_id"] == 1094 or top["projection"] >= u[u["team_id"] == 109]["projection"].max()


def test_player_points_experiment(db_path):
    g = _games(days=300)
    _store_games(db_path, g, players=True)
    res = PR.run_experiment(db_path, now=datetime(2026, 12, 15, tzinfo=UTC))
    eid, r = res["player points"]
    assert r["verdict"] in E.VERDICTS and r["n_test"] > 500 and eid.startswith("EXP-20261215-")


def test_points_view_shows_both_tables(db_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    t = pd.Timestamp("2030-01-01T00:00:00Z")
    monkeypatch.setattr(P, "upcoming", lambda **k: pd.DataFrame([{
        "t": t, "home_team": "BOS", "away_team": "NYK", "home_pts": 114.0, "away_pts": 108.0, "total": 222.0,
        "sd_total": 18.0}]))
    monkeypatch.setattr(PR, "upcoming", lambda **k: pd.DataFrame([{
        "t": t, "home_team": "BOS", "away_team": "NYK", "home": 1, "player_name": "A Player", "projection": 24.2,
        "season_avg": 23.0, "exp_min": 35.0, "opp_factor": 1.02, "status": ""}]))
    at = AppTest.from_string("from nba_edge.ui.points_view import points_view\npoints_view()", default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    assert len(at.dataframe) == 2
    at.number_input(key="pts_line").set_value(222.0).run()
    assert "Over 222" in at.dataframe[0].value.columns
    assert at.dataframe[0].value["Over 222"].iloc[0] == pytest.approx(0.5)
