"""Injury impact: names, recent minutes, the missing share per team, the evaluation and the backfill cursor."""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd

from nba_edge.db import get_connection, read_sql
from nba_edge.players import injury_impact as ii


def test_names_match_report_and_box_score_styles():
    assert ii.norm_name("Doncic, Luka") == ii.norm_name("Luka Dončić") == "luka doncic"
    assert ii.norm_name("Jackson Jr., Jaren") == "jaren jackson jr" == ii.norm_name("Jaren Jackson Jr.")
    assert ii.norm_name("Gilgeous-Alexander, Shai") == "shai gilgeous alexander"
    assert ii.norm_name("") == ""


def _box(conn, gid, day, team, players):
    for name, mins in players:
        conn.execute("""INSERT INTO player_games(game_id, player_id, player_name, team_id, team_abbreviation, season,
                        game_date, min) VALUES (?,?,?,?,?,?,?,?)""",
                     (gid, abs(hash(name)) % 10**6, name, 1, team, "2026-27", day, mins))


def _report(conn, ts, day, team, rows):
    for name, status in rows:
        conn.execute("""INSERT INTO injury_report_entries(report_ts_et, game_date, game_time_et, matchup, team,
                        player_name, status, reason) VALUES (?,?,?,?,?,?,?,?)""",
                     (ts, day, "07:00 PM", "BOS@DET", team, name, status, "Injury/Illness"))


def _data(db_path):
    with get_connection(db_path) as conn:
        for i in range(10):
            day = f"2026-12-{i + 1:02d}"
            _box(conn, f"D{i}", day, "DET", [("Cade Cunningham", 36), ("Jalen Duren", 30 if i < 8 else 0),
                                             ("Ausar Thompson", 24)])
            _box(conn, f"B{i}", day, "BOS", [("Jayson Tatum", 35), ("Derrick White", 32)])
        _report(conn, "2026-12-15 17:30", "2026-12-15", "DET", [("Cunningham, Cade", "out"),
                                                                 ("Thompson, Ausar", "questionable")])
        _report(conn, "2026-12-15 17:30", "2026-12-15", "BOS", [("White, Derrick", "probable")])
        _report(conn, "2026-12-15 20:00", "2026-12-15", "DET", [("Duren, Jalen", "out")])   # after the cut-off
        conn.execute("""INSERT INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id, away_team_id,
                        home_team, away_team, status, updated_at) VALUES ('G2','2026-27','2026-12-15',
                        '2026-12-16T00:00:00Z',1,2,'DET','BOS','scheduled','2026-12-15T00:00:00Z')""")


def test_recent_minutes_count_missed_games_as_zero(db_path):
    _data(db_path)
    m = ii.team_minutes("DET", "2026-12-15", db_path)
    assert m["cade cunningham"] == 36 and m["jalen duren"] == 24.0          # 8 x 30 + 2 x 0 over 10 games


def test_missing_share_uses_only_reports_before_the_cut_off(db_path):
    _data(db_path)
    out = ii.todays_impact(date(2026, 12, 15), db_path, now=datetime(2026, 12, 15, 23, 0, tzinfo=UTC))
    r = out.iloc[0]
    assert r["home_missing"] == (36 + 0.4 * 24) / 240                       # Duren's later report not used
    assert r["away_missing"] == 0.1 * 32 / 240
    assert r["edge"] < 0                                                     # Detroit (home) hurt more
    assert r["home_out"].startswith("Cade Cunningham (out, 36 min)")


def test_evaluate_waits_for_enough_games_then_reports():
    assert ii.evaluate(hist=pd.DataFrame(columns=["game_id", "home_win", "edge", "pinnacle"]))["state"] == "too early"
    rng = np.random.default_rng(3)
    n = 600
    pin = rng.uniform(0.3, 0.7, n)
    edge = rng.normal(0, 0.08, n)
    p = 1 / (1 + np.exp(-(np.log(pin / (1 - pin)) + 4 * edge)))              # injuries matter beyond Pinnacle
    h = pd.DataFrame({"game_id": range(n), "home_win": (rng.uniform(size=n) < p).astype(int), "edge": edge,
                      "pinnacle": pin})
    res = ii.evaluate(hist=h)
    assert res["state"] == "adds" and "Pinnacle" in res["against"]
    h["edge"] = rng.normal(0, 0.08, n)                                       # pure noise
    assert ii.evaluate(hist=h)["state"] in ("nothing", "backwards")


def test_backfill_walks_back_a_few_days_per_run(db_path, monkeypatch):
    from nba_edge.players import injury_reports
    seen = []
    monkeypatch.setattr(injury_reports, "backfill",
                        lambda start, end, db=None, **kw: seen.append((start, end)) or {"days": 0, "stored": 0,
                                                                                          "missing": 0, "entries": 0})
    today = date(2026, 12, 15)
    a = ii.backfill(db_path, days=5, since=date(2026, 12, 1), today=today)
    b = ii.backfill(db_path, days=5, since=date(2026, 12, 1), today=today)
    assert seen == [(date(2026, 12, 9), date(2026, 12, 13)), (date(2026, 12, 4), date(2026, 12, 8))]
    ii.backfill(db_path, days=5, since=date(2026, 12, 1), today=today)
    assert seen[-1] == (date(2026, 12, 1), date(2026, 12, 3))
    assert ii.backfill(db_path, days=5, since=date(2026, 12, 1), today=today)["done"]
    assert a["from"] == "2026-12-09" and b["to"] == "2026-12-08"
