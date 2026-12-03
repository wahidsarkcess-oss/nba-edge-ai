"""Soccer on the league engine: three-way probabilities, draws, extra time, draw odds, picks, migration."""

import sqlite3
from datetime import UTC, datetime

import pandas as pd
import pytest

from nba_edge.db import init_db, read_sql
from nba_edge.leagues import daily, espn, store
from nba_edge.leagues.model import Params, outcome_probs, params_for
from nba_edge.leagues.picks import add_pick, pick_of, price_for


def test_outcome_probabilities_sum_to_one_and_draw_boost():
    h, d, a = outcome_probs(1.6, 1.1, Params(dist="soccer"))
    assert h + d + a == pytest.approx(1) and h > a and 0.2 < d < 0.32
    _, d2, _ = outcome_probs(1.6, 1.1, Params(dist="soccer", draw_boost=1.2))
    assert d2 > d
    assert params_for("epl").dist == "soccer" and params_for("ucl").dist == "soccer"


def _event(status="STATUS_FULL_TIME", hs="2", as_="2", odds=True):
    comp = {"status": {"type": {"name": status}}, "competitors": [
        {"homeAway": "home", "score": hs, "team": {"id": "359", "abbreviation": "ARS", "displayName": "Arsenal"}},
        {"homeAway": "away", "score": as_, "team": {"id": "364", "abbreviation": "LIV", "displayName": "Liverpool"}}]}
    if odds:
        comp["odds"] = [{"provider": {"name": "DraftKings"}, "overUnder": 2.5, "moneyline": {
            "home": {"close": {"odds": "+150"}}, "away": {"close": {"odds": "+170"}},
            "draw": {"close": {"odds": "+240"}}}}]
    return {"id": "740001", "date": "2026-12-05T15:00Z", "competitions": [comp]}


def test_parse_soccer_status_and_draw_price():
    r = espn.parse_event("epl", _event())
    assert r["status"] == "final" and (r["home_score"], r["away_score"]) == (2.0, 2.0)
    assert (r["ml_home"], r["ml_draw"], r["ml_away"]) == (2.5, 3.4, 2.7)
    assert espn.parse_event("ucl", _event("STATUS_FINAL_PEN"))["status"] == "final_et"


def _row(gid, ph, pdraw, hs=None, as_=None, status="scheduled"):
    return {"league": "epl", "game_id": gid, "season": 2027, "game_date": "2026-12-05", "tipoff_utc": "2026-12-05T15:00Z",
            "home_id": "359", "home_name": "Arsenal", "home_abbr": "ARS", "away_id": "364", "away_name": "Liverpool",
            "away_abbr": "LIV", "neutral": 0, "status": status, "home_score": hs, "away_score": as_,
            "ml_home": 2.5, "ml_away": 2.7, "ml_draw": 3.4}


def test_draws_settle_and_extra_time_is_left_ungraded(db_path):
    rows = [_row("1", 0.45, 0.27), _row("2", 0.30, 0.36), _row("3", 0.45, 0.27)]
    store.upsert_games(rows, db_path)
    now = datetime(2026, 12, 4, tzinfo=UTC).isoformat()
    with sqlite3.connect(db_path) as con:
        for gid, ph, pdraw in (("1", 0.45, 0.27), ("2", 0.30, 0.36), ("3", 0.45, 0.27)):
            con.execute("INSERT INTO league_predictions(league, game_id, created_at, model_version, game_date, "
                        "home_id, away_id, home_abbr, away_abbr, home_win_prob, draw_prob) VALUES "
                        "('epl', ?, ?, 'epl-goals-v1', '2026-12-05', '359', '364', 'ARS', 'LIV', ?, ?)", (gid, now, ph, pdraw))
    store.upsert_games([_row("1", 0, 0, 1, 1, "final"), _row("2", 0, 0, 0, 0, "final"),
                        _row("3", 0, 0, 2, 2, "final_et")], db_path)
    assert daily.settle("epl", db_path) == 2
    p = read_sql("SELECT game_id, correct, settled_at FROM league_predictions ORDER BY game_id", path=db_path)
    assert p["correct"].tolist()[:2] == [0, 1]      # home pick vs 1-1 draw: lost; draw pick vs 0-0: won
    assert pd.isna(p.loc[2, "settled_at"])           # decided after extra time / penalties: not graded


def test_pick_helpers_three_and_two_way():
    soccer = {"home_win_prob": 0.30, "draw_prob": 0.36, "home_abbr": "ARS", "away_abbr": "LIV", "ml_draw": 3.4}
    assert pick_of(soccer) == ("draw", 0.36, "Draw", 3.4)
    nba = {"home_win_prob": 0.4, "draw_prob": None, "home_abbr": "KC", "away_abbr": "BUF", "ml_away": 1.8}
    assert pick_of(nba)[:3] == ("away", 0.6, "BUF")
    df = add_pick(pd.DataFrame([soccer, nba | {"draw_prob": float("nan")}]).assign(ml_home=[2.5, 2.1],
                                                                                  ml_away=[2.7, 1.8]))
    assert df["pick_label"].tolist() == ["Draw", "BUF"] and price_for(df).tolist() == [3.4, 1.8]


def test_migration_adds_draw_columns_to_existing_database(tmp_path):
    db = tmp_path / "old.db"
    init_db(db)
    with sqlite3.connect(db) as con:   # simulate a database created before soccer existed
        con.execute("DROP TRIGGER trg_league_predictions_immutable")
        con.execute("ALTER TABLE league_predictions DROP COLUMN draw_prob")
        con.execute("ALTER TABLE league_predictions DROP COLUMN ml_draw")
        con.execute("ALTER TABLE league_games DROP COLUMN ml_draw")
    init_db(db)
    with sqlite3.connect(db) as con:
        assert "draw_prob" in [r[1] for r in con.execute("PRAGMA table_info(league_predictions)")]
        assert "ml_draw" in [r[1] for r in con.execute("PRAGMA table_info(league_games)")]
        sql = con.execute("SELECT sql FROM sqlite_master WHERE name='trg_league_predictions_immutable'").fetchone()[0]
        assert "draw_prob" in sql


def test_cup_predictions_use_pooled_league_games(db_path, monkeypatch):
    """A cup game between two league teams is rated from their league results (cup-only history is empty)."""
    from nba_edge.leagues import LEAGUES, daily, model
    assert LEAGUES["ucl"]["pooled"] and daily.MODEL_VERSION["ucl"] == "ucl-pooled-v2"
    rows = []
    for i in range(60):   # 60 league games: team S always beats team W 3-0
        d = (datetime(2026, 8, 1, tzinfo=UTC) + pd.Timedelta(days=i)).date().isoformat()
        rows.append(_row(f"L{i}", 0, 0, 3, 0, "final") | {"game_id": f"L{i}", "game_date": d,
                    "tipoff_utc": d + "T15:00Z", "home_id": "S", "away_id": "W", "home_abbr": "S", "away_abbr": "W"})
    store.upsert_games(rows, db_path)
    cup = _row("C1", 0, 0) | {"league": "ucl", "game_id": "C1", "game_date": "2026-12-09",
                              "tipoff_utc": "2026-12-09T20:00Z", "home_id": "S", "away_id": "W",
                              "home_abbr": "S", "away_abbr": "W"}
    store.upsert_games([cup], db_path)
    assert daily.predict("ucl", db_path, datetime(2026, 12, 9, 6, 0, tzinfo=UTC)) == 1
    p = read_sql("SELECT home_win_prob, draw_prob, model_version FROM league_predictions WHERE league='ucl'", path=db_path)
    assert p.loc[0, "model_version"] == "ucl-pooled-v2" and p.loc[0, "home_win_prob"] > 0.7
