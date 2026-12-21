"""A box score saved seconds too early is corrected to the official final, and only then."""

import json

import pytest

from nba_edge.db import get_connection, init_db, read_sql
from nba_edge.ingestion import cdn_source, nba_api_fetcher
from nba_edge.ingestion.result_repair import repair_stale_results, stale_results
from nba_edge.players import ingest
from nba_edge.tracker import evaluate_settlement

HOME, AWAY, GID = 1610612738, 1610612752, "0022600101"


def _game(home_pts, away_pts=109, status=3, home=HOME):
    def team(tid, tri, name, pts, opp, pid):
        # every point is a free throw, so the box score adds up and passes validation
        s = {"points": pts, "pointsAgainst": opp, "freeThrowsMade": pts, "freeThrowsAttempted": pts,
             "fieldGoalsMade": 0, "fieldGoalsAttempted": 5, "threePointersMade": 0, "threePointersAttempted": 0,
             "reboundsOffensive": 1, "reboundsDefensive": 2, "reboundsPersonal": 3, "assists": 4, "steals": 1,
             "blocks": 1, "turnovers": 1, "foulsPersonal": 1}
        player = {"personId": pid, "name": f"Player {pid}", "played": "1",
                  "statistics": {**s, "minutes": "PT240M00.00S", "plusMinusPoints": float(pts - opp)}}
        return {"teamId": tid, "teamTricode": tri, "teamCity": "", "teamName": name, "score": pts,
                "players": [player], "statistics": s}
    return {"gameId": GID, "gameStatus": status, "gameEt": "2026-11-18T19:30:00-05:00",
            "homeTeam": team(home, "BOS", "Celtics", home_pts, away_pts, 1),
            "awayTeam": team(AWAY, "NYK", "Knicks", away_pts, home_pts, 2)}


@pytest.fixture
def cdn(monkeypatch, tmp_path):
    """The CDN: ``box`` is what the box score URL answers now."""
    state = {"box": _game(116)}

    def get(url, timeout):
        if url == cdn_source.SCHEDULE_URL:
            return {"leagueSchedule": {"seasonYear": "2026-27", "gameDates": [
                {"games": [{"gameId": GID, "gameStatus": 3}]}]}}
        if isinstance(state["box"], Exception):
            raise state["box"]
        return {"game": state["box"]}

    monkeypatch.setattr(cdn_source, "_get_json", get)
    monkeypatch.setattr(cdn_source, "BOXSCORE_CACHE", tmp_path / "box")
    monkeypatch.setattr(nba_api_fetcher, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setenv("NBA_EDGE_DATA_SOURCE", "cdn")
    return state


@pytest.fixture
def early(db_path, cdn, tmp_path):
    """Stored two points short (116), official final 118-109, one open prediction."""
    init_db(db_path)
    nba_api_fetcher.fetch_and_import("2026-27", db_path=db_path)
    ingest.fetch_player_season("2026-27", db_path=db_path, out_dir=tmp_path / "players")
    with get_connection(db_path) as conn:
        conn.execute("INSERT INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id, away_team_id, home_team, "
                     "away_team, status, home_score, away_score, source, updated_at) VALUES "
                     "(?,'2026-27','2026-11-18','2026-11-19T00:30:00Z',?,?,'BOS','NYK','final',118,109,'t','t')",
                     (GID, HOME, AWAY))
        conn.execute("INSERT INTO predictions(game_id, created_at, model_version, model_kind, game_date, tipoff_utc, "
                     "home_team_id, away_team_id, home_team, away_team, home_win_prob, away_win_prob, pred_home_pts, "
                     "pred_away_pts, pred_total, pred_margin, confidence, uncertainty, source) VALUES "
                     "(?,'2026-11-18T15:00:00+00:00','v1','production','2026-11-18','2026-11-19T00:30:00Z',?,?,'BOS',"
                     "'NYK',0.6,0.4,115,110,225,5,0.6,'lean','fixture')", (GID, HOME, AWAY))
    return db_path


def _pts(db, table="team_games"):
    d = read_sql(f"SELECT team_id, SUM(pts) p FROM {table} GROUP BY team_id", path=db)
    return dict(zip(d["team_id"], d["p"]))


def test_early_score_is_corrected_and_the_game_can_settle(early, cdn):
    assert evaluate_settlement(early)["reason"].tolist() == ["result conflict"]
    cdn["box"] = _game(118)
    assert repair_stale_results(early) == {"found": 1, "corrected": [GID], "skipped": {}}
    assert _pts(early) == {HOME: 118, AWAY: 109}
    assert _pts(early, "player_games") == {HOME: 118, AWAY: 109}   # came from the same early copy
    pm = read_sql("SELECT plus_minus FROM team_games WHERE team_id=?", (HOME,), path=early)["plus_minus"][0]
    assert pm == 9
    ev = evaluate_settlement(early).iloc[0]
    assert (ev["decision"], ev["home_pts"], ev["away_pts"]) == ("settle", 118, 109)
    issue = read_sql("SELECT * FROM validation_issues WHERE rule='score_corrected'", path=early).iloc[0]
    assert issue["game_id"] == GID and "116 -> 118" in issue["message"]
    assert repair_stale_results(early)["found"] == 0   # nothing left to do


@pytest.mark.parametrize("box, why", [
    (_game(116), "still shows 116-109"),
    (_game(118, status=2), "not final"),
    (_game(118, home=1610612747), "teams differ"),
    (RuntimeError("403"), "RuntimeError"),
])
def test_nothing_changes_unless_the_fresh_box_score_matches(early, cdn, box, why):
    before = read_sql("SELECT * FROM team_games ORDER BY team_id", path=early)
    cdn["box"] = box
    r = repair_stale_results(early)
    assert r["corrected"] == [] and why in r["skipped"][GID]
    assert read_sql("SELECT * FROM team_games ORDER BY team_id", path=early).equals(before)


def test_correct_or_unfinished_games_are_left_alone(early):
    with get_connection(early) as conn:
        conn.execute("UPDATE fixtures SET status='live'")
    assert stale_results(early).empty
    with get_connection(early) as conn:
        conn.execute("UPDATE fixtures SET status='final', home_score=116")
    assert stale_results(early).empty


def test_results_step_runs_the_repair_and_survives_its_failure(early, cdn, monkeypatch):
    from nba_edge import daily_orchestrator as o
    from nba_edge.ingestion import result_repair
    monkeypatch.setattr(o, "_season", lambda: "2026-27")
    with monkeypatch.context() as m:
        m.setattr(result_repair, "repair_stale_results", lambda db: 1 / 0)
        assert "ZeroDivisionError" in o.op_results(early)["details"]["score_repair"]["error"]
    cdn["box"] = _game(118)
    r = o.op_results(early)
    assert r["details"]["score_repair"]["corrected"] == [GID]
    json.dumps(r["details"])   # stored as JSON in the pipeline log
