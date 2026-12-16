"""NBA games that started with no prediction (nba_edge.missed_games), upgrade Phase 1."""

from datetime import UTC, datetime, timedelta

from nba_edge import missed_games as M
from nba_edge.db import get_connection

NOW = datetime(2026, 12, 15, 6, 0, tzinfo=UTC)


def _fx(db_path, gid, hours_from_now, status="final", game_type="regular"):
    t = NOW + timedelta(hours=hours_from_now)
    with get_connection(db_path) as conn:
        conn.execute("""INSERT INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id, away_team_id,
                        home_team, away_team, status, game_type, home_score, away_score, updated_at)
                        VALUES (?, '2026-27', ?, ?, 1, 2, 'AAA', 'BBB', ?, ?, ?, ?, ?)""",
                     (gid, t.date().isoformat(), t.strftime("%Y-%m-%dT%H:%M:%SZ"), status, game_type,
                      101 if status == "final" else None, 99 if status == "final" else None, NOW.isoformat()))


def _pred(db_path, gid, day):
    with get_connection(db_path) as conn:
        conn.execute("""INSERT INTO predictions(game_id, created_at, model_version, model_kind, game_date,
                        home_team_id, away_team_id, home_team, away_team, home_win_prob, away_win_prob)
                        VALUES (?, ?, 'v1', 'production', ?, 1, 2, 'AAA', 'BBB', 0.6, 0.4)""",
                     (gid, NOW.isoformat(), day))


def test_missed_and_at_risk_games(db_path):
    _fx(db_path, "done", -30)
    _pred(db_path, "done", (NOW - timedelta(hours=30)).date().isoformat())
    _fx(db_path, "miss", -10)
    _fx(db_path, "ppd", -8, status="postponed")
    _fx(db_path, "pre", -9, game_type="preseason")
    _fx(db_path, "soon", 3, status="scheduled")
    _fx(db_path, "later", 30, status="scheduled")
    assert list(M.missed_games(db_path, NOW)["game_id"]) == ["miss"]
    assert list(M.at_risk_games(db_path, NOW)["game_id"]) == ["soon"]
    cov = M.coverage(db_path, NOW)
    assert cov["games"].sum() == 2 and cov["missed"].sum() == 1


def test_gap_alert_is_sent_once_per_game(db_path):
    _fx(db_path, "done", -30)
    _pred(db_path, "done", (NOW - timedelta(hours=30)).date().isoformat())
    _fx(db_path, "miss", -10)
    _fx(db_path, "soon", 3, status="scheduled")
    title, body, keys = M.gap_alert(db_path, NOW)
    assert "2 game(s)" in title and "Not predicted (1)" in body and "within 6 h (1)" in body
    assert sorted(keys) == ["nba_gap:missed:miss", "nba_gap:risk:soon"]
    M.mark_sent(keys, db_path)
    assert M.gap_alert(db_path, NOW) is None
    _fx(db_path, "miss2", -1)
    title, body, keys = M.gap_alert(db_path, NOW)
    assert keys == ["nba_gap:missed:miss2"] and "within 6 h" not in body


def test_no_predictions_yet_means_nothing_is_missed(db_path):
    _fx(db_path, "miss", -10)
    assert M.missed_games(db_path, NOW).empty
