"""Data health alerts for other leagues (nba_edge.leagues.health)."""

from datetime import UTC, datetime, timedelta

from nba_edge.leagues import health, store

NOW = datetime(2026, 12, 3, 20, 0, tzinfo=UTC)


def _g(i, hours_ago, status="scheduled"):
    t = NOW - timedelta(hours=hours_ago)
    return {"league": "epl", "game_id": f"x{i}", "season": 2027, "game_date": t.date().isoformat(),
            "tipoff_utc": t.strftime("%Y-%m-%dT%H:%MZ"), "home_id": "A", "home_name": "A", "home_abbr": "A",
            "away_id": "B", "away_name": "B", "away_abbr": "B", "neutral": 0, "status": status}


def test_overdue_games_raise_one_alert_per_day(db_path):
    store.upsert_games([_g(1, 20), _g(2, 30), _g(3, 40), _g(4, 5), _g(5, 50, "final"), _g(6, 24 * 30)], db_path)
    assert health.overdue("epl", db_path, NOW) == 3        # 5 h ago: too recent; final: fine; 30 days: too old
    title, body, keys = health.alert_message(["epl", "nhl"], db_path=db_path, now=NOW)
    assert "1 competition" in title and "Premier League" in body and "3 games" in body
    health.mark_sent(keys, db_path)
    assert health.alert_message(["epl"], db_path=db_path, now=NOW) is None          # already sent today
    assert health.alert_message(["epl"], db_path=db_path, now=NOW + timedelta(days=1)) is not None


def test_failed_refresh_is_reported(db_path):
    assert health.alert_message(["nfl"], db_path=db_path, now=NOW) is None
    title, body, _ = health.alert_message(["nfl"], {"nfl": "HTTPError: 404"}, db_path=db_path, now=NOW)
    assert "NFL football" in body and "refresh failed: HTTPError: 404" in body
