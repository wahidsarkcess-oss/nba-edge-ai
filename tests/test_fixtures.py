"""Phase 3: fixture imports, de-duplication, live status and predictability."""

from datetime import UTC, datetime

import pandas as pd

from nba_edge.fixtures import (
    is_predictable,
    load_fixtures,
    normalize_schedule,
    normalize_scoreboard,
    upsert_fixtures,
)


def _schedule(status=1, text="7:00 pm ET", home_score=0, away_score=0, game_id="0022600100", tip="2030-01-05T00:00:00Z"):
    return pd.DataFrame([{
        "gameId": game_id, "gameDateEst": "2030-01-04T00:00:00Z", "gameDateTimeUTC": tip, "gameStatus": status,
        "gameStatusText": text, "postponedStatus": "A", "homeTeam_teamId": 1610612738, "awayTeam_teamId": 1610612747,
        "homeTeam_teamTricode": "BOS", "awayTeam_teamTricode": "LAL", "homeTeam_score": home_score,
        "awayTeam_score": away_score, "arenaName": "TD Garden", "isNeutral": 0}])


def test_normalize_schedule_fields():
    rows = normalize_schedule(_schedule(), "2029-30")
    r = rows.iloc[0]
    assert r["game_id"] == "0022600100" and r["game_type"] == "regular"
    assert r["home_team"] == "BOS" and r["away_team"] == "LAL" and r["status"] == "scheduled"
    assert r["game_date"] == "2030-01-04" and r["tipoff_utc"] == "2030-01-05T00:00:00Z"
    assert pd.isna(r["home_score"])  # 0-0 placeholder scores are not stored for scheduled games


def test_status_detection():
    assert normalize_schedule(_schedule(2, "Q3 5:12"), "x").iloc[0]["status"] == "live"
    assert normalize_schedule(_schedule(3, "Final", 110, 101), "x").iloc[0]["status"] == "final"
    pp = _schedule(1, "PPD")
    assert normalize_schedule(pp, "x").iloc[0]["status"] == "postponed"


def test_tbd_games_are_dropped():
    df = _schedule()
    df.loc[0, "homeTeam_teamId"] = 0
    assert normalize_schedule(df, "x").empty


def test_upsert_never_duplicates(db_path):
    r1 = upsert_fixtures(normalize_schedule(_schedule(), "2029-30"), db_path)
    r2 = upsert_fixtures(normalize_schedule(_schedule(2, "Q1"), "2029-30"), db_path)
    r3 = upsert_fixtures(normalize_schedule(_schedule(3, "Final", 118, 112), "2029-30"), db_path)
    assert (r1["inserted"], r2["updated"], r3["updated"]) == (1, 1, 1)
    fx = load_fixtures(db_path)
    assert len(fx) == 1
    assert fx.iloc[0]["status"] == "final" and fx.iloc[0]["home_score"] == 118


def test_duplicate_rows_in_one_feed(db_path):
    df = pd.concat([_schedule(), _schedule(2, "Q2")], ignore_index=True)
    rows = normalize_schedule(df, "x")
    assert len(rows) == 1 and rows.iloc[0]["status"] == "live"


def test_scoreboard_normalisation_and_merge(db_path):
    upsert_fixtures(normalize_schedule(_schedule(), "2029-30"), db_path)
    sb = {"scoreboard": {"gameDate": "2030-01-04", "games": [{
        "gameId": "0022600100", "gameStatus": 2, "gameStatusText": "Q4 1:02", "gameTimeUTC": "2030-01-05T00:00:00Z",
        "gameEt": "2030-01-04T19:00:00Z",
        "homeTeam": {"teamId": 1610612738, "teamTricode": "BOS", "score": 99},
        "awayTeam": {"teamId": 1610612747, "teamTricode": "LAL", "score": 97}}]}}
    rows = normalize_scoreboard(sb)
    upsert_fixtures(rows, db_path)
    fx = load_fixtures(db_path).iloc[0]
    assert fx["status"] == "live" and fx["home_score"] == 99
    assert fx["arena"] == "TD Garden" and fx["season"] == "2029-30"  # not wiped by the sparser feed


def test_is_predictable():
    now = datetime(2030, 1, 4, 12, tzinfo=UTC)
    fx = normalize_schedule(_schedule(), "x").iloc[0]
    assert is_predictable(fx, now)[0]
    assert not is_predictable(fx, datetime(2030, 1, 5, 1, tzinfo=UTC))[0]  # past tipoff
    live = normalize_schedule(_schedule(2, "Q1"), "x").iloc[0]
    ok, why = is_predictable(live, now)
    assert not ok and "live" in why
    final = normalize_schedule(_schedule(3, "Final", 100, 90), "x").iloc[0]
    assert not is_predictable(final, now)[0]
