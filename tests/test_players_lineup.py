"""Phase 3: player statistics, availability tracking, lineup features."""

import numpy as np
import pandas as pd
import pytest

from nba_edge.db import read_sql
from nba_edge.features import load_team_games
from nba_edge.ml.lineup import (
    add_lineup_features,
    compute_lineup_table,
    expected_lineup,
    lineup_coverage,
    lineup_feature_columns,
    lineup_values_from_statuses,
    load_player_rows,
)
from nba_edge.players.availability import current_statuses, fetch_espn_injuries, record_status, status_history
from nba_edge.players.ingest import import_player_csv, import_player_frame
from nba_edge.players.stats import game_score, load_player_games, recent_form, season_summary

# ---------------------------------------------------------------- ingestion & stats


def test_player_import_and_duplicates(player_db, league_with_players):
    n = read_sql("SELECT COUNT(*) n FROM player_games", path=player_db)["n"][0]
    assert n > 3000
    rep = import_player_csv(league_with_players[1].read_bytes(), "again.csv", db_path=player_db)
    assert rep.inserted == 0 and rep.duplicates == rep.rows_total


def test_player_import_rejects_bad_rows(db_path):
    raw = pd.DataFrame([
        {"GAME_ID": "0021600001", "PLAYER_ID": "1", "PLAYER_NAME": "A", "TEAM_ID": "9", "GAME_DATE": "2016-11-01",
         "MIN": "30", "PTS": "10", "FGM": "8", "FGA": "5"},        # made > attempted
        {"GAME_ID": "0021600001", "PLAYER_ID": "2", "PLAYER_NAME": "B", "TEAM_ID": "9", "GAME_DATE": "2016-11-01",
         "MIN": "20", "PTS": "6", "FGM": "3", "FGA": "7"},
    ])
    rep = import_player_frame(raw, "test", db_path=db_path)
    assert rep.invalid == 1 and rep.inserted == 1
    rep2 = import_player_frame(raw.drop(columns=["PTS"]), "test", db_path=db_path)
    assert "PTS" in rep2.message


def test_usage_rate_and_game_score(player_db):
    pg = load_player_games(player_db, season="2017-18")
    r = pg.iloc[0]
    expected = 100 * (r.fga + 0.44 * r.fta + r.tov) * (r.team_min / 5) / (r["min"] * (r.team_fga + 0.44 * r.team_fta
                                                                                       + r.team_tov))
    assert np.isclose(r.usg_pct, expected)
    gs = (r.pts + 0.4 * r.fgm - 0.7 * r.fga - 0.4 * (r.fta - r.ftm) + 0.7 * r.oreb + 0.3 * r.dreb + r.stl
          + 0.7 * r.ast + 0.7 * r.blk - 0.4 * r.pf - r.tov)
    assert np.isclose(game_score(pg.iloc[[0]]).iloc[0], gs)


def test_season_summary_and_recent_form(player_db):
    pg = load_player_games(player_db, season="2018-19")
    s = season_summary(pg)
    star = s[s["player_name"] == "TAA Player 1"].iloc[0]
    d = pg[pg["player_name"] == "TAA Player 1"]
    assert star["gp"] == d["game_id"].nunique()
    assert np.isclose(star["pts"], d["pts"].mean())
    assert np.isclose(star["fg_pct"], d["fgm"].sum() / d["fga"].sum())
    rf = recent_form(pg).set_index("player_name").loc["TAA Player 1"]
    assert np.isclose(rf["l5_pts"], d.sort_values("game_date")["pts"].tail(5).mean())
    assert rf["l10_gp"] == 10


# ---------------------------------------------------------------- availability


def test_status_history_is_append_only_and_unknown_by_default(player_db):
    assert current_statuses(player_db).empty  # nothing recorded -> nothing assumed
    record_status("TAA Player 1", "questionable", player_id=1700000001 * 100, team_id=1700000001, db_path=player_db)
    record_status("TAA Player 1", "out", player_id=1700000001 * 100, team_id=1700000001, reason="ankle",
                  db_path=player_db)
    hist = status_history(player_db)
    assert len(hist) == 2
    cur = current_statuses(player_db)
    assert len(cur) == 1 and cur["status"].iloc[0] == "out"
    with pytest.raises(ValueError):
        record_status("X", "probably fine", db_path=player_db)


def test_status_effective_date(player_db):
    pid = 1700000002 * 100
    record_status("TBB Player 1", "out", player_id=pid, effective_date="2020-01-10", db_path=player_db)
    assert current_statuses(player_db, as_of="2020-01-11").empty
    assert current_statuses(player_db, as_of="2020-01-10")["status"].iloc[0] == "out"


def test_espn_feed_matching_and_unmatched(player_db):
    payload = {"timestamp": "2026-11-13T00:00Z", "injuries": [
        {"displayName": "Synthetic TAA", "injuries": [
            {"status": "Out", "date": "2026-11-12T20:00Z", "shortComment": "knee",
             "athlete": {"displayName": "TAA Player 1"}},
            {"status": "Day-To-Day", "athlete": {"displayName": "TAA Player 2"}},
            {"status": "Out", "athlete": {"displayName": "Nobody Known"}},
            {"status": "Weird", "athlete": {"displayName": "TAA Player 3"}}]}]}
    r = fetch_espn_injuries(player_db, payload=payload)
    assert r["matched"] == 2 and r["unmatched"] == ["Nobody Known (Synthetic TAA)"] and r["skipped"] == 1
    cur = current_statuses(player_db).set_index("player_name")
    assert cur.loc["TAA Player 1", "status"] == "out" and cur.loc["TAA Player 2", "status"] == "questionable"
    assert cur.loc["TAA Player 2", "raw_status"] == "Day-To-Day"
    hist = status_history(player_db)
    assert hist.loc[hist["player_name"] == "Nobody Known", "player_id"].isna().all()


# ---------------------------------------------------------------- lineup features


@pytest.fixture
def lineup_table(player_db):
    return compute_lineup_table(load_team_games(player_db), load_player_rows(player_db))


def test_lineup_table_covers_team_games(player_db, lineup_table):
    tg = load_team_games(player_db)
    assert len(lineup_table) == len(tg)
    assert lineup_coverage(player_db)["ready"]


def test_star_absence_is_detected(player_db, lineup_table):
    pg = load_player_rows(player_db)
    tg = load_team_games(player_db)
    star = 1700000001 * 100
    team_games = tg[tg["team_id"] == 1700000001]
    played = set(pg.loc[pg["player_id"] == star, "game_id"])
    lt = lineup_table.set_index(["game_id", "team_id"])
    missed = [g for g in team_games["game_id"] if g not in played]
    vals_missed = lt.loc[[(g, 1700000001) for g in missed], "lineup_missing_value"].dropna()
    vals_played = lt.loc[[(g, 1700000001) for g in team_games["game_id"] if g in played], "lineup_missing_value"]
    assert (vals_missed > 0).mean() > 0.8
    assert vals_played.dropna().max() == 0  # nobody else ever sits in the synthetic league


def test_lineup_features_are_pregame(player_db, lineup_table):
    """Changing a game's own box score must not change that game's lineup features."""
    tg, pg = load_team_games(player_db), load_player_rows(player_db)
    gid = tg.sort_values("game_date")["game_id"].iloc[300]
    pg2 = pg.copy()
    pg2.loc[pg2["game_id"] == gid, ["min", "gs"]] *= 3
    lt2 = compute_lineup_table(tg, pg2).set_index(["game_id", "team_id"])
    lt1 = lineup_table.set_index(["game_id", "team_id"])
    pd.testing.assert_frame_equal(lt1.loc[[gid]], lt2.loc[[gid]])


def test_add_lineup_features_to_matchups(player_db):
    from nba_edge.ml.matchups import build_matchups
    m, _ = build_matchups(load_team_games(player_db))
    m2 = add_lineup_features(m, player_db)
    assert set(lineup_feature_columns()) <= set(m2.columns) and len(m2) == len(m)
    assert m2["home_lineup_missing_value"].notna().mean() > 0.9


def test_lineup_signal_present_and_used_in_training(player_db, fast_cfg):
    """The synthetic league has a true star effect: missing value must correlate with a worse margin,
    and lineup-enabled training must include the features."""
    from dataclasses import replace
    from scipy.stats import pearsonr
    from nba_edge.ml.matchups import build_matchups
    from nba_edge.ml.training import train_models
    m = add_lineup_features(build_matchups(load_team_games(player_db))[0], player_db)
    m = m.dropna(subset=["lineup_missing_value_diff"])
    r, p = pearsonr(m["lineup_missing_value_diff"], m["home_pts"] - m["away_pts"])
    assert r < 0 and p < 0.01
    _, lu, _ = train_models(player_db, replace(fast_cfg, lineup_features=True), save=False)
    assert "home_lineup_missing_value" in lu.feature_columns and lu.n_games["test"] == 112


def test_coverage_blocks_lineup_training_without_player_data(league_db, fast_cfg):
    from dataclasses import replace
    from nba_edge.ml.training import InsufficientDataError, train_models
    assert not lineup_coverage(league_db)["ready"]
    with pytest.raises(InsufficientDataError):
        train_models(league_db, replace(fast_cfg, lineup_features=True), save=False)


# ---------------------------------------------------------------- missing lineup information


def test_expected_lineup_and_statuses(player_db):
    tg = load_team_games(player_db)
    last = pd.to_datetime(tg["game_date"]).max() + pd.Timedelta(days=2)
    lu = expected_lineup(1700000003, str(last.date()), player_db)
    assert len(lu) >= 8 and lu["expected_minutes"].sum() == pytest.approx(240, abs=40)
    none = lineup_values_from_statuses(lu, pd.DataFrame(columns=["player_id", "status"]))
    assert none["complete"] is False  # every rotation player unknown -> incomplete, not assumed available
    assert none["lineup_missing_value"] == 0
    star = lu.iloc[0]["player_id"]
    st = pd.DataFrame({"player_id": lu["player_id"], "status": "available"})
    st.loc[st["player_id"] == star, "status"] = "out"
    v = lineup_values_from_statuses(lu, st)
    assert v["complete"] is True and v["lineup_missing_value"] == pytest.approx(lu.iloc[0]["expected_value"])
    st.loc[st.index[1], "status"] = "doubtful"
    assert lineup_values_from_statuses(lu, st)["complete"] is False


def test_unlisted_players_count_as_available_with_fresh_report(player_db):
    tg = load_team_games(player_db)
    last = pd.to_datetime(tg["game_date"]).max() + pd.Timedelta(days=2)
    lu = expected_lineup(1700000003, str(last.date()), player_db)
    empty = pd.DataFrame(columns=["player_id", "status"])
    v = lineup_values_from_statuses(lu, empty, unlisted_available=True)
    assert v["complete"] is True and v["uncertain_rotation_players"] == [] and v["lineup_missing_value"] == 0
    st = pd.DataFrame({"player_id": [lu.iloc[1]["player_id"]], "status": ["questionable"]})
    q = lineup_values_from_statuses(lu, st, unlisted_available=True)
    assert q["complete"] is False and q["uncertain_rotation_players"] == [lu.iloc[1]["player_name"]]
