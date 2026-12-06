"""Engine v2 live path: train -> champion -> three-market predictions recorded immutably, with the filter."""

import sqlite3
from datetime import UTC, datetime

import pandas as pd
import pytest

from nba_edge.db import get_connection, read_sql
from nba_edge.fixtures import normalize_schedule, upsert_fixtures


@pytest.fixture
def champion(player_db, tmp_path, monkeypatch):
    monkeypatch.setenv("NBA_EDGE_MARKET_MODELS_DIR", str(tmp_path / "market_models"))
    from nba_edge.features import load_team_games
    from nba_edge.ml import promotion as pr
    from nba_edge.ml.lineup import compute_lineup_table, load_player_rows
    from nba_edge.ml.market_models import MarketConfig, run_production
    from nba_edge.ml.matchups import build_matchups
    from nba_edge.ml.ratings import RatingParams
    tg = load_team_games(player_db)
    m, _ = build_matchups(tg)
    seasons = sorted(tg["season"].unique())
    cfg = MarketConfig(rating_params=RatingParams().to_dict(), xgb_n_estimators=20, n_jobs=1)
    res = run_production(tg, m, seasons, cfg, lineup_table=compute_lineup_table(tg, load_player_rows(player_db)))
    v = pr.save_market_version(res)
    pr.set_champion(v, "test")
    return player_db, v, tg


def _fixture(db, tg, game_id="0029900001", days=3):
    ids = tg.drop_duplicates("team_id").set_index("team_abbreviation")["team_id"]
    last = pd.to_datetime(tg["game_date"]).max()
    date = (last + pd.Timedelta(days=days)).date()
    df = pd.DataFrame([{"gameId": game_id, "gameDateEst": f"{date}T00:00:00Z", "gameDateTimeUTC": f"{date}T23:00:00Z",
                        "gameStatus": 1, "gameStatusText": "x", "homeTeam_teamId": int(ids["TAA"]),
                        "awayTeam_teamId": int(ids["TBB"]), "homeTeam_teamTricode": "TAA",
                        "awayTeam_teamTricode": "TBB", "homeTeam_score": 0, "awayTeam_score": 0, "arenaName": "A",
                        "isNeutral": 0}])
    upsert_fixtures(normalize_schedule(df, "2020-21"), db)
    return {"game_id": game_id, "status": "scheduled", "tipoff_utc": f"{date}T23:00:00Z", "game_date": str(date),
            "home_team_id": int(ids["TAA"]), "away_team_id": int(ids["TBB"]), "home_team": "TAA", "away_team": "TBB"}


def test_three_markets_recorded_and_no_bet_without_prices(champion):
    from nba_edge.market_predict import predict_markets
    db, v, tg = champion
    fx = _fixture(db, tg)
    r = predict_markets(fx, db, now=datetime(2000, 1, 1, tzinfo=UTC))
    assert "error" not in r, r
    out = r["outputs"]
    assert 0.01 <= out["p_home"] <= 0.99 and out["sigma_margin"] > 0 and out["sigma_total"] > 0
    rows = read_sql("SELECT * FROM market_predictions", path=db)
    assert sorted(rows["market"]) == ["moneyline", "spread", "total"]
    assert (rows["tier"] == "NO BET").all()                     # no odds stored -> never a selection
    assert rows["reasons_json"].str.contains("no complete decision-time price").all()
    assert (rows["model_version"] == v).all()
    # predicting again with the same champion returns the existing record
    again = predict_markets(fx, db, now=datetime(2000, 1, 1, tzinfo=UTC))
    assert again.get("duplicate") and len(read_sql("SELECT * FROM market_predictions", path=db)) == 3


def test_market_predictions_are_immutable(champion):
    from nba_edge.market_predict import predict_markets
    db, _, tg = champion
    predict_markets(_fixture(db, tg), db, now=datetime(2000, 1, 1, tzinfo=UTC))
    with pytest.raises(sqlite3.IntegrityError):
        with get_connection(db) as conn:
            conn.execute("UPDATE market_predictions SET tier='HIGH'")
    with pytest.raises(sqlite3.IntegrityError):
        with get_connection(db) as conn:
            conn.execute("DELETE FROM market_predictions")


def test_stale_inputs_are_refused(champion):
    from nba_edge.market_predict import predict_markets
    db, _, tg = champion
    _fixture(db, tg, game_id="0029900002", days=2)              # an earlier unplayed game for both teams
    fx = _fixture(db, tg, game_id="0029900001", days=4)
    r = predict_markets(fx, db, now=datetime(2000, 1, 1, tzinfo=UTC))
    assert "not up to date" in r["error"]
    assert read_sql("SELECT COUNT(*) n FROM market_predictions", path=db)["n"].iloc[0] == 0


def test_live_features_match_training_features(champion):
    """Train/serve consistency: features for a placeholder game equal the training rows' construction."""
    from nba_edge.market_predict import build_features
    from nba_edge.ml.lineup import compute_lineup_table, load_player_rows
    from nba_edge.ml.promotion import load_market_bundle
    db, _, tg = champion
    bundle, _ = load_market_bundle()
    lt = compute_lineup_table(tg, load_player_rows(db))
    last = tg[tg["game_date"] == tg["game_date"].max()]
    gid = last["game_id"].iloc[0]
    g = last[last["game_id"] == gid]
    home, away = int(g.loc[g["is_home"] == 1, "team_id"].iloc[0]), int(g.loc[g["is_home"] == 0, "team_id"].iloc[0])
    before = tg[tg["game_id"] != gid]                          # rebuild that game as if it were tomorrow
    row = build_features(home, away, str(pd.to_datetime(g["game_date"].iloc[0]).date()), bundle, before,
                         lt[lt["game_id"] != gid])
    from nba_edge.ml.market_models import add_absence_proxy, add_derived
    from nba_edge.ml.matchups import build_matchups
    from nba_edge.ml.ratings import RatingParams, add_rating_features
    full = add_derived(add_absence_proxy(add_rating_features(build_matchups(tg)[0], tg,
                                                             RatingParams(**bundle["rating_params"])), lt))
    ref = full[full["game_id"] == gid].reset_index(drop=True)
    cols = bundle["feature_columns"]
    pd.testing.assert_frame_equal(row[cols].astype(float), ref[cols].astype(float), check_exact=False, atol=1e-9)
