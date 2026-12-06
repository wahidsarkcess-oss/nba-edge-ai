"""Totals-only promotion: separate gate, per-market champion pointer, isolation of moneyline/spread, leakage."""

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from nba_edge.db import get_connection, read_sql
from nba_edge.ml import promotion as pr
from tests.test_market_predict import _fixture

FOLDS = ["2022-23", "2023-24", "2024-25", "2025-26"]


def _wf(n=4000, err_new=14.0, err_old=15.0, seed=0, regress_fold=None):
    """Walk-forward-like frame: only total columns (no moneyline columns at all)."""
    rng = np.random.default_rng(seed)
    total = rng.normal(225, 19, n)
    exp = total + rng.normal(0, 17, n)                    # market-like expectation
    new = total + rng.normal(0, err_new, n)
    old = total + rng.normal(0, err_old, n)
    fold = np.repeat(FOLDS, n // 4)
    if regress_fold:
        m = fold == regress_fold
        new[m] = total[m] + rng.normal(0, err_old + 2.0, m.sum())
    return pd.DataFrame({"fold": fold, "total": total, "rt_exp_total": exp, "total_new": new, "total_old": old})


def _live(n=150, err_new=14.0, err_old=15.0, seed=1):
    rng = np.random.default_rng(seed)
    total = rng.normal(225, 19, n)
    return pd.DataFrame({"total": total, "total_challenger": total + rng.normal(0, err_new, n),
                         "total_champion": total + rng.normal(0, err_old, n)})


# ---------------------------------------------------------------- gate

def test_totals_gate_promotes_a_clearly_better_totals_model():
    r = pr.evaluate_totals_challenger(_wf(), "old", "new", live=_live())
    assert r["promote"], r["checks"]
    assert r["market"] == "total" and r["mae_diff"] < 0 and r["prob_better"] >= 0.9


def test_totals_gate_rejects_equal_or_worse():
    assert not pr.evaluate_totals_challenger(_wf(err_new=15.0, err_old=15.0), "old", "new", live=_live())["promote"]
    r = pr.evaluate_totals_challenger(_wf(err_new=16.0, err_old=15.0), "old", "new", live=_live())
    assert not r["promote"] and not r["checks"]["total_mae_better"]


def test_totals_gate_blocks_a_season_regression():
    r = pr.evaluate_totals_challenger(_wf(err_new=13.0, regress_fold="2024-25"), "old", "new", live=_live())
    assert not r["checks"]["no_season_regression"] and not r["promote"]


def test_totals_gate_requires_live_evidence_for_the_artifact():
    assert not pr.evaluate_totals_challenger(_wf(), "old", "new", live=None)["promote"]
    assert not pr.evaluate_totals_challenger(_wf(), "old", "new", live=_live(n=50))["promote"]
    worse = pr.evaluate_totals_challenger(_wf(), "old", "new", live=_live(n=400, err_new=17.0, err_old=14.0))
    assert not worse["checks"]["live_not_worse"] and not worse["promote"]


def test_totals_gate_needs_enough_games():
    r = pr.evaluate_totals_challenger(_wf(n=1000), "old", "new", live=_live())
    assert not r["checks"]["enough_games"] and not r["promote"]


def test_prior_fold_sigma_uses_only_the_previous_season():
    df = _wf()
    s = pr.prior_fold_sigma(df, "new")
    assert s[df["fold"] == FOLDS[0]].isna().all()
    first = df[df["fold"] == FOLDS[0]]
    expect = np.std(first["total"] - first["total_new"], ddof=1)
    assert np.allclose(s[df["fold"] == FOLDS[1]], expect)
    # changing the LAST season's outcomes cannot change any sigma used for it
    df2 = df.copy()
    df2.loc[df2["fold"] == FOLDS[-1], "total"] += 30
    pd.testing.assert_series_equal(pr.prior_fold_sigma(df2, "new"), s)


def test_proxy_line_is_never_a_whole_number():
    line = pr.proxy_total_line([220.2, 221.0, 219.74])
    assert np.allclose(line % 1, 0.5)


# ---------------------------------------------------------------- config evidence

def test_backfilled_option_missing_from_old_evidence_means_its_default():
    ev = {"ridge_alpha": 30.0, "absence_proxy": True}                      # predates lineup_features
    assert pr.config_mismatch({"ridge_alpha": 30.0, "absence_proxy": True, "lineup_features": False}, ev) == []
    assert pr.config_mismatch({"ridge_alpha": 30.0, "absence_proxy": True, "lineup_features": True}, ev) == \
        ["lineup_features"]
    assert pr.config_mismatch({"ridge_alpha": 30.0}, ev) == ["absence_proxy"]   # other keys stay strict


# ---------------------------------------------------------------- registry isolation

@pytest.fixture
def market_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("NBA_EDGE_MARKET_MODELS_DIR", str(tmp_path / "mm"))
    reg = {"champion": None, "versions": ["mA", "mB"], "history": []}
    pr._save_registry(reg)
    return tmp_path / "mm"


def test_totals_pointer_moves_only_the_total_market(market_dir):
    pr.set_market_champion("total", "mB", "test")
    reg = pr.load_registry()
    assert reg["champion"] is None
    assert pr.market_champion("total") == "mB"
    assert pr.market_champion("moneyline") is None and pr.market_champion("spread") is None
    pr.set_champion("mA", "overall")
    assert pr.market_champion("moneyline") == "mA" and pr.market_champion("spread") == "mA"
    assert pr.market_champion("total") == "mB"


def test_totals_rollback_restores_previous_pointer_and_leaves_overall_alone(market_dir):
    pr.set_champion("mA", "overall")
    pr.set_market_champion("total", "mB", "test")
    pr.rollback_market("total")
    assert pr.market_champion("total") == "mA"                 # back to the overall champion
    assert "total" not in pr.load_registry()["market_champions"]
    with pytest.raises(ValueError):
        pr.rollback_market("total")
    with pytest.raises(ValueError):                            # overall rollback ignores market history
        pr.rollback()
    with pytest.raises(ValueError):
        pr.set_market_champion("total", "unknown", "x")
    with pytest.raises(ValueError):
        pr.set_market_champion("parlay", "mA", "x")


# ---------------------------------------------------------------- serving isolation

@pytest.fixture
def two_models(player_db, tmp_path, monkeypatch):
    monkeypatch.setenv("NBA_EDGE_MARKET_MODELS_DIR", str(tmp_path / "market_models"))
    from nba_edge.features import load_team_games
    from nba_edge.ml.lineup import compute_lineup_table, load_player_rows
    from nba_edge.ml.market_models import MarketConfig, run_production
    from nba_edge.ml.matchups import build_matchups
    from nba_edge.ml.ratings import RatingParams
    tg = load_team_games(player_db)
    m, _ = build_matchups(tg)
    lt = compute_lineup_table(tg, load_player_rows(player_db))
    seasons = sorted(tg["season"].unique())
    rp = RatingParams().to_dict()
    va = pr.save_market_version(run_production(tg, m, seasons, MarketConfig(rating_params=rp, xgb_n_estimators=20,
                                                                            n_jobs=1), lineup_table=lt))
    vb = pr.save_market_version(run_production(tg, m, seasons, MarketConfig(rating_params=rp, xgb_n_estimators=40,
                                                                            ridge_alpha=3.0, n_jobs=1),
                                               lineup_table=lt))
    return player_db, va, vb, tg, lt


NOW = datetime(2000, 1, 1, tzinfo=UTC)


def test_totals_only_champion_records_only_total_rows_and_never_touches_legacy(two_models):
    from nba_edge.market_predict import predict_markets
    db, va, vb, tg, lt = two_models
    legacy_before = read_sql("SELECT COUNT(*) n FROM predictions", path=db)["n"].iloc[0]
    pr.set_market_champion("total", vb, "test")
    r = predict_markets(_fixture(db, tg), db, tg=tg, lineup_table=lt, now=NOW)
    assert "error" not in r, r
    rows = read_sql("SELECT market, model_version FROM market_predictions", path=db)
    assert rows["market"].tolist() == ["total"] and rows["model_version"].tolist() == [vb]
    assert read_sql("SELECT COUNT(*) n FROM predictions", path=db)["n"].iloc[0] == legacy_before
    again = predict_markets(_fixture(db, tg), db, tg=tg, lineup_table=lt, now=NOW)
    assert again.get("duplicate")


def test_totals_promotion_cannot_change_moneyline_or_spread(two_models):
    from nba_edge.market_predict import predict_markets
    db, va, vb, tg, lt = two_models
    fx = _fixture(db, tg)
    pr.set_champion(va, "overall")
    before = {m["market"]: m for m in predict_markets(fx, db, tg=tg, lineup_table=lt, now=NOW, record=False)["markets"]}
    pr.set_market_champion("total", vb, "totals-only")
    after = predict_markets(fx, db, tg=tg, lineup_table=lt, now=NOW, record=False)
    got = {m["market"]: m for m in after["markets"]}
    assert after["versions"] == {"moneyline": va, "spread": va, "total": vb}
    for mk in ("moneyline", "spread"):
        assert got[mk]["pred_value"] == before[mk]["pred_value"] and got[mk]["sigma"] == before[mk]["sigma"]
    assert got["total"]["pred_value"] != before["total"]["pred_value"]   # the totals model really changed
    pr.rollback_market("total")
    back = {m["market"]: m for m in predict_markets(fx, db, tg=tg, lineup_table=lt, now=NOW, record=False)["markets"]}
    assert back["total"]["pred_value"] == before["total"]["pred_value"]
    # recorded rows carry the version that produced each market
    predict_markets(fx, db, tg=tg, lineup_table=lt, now=NOW)
    pr.set_market_champion("total", vb, "again")
    predict_markets(fx, db, tg=tg, lineup_table=lt, now=NOW)
    rows = read_sql("SELECT market, model_version FROM market_predictions ORDER BY mp_id", path=db)
    assert rows.values.tolist() == [["moneyline", va], ["spread", va], ["total", va], ["total", vb]]


# ---------------------------------------------------------------- live evaluation leakage

def test_live_totals_frame_uses_only_unseen_games_and_pre_tipoff_legacy_records(player_db, tmp_path, monkeypatch):
    monkeypatch.setenv("NBA_EDGE_MARKET_MODELS_DIR", str(tmp_path / "market_models"))
    from nba_edge.features import load_team_games
    from nba_edge.ml.lineup import compute_lineup_table, load_player_rows
    from nba_edge.ml.market_models import MarketConfig, run_production
    from nba_edge.ml.matchups import build_matchups
    from nba_edge.ml.ratings import RatingParams
    from nba_edge.ml.totals_eval import live_totals_frame
    tg = load_team_games(player_db)
    m, _ = build_matchups(tg)
    lt = compute_lineup_table(tg, load_player_rows(player_db))
    seasons = sorted(tg["season"].unique())
    v = pr.save_market_version(run_production(
        tg, m, seasons[:-1], MarketConfig(rating_params=RatingParams().to_dict(), xgb_n_estimators=20, n_jobs=1),
        lineup_table=lt))
    games = tg[tg["is_home"] == 1].drop_duplicates("game_id")
    unseen = games[games["season"] == seasons[-1]].iloc[:3]
    seen = games[games["season"] == seasons[0]].iloc[:1]
    def ins(conn, g, created, tip):
        conn.execute("""INSERT INTO predictions (game_id, created_at, model_version, model_kind, game_date, tipoff_utc,
                        home_team_id, away_team_id, home_team, away_team, home_win_prob, away_win_prob, pred_total)
                        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                     (g.game_id, created, "v004", "production", str(g.game_date)[:10], tip, int(g.team_id),
                      int(g.opponent_team_id) if hasattr(g, "opponent_team_id") else 0, "H", "A", 0.5, 0.5, 220.0))
    with get_connection(player_db) as conn:
        for i, g in enumerate(unseen.itertuples()):
            day = str(g.game_date)[:10]
            # third record is made AFTER tip-off -> must be excluded
            ins(conn, g, f"{day}T{'12' if i < 2 else '23'}:00:00+00:00", f"{day}T20:00:00+00:00")
        g = next(seen.itertuples())
        ins(conn, g, f"{str(g.game_date)[:10]}T12:00:00+00:00", f"{str(g.game_date)[:10]}T20:00:00+00:00")
    fr = live_totals_frame(v, player_db, tg=tg, lineup_table=lt)
    assert sorted(fr["game_id"]) == sorted(unseen["game_id"].iloc[:2])
    assert (fr["season"] == seasons[-1]).all() and fr["total_challenger"].notna().all()


def test_totals_rollback_restores_the_previous_totals_champion(market_dir):
    pr.set_market_champion("total", "mA", "first")
    pr.set_market_champion("total", "mB", "second")
    assert pr.market_champion("total") == "mB"
    pr.rollback_market("total")
    assert pr.market_champion("total") == "mA" and pr.load_registry()["champion"] is None
    assert pr.market_champion("moneyline") is None and pr.market_champion("spread") is None
    pr.rollback_market("total")
    assert pr.market_champion("total") is None
