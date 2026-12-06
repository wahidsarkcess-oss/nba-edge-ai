"""Champion/challenger gate, retrain rule, degradation monitor and market-model registry."""

import json

import numpy as np
import pandas as pd
import pytest

from nba_edge.ml import promotion as pr


def _frame(n=3000, noise_new=0.0, noise_old=0.12, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.25, 0.75, n)
    y = (rng.uniform(size=n) < p).astype(int)
    margin = rng.normal(0, 13, n)
    total = rng.normal(225, 18, n)
    return pd.DataFrame({
        "home_win": y, "fold": np.repeat(["2023-24", "2024-25", "2025-26"], n // 3),
        "p_new": np.clip(p + rng.normal(0, noise_new, n), 0.02, 0.98) if noise_new else p,
        "p_old": np.clip(p + rng.normal(0, noise_old, n), 0.02, 0.98),
        "margin": margin, "total": total,
        "margin_new": margin + rng.normal(0, 11, n), "margin_old": margin + rng.normal(0, 11, n),
        "total_new": total + rng.normal(0, 15, n), "total_old": total + rng.normal(0, 15, n)})


def test_better_challenger_is_promoted():
    r = pr.evaluate_challenger(_frame(), "old", "new")
    assert r["promote"] and r["log_loss_diff"] < 0 and r["prob_better"] > 0.99


def test_worse_or_equal_challenger_is_rejected():
    r = pr.evaluate_challenger(_frame(), "new", "old")        # swap: the noisy model challenges
    assert not r["promote"] and not r["checks"]["log_loss_better"]
    same = _frame(noise_old=0.0)
    r2 = pr.evaluate_challenger(same, "old", "new")
    assert not r2["promote"]                                  # no evidence of improvement -> keep champion


def test_too_few_games_never_promotes():
    df = _frame(n=300)
    r = pr.evaluate_challenger(df, "old", "new")
    assert not r["checks"]["enough_games"] and not r["promote"]


def test_total_regression_blocks_promotion():
    df = _frame()
    df["total_new"] = df["total"] + 25.0                      # biased totals model
    r = pr.evaluate_challenger(df, "old", "new")
    assert not r["checks"]["total_mae_ok"] and not r["promote"]


def test_retrain_rule_requires_enough_new_data():
    meta = {"data_through": "2026-11-01"}
    assert not pr.retrain_due("2026-11-20", 120, meta, False)["due"]
    assert pr.retrain_due("2027-01-20", 450, meta, False)["due"]
    assert pr.retrain_due("2027-07-01", 10, meta, True)["due"]
    assert pr.retrain_due("2026-11-20", 0, None, False)["due"]


def test_degradation_needs_a_sample_and_never_reacts_to_noise():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.3, 0.7, 40)
    y = (rng.uniform(size=40) < p).astype(int)
    assert pr.degradation_check(y, p, 0.21)["status"] == "insufficient"
    p = rng.uniform(0.3, 0.7, 1500)
    y = (rng.uniform(size=1500) < p).astype(int)
    ok = pr.degradation_check(y, p, float(np.mean((p - y) ** 2)))
    assert ok["status"] == "ok"
    bad = pr.degradation_check(y, 1 - p, float(np.mean((p - y) ** 2)))   # inverted model
    assert bad["status"] == "degraded"


def test_registry_keeps_versions_and_rolls_back(tmp_path, monkeypatch):
    monkeypatch.setenv("NBA_EDGE_MARKET_MODELS_DIR", str(tmp_path))
    fake = {"models": {"x": 1}, "combiner_obj": {"y": 2}, "feature_columns": ["a"], "rating_params": {},
            "config": {}, "engine": "market-v2", "kind": "production", "seasons": ["s"], "combiner": {},
            "data_through": "2026-01-01", "validation_predictions": pd.DataFrame({"a": [1]})}
    v1 = pr.save_market_version(fake)
    v2 = pr.save_market_version(fake)
    assert pr.load_registry()["champion"] is None             # saving never promotes
    pr.set_champion(v1, "initial")
    pr.set_champion(v2, "passed gate")
    assert pr.rollback()["champion"] == v1
    bundle, meta = pr.load_market_bundle()
    assert bundle["models"] == {"x": 1} and meta["version"] == v1
    assert set(json.loads((tmp_path / "registry.json").read_text())["versions"]) == {v1, v2}
    with pytest.raises(ValueError):
        pr.set_champion("nope", "x")


def test_promotion_evidence_must_match_the_version_config():
    """Walk-forward evidence for one configuration is not evidence for another."""
    cfg = {"ridge_alpha": 30.0, "feature_set": "full", "absence_proxy": True, "n_jobs": -1, "rating_params": None}
    assert pr.config_mismatch(cfg, dict(cfg, n_jobs=2, rating_params={"k": 0.05})) == []   # runtime-only keys
    assert pr.config_mismatch(cfg, dict(cfg, feature_set="compact")) == ["feature_set"]
    assert pr.config_mismatch(cfg, None) == ["evidence has no recorded market configuration"]


def test_repeated_rollback_walks_back_instead_of_ping_ponging(tmp_path, monkeypatch):
    monkeypatch.setenv("NBA_EDGE_MARKET_MODELS_DIR", str(tmp_path / "mm"))
    pr._save_registry({"champion": None, "versions": ["a", "b", "c"], "history": []})
    for v in ("a", "b", "c"):
        pr.set_champion(v, "x")
    assert pr.rollback()["champion"] == "b"
    assert pr.rollback()["champion"] == "a"
    with pytest.raises(ValueError):
        pr.rollback()
