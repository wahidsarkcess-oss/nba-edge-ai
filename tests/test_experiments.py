"""Research log: experiment IDs, leak-free walk-forward folds, verdicts and storage."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from nba_edge import experiments as E

NOW = datetime(2026, 12, 15, 21, 0, tzinfo=UTC)


def _games(n_days=120, per_day=4, seed=1):
    """Synthetic yes/no market where a team-strength feature really helps."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2025-01-01", periods=n_days, freq="D")
    rows = []
    for d in days:
        for _ in range(per_day):
            x = rng.normal()
            p = 1 / (1 + np.exp(-(0.2 + 1.5 * x)))
            rows.append({"game_date": d.date().isoformat(), "x": x, "y": int(rng.random() < p)})
    return pd.DataFrame(rows)


def _logit_model(train, test):
    """Two-bin model: the training frequency of the event for strong (x > 0) and weak sides."""
    hi = train.loc[train["x"] > 0, "y"].mean()
    lo = train.loc[train["x"] <= 0, "y"].mean()
    return np.clip(np.where(test["x"] > 0, hi, lo), 0.02, 0.98)


def test_ids_count_up_within_a_day(db_path):
    a = E.register("home edge is real", "football", "1x2_home", "base rate", "logit", db_path, NOW)
    b = E.register("second idea", "nba", "moneyline", "elo", "elo+injuries", db_path, NOW)
    assert (a, b) == ("EXP-20261215-001", "EXP-20261215-002")
    with sqlite3.connect(db_path) as c:
        assert c.execute("SELECT status FROM research_experiments WHERE experiment_id=?", (a,)).fetchone()[0] == "planned"


def test_an_experiment_needs_a_hypothesis(db_path):
    with pytest.raises(ValueError):
        E.register("  ", "nba", "moneyline", "a", "b", db_path, NOW)


def test_folds_never_train_on_the_future_or_the_same_day():
    df = _games(40, 3)
    folds = E.expanding_folds(df["game_date"], n_folds=4)
    assert len(folds) == 4
    d = pd.to_datetime(df["game_date"]).to_numpy()
    seen = set()
    for tr, te in folds:
        assert d[tr].max() < d[te].min()                      # strictly earlier days only
        assert not seen & set(te)                              # test blocks never overlap
        seen |= set(te)
    assert len(seen) == len(df) - int(np.sum(d < d[folds[0][1]].min()))   # every later row is tested once


def test_both_models_are_scored_on_identical_rows():
    df = _games(60, 4)
    seen = {}

    def spy(name, fn):
        def f(train, test):
            seen.setdefault(name, []).append(tuple(test.index))
            return fn(train, test)
        return f
    oos = E.walk_forward(df, "y", spy("b", E.base_rate), spy("c", _logit_model))
    assert seen["b"] == seen["c"]
    assert oos["row"].is_unique and set(oos.columns) >= {"y", "p_baseline", "p_challenger", "fold"}


def test_a_real_improvement_is_found_and_stored(db_path):
    df = _games()
    exp_id, res = E.run("team strength beats the base rate", "football", "1x2_home", df, "y",
                        ("base rate", E.base_rate), ("logit", _logit_model), db_path, now=NOW)
    assert res["verdict"] == "better" and res["n_test"] >= E.MIN_TEST_ROWS
    assert res["comparison"]["brier"]["ci_high"] < 0
    log = E.load(db_path)
    row = log.set_index("experiment_id").loc[exp_id]
    assert row["status"] == "done" and row["verdict"] == "better"
    assert row["challenger_brier"] < row["baseline_brier"]
    assert json.loads(row["comparison_json"])["brier"]["diff"] < 0
    assert row["data_start"] <= row["data_end"]


def test_no_real_difference_is_not_called_better(db_path):
    df = _games()
    _, res = E.run("a copy of the baseline", "nba", "moneyline", df, "y", ("base rate", E.base_rate),
                   ("base rate again", E.base_rate), db_path, now=NOW)
    assert res["verdict"] == "no_clear_difference"


def test_small_samples_are_flagged(db_path):
    df = _games(20, 2)
    _, res = E.run("tiny sample", "nba", "moneyline", df, "y", ("base rate", E.base_rate), ("logit", _logit_model),
                   db_path, now=NOW)
    assert res["verdict"] == "too_few_games"


def test_a_crash_is_logged_as_failed(db_path):
    def broken(train, test):
        raise RuntimeError("model blew up")
    with pytest.raises(RuntimeError):
        E.run("broken model", "nba", "moneyline", _games(30, 2), "y", ("base rate", E.base_rate), ("broken", broken),
              db_path, now=NOW)
    row = E.load(db_path).iloc[0]
    assert row["status"] == "failed" and "model blew up" in row["notes"]


def test_the_log_survives_a_data_reset(db_path):
    from nba_edge.db.connection import reset_db
    E.register("kept", "nba", "moneyline", "a", "b", db_path, NOW)
    reset_db(db_path)
    assert len(E.load(db_path)) == 1
