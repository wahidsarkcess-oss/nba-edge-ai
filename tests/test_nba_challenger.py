"""Phase 2 pieces: neutral-site averaging, recency weights, the current-season option and the challenger report."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nba_edge.ml.config import TrainingConfig
from nba_edge.ml.training import current_seasons, season_weights


class _Clf:
    """Home chance rises with the 'edge' feature, plus a fixed home-court bump."""

    def __init__(self, bump):
        self.bump = bump

    def predict_proba_home(self, X):
        return np.clip(0.5 + 0.1 * X["edge"].to_numpy() + self.bump, 0.01, 0.99)


class _Reg:
    def __init__(self, base, sign):
        self.base, self.sign = base, sign

    def predict(self, X):   # the listed home side scores more as its edge grows; its opponent scores less
        return self.base + self.sign * 2 * X["edge"].to_numpy()


def _bundle():
    return {"classifiers": {"a": _Clf(0.06), "b": _Clf(0.04)}, "class_weights": {"a": 0.5, "b": 0.5},
            "regressors": {"home_pts": {"r": _Reg(115.0, 1)}, "away_pts": {"r": _Reg(110.0, -1)}},
            "score_weights": {"home_pts": {"r": 1.0}, "away_pts": {"r": 1.0}}}


def test_neutral_site_removes_the_home_court_bump():
    pytest.importorskip("joblib")
    from nba_edge.ml.predict import _evaluate_site
    even = pd.DataFrame({"edge": [0.0]})
    probs, summary, scores = _evaluate_site(_bundle(), even, None)
    assert summary["home_win_prob"] == pytest.approx(0.55)            # home court counts at a home game
    probs, summary, scores = _evaluate_site(_bundle(), even, even.copy())
    assert summary["home_win_prob"] == pytest.approx(0.5)             # two equal teams, no home court
    assert scores["home_pts"]["ensemble"] == pytest.approx(scores["away_pts"]["ensemble"])


def test_neutral_site_keeps_the_stronger_team_ahead():
    pytest.importorskip("joblib")
    from nba_edge.ml.predict import _evaluate_site
    listed_home_better = pd.DataFrame({"edge": [1.0]})
    swapped = pd.DataFrame({"edge": [-1.0]})
    _, summary, scores = _evaluate_site(_bundle(), listed_home_better, swapped)
    assert summary["home_win_prob"] == pytest.approx(0.6)
    assert scores["home_pts"]["ensemble"] > scores["away_pts"]["ensemble"]


def test_daily_reads_the_neutral_flag():
    pytest.importorskip("joblib")
    from nba_edge.daily import _is_neutral
    assert _is_neutral({"is_neutral": 1}) is True
    assert _is_neutral({"is_neutral": 0}) is False
    assert _is_neutral({"is_neutral": None}) is False
    assert _is_neutral(pd.Series({"is_neutral": np.nan})) is False
    assert _is_neutral({}) is False


def test_season_weights_halve_every_half_life():
    s = pd.Series(["2022-23", "2023-24", "2024-25", "2024-25", "2025-26"])
    w = season_weights(s, 1.0)
    assert list(w) == pytest.approx([0.125, 0.25, 0.5, 0.5, 1.0])
    assert season_weights(s, None) is None
    assert season_weights(s, 0) is None
    assert season_weights(s, 3.0)[-1] == pytest.approx(1.0)


def test_config_round_trips_the_new_settings():
    cfg = TrainingConfig(season_half_life=3.0, include_current_season=True)
    back = TrainingConfig.from_dict(cfg.to_dict())
    assert back.season_half_life == 3.0 and back.include_current_season is True
    old = TrainingConfig.from_dict({"elo_home_advantage": 100.0})   # metadata saved before these settings existed
    assert old.season_half_life is None and old.include_current_season is False


def test_current_seasons_only_counts_the_season_in_progress():
    class A:
        complete_seasons = ["2023-24", "2024-25", "2025-26"]
        incomplete_seasons = ["2013-14", "2026-27"]
    assert current_seasons(A()) == ["2026-27"]


def test_weighted_fit_passes_weights_to_the_model_step():
    pytest.importorskip("sklearn")
    from nba_edge.ml.models import CalibratedClassifier, fit_weights
    assert fit_weights(None) == {}
    assert list(fit_weights([1, 2, 3], slice(0, 2))["model__sample_weight"]) == [1.0, 2.0]
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.normal(size=400)})
    y = pd.Series((X["x"] + rng.normal(scale=1.0, size=400) > 0).astype(int))
    cfg = TrainingConfig(n_estimators=10)
    w = np.where(np.arange(400) < 200, 0.1, 1.0)
    clf = CalibratedClassifier("logistic_regression", cfg).fit(X, y, sample_weight=w)
    p = clf.predict_proba_home(X)
    assert p.shape == (400,) and np.all((p > 0) & (p < 1))


def test_challenger_report_reads_well():
    from scripts.nba_challenger import metrics, to_markdown
    m = metrics([1, 0, 1, 1], [0.7, 0.4, 0.6, 0.45])
    assert m["games"] == 4 and m["hit_rate"] == pytest.approx(0.75)
    rep = {"deployed_version": "v004", "chosen_hca": 80.0, "hca_log_loss_last_3_completed": {"80.0": 0.65},
           "challenger_config": {"lineup_features": False},
           "C0": {"label": "Trained on completed seasons only", "from": "2026-11-13", "to": "2026-12-15",
                  "deployed_raw": m, "challenger": m, "brier_diff": {"mean": -0.01, "ci95": [-0.02, 0.0]}},
           "C2_version": "v001"}
    md = to_markdown(rep)
    assert "Elo home advantage chosen: **80.0**" in md and "Below zero means the challenger did better" in md
