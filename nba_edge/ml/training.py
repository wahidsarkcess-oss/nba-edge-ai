"""Training workflows (Modules 4-7 of Phase 2, Modules 1-2 of Phase 3).

Model kinds
-----------
research    train < validation < test. Phase A fits on TRAIN and scores VALIDATION
            (metrics + ensemble weights); Phase B refits on TRAIN+VALIDATION and scores
            the held-out TEST season once. Produces the honest out-of-sample record.
validation  hyper-parameter tuning trials (see ``tuning.py``): scored on the validation
            season only, never saved as deployable models.
production  uses every completed season. Phase A fits on all seasons before the latest
            completed season and scores that season (weights, calibration check and
            out-of-sample residuals for score intervals); Phase B refits on all completed
            seasons. No test season exists, so the research model's held-out test results
            are carried along as the reference evaluation.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.features import load_team_games
from nba_edge.ml.audit import AuditReport, audit_database
from nba_edge.ml.config import TrainingConfig
from nba_edge.ml.ensemble import combine, optimize_weights, robust_weights
from nba_edge.ml.evaluation import (
    baseline_average_scores,
    baseline_elo,
    baseline_home_rate,
    calibration_table,
    classification_metrics,
    expected_calibration_error,
    residual_quantiles,
    score_metrics,
)
from nba_edge.ml.matchups import build_matchups, model_feature_columns
from nba_edge.ml.models import CalibratedClassifier, fit_weights, make_regressor
from nba_edge.ml.splits import SeasonSplit, assert_chronological, chronological_split

Progress = Callable[[float, str], None]
SCORE_TARGETS = ("home_pts", "away_pts")


class InsufficientDataError(RuntimeError):
    def __init__(self, audit: AuditReport):
        self.audit = audit
        super().__init__("Training blocked by data audit: " + " ".join(audit.blocking))


@dataclass
class SplitResult:
    split: SeasonSplit
    n_games: dict
    feature_columns: list[str]
    kind: str = "research"
    classifiers: dict = field(default_factory=dict)        # name -> CalibratedClassifier (final fit)
    regressors: dict = field(default_factory=dict)         # target -> name -> Pipeline (final fit)
    class_weights: dict = field(default_factory=dict)
    score_weights: dict = field(default_factory=dict)      # target -> name -> weight
    validation: dict = field(default_factory=dict)
    test: dict = field(default_factory=dict)
    calibration: dict = field(default_factory=dict)        # name -> reliability records (out-of-sample)
    calibration_info: dict = field(default_factory=dict)
    predictions: pd.DataFrame = field(default_factory=pd.DataFrame)  # out-of-sample predictions
    residual_quantiles: dict = field(default_factory=dict)
    importance: dict = field(default_factory=dict)
    seconds: float = 0.0


def _noop(_f: float, _m: str) -> None:
    pass


def feature_columns(cfg: TrainingConfig) -> list[str]:
    cols = model_feature_columns()
    if cfg.lineup_features:
        from nba_edge.ml.lineup import lineup_feature_columns
        cols = cols + lineup_feature_columns()
    return cols


@dataclass
class _Phase:
    probs: dict
    scores: dict
    classifiers: dict
    regressors: dict
    calibration_info: dict
    importance: dict


def season_weights(seasons: pd.Series, half_life: float | None) -> np.ndarray | None:
    """Per-row weights that halve every ``half_life`` seasons back from the newest season in ``seasons``.
    ``None`` (or a non-positive half-life) means unweighted."""
    if not half_life or half_life <= 0 or len(seasons) == 0:
        return None
    order = {s: i for i, s in enumerate(sorted(seasons.unique()))}
    age = (len(order) - 1) - seasons.map(order).to_numpy(dtype=float)
    return np.power(0.5, age / float(half_life))


def _fit_phase(m: pd.DataFrame, X: pd.DataFrame, fit: pd.Series, score: pd.Series | None, cfg: TrainingConfig,
               tick: Callable[[str], None], label: str, keep: bool) -> _Phase:
    """Fit every model on rows ``fit``; predict rows ``score`` (if given)."""
    y = m["home_win"].astype(int)
    ph = _Phase({}, {t: {} for t in SCORE_TARGETS}, {}, {}, {}, {})
    w = season_weights(m.loc[fit, "season"], cfg.season_half_life)
    for name in cfg.classifiers:
        mdl = CalibratedClassifier(name, cfg).fit(X[fit], y[fit], sample_weight=w)
        if score is not None:
            ph.probs[name] = mdl.predict_proba_home(X[score])
        ph.calibration_info[name] = mdl.calibration_info
        if keep:
            ph.classifiers[name] = mdl
            imp = mdl.feature_importance(list(X.columns))
            if imp is not None:
                ph.importance[name] = imp.head(25).to_dict()
        tick(f"{label} · {name}")
    for target in SCORE_TARGETS:
        for name in cfg.regressors:
            reg = make_regressor(name, cfg).fit(X[fit], m.loc[fit, target], **fit_weights(w))
            if score is not None:
                ph.scores[target][name] = reg.predict(X[score])
            if keep:
                ph.regressors.setdefault(target, {})[name] = reg
            tick(f"{label} · {name} · {target}")
    return ph


def _weights(ph: _Phase, m: pd.DataFrame, fit: pd.Series, score: pd.Series, cfg: TrainingConfig):
    names = list(cfg.classifiers)
    y = m.loc[score, "home_win"].astype(int).to_numpy()
    preds = np.column_stack([ph.probs[n] for n in names])
    if getattr(cfg, "weight_method", "optimal") == "robust":
        w, _ = robust_weights(preds, y, names)
    else:
        w = optimize_weights(preds, y, "logloss")
    class_w = dict(zip(names, map(float, w)))
    score_w = {}
    for target in SCORE_TARGETS:
        rn = list(cfg.regressors)
        mu = m.loc[fit, target].mean()  # scale-free: optimise deviations from the fit-period mean
        sw = optimize_weights(np.column_stack([ph.scores[target][n] - mu for n in rn]),
                              m.loc[score, target].to_numpy() - mu, "mse")
        score_w[target] = dict(zip(rn, map(float, sw)))
    return class_w, score_w


def _ensemble(ph: _Phase, class_w: dict, score_w: dict) -> tuple[np.ndarray, dict]:
    names = list(class_w)
    p = combine(np.column_stack([ph.probs[n] for n in names]), np.array([class_w[n] for n in names]))
    sc = {t: combine(np.column_stack([ph.scores[t][n] for n in score_w[t]]), np.array(list(score_w[t].values())))
          for t in SCORE_TARGETS}
    return p, sc


def _crossfit_ensemble(ph: _Phase, m: pd.DataFrame, fit: pd.Series, score: pd.Series,
                       cfg: TrainingConfig) -> tuple[np.ndarray, dict, dict]:
    """Two-fold chronological cross-fitting of ensemble weights over the scored rows.

    The scored rows are split into an earlier and a later half; weights fitted on one half are
    applied to the other. Base-model predictions are already out-of-sample (models were fitted on
    ``fit`` rows only), so the combined predictions are out-of-sample end to end.
    """
    idx = np.flatnonzero(score.to_numpy())
    half = len(idx) // 2
    parts = [idx[:half], idx[half:]]
    n_score = len(idx)
    p = np.empty(n_score)
    sc = {t: np.empty(n_score) for t in SCORE_TARGETS}
    pos = {r: i for i, r in enumerate(idx)}
    weights_used = []
    for k in (0, 1):
        tr_rows, ev_rows = parts[1 - k], parts[k]
        sub = lambda arr, rows: arr[[pos[r] for r in rows]]  # noqa: E731
        ph_tr = _Phase({n: sub(v, tr_rows) for n, v in ph.probs.items()},
                       {t: {n: sub(v, tr_rows) for n, v in d.items()} for t, d in ph.scores.items()}, {}, {}, {}, {})
        tr_mask = pd.Series(False, index=m.index)
        tr_mask.iloc[tr_rows] = True
        cw, sw = _weights(ph_tr, m, fit, tr_mask, cfg)
        ph_ev = _Phase({n: sub(v, ev_rows) for n, v in ph.probs.items()},
                       {t: {n: sub(v, ev_rows) for n, v in d.items()} for t, d in ph.scores.items()}, {}, {}, {}, {})
        pe, se = _ensemble(ph_ev, cw, sw)
        out_pos = [pos[r] for r in ev_rows]
        p[out_pos] = pe
        for t in SCORE_TARGETS:
            sc[t][out_pos] = se[t]
        weights_used.append({"scored_half": "first" if k == 0 else "second", "class_weights": cw,
                             "score_weights": sw})
    return p, sc, {"folds": weights_used, "rows": int(n_score)}


def _prepare(m: pd.DataFrame, cfg: TrainingConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    m = m[m["home_win"].notna()].sort_values(["game_date", "game_id"]).reset_index(drop=True)
    return m, m[feature_columns(cfg)]


def _ticker(progress: Progress, cfg: TrainingConfig, phases: int):
    total = phases * (len(cfg.classifiers) + len(cfg.regressors) * len(SCORE_TARGETS))
    state = {"step": 0}

    def tick(msg: str) -> None:
        state["step"] += 1
        progress(state["step"] / total, msg)
    return tick


def run_split(m: pd.DataFrame, split: SeasonSplit, cfg: TrainingConfig, progress: Progress = _noop,
              keep_models: bool = True) -> SplitResult:
    """Research protocol on one chronological split."""
    t0 = time.time()
    m, X = _prepare(m, cfg)
    assert_chronological(m, split)
    tr, va, te = split.masks(m)
    if not (tr.any() and va.any() and te.any()):
        raise ValueError(f"Empty partition for split {split.to_dict()}")
    res = SplitResult(split, {"train": int(tr.sum()), "validation": int(va.sum()), "test": int(te.sum())},
                      list(X.columns), kind="research")
    tick = _ticker(progress, cfg, 2)
    names = list(cfg.classifiers)

    # Phase A: train -> validation
    A = _fit_phase(m, X, tr, va, cfg, tick, "Validation", keep=False)
    res.class_weights, res.score_weights = _weights(A, m, tr, va, cfg)
    yv = m.loc[va, "home_win"].astype(int)
    for n in names:
        res.validation[n] = classification_metrics(yv, A.probs[n])
    p_val, _ = _ensemble(A, res.class_weights, res.score_weights)
    res.validation["ensemble"] = classification_metrics(yv, p_val)
    res.validation["ensemble"]["note"] = "weights were fitted on this season (in-sample for the ensemble)"
    res.validation["scores"] = {
        n: score_metrics(m.loc[va, "home_pts"], m.loc[va, "away_pts"], A.scores["home_pts"][n],
                         A.scores["away_pts"][n]) for n in cfg.regressors}

    # Phase B: train+validation -> test
    trva = tr | va
    B = _fit_phase(m, X, trva, te, cfg, tick, "Test", keep=keep_models)
    res.classifiers, res.regressors = B.classifiers, B.regressors
    res.calibration_info, res.importance = B.calibration_info, B.importance
    p_test, sc = _ensemble(B, res.class_weights, res.score_weights)
    yt = m.loc[te, "home_win"].astype(int).to_numpy()
    for n in names:
        res.test[n] = classification_metrics(yt, B.probs[n])
        res.test[n]["ece"] = expected_calibration_error(yt, B.probs[n])
    res.test["ensemble"] = classification_metrics(yt, p_test)
    res.test["ensemble"]["ece"] = expected_calibration_error(yt, p_test)
    p_home_rate = baseline_home_rate(m.loc[trva, "home_win"].to_numpy(), int(te.sum()))
    p_elo = baseline_elo(m.loc[te, "elo_home_prob"])
    res.test["baseline_home_rate"] = classification_metrics(yt, p_home_rate)
    res.test["baseline_elo"] = classification_metrics(yt, p_elo)
    res.test["baseline_elo"]["ece"] = expected_calibration_error(yt, p_elo)
    for name, p in {**B.probs, "ensemble": p_test, "baseline_elo": p_elo}.items():
        res.calibration[name] = calibration_table(yt, p).to_dict(orient="records")

    hp, ap = m.loc[te, "home_pts"], m.loc[te, "away_pts"]
    res.test["scores"] = {n: score_metrics(hp, ap, B.scores["home_pts"][n], B.scores["away_pts"][n])
                          for n in cfg.regressors}
    res.test["scores"]["ensemble"] = score_metrics(hp, ap, sc["home_pts"], sc["away_pts"])
    bh, ba = baseline_average_scores(m[trva], int(te.sum()))
    res.test["scores"]["baseline_historical_average"] = score_metrics(hp, ap, bh, ba)
    rh, ra = baseline_average_scores(m[trva], int(te.sum()), recent_only=True)
    res.test["scores"]["baseline_last_season_average"] = score_metrics(hp, ap, rh, ra)
    res.residual_quantiles = residual_quantiles(hp, ap, sc["home_pts"], sc["away_pts"])
    res.residual_quantiles["source"] = f"held-out test season {split.test_season}"

    res.predictions = _prediction_frame(m, te, B, p_test, sc, names)
    res.seconds = time.time() - t0
    return res


def run_production(m: pd.DataFrame, seasons: list[str], cfg: TrainingConfig, progress: Progress = _noop,
                   final_extra: list[str] | tuple[str, ...] = ()) -> SplitResult:
    """Production protocol: fit on every completed season in ``seasons``.

    Phase A: fit on seasons[:-1], score seasons[-1] (ensemble weights, out-of-sample metrics,
    calibration and score residuals). Phase B: refit on all of ``seasons`` plus the finished games of any
    ``final_extra`` season (the in-progress season, when ``include_current_season`` is set).
    """
    t0 = time.time()
    seasons = sorted(seasons)
    if len(seasons) < 2:
        raise ValueError("Production training needs at least two completed seasons.")
    extra = [s for s in final_extra if s not in seasons]
    m, X = _prepare(m[m["season"].isin(seasons + extra)], cfg)
    last = seasons[-1]
    fit_a, score_a = m["season"] < last, m["season"] == last
    allrows = pd.Series(True, index=m.index)
    split = SeasonSplit(tuple(seasons[:-1]), last, "")
    res = SplitResult(split, {"train": int(len(m)), "validation": int(score_a.sum()), "test": 0},
                      list(X.columns), kind="production")
    tick = _ticker(progress, cfg, 2)
    names = list(cfg.classifiers)

    A = _fit_phase(m, X, fit_a, score_a, cfg, tick, f"Out-of-sample check on {last}", keep=False)
    # deployed weights use the whole season; everything *reported* (metrics, calibration, residuals for
    # score intervals) uses cross-fitted weights so no game is scored with weights fitted on itself
    res.class_weights, res.score_weights = _weights(A, m, fit_a, score_a, cfg)
    yv = m.loc[score_a, "home_win"].astype(int).to_numpy()
    p_val, sc, cf_info = _crossfit_ensemble(A, m, fit_a, score_a, cfg)
    for n in names:
        res.validation[n] = classification_metrics(yv, A.probs[n])
    res.validation["ensemble"] = classification_metrics(yv, p_val)
    res.validation["ensemble"]["note"] = ("cross-fitted: each half of the season is scored with ensemble weights "
                                          "fitted on the other half (fully out-of-sample)")
    res.validation["ensemble"]["crossfit"] = cf_info
    res.validation["baseline_elo"] = classification_metrics(yv, baseline_elo(m.loc[score_a, "elo_home_prob"]))
    hp, ap = m.loc[score_a, "home_pts"], m.loc[score_a, "away_pts"]
    res.validation["scores"] = {n: score_metrics(hp, ap, A.scores["home_pts"][n], A.scores["away_pts"][n])
                                for n in cfg.regressors}
    res.validation["scores"]["ensemble"] = score_metrics(hp, ap, sc["home_pts"], sc["away_pts"])
    for name, p in {**A.probs, "ensemble": p_val}.items():
        res.calibration[name] = calibration_table(yv, p).to_dict(orient="records")
    res.residual_quantiles = residual_quantiles(hp, ap, sc["home_pts"], sc["away_pts"])
    res.residual_quantiles["source"] = f"out-of-sample season {last} (models fitted on earlier seasons)"
    res.predictions = _prediction_frame(m, score_a, A, p_val, sc, names)

    B = _fit_phase(m, X, allrows, None, cfg, tick, "Final fit on all completed seasons", keep=True)
    res.classifiers, res.regressors = B.classifiers, B.regressors
    res.calibration_info, res.importance = B.calibration_info, B.importance
    res.seconds = time.time() - t0
    return res


def _prediction_frame(m, mask, ph: _Phase, p_ens, sc, names) -> pd.DataFrame:
    pred = m.loc[mask, ["game_id", "game_date", "season", "home_team", "away_team", "home_pts", "away_pts",
                        "home_win", "elo_home_prob"]].copy()
    for n in names:
        pred[f"p_{n}"] = ph.probs[n]
    pred["p_ensemble"] = p_ens
    pred["pred_home_pts"] = sc["home_pts"]
    pred["pred_away_pts"] = sc["away_pts"]
    return pred.reset_index(drop=True)


def load_matchups(db_path: Path | None = None, cfg: TrainingConfig | None = None) -> tuple[pd.DataFrame, dict]:
    cfg = cfg or TrainingConfig()
    tg = load_team_games(db_path)
    m, stats = build_matchups(tg, elo_kwargs=elo_kwargs(cfg))
    if cfg.lineup_features:
        from nba_edge.ml.lineup import add_lineup_features
        m = add_lineup_features(m, db_path)
    return m, stats


def elo_kwargs(cfg: TrainingConfig) -> dict:
    return {"k": cfg.elo_k, "home_advantage": cfg.elo_home_advantage,
            "season_regression": cfg.elo_season_regression}


def _audit_or_raise(db_path, cfg) -> AuditReport:
    audit = audit_database(db_path, cfg)
    if not audit.ready:
        raise InsufficientDataError(audit)
    if cfg.lineup_features:
        from nba_edge.ml.lineup import lineup_coverage
        cov = lineup_coverage(db_path)
        if not cov["ready"]:
            audit.blocking.append(cov["message"])
            raise InsufficientDataError(audit)
    return audit


def train_models(db_path: Path | None = None, cfg: TrainingConfig | None = None,
                 progress: Progress = _noop, save: bool = True) -> tuple[str | None, SplitResult, AuditReport]:
    """Research run: audit -> matchups -> chronological split -> train/evaluate -> save new version."""
    cfg = cfg or TrainingConfig()
    progress(0.0, "Auditing database")
    audit = _audit_or_raise(db_path, cfg)
    progress(0.02, "Building pre-game features and matchups")
    m, mstats = load_matchups(db_path, cfg)
    split = chronological_split(sorted(m["season"].unique()), audit.complete_seasons,
                                cfg.test_season, cfg.validation_season)
    res = run_split(m, split, cfg, progress=lambda f, msg: progress(0.05 + 0.9 * f, msg))
    version = None
    if save:
        from nba_edge.ml.registry import save_version
        progress(0.97, "Saving model version")
        version = save_version(res, cfg, audit, mstats)
    progress(1.0, "Done")
    return version, res, audit


def current_seasons(audit) -> list[str]:
    """Incomplete seasons newer than every completed one (the season in progress)."""
    done = sorted(audit.complete_seasons)
    newest = done[-1] if done else ""
    return sorted(s for s in audit.incomplete_seasons if s > newest)


def train_production(db_path: Path | None = None, cfg: TrainingConfig | None = None,
                     progress: Progress = _noop, save: bool = True) -> tuple[str | None, SplitResult, AuditReport]:
    """Production run on every completed regular season (incomplete seasons excluded)."""
    cfg = cfg or TrainingConfig()
    progress(0.0, "Auditing database")
    audit = _audit_or_raise(db_path, cfg)
    progress(0.02, "Building pre-game features and matchups")
    m, mstats = load_matchups(db_path, cfg)
    # only completed seasons: the in-progress season (and anything after it) is excluded
    eligible = sorted(audit.complete_seasons)
    extra = current_seasons(audit) if cfg.include_current_season else []
    res = run_production(m, eligible, cfg, progress=lambda f, msg: progress(0.05 + 0.9 * f, msg), final_extra=extra)
    version = None
    if save:
        from nba_edge.ml.registry import save_version
        progress(0.97, "Saving production version")
        version = save_version(res, cfg, audit, mstats)
    progress(1.0, "Done")
    return version, res, audit
