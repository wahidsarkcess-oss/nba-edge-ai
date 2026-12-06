"""Market-specific NBA models (engine v2): moneyline, point spread and game total.

Three separate outputs, each with its own uncertainty:

  MONEYLINE  P(home win). Blend of a logistic model, a gradient-boosted classifier and the
             margin model's normal probability, weights fitted on the validation season, then
             a calibration method (none / Platt / isotonic) chosen by cross-fitting on validation.
  SPREAD     predicted home margin and its out-of-sample residual SD; cover probability for any
             line  P(margin + line > 0)  with an explicit push probability on whole-number lines.
  TOTAL      predicted combined points and its residual SD; P(over) / P(under) / P(push).

Protocol per chronological split (identical to the legacy research protocol so the two engines
can be compared on the same games):
  rating hyper-parameters  fitted on TRAIN seasons only (``ratings.fit_params``)
  Phase A                  fit on TRAIN, predict VALIDATION -> blend weights, residual SDs, calibrator
  Phase B                  refit on TRAIN+VALIDATION, predict TEST (scored once)
No test-season information reaches any fitted quantity.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from nba_edge.ml.calibration import Calibrator, select_calibrator
from nba_edge.ml.ensemble import optimize_weights
from nba_edge.ml.ratings import RATING_FEATURES, RatingParams, add_rating_features, fit_params
from nba_edge.ml.splits import SeasonSplit, assert_chronological

ENGINE = "market-v2"

_SIDE = ["rest_days", "back_to_back", "games_last_7d", "prev_game_ot", "games_played_season", "net_rtg_l10",
         "net_rtg_season", "pace_l10", "pace_season", "off_rtg_l10", "def_rtg_l10", "off_rtg_season",
         "def_rtg_season", "efg_pct_l10", "opp_efg_pct_l10", "tov_rate_l10", "oreb_pct_l10", "fg3_pct_l10",
         "ft_pct_season", "margin_l5", "win_pct_season", "elo_pre"]
_DIFF = ["rest_diff", "elo_diff", "net_rtg_diff_l10", "net_rtg_diff_season", "pace_diff_season"]
ABSENCE_FEATURES = ["home_prev_missing_value", "away_prev_missing_value", "prev_missing_value_diff"]


def feature_columns(absence_proxy: bool = False, feature_set: str = "compact", lineup: bool = False) -> list[str]:
    """compact: ratings + 49 hand-picked team/schedule features; full: ratings + all 164 legacy features."""
    if feature_set == "full":
        from nba_edge.ml.matchups import model_feature_columns
        cols = list(RATING_FEATURES) + model_feature_columns()
    else:
        cols = list(RATING_FEATURES) + [f"{s}_{c}" for s in ("home", "away") for c in _SIDE] + _DIFF
    cols += ["exp_pace", "b2b_diff"]
    if absence_proxy:
        cols += ABSENCE_FEATURES
    if lineup:  # same-game absences: hindsight in history, injury report live (see audit 3.3)
        from nba_edge.ml.lineup import lineup_feature_columns
        cols += lineup_feature_columns()
    return cols


@dataclass
class MarketConfig:
    ridge_alpha: float = 30.0
    logistic_c: float = 0.05
    xgb_n_estimators: int = 300
    xgb_max_depth: int = 3
    xgb_learning_rate: float = 0.03
    recency_half_life: float | None = 6.0   # seasons; sample weight halves every N seasons back (None = equal)
    absence_proxy: bool = True              # previous-game absences (knowable pre-game, train/serve consistent)
    feature_set: str = "full"               # "compact" or "full" (full chosen on selection folds 2020-22)
    lineup_features: bool = False           # same-game lineup features (matchups must carry them)
    calibration_min_gain: float = 0.001
    random_state: int = 42
    n_jobs: int = -1
    rating_params: dict | None = None       # fixed rating params (skip the train-season search)
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> MarketConfig:
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})


# ------------------------------------------------------------------ dataset

def add_derived(m: pd.DataFrame) -> pd.DataFrame:
    m = m.copy()
    m["exp_pace"] = (m["home_pace_season"] + m["away_pace_season"]) / 2
    m["b2b_diff"] = m["home_back_to_back"] - m["away_back_to_back"]
    if "home_pts" in m:
        m["margin"] = m["home_pts"] - m["away_pts"]
        m["total"] = m["home_pts"] + m["away_pts"]
    return m


def add_absence_proxy(m: pd.DataFrame, lineup_table: pd.DataFrame) -> pd.DataFrame:
    """Expected value of players missing from each team's PREVIOUS game (known before tip-off).

    ``lineup_table``: output of ``lineup.compute_lineup_table`` (game_id, team_id, lineup_missing_value, ...).
    Shifted by one team game, so the value for game g uses only box scores of games before g. This is the
    same quantity live (from the last imported box score), unlike same-game absences which need hindsight.
    """
    lt = lineup_table[["game_id", "team_id", "lineup_missing_value"]].copy()
    dates = pd.concat([m[["game_id", "game_date", "home_team_id"]].rename(columns={"home_team_id": "team_id"}),
                       m[["game_id", "game_date", "away_team_id"]].rename(columns={"away_team_id": "team_id"})])
    lt = lt.merge(dates, on=["game_id", "team_id"])
    # unplayed (placeholder / future) games have no box score yet: add them so they receive the value of the
    # team's previous game. Played games are unchanged.
    if "home_pts" in m:
        future = dates[dates["game_id"].isin(m.loc[m["home_pts"].isna(), "game_id"])]
        lt = pd.concat([lt, future.assign(lineup_missing_value=np.nan)], ignore_index=True)
    lt = lt.sort_values(["team_id", "game_date", "game_id"])
    lt["prev_missing_value"] = lt.groupby("team_id")["lineup_missing_value"].shift(1)
    out = m.merge(lt[["game_id", "team_id", "prev_missing_value"]].rename(
        columns={"team_id": "home_team_id", "prev_missing_value": "home_prev_missing_value"}),
        on=["game_id", "home_team_id"], how="left")
    out = out.merge(lt[["game_id", "team_id", "prev_missing_value"]].rename(
        columns={"team_id": "away_team_id", "prev_missing_value": "away_prev_missing_value"}),
        on=["game_id", "away_team_id"], how="left")
    out["prev_missing_value_diff"] = out["home_prev_missing_value"] - out["away_prev_missing_value"]
    return out


def build_dataset(tg: pd.DataFrame, rating_params: RatingParams | None = None, elo_kwargs: dict | None = None,
                  matchups: pd.DataFrame | None = None, lineup_table: pd.DataFrame | None = None) -> pd.DataFrame:
    """Matchups + rating features + derived columns. ``matchups`` may be passed to reuse a legacy build."""
    from nba_edge.ml.matchups import build_matchups
    m = matchups if matchups is not None else build_matchups(tg, elo_kwargs=elo_kwargs)[0]
    m = add_rating_features(m, tg, rating_params)
    if lineup_table is not None:
        m = add_absence_proxy(m, lineup_table)
    return add_derived(m)


# ------------------------------------------------------------------ models

def _reg_ridge(cfg):
    return Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                     ("scale", StandardScaler()), ("model", Ridge(alpha=cfg.ridge_alpha))])


def _reg_xgb(cfg):
    return Pipeline([("model", XGBRegressor(
        n_estimators=cfg.xgb_n_estimators, max_depth=cfg.xgb_max_depth, learning_rate=cfg.xgb_learning_rate,
        subsample=0.8, colsample_bytree=0.6, min_child_weight=20, reg_lambda=10.0, tree_method="hist",
        n_jobs=cfg.n_jobs, random_state=cfg.random_state))])


def _clf_logistic(cfg):
    return Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                     ("scale", StandardScaler()), ("model", LogisticRegression(C=cfg.logistic_c, max_iter=3000))])


def _clf_xgb(cfg):
    return Pipeline([("model", XGBClassifier(
        n_estimators=cfg.xgb_n_estimators, max_depth=cfg.xgb_max_depth, learning_rate=cfg.xgb_learning_rate,
        subsample=0.8, colsample_bytree=0.6, min_child_weight=20, reg_lambda=10.0, objective="binary:logistic",
        eval_metric="logloss", tree_method="hist", n_jobs=cfg.n_jobs, random_state=cfg.random_state))])


REGRESSORS = {"ridge": _reg_ridge, "xgboost": _reg_xgb}
CLASSIFIERS = {"logistic": _clf_logistic, "xgboost": _clf_xgb}


def _weights(seasons: pd.Series, cfg: MarketConfig) -> np.ndarray | None:
    if not cfg.recency_half_life:
        return None
    order = {s: i for i, s in enumerate(sorted(seasons.unique()))}
    age = seasons.map(order).max() - seasons.map(order)
    return (0.5 ** (age / cfg.recency_half_life)).to_numpy(dtype=float)


def _fit(pipe: Pipeline, X, y, w):
    return pipe.fit(X, y, model__sample_weight=w) if w is not None else pipe.fit(X, y)


@dataclass
class FittedModels:
    regressors: dict          # target -> name -> pipeline
    classifiers: dict         # name -> pipeline


def fit_models(d: pd.DataFrame, cols: list[str], cfg: MarketConfig) -> FittedModels:
    X, w = d[cols], _weights(d["season"], cfg)
    regs = {t: {n: _fit(f(cfg), X, d[t], w) for n, f in REGRESSORS.items()} for t in ("margin", "total")}
    clfs = {n: _fit(f(cfg), X, d["home_win"].astype(int), w) for n, f in CLASSIFIERS.items()}
    return FittedModels(regs, clfs)


def raw_predictions(fm: FittedModels, X: pd.DataFrame) -> dict:
    out = {f"{t}_{n}": r.predict(X) for t, d in fm.regressors.items() for n, r in d.items()}
    out.update({f"p_{n}": c.predict_proba(X)[:, 1] for n, c in fm.classifiers.items()})
    return out


@dataclass
class Combiner:
    """Everything fitted on validation predictions (Phase A)."""
    reg_weights: dict = field(default_factory=dict)   # target -> name -> weight
    sigma: dict = field(default_factory=dict)         # target -> residual SD
    clf_weights: dict = field(default_factory=dict)   # component -> weight (logistic, xgboost, normal)
    calibrator: Calibrator = field(default_factory=Calibrator)
    info: dict = field(default_factory=dict)

    def point(self, raw: dict, target: str) -> np.ndarray:
        return sum(w * raw[f"{target}_{n}"] for n, w in self.reg_weights[target].items())

    def components(self, raw: dict) -> dict:
        comp = {n: raw[f"p_{n}"] for n in CLASSIFIERS}
        comp["normal"] = norm.cdf(self.point(raw, "margin") / self.sigma["margin"])
        return comp

    def p_home_raw(self, raw: dict) -> np.ndarray:
        comp = self.components(raw)
        return sum(w * comp[n] for n, w in self.clf_weights.items())

    def apply(self, raw: dict) -> pd.DataFrame:
        p_raw = self.p_home_raw(raw)
        return pd.DataFrame({"p_home_raw": p_raw, "p_home": np.clip(self.calibrator.transform(p_raw), 0.01, 0.99),
                             "pred_margin": self.point(raw, "margin"), "pred_total": self.point(raw, "total"),
                             "sigma_margin": self.sigma["margin"], "sigma_total": self.sigma["total"],
                             **{f"p_{k}": v for k, v in self.components(raw).items()}})


def fit_combiner(raw: dict, d: pd.DataFrame, cfg: MarketConfig) -> Combiner:
    c = Combiner()
    for t in ("margin", "total"):
        names = list(REGRESSORS)
        mu = float(d[t].mean())
        w = optimize_weights(np.column_stack([raw[f"{t}_{n}"] - mu for n in names]), d[t].to_numpy() - mu, "mse")
        c.reg_weights[t] = dict(zip(names, map(float, w)))
        c.sigma[t] = float(np.std(d[t].to_numpy() - c.point(raw, t), ddof=1))
    comp = c.components(raw)
    names = list(comp)
    y = d["home_win"].astype(int).to_numpy()
    w = optimize_weights(np.column_stack([comp[n] for n in names]), y, "logloss")
    c.clf_weights = dict(zip(names, map(float, w)))
    c.calibrator, c.info["calibration"] = select_calibrator(c.p_home_raw(raw), y, cfg.calibration_min_gain)
    c.info["residual_bias"] = {t: float(np.mean(d[t].to_numpy() - c.point(raw, t))) for t in ("margin", "total")}
    return c


# ------------------------------------------------------------------ market probabilities

def spread_probabilities(pred_margin, sigma, home_line) -> dict:
    """Home side at ``home_line`` (e.g. -5.5 = home favoured by 5.5). Home covers if margin + line > 0.

    Margins are integers, so a whole-number line has a push probability: P(margin == -line), approximated by
    the normal mass on [-line - 0.5, -line + 0.5]. Half-point lines have no push.
    """
    mu, s, line = np.asarray(pred_margin, float), np.asarray(sigma, float), np.asarray(home_line, float)
    thr = -line
    whole = np.isclose(thr, np.round(thr))
    p_le_hi = norm.cdf((np.where(whole, thr + 0.5, thr) - mu) / s)
    p_lt_lo = norm.cdf((np.where(whole, thr - 0.5, thr) - mu) / s)
    p_push = np.where(whole, p_le_hi - p_lt_lo, 0.0)
    p_home = 1 - p_le_hi
    p_away = p_lt_lo
    return {"home": p_home, "push": p_push, "away": p_away}


def total_probabilities(pred_total, sigma, line) -> dict:
    mu, s, line = np.asarray(pred_total, float), np.asarray(sigma, float), np.asarray(line, float)
    whole = np.isclose(line, np.round(line))
    p_le_hi = norm.cdf((np.where(whole, line + 0.5, line) - mu) / s)
    p_lt_lo = norm.cdf((np.where(whole, line - 0.5, line) - mu) / s)
    return {"over": 1 - p_le_hi, "push": np.where(whole, p_le_hi - p_lt_lo, 0.0), "under": p_lt_lo}


# ------------------------------------------------------------------ protocol

def _clean(d: pd.DataFrame) -> pd.DataFrame:
    return d[d["home_win"].notna()].sort_values(["game_date", "game_id"]).reset_index(drop=True)


def run_split(tg: pd.DataFrame, matchups: pd.DataFrame, split: SeasonSplit, cfg: MarketConfig | None = None,
              lineup_table: pd.DataFrame | None = None, keep_models: bool = False) -> dict:
    """Research protocol for one split. Returns out-of-sample test predictions and fitted pieces."""
    cfg = cfg or MarketConfig()
    t0 = time.time()
    if cfg.absence_proxy and lineup_table is None:
        raise ValueError("absence_proxy=True needs lineup_table (lineup.compute_lineup_table); "
                         "pass it or set absence_proxy=False.")
    if cfg.rating_params:
        rp, rinfo = RatingParams(**cfg.rating_params), {"fixed": True}
    else:
        rp, rinfo = fit_params(tg, list(split.train_seasons))
        rinfo = {"scored_seasons": rinfo["scored_seasons"], "best_loss": rinfo["best_loss"]}
    d = _clean(build_dataset(tg, rp, matchups=matchups,
                             lineup_table=lineup_table if cfg.absence_proxy else None))
    assert_chronological(d, split)
    cols = feature_columns(cfg.absence_proxy, cfg.feature_set, cfg.lineup_features)
    tr, va, te = split.masks(d)
    if not (tr.any() and va.any() and te.any()):
        raise ValueError(f"Empty partition for split {split.to_dict()}")
    # Phase A
    fa = fit_models(d[tr], cols, cfg)
    comb = fit_combiner(raw_predictions(fa, d.loc[va, cols]), d[va].reset_index(drop=True), cfg)
    # Phase B
    fb = fit_models(d[tr | va], cols, cfg)
    test = comb.apply(raw_predictions(fb, d.loc[te, cols]))
    ids = d.loc[te, ["game_id", "game_date", "season", "home_team", "away_team", "home_pts", "away_pts",
                     "home_win", "margin", "total", "elo_home_prob", "rt_exp_margin", "rt_exp_total"]]
    pred = pd.concat([ids.reset_index(drop=True), test], axis=1)
    out = {"engine": ENGINE, "split": split.to_dict(), "config": cfg.to_dict(), "rating_params": rp.to_dict(),
           "rating_fit": rinfo, "feature_columns": cols, "predictions": pred,
           "combiner": {"reg_weights": comb.reg_weights, "sigma": comb.sigma, "clf_weights": comb.clf_weights,
                        "calibrator": comb.calibrator.describe(), **comb.info},
           "n_games": {"train": int(tr.sum()), "validation": int(va.sum()), "test": int(te.sum())},
           "seconds": time.time() - t0}
    if keep_models:
        out["models"], out["combiner_obj"] = fb, comb
    return out


def run_production(tg: pd.DataFrame, matchups: pd.DataFrame, seasons: list[str], cfg: MarketConfig | None = None,
                   lineup_table: pd.DataFrame | None = None) -> dict:
    """Fit on every completed season: Phase A = all but the last -> last (weights, SDs, calibrator,
    out-of-sample record); Phase B = refit on all ``seasons``. Ratings fitted on seasons[:-1]."""
    cfg = cfg or MarketConfig()
    seasons = sorted(seasons)
    if cfg.absence_proxy and lineup_table is None:
        raise ValueError("absence_proxy=True needs lineup_table (lineup.compute_lineup_table); "
                         "pass it or set absence_proxy=False.")
    if len(seasons) < 3:
        raise ValueError("Production training needs at least three completed seasons.")
    split = SeasonSplit(tuple(seasons[:-1]), seasons[-1], "")
    if cfg.rating_params:
        rp = RatingParams(**cfg.rating_params)
    else:
        rp, _ = fit_params(tg, list(split.train_seasons))
    d = _clean(build_dataset(tg, rp, matchups=matchups,
                             lineup_table=lineup_table if cfg.absence_proxy else None))
    d = d[d["season"].isin(seasons)].reset_index(drop=True)
    cols = feature_columns(cfg.absence_proxy, cfg.feature_set, cfg.lineup_features)
    fit_a, val = d["season"] < seasons[-1], d["season"] == seasons[-1]
    fa = fit_models(d[fit_a], cols, cfg)
    raw_val = raw_predictions(fa, d.loc[val, cols])
    comb = fit_combiner(raw_val, d[val].reset_index(drop=True), cfg)
    oos = pd.concat([d.loc[val, ["game_id", "game_date", "season", "home_team", "away_team", "home_pts",
                                 "away_pts", "home_win", "margin", "total"]].reset_index(drop=True),
                     comb.apply(raw_val)], axis=1)
    fb = fit_models(d, cols, cfg)
    return {"engine": ENGINE, "kind": "production", "seasons": seasons, "config": cfg.to_dict(),
            "rating_params": rp.to_dict(), "feature_columns": cols, "models": fb, "combiner_obj": comb,
            "combiner": {"reg_weights": comb.reg_weights, "sigma": comb.sigma, "clf_weights": comb.clf_weights,
                         "calibrator": comb.calibrator.describe(), **comb.info},
            "validation_predictions": oos, "data_through": str(pd.to_datetime(d["game_date"]).max().date())}
