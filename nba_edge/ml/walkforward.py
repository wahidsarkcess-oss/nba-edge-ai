"""Walk-forward comparison of the legacy engine and the three-market (v2) engine on identical unseen games.

For each test season T: train = every season before T-1, validation = T-1, test = T (expanding window).
Both engines use the same folds and are scored on exactly the same test games. Nothing in a fold sees the
test season: ratings parameters, ensemble weights, calibration, ML candidate and sigmas are chosen on
train/validation only.

Profitability cannot be backtested historically: the database holds no bookmaker prices before 2026-11-14.
Spread and total probabilities are therefore checked for calibration against (a) the realised outcome at
every half-point threshold via PIT / interval coverage and (b) a *proxy* line (the pre-game rating
expectation rounded to .5, a market-like line independent of the model being scored). Real-price ROI and
CLV are measured on live games in ``nba_edge/performance.py``.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from nba_edge.ml.backtest import backtests_dir
from nba_edge.ml.config import TrainingConfig
from nba_edge.ml.calibration import log_loss
from nba_edge.ml.evaluation import calibration_table, expected_calibration_error
from nba_edge.ml.market_models import MarketConfig, run_split as run_market_split, spread_probabilities, total_probabilities
from nba_edge.ml.splits import SeasonSplit

EPS = 1e-6


def prob_metrics(y, p) -> dict:
    y = np.asarray(y, int)
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return {"n": int(len(y)), "accuracy": float(np.mean((p >= 0.5) == y)), "brier": float(np.mean((p - y) ** 2)),
            "log_loss": log_loss(y, p), "ece": expected_calibration_error(y, p),
            "mean_confidence": float(np.mean(np.maximum(p, 1 - p)))}


def confidence_buckets(y, p, edges=(0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 1.0001)) -> list[dict]:
    """Calibration by confidence bucket of the *picked side*: stated confidence vs realised hit rate."""
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    conf = np.maximum(p, 1 - p)
    hit = (p >= 0.5) == y
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (conf >= lo) & (conf < hi)
        if s.any():
            out.append({"bucket": f"{lo:.2f}-{min(hi, 1):.2f}", "n": int(s.sum()),
                        "stated": float(conf[s].mean()), "realised": float(hit[s].mean())})
    return out


def distribution_checks(actual, pred, sigma: float) -> dict:
    """Is the predictive Normal(pred, sigma) calibrated? PIT histogram and central-interval coverage."""
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    pit = norm.cdf((actual - pred) / sigma)
    cov = {f"{int(lv * 100)}%": float(np.mean(np.abs(actual - pred) <= norm.ppf(0.5 + lv / 2) * sigma))
           for lv in (0.5, 0.8, 0.9)}
    hist = np.histogram(pit, bins=10, range=(0, 1))[0] / len(pit)
    return {"sigma": float(sigma), "mae": float(np.mean(np.abs(actual - pred))),
            "bias": float(np.mean(pred - actual)), "interval_coverage": cov,
            "pit_deciles": [float(x) for x in hist], "pit_max_dev": float(np.max(np.abs(hist - 0.1)))}


def proxy_line_checks(df: pd.DataFrame) -> dict:
    """Calibration of spread/total probabilities at a market-like proxy line (rating expectation to .5)."""
    out = {}
    line = -(np.round(df["rt_exp_margin"] * 2) / 2)              # home line, e.g. -4.5
    line = np.where(np.isclose(line % 1, 0), line - 0.5, line)   # force half-point lines: no pushes
    pr = spread_probabilities(df["pred_margin"], df["sigma_margin"], line)["home"]
    y = ((df["margin"] + line) > 0).astype(int)
    out["spread"] = {**prob_metrics(y, pr), "buckets": confidence_buckets(y, pr),
                     "base_rate_brier": float(np.mean((y.mean() - y) ** 2))}
    tl = np.round(df["rt_exp_total"] * 2) / 2
    tl = np.where(np.isclose(tl % 1, 0), tl + 0.5, tl)
    po = total_probabilities(df["pred_total"], df["sigma_total"], tl)["over"]
    y = (df["total"] > tl).astype(int)
    out["total"] = {**prob_metrics(y, po), "buckets": confidence_buckets(y, po),
                    "base_rate_brier": float(np.mean((y.mean() - y) ** 2))}
    return out


def paired_bootstrap(y, p_new, p_old, n_boot: int = 2000, seed: int = 0) -> dict:
    """95 % CI of (new - old) Brier and log loss on identical games (negative = new is better)."""
    y = np.asarray(y, float)
    p_new = np.clip(np.asarray(p_new, float), EPS, 1 - EPS)
    p_old = np.clip(np.asarray(p_old, float), EPS, 1 - EPS)
    db = (p_new - y) ** 2 - (p_old - y) ** 2
    dl = -(y * np.log(p_new) + (1 - y) * np.log(1 - p_new)) + (y * np.log(p_old) + (1 - y) * np.log(1 - p_old))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), (n_boot, len(y)))
    out = {}
    for name, d in (("brier", db), ("log_loss", dl)):
        bs = d[idx].mean(axis=1)
        out[name] = {"diff": float(d.mean()), "ci_low": float(np.quantile(bs, 0.025)),
                     "ci_high": float(np.quantile(bs, 0.975)), "p_new_better": float(np.mean(bs < 0))}
    return out


def served_frame(m_hindsight: pd.DataFrame, m_pregame: pd.DataFrame, test_season: str) -> pd.DataFrame:
    """Emulate deployment of a model trained on hindsight lineup features: training and validation rows keep
    the hindsight values the model was built with; test-season rows get only what is known before tip-off
    (``lineup.previous_game_lineup``). Scoring this frame measures the model as it is actually served."""
    test = m_hindsight["season"] == test_season
    pre = m_pregame.set_index("game_id").loc[m_hindsight.loc[test, "game_id"]].reset_index()
    return pd.concat([m_hindsight[~test], pre[m_hindsight.columns]], ignore_index=True).sort_values(
        ["game_date", "game_id"]).reset_index(drop=True)


def legacy_predictions(frame: pd.DataFrame, split: SeasonSplit, cfg: TrainingConfig, name: str) -> pd.DataFrame:
    """Legacy research protocol on one split; returns game_id, p_<name>, margin_<name>, total_<name>."""
    from nba_edge.ml.training import run_split
    res = run_split(frame, split, cfg, keep_models=False)
    lp = res.predictions[["game_id", "p_ensemble", "pred_home_pts", "pred_away_pts"]].rename(
        columns={"p_ensemble": f"p_{name}"})
    lp[f"margin_{name}"] = lp["pred_home_pts"] - lp["pred_away_pts"]
    lp[f"total_{name}"] = lp.pop("pred_home_pts") + lp.pop("pred_away_pts")
    return lp


def folds_for(seasons: list[str], test_seasons: list[str]) -> list[SeasonSplit]:
    seasons = sorted(seasons)
    out = []
    for t in test_seasons:
        i = seasons.index(t)
        out.append(SeasonSplit(tuple(seasons[: i - 1]), seasons[i - 1], t))
    return out


def run_walkforward(m_legacy: pd.DataFrame, tg: pd.DataFrame, legacy_cfgs: dict[str, TrainingConfig],
                    test_seasons: list[str], market_cfg: MarketConfig | None = None, log=print,
                    save: bool = True, lineup_table: pd.DataFrame | None = None) -> dict:
    from nba_edge.ml.training import run_split
    folds = folds_for(sorted(m_legacy["season"].unique()), test_seasons)
    frames, diags = [], []
    for split in folds:
        log(f"fold test={split.test_season} val={split.validation_season} train={split.train_seasons[0]}..")
        res2 = run_market_split(tg, m_legacy, split, market_cfg, lineup_table=lineup_table)
        comb = res2["combiner"]
        diags.append({"test_season": split.test_season, "rating_params": res2["rating_params"],
                      "seconds": res2["seconds"], "n_games": res2["n_games"],
                      **{k: comb[k] for k in ("reg_weights", "sigma", "clf_weights", "calibrator",
                                              "residual_bias")},
                      "calibration_crossfit": comb["calibration"]["crossfit"]})
        log(f"  v2 done in {res2['seconds']:.0f}s calibration={comb['calibrator']['method']} "
            f"sigma={ {k: round(v, 2) for k, v in comb['sigma'].items()} }")
        frame = res2["predictions"].drop(columns=["elo_home_prob"]).rename(
            columns={"p_home": "p_v2", "pred_margin": "margin_v2", "pred_total": "total_v2"})
        for name, cfg in legacy_cfgs.items():
            res = run_split(m_legacy, split, cfg, keep_models=False)
            lp = res.predictions[["game_id", "p_ensemble", "pred_home_pts", "pred_away_pts"]].rename(
                columns={"p_ensemble": f"p_{name}"})
            lp[f"margin_{name}"] = lp.pop("pred_home_pts") - lp["pred_away_pts"]
            lp[f"total_{name}"] = lp[f"margin_{name}"] + 2 * lp.pop("pred_away_pts")
            frame = frame.merge(lp, on="game_id", how="inner")
            log(f"  {name} done in {res.seconds:.0f}s")
        el = m_legacy[["game_id", "elo_home_prob"]]
        frames.append(frame.merge(el, on="game_id", how="left").assign(fold=split.test_season))
    df = pd.concat(frames, ignore_index=True)
    result = summarize(df, list(legacy_cfgs))
    result.update({"market_config": (market_cfg or MarketConfig()).to_dict(), "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
                   "folds": [f.to_dict() for f in folds], "diagnostics": diags,
                   "legacy_configs": {k: v.to_dict() for k, v in legacy_cfgs.items()}})
    if save:
        d = backtests_dir()
        d.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = d / f"walkforward_{stamp}.json"
        path.write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
        df.to_csv(d / f"walkforward_{stamp}_predictions.csv", index=False)
        result["path"] = str(path)
    return result


def summarize(df: pd.DataFrame, legacy_names: list[str]) -> dict:
    y = df["home_win"].astype(int).to_numpy()
    models = ["v2", *legacy_names]
    ml = {n: prob_metrics(y, df[f"p_{n}"]) for n in models}
    ml["elo_baseline"] = prob_metrics(y, df["elo_home_prob"].fillna(0.5))
    per_fold = []
    for fold, g in df.groupby("fold"):
        yy = g["home_win"].astype(int)
        for n in models:
            per_fold.append({"fold": fold, "model": n, **prob_metrics(yy, g[f"p_{n}"]),
                             "margin_mae": float(np.mean(np.abs(g["margin"] - g[f"margin_{n}"]))),
                             "total_mae": float(np.mean(np.abs(g["total"] - g[f"total_{n}"]))),
                             "total_bias": float(np.mean(g[f"total_{n}"] - g["total"]))})
    scores = {n: {"margin_mae": float(np.mean(np.abs(df["margin"] - df[f"margin_{n}"]))),
                  "margin_rmse": float(np.sqrt(np.mean((df["margin"] - df[f"margin_{n}"]) ** 2))),
                  "total_mae": float(np.mean(np.abs(df["total"] - df[f"total_{n}"]))),
                  "total_rmse": float(np.sqrt(np.mean((df["total"] - df[f"total_{n}"]) ** 2))),
                  "total_bias": float(np.mean(df[f"total_{n}"] - df["total"]))} for n in models}
    calib = {n: {"buckets": confidence_buckets(y, df[f"p_{n}"]),
                 "reliability": calibration_table(y, df[f"p_{n}"]).to_dict(orient="records")} for n in models}
    comparisons = {f"v2_vs_{n}": paired_bootstrap(y, df["p_v2"], df[f"p_{n}"]) for n in legacy_names}
    dist = {"margin": [distribution_checks(g["margin"], g["margin_v2"], g["sigma_margin"].iloc[0]) | {"fold": f}
                       for f, g in df.groupby("fold")],
            "total": [distribution_checks(g["total"], g["total_v2"], g["sigma_total"].iloc[0]) | {"fold": f}
                      for f, g in df.groupby("fold")]}
    proxy = proxy_line_checks(df.rename(columns={"margin_v2": "pred_margin", "total_v2": "pred_total"}))
    return {"n_games": int(len(df)), "moneyline": ml, "per_fold": per_fold, "scores": scores,
            "calibration": calib, "comparisons": comparisons, "distribution": dist, "proxy_lines": proxy}
