"""Chronological protocol for the totals baseline model.

    train      every complete season before the validation season
    validation complete season before the test season - selects the ridge penalty for total and margin
               separately (by validation MAE) and provides out-of-sample residuals for intervals
    test       latest complete season - scored ONCE with the model refitted on train + validation

The in-progress season is never used for fitting or evaluation. Baselines are computed with the same fit
rows as the model they are compared with. If a winner-model research version was evaluated on the same test
season, its saved out-of-sample home + away projections are compared on the identical games (read-only).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.totals import evaluation as ev
from nba_edge.totals.baselines import compute_baselines
from nba_edge.totals.config import FEATURE_VERSION, TotalsConfig
from nba_edge.totals.data import complete_seasons, eligible_games, load_final_fixtures, load_team_games
from nba_edge.totals.features import build_totals_frame, totals_feature_columns
from nba_edge.totals.model import TotalsModel

Progress = Callable[[float, str], None]


class InsufficientTotalsData(RuntimeError):
    pass


@dataclass
class TotalsResult:
    model: TotalsModel
    split: dict
    alphas: dict
    validation: dict = field(default_factory=dict)
    test: dict = field(default_factory=dict)
    residual_quantiles: dict = field(default_factory=dict)
    alpha_search: list = field(default_factory=list)
    data: dict = field(default_factory=dict)
    frames: dict = field(default_factory=dict)
    seconds: float = 0.0


def _noop(_f, _m):
    pass


def choose_split(seasons: list[str], cfg: TotalsConfig) -> tuple[list[str], str, str]:
    seasons = sorted(seasons)
    if len(seasons) < cfg.min_seasons:
        raise InsufficientTotalsData(f"need at least {cfg.min_seasons} complete seasons, found {len(seasons)}: "
                                     f"{', '.join(seasons) or 'none'}")
    test = cfg.test_season or seasons[-1]
    val = cfg.validation_season or seasons[seasons.index(test) - 1]
    train = [s for s in seasons if s < val]
    if not train or not (val < test):
        raise InsufficientTotalsData(f"invalid split train<{val}<{test}")
    return train, val, test


def _select_alpha(tr: pd.DataFrame, va: pd.DataFrame, features: list[str], cfg: TotalsConfig):
    rows = []
    for a in cfg.ridge_alphas:
        p = TotalsModel(features, a, a).fit(tr).predict(va)
        rows.append({"alpha": a, "total_mae": float(np.mean(np.abs(p["pred_total"] - va["total"]))),
                     "margin_mae": float(np.mean(np.abs(p["pred_margin"] - va["margin"])))})
    best_t = min(rows, key=lambda r: r["total_mae"])["alpha"]
    best_m = min(rows, key=lambda r: r["margin_mae"])["alpha"]
    return best_t, best_m, rows


def winner_model_reference(test_season: str, games: pd.DataFrame) -> dict | None:
    """Out-of-sample home+away projections of a winner research model tested on the same season (read-only)."""
    try:
        from nba_edge.ml import registry as wreg
        versions = [v for v in wreg.list_versions() if v["kind"] == "research" and v["test_season"] == test_season]
    except Exception:
        return None
    if not versions:
        return None
    active = wreg.active_version("research")
    v = next((x for x in versions if x["version"] == active), versions[0])
    p = wreg.load_test_predictions(v["version"])
    if p.empty or "pred_home_pts" not in p:
        return None
    p = p.assign(game_id=p["game_id"].astype(str).str.zfill(10))
    j = games[["game_id", "home_pts", "away_pts", "total", "margin"]].merge(
        p[["game_id", "pred_home_pts", "pred_away_pts"]], on="game_id", how="inner")
    if j.empty:
        return None
    pred = pd.DataFrame({"pred_home_pts": j["pred_home_pts"], "pred_away_pts": j["pred_away_pts"],
                         "pred_total": j["pred_home_pts"] + j["pred_away_pts"],
                         "pred_margin": j["pred_home_pts"] - j["pred_away_pts"]})
    return {"version": v["version"], "games": int(len(j)), "game_ids": j["game_id"].tolist(),
            "metrics": ev.full_metrics(j, pred)}


def run_protocol(frame: pd.DataFrame, seasons: list[str], cfg: TotalsConfig, progress: Progress = _noop) -> TotalsResult:
    t0 = time.time()
    features = totals_feature_columns(cfg)
    train, val, test = choose_split(seasons, cfg)
    f = frame[frame["season"].isin(train + [val, test]) & frame["total"].notna()].reset_index(drop=True)
    tr, va, te = f[f["season"].isin(train)], f[f["season"] == val], f[f["season"] == test]
    big = max(cfg.league_windows)

    progress(0.1, "Selecting ridge penalty on the validation season")
    a_t, a_m, search = _select_alpha(tr, va, features, cfg)

    progress(0.4, "Validation: fit on train, score validation")
    mod_a = TotalsModel(features, a_t, a_m).fit(tr)
    pv = mod_a.predict(va)
    validation = {"model": ev.full_metrics(va, pv)}
    for name, bp in compute_baselines(tr, va, big).items():
        validation[name] = ev.full_metrics(va, bp)
    rq = {"total": ev.residual_quantiles(va["total"], pv["pred_total"]),
          "margin": ev.residual_quantiles(va["margin"], pv["pred_margin"]),
          "home": ev.residual_quantiles(va["home_pts"], pv["pred_home_pts"]),
          "away": ev.residual_quantiles(va["away_pts"], pv["pred_away_pts"]),
          "source": f"validation season {val} (model fitted on {train[0]}..{train[-1]})"}

    progress(0.7, "Test: refit on train + validation, score the test season once")
    trva = pd.concat([tr, va])
    model = TotalsModel(features, a_t, a_m).fit(trva)
    pt = model.predict(te)
    test_m = {"model": ev.full_metrics(te, pt)}
    test_m["model"]["interval_coverage"] = {
        "total": ev.coverage(te["total"], pt["pred_total"], rq["total"], cfg.interval_level),
        "margin": ev.coverage(te["margin"], pt["pred_margin"], rq["margin"], cfg.interval_level),
        "level": cfg.interval_level}
    base_te = compute_baselines(trva, te, big)
    for name, bp in base_te.items():
        test_m[name] = ev.full_metrics(te, bp)
    ref = winner_model_reference(test, te)
    if ref:
        same = te["game_id"].isin(ref["game_ids"])
        test_m["winner_model_sum"] = {**ref["metrics"], "version": ref["version"],
                                      "note": "existing winner model: home + away regressors, research test season"}
        test_m["model_on_winner_games"] = ev.full_metrics(te[same], pt[same.to_numpy()])
    test_m["model_by_month"] = [
        {"month": mth, **ev.total_metrics(g["total"], pt.loc[g.index, "pred_total"])}
        for mth, g in te.assign(_m=pd.to_datetime(te["game_date"]).dt.strftime("%Y-%m")).groupby("_m")]

    def out_frame(src, pred, base):
        d = src[["game_id", "game_date", "season", "home_team", "away_team", "home_pts", "away_pts", "total",
                 "margin"]].copy()
        d[list(pred.columns)] = pred.to_numpy()
        for n, b in base.items():
            d[f"{n}_total"] = b["pred_total"].to_numpy()
        return d.reset_index(drop=True)

    res = TotalsResult(model=model, split={"train_seasons": train, "validation_season": val, "test_season": test},
                       alphas={"total": a_t, "margin": a_m}, validation=validation, test=test_m,
                       residual_quantiles=rq, alpha_search=search,
                       data={"games": {"train": int(len(tr)), "validation": int(len(va)), "test": int(len(te))}})
    res.frames = {"validation_predictions": out_frame(va, pv, compute_baselines(tr, va, big)),
                  "test_predictions": out_frame(te, pt, base_te)}
    res.seconds = time.time() - t0
    progress(1.0, "Done")
    return res


def train_baseline(db_path: Path | None = None, cfg: TotalsConfig | None = None, progress: Progress = _noop,
                   save: bool = True) -> tuple[str | None, TotalsResult]:
    cfg = cfg or TotalsConfig()
    progress(0.0, "Loading games (read-only)")
    tg_all = load_team_games(db_path)
    tg, excl = eligible_games(tg_all, load_final_fixtures(db_path))
    seasons = complete_seasons(tg, cfg)
    progress(0.05, "Building totals features")
    frame = build_totals_frame(tg, cfg)
    res = run_protocol(frame, seasons, cfg, progress=lambda x, m: progress(0.1 + 0.85 * x, m))
    res.data.update({"stored_games": int(tg_all["game_id"].nunique()), "eligible_games": int(tg["game_id"].nunique()),
                     "excluded_games": int(len(excl)),
                     "exclusion_reasons": excl["reason"].value_counts().to_dict() if len(excl) else {},
                     "complete_seasons": seasons,
                     "first_date": str(tg["game_date"].min()), "last_date": str(tg["game_date"].max())})
    version = None
    if save:
        from nba_edge.totals import registry
        meta = {"kind": "research_baseline", "model": TotalsModel.kind, "feature_version": FEATURE_VERSION,
                "features": res.model.features, "n_features": len(res.model.features), "config": cfg.to_dict(),
                "split": res.split, "alphas": res.alphas, "alpha_search": res.alpha_search, "data": res.data,
                "validation_metrics": res.validation, "test_metrics": res.test,
                "residual_quantiles": res.residual_quantiles,
                "coefficients": {"total": res.model.coefficients("total"),
                                 "margin": res.model.coefficients("margin")},
                "training_seconds": round(res.seconds, 1)}
        version = registry.save_version(res.model, meta, {**res.frames, "exclusions": excl})
    return version, res
