"""Phase C - walk-forward model comparison, locked selection, single disclosed hold-out evaluation.

Protocol (fixed before any result was seen)
-------------------------------------------
* Walk-forward folds: for each SELECTION season s (default 2021-22, 2022-23, 2023-24, 2024-25) every candidate is
  fitted on all complete seasons before s and scores s. A WARM-UP season (2020-21) is scored the same way only to
  provide out-of-sample residuals for the first fold's intervals / probabilities.
* Linear learners pick their penalty inside each fold on the last training season (never on s). Tree learners use
  fixed a-priori settings. Ensembles are pre-specified equal-weight averages.
* Intervals and Over/Under distributions for season s use the same model's out-of-sample residuals from the
  previous season only.
* Selection rule (per target: total and margin), applied to pooled walk-forward MAE:
      reference = ridge_base (the Phase B model)
      best      = candidate (total/margin mode) with the lowest pooled MAE
      adopt best only if its paired block-bootstrap 95% CI of the MAE difference vs the reference lies entirely
      below 0; otherwise keep the reference (simpler model wins ties).
  Home and away points are derived from the selected total and margin components.
* The selection is written to ``selection.json`` (with a hash of the walk-forward predictions) BEFORE the
  hold-out is touched. ``evaluate_holdout`` refuses to run without that file.
* Hold-out = 2025-26. DISCLOSURE: this season was already examined in Phase B (ridge_base results were seen), so
  it is not an untouched test set; it was not used for any Phase C selection decision.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.totals import evaluation as ev
from nba_edge.totals.baselines import compute_baselines
from nba_edge.totals.config import TotalsConfig, models_dir
from nba_edge.totals.estimators import AverageEstimator, TotalsEstimator, available_learners
from nba_edge.totals.features import feature_set
from nba_edge.totals.probability import (TotalDistribution, binary_scores, pit_summary, reliability, required_gap,
                                         round_half)
from nba_edge.totals.stats import paired_abs_error_difference

Progress = Callable[[str], None]
METHOD_VERSION = "tc-1.0"
SELECTION_SEASONS = ("2021-22", "2022-23", "2023-24", "2024-25")
WARMUP_SEASON = "2020-21"
HOLDOUT_SEASON = "2025-26"
REFERENCE = "ridge_base"
BASELINES = ("historical_average", "last_season_average", "league_recent", "pace_ratings")
ENSEMBLES = {"avg_ridge_hgb_full": ("ridge_full", "hgb_full"), "avg_ridge_xgb_full": ("ridge_full", "xgb_full")}
PRED = ("pred_total", "pred_margin", "pred_home_pts", "pred_away_pts")
THRESHOLD_OFFSETS = (-10, -5, -2.5, 0, 2.5, 5, 10)


def candidate_specs() -> dict[str, dict]:
    learners = available_learners()
    specs = {
        "ridge_base": {"features": "base", "learner": "ridge", "mode": "total_margin"},
        "ridge_full": {"features": "full", "learner": "ridge", "mode": "total_margin"},
        "ridge_core": {"features": "core", "learner": "ridge", "mode": "total_margin"},
        "enet_full": {"features": "full", "learner": "enet", "mode": "total_margin"},
        "hgb_full": {"features": "full", "learner": "hgb", "mode": "total_margin"},
        "hgb_core": {"features": "core", "learner": "hgb", "mode": "total_margin"},
        "rf_full": {"features": "full", "learner": "rf", "mode": "total_margin"},
        "xgb_full": {"features": "full", "learner": "xgb", "mode": "total_margin"},
        "ridge_full_home_away": {"features": "full", "learner": "ridge", "mode": "home_away"},
    }
    return {k: v for k, v in specs.items() if v["learner"] in learners}


def build_estimator(name: str, spec: dict, cfg: TotalsConfig) -> TotalsEstimator:
    feats = feature_set(spec["features"], cfg)
    targets = ("total", "margin") if spec["mode"] == "total_margin" else ("home_pts", "away_pts")
    return TotalsEstimator(name, feats, {t: spec["learner"] for t in targets}, spec["mode"])


# ---------------------------------------------------------------- walk-forward

def _fold_frames(frame, seasons, s):
    fit = frame[frame["season"].isin([x for x in seasons if x < s])]
    return fit, frame[frame["season"] == s]


def walk_forward(frame: pd.DataFrame, seasons: list[str], cfg: TotalsConfig, score_seasons: list[str],
                 specs: dict[str, dict] | None = None, progress: Progress = print,
                 winner_reference: pd.DataFrame | None = None) -> pd.DataFrame:
    """Long frame: one row per (season, game, model) with predictions and actuals; out-of-sample only."""
    specs = specs or candidate_specs()
    big = max(cfg.league_windows)
    rows = []
    for s in score_seasons:
        fit, score = _fold_frames(frame, seasons, s)
        if fit.empty or score.empty:
            raise ValueError(f"fold {s}: empty fit or score rows")
        assert fit["season"].max() < s, "walk-forward leak"
        base = score[["game_id", "game_date", "season", "home_pts", "away_pts", "total", "margin"]].reset_index(drop=True)
        fold_preds = {}
        for name, spec in specs.items():
            t0 = time.time()
            est = build_estimator(name, spec, cfg).fit(fit)
            fold_preds[name] = est.predict(score).reset_index(drop=True)
            progress(f"  fold {s}: {name:22s} fitted on {fit['season'].min()}..{fit['season'].max()} "
                     f"({len(fit):,} games) in {time.time() - t0:5.1f}s; alphas {est.alphas}")
        for name, (a, b) in ENSEMBLES.items():
            if a in fold_preds and b in fold_preds:
                fold_preds[name] = (fold_preds[a] + fold_preds[b]) / 2
        for name, p in compute_baselines(fit, score, big).items():
            fold_preds[name] = p.reset_index(drop=True)
        if winner_reference is not None and len(winner_reference):
            w = base[["game_id"]].merge(winner_reference, on="game_id", how="left")
            if w["pred_home_pts"].notna().all():
                fold_preds["winner_model_backtest"] = pd.DataFrame({
                    "pred_total": w["pred_home_pts"] + w["pred_away_pts"],
                    "pred_margin": w["pred_home_pts"] - w["pred_away_pts"],
                    "pred_home_pts": w["pred_home_pts"], "pred_away_pts": w["pred_away_pts"]})
        for name, p in fold_preds.items():
            rows.append(pd.concat([base, p[list(PRED)]], axis=1).assign(model=name))
    return pd.concat(rows, ignore_index=True)


def winner_backtest_reference() -> pd.DataFrame:
    """Out-of-sample home/away projections from the latest saved winner-model backtest (read-only)."""
    try:
        from nba_edge.ml.backtest import list_backtests, load_backtest
        for path in sorted(list_backtests(), reverse=True):
            bt = load_backtest(path)
            p = bt.get("predictions")
            if p is not None and len(p) and "pred_home_pts" in p:
                p = pd.DataFrame(p)
                p["game_id"] = p["game_id"].astype(str).str.zfill(10)
                out = p[["game_id", "pred_home_pts", "pred_away_pts"]].copy()
                out.attrs["source"] = path.name
                out.attrs["lineup_features"] = bool((bt.get("config") or {}).get("lineup_features"))
                return out
    except Exception:
        pass
    return pd.DataFrame(columns=["game_id", "pred_home_pts", "pred_away_pts"])


# ---------------------------------------------------------------- metrics

def _residual_q(df, target):
    col = "total" if target == "total" else target
    return ev.residual_quantiles(df[col], df[f"pred_{target}" if target != "total" else "pred_total"])


def model_metrics(wf: pd.DataFrame, score_seasons: list[str], level: float) -> dict:
    """Pooled and per-fold metrics; interval coverage uses the previous season's residuals of the same model."""
    out = {}
    order = sorted(wf["season"].unique())
    for name, d in wf.groupby("model"):
        sc = d[d["season"].isin(score_seasons)]
        if sc.empty:
            continue
        m = ev.full_metrics(sc, sc)
        m["per_season"] = {s: ev.full_metrics(g, g) for s, g in sc.groupby("season")}
        cov_t, cov_m, n_cov = [], [], 0
        for s, g in sc.groupby("season"):
            prev = order[order.index(s) - 1] if order.index(s) > 0 else None
            pg = d[d["season"] == prev] if prev else pd.DataFrame()
            if len(pg) < 30:
                continue
            qt = ev.residual_quantiles(pg["total"], pg["pred_total"])
            qm = ev.residual_quantiles(pg["margin"], pg["pred_margin"])
            cov_t.append(ev.coverage(g["total"], g["pred_total"], qt, level) * len(g))
            cov_m.append(ev.coverage(g["margin"], g["pred_margin"], qm, level) * len(g))
            n_cov += len(g)
        if n_cov:
            m["interval_coverage"] = {"total": sum(cov_t) / n_cov, "margin": sum(cov_m) / n_cov, "level": level,
                                      "games": n_cov}
        mon = pd.to_datetime(sc["game_date"]).dt.month
        m["by_month"] = {int(k): ev.total_metrics(g["total"], g["pred_total"]) for k, g in sc.groupby(mon)}
        out[name] = m
    return out


def paired_tests(wf: pd.DataFrame, score_seasons: list[str], against: list[str], targets=("total", "margin", "home_pts",
                                                                                           "away_pts")) -> dict:
    sc = wf[wf["season"].isin(score_seasons)]
    piv = {t: sc.pivot_table(index=["game_id", "game_date"], columns="model",
                             values=f"pred_{t}" if t != "total" else "pred_total") for t in targets}
    act = sc.drop_duplicates("game_id").set_index("game_id")
    out = {}
    for ref in against:
        for model in piv["total"].columns:
            if model == ref:
                continue
            res = {}
            for t in targets:
                p = piv[t][[model, ref]].dropna()
                if p.empty:
                    continue
                y = act.loc[p.index.get_level_values("game_id"), t if t != "total" else "total"].to_numpy()
                res[t] = paired_abs_error_difference(y, p[model], p[ref], p.index.get_level_values("game_date"))
            out[f"{model}__vs__{ref}"] = res
    return out


def select(metrics: dict, tests: dict, specs: dict) -> dict:
    eligible = [n for n in metrics if (n in specs and specs[n]["mode"] == "total_margin") or n in ENSEMBLES]
    choice = {}
    for target, key in (("total", "total_mae"), ("margin", "margin_mae")):
        best = min(eligible, key=lambda n: metrics[n][key])
        decision = {"best_by_pooled_mae": best, "best_mae": metrics[best][key],
                    "reference_mae": metrics[REFERENCE][key]}
        if best == REFERENCE:
            decision.update(selected=REFERENCE, reason="reference has the lowest pooled MAE")
        else:
            t = tests[f"{best}__vs__{REFERENCE}"][target]
            decision["paired_vs_reference"] = t
            if t["ci_high"] < 0:
                decision.update(selected=best, reason="improvement over the reference is significant "
                                                      "(95% block-bootstrap CI below 0)")
            else:
                decision.update(selected=REFERENCE, reason="improvement over the reference is not significant; "
                                                           "simpler reference kept")
        choice[target] = decision
    return choice


# ---------------------------------------------------------------- Over / Under calibration (no bookmaker lines)

def over_under_study(wf: pd.DataFrame, model: str, seasons: list[str]) -> dict:
    d = wf[wf["model"] == model]
    order = sorted(d["season"].unique())
    res = {"method": {}, "note": "Thresholds are placed relative to the projection or at the recent league average; "
                                 "they are NOT bookmaker lines. No historical bookmaker totals are stored, so "
                                 "Over/Under profitability cannot be evaluated."}
    for method in ("empirical", "normal"):
        pits, ev_p, ev_y, ev_off, ref_p, ref_y, sds = [], [], [], [], [], [], []
        for s in seasons:
            prev = order[order.index(s) - 1]
            pg, g = d[d["season"] == prev], d[d["season"] == s]
            dist = TotalDistribution(pg["total"] - pg["pred_total"], method)
            sds.append(dist.sd)
            pits.append(dist.pit(g["total"], g["pred_total"]))
            for k in THRESHOLD_OFFSETS:
                line = round_half(g["pred_total"] + k)
                ev_p.append(dist.over_under(g["pred_total"].to_numpy(), line)["over"])
                ev_y.append((g["total"].to_numpy() > line).astype(float))
                ev_off.append(np.full(len(g), k, float))
            if "league_recent_line" in g:
                line = round_half(g["league_recent_line"])
                ref_p.append(dist.over_under(g["pred_total"].to_numpy(), line)["over"])
                ref_y.append((g["total"].to_numpy() > line).astype(float))
        p, y, off = np.concatenate(ev_p), np.concatenate(ev_y), np.concatenate(ev_off)
        block = {"pit": pit_summary(np.concatenate(pits)),
                 "threshold_events": binary_scores(p, y),
                 "threshold_events_by_offset": {str(k): binary_scores(p[off == k], y[off == k])
                                                for k in THRESHOLD_OFFSETS},
                 "threshold_reliability": reliability(p, y),
                 "residual_sd_by_season": dict(zip(seasons, map(float, sds)))}
        if ref_p:
            rp, ry = np.concatenate(ref_p), np.concatenate(ref_y)
            block["league_average_threshold"] = {**binary_scores(rp, ry), "reliability": reliability(rp, ry),
                                                 "share_p_over_55_or_more": float(np.mean(rp >= 0.55)),
                                                 "share_p_under_55_or_more": float(np.mean(rp <= 0.45))}
        res["method"][method] = block
    sd = float(np.mean(list(res["method"]["normal"]["residual_sd_by_season"].values())))
    res["required_gap_points"] = {"residual_sd": sd, **required_gap(sd)}
    return res


# ---------------------------------------------------------------- composite (locked) model

class CompositeEstimator:
    """Total from one estimator, margin from another (both total/margin mode); home/away derived."""

    def __init__(self, total_est, margin_est):
        self.total_est, self.margin_est = total_est, margin_est
        self.name = total_est.name if total_est is margin_est else f"{total_est.name}+{margin_est.name}"

    def fit(self, frame):
        self.total_est.fit(frame)
        if self.margin_est is not self.total_est:
            self.margin_est.fit(frame)
        return self

    def predict(self, frame):
        t = self.total_est.predict(frame)["pred_total"].to_numpy()
        m = self.margin_est.predict(frame)["pred_margin"].to_numpy()
        return pd.DataFrame({"pred_total": t, "pred_margin": m, "pred_home_pts": (t + m) / 2,
                             "pred_away_pts": (t - m) / 2}, index=frame.index)

    def describe(self):
        return {"total": self.total_est.describe(), "margin": self.margin_est.describe()}


def make_selected(name: str, specs: dict, cfg: TotalsConfig):
    if name in ENSEMBLES:
        return AverageEstimator(name, [build_estimator(m, specs[m], cfg) for m in ENSEMBLES[name]])
    return build_estimator(name, specs[name], cfg)


def composite_walk_forward(wf: pd.DataFrame, total_name: str, margin_name: str) -> pd.DataFrame:
    t = wf[wf["model"] == total_name].set_index(["season", "game_id"])
    m = wf[wf["model"] == margin_name].set_index(["season", "game_id"])
    out = t.copy()
    out["pred_margin"] = m.loc[t.index, "pred_margin"]
    out["pred_home_pts"] = (out["pred_total"] + out["pred_margin"]) / 2
    out["pred_away_pts"] = (out["pred_total"] - out["pred_margin"]) / 2
    return out.reset_index().assign(model="selected")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_selection(frame: pd.DataFrame, seasons: list[str], cfg: TotalsConfig, out_dir: Path,
                  progress: Progress = print, selection_seasons=SELECTION_SEASONS, warmup=WARMUP_SEASON,
                  specs: dict | None = None, holdout: str = HOLDOUT_SEASON) -> dict:
    """Walk-forward on the selection folds, apply the pre-registered rule and LOCK the choice to disk."""
    specs = specs or candidate_specs()
    if holdout in selection_seasons or holdout == warmup or any(s >= holdout for s in [warmup, *selection_seasons]):
        raise ValueError("selection folds must all precede the hold-out season")
    out_dir.mkdir(parents=True, exist_ok=False)
    winner = winner_backtest_reference()
    folds = [warmup, *selection_seasons]
    frame = frame.assign(league_recent_line=frame[f"lg_total_l{max(cfg.league_windows)}"])
    wf = walk_forward(frame, seasons, cfg, folds, specs, progress, winner)
    wf = wf.merge(frame[["game_id", "league_recent_line"]], on="game_id", how="left")
    metrics = model_metrics(wf, list(selection_seasons), cfg.interval_level)
    against = [REFERENCE, "league_recent", "pace_ratings"] + (["winner_model_backtest"]
                                                               if "winner_model_backtest" in metrics else [])
    tests = paired_tests(wf, list(selection_seasons), against)
    choice = select(metrics, tests, specs)
    comp = composite_walk_forward(wf, choice["total"]["selected"], choice["margin"]["selected"])
    wf_all = pd.concat([wf, comp], ignore_index=True)
    sel_metrics = model_metrics(wf_all[wf_all["model"] == "selected"], list(selection_seasons), cfg.interval_level)
    tests_sel = paired_tests(wf_all, list(selection_seasons), ["selected"])
    ou = over_under_study(wf_all, "selected", list(selection_seasons))
    wf_path = out_dir / "walkforward_predictions.csv"
    wf_all.to_csv(wf_path, index=False)
    selection = {
        "method_version": METHOD_VERSION, "locked_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "selection_seasons": list(selection_seasons), "warmup_season": warmup, "holdout_season": holdout,
        "rule": __doc__.split("Selection rule")[1].split("* The selection")[0].strip(),
        "choice": choice, "candidates": specs, "ensembles": ENSEMBLES,
        "walkforward_predictions_sha256": _sha(wf_path),
        "winner_reference": {"source": winner.attrs.get("source"), "lineup_features": winner.attrs.get("lineup_features"),
                             "note": "winner backtest lineup features are built from who actually played (not a "
                                     "timestamped pre-game report); its margin numbers are therefore optimistic"}}
    (out_dir / "selection.json").write_text(json.dumps(_clean(selection), indent=2), encoding="utf-8")
    report = {"metrics": metrics, "selected_metrics": sel_metrics.get("selected"), "paired_tests": tests,
              "paired_tests_vs_selected": tests_sel, "over_under": ou}
    (out_dir / "walkforward_metrics.json").write_text(json.dumps(_clean(report), indent=2), encoding="utf-8")
    return {"selection": selection, **report, "walkforward": wf_all}


def evaluate_holdout(frame: pd.DataFrame, seasons: list[str], cfg: TotalsConfig, out_dir: Path,
                     progress: Progress = print) -> dict:
    """Score the hold-out season ONCE with the locked selection (refit on every complete season before it)."""
    lock = out_dir / "selection.json"
    if not lock.exists():
        raise RuntimeError("selection.json missing: lock the model selection before evaluating the hold-out")
    if (out_dir / "holdout_metrics.json").exists():
        raise RuntimeError("hold-out already evaluated for this selection; it is scored only once")
    sel = json.loads(lock.read_text(encoding="utf-8"))
    hold = sel["holdout_season"]
    specs = sel["candidates"]
    t_name, m_name = sel["choice"]["total"]["selected"], sel["choice"]["margin"]["selected"]
    t_est = make_selected(t_name, specs, cfg)
    m_est = t_est if m_name == t_name else make_selected(m_name, specs, cfg)
    model = CompositeEstimator(t_est, m_est)
    fit, score = _fold_frames(frame, seasons, hold)
    progress(f"  hold-out {hold}: fitting locked model {model.name} on {fit['season'].min()}..{fit['season'].max()}")
    model.fit(fit)
    p = model.predict(score)
    big = max(cfg.league_windows)
    base = score[["game_id", "game_date", "season", "home_pts", "away_pts", "total", "margin"]].reset_index(drop=True)
    preds = {"selected": p.reset_index(drop=True)}
    ref = build_estimator(REFERENCE, specs[REFERENCE], cfg).fit(fit) if REFERENCE not in (t_name, m_name) else None
    if ref is not None:
        preds[REFERENCE] = ref.predict(score).reset_index(drop=True)
    for n, b in compute_baselines(fit, score, big).items():
        preds[n] = b.reset_index(drop=True)
    winner = winner_backtest_reference()
    if len(winner):
        w = base[["game_id"]].merge(winner, on="game_id", how="left")
        if w["pred_home_pts"].notna().all():
            preds["winner_model_backtest"] = pd.DataFrame({
                "pred_total": w["pred_home_pts"] + w["pred_away_pts"], "pred_margin": w["pred_home_pts"] - w["pred_away_pts"],
                "pred_home_pts": w["pred_home_pts"], "pred_away_pts": w["pred_away_pts"]})
    hf = pd.concat([pd.concat([base, v[list(PRED)]], axis=1).assign(model=k) for k, v in preds.items()],
                   ignore_index=True)
    metrics = {k: ev.full_metrics(g, g) for k, g in hf.groupby("model")}
    # intervals / probabilities from the locked model's out-of-sample residuals on the last selection season
    wf = pd.read_csv(out_dir / "walkforward_predictions.csv", dtype={"game_id": str})
    prev = wf[(wf["model"] == "selected") & (wf["season"] == sel["selection_seasons"][-1])]
    qt = ev.residual_quantiles(prev["total"], prev["pred_total"])
    qm = ev.residual_quantiles(prev["margin"], prev["pred_margin"])
    sp = hf[hf["model"] == "selected"]
    metrics["selected"]["interval_coverage"] = {
        "total": ev.coverage(sp["total"], sp["pred_total"], qt, cfg.interval_level),
        "margin": ev.coverage(sp["margin"], sp["pred_margin"], qm, cfg.interval_level), "level": cfg.interval_level,
        "residual_source": f"locked model, out-of-sample season {sel['selection_seasons'][-1]}"}
    mon = pd.to_datetime(sp["game_date"]).dt.month
    metrics["selected"]["by_month"] = {int(k): ev.total_metrics(g["total"], g["pred_total"]) for k, g in sp.groupby(mon)}
    dist = TotalDistribution(prev["total"] - prev["pred_total"], "empirical")
    metrics["selected"]["pit"] = pit_summary(dist.pit(sp["total"], sp["pred_total"]))
    tests = paired_tests(hf.assign(season=hold), [hold], ["selected"])
    out = {"holdout_season": hold, "evaluated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
           "disclosure": f"{hold} was already examined in Phase B (ridge_base results were seen). It was not used for "
                         "any Phase C selection decision, but it is not an untouched test set.",
           "locked_selection_sha256": _sha(lock), "model": model.describe(), "metrics": metrics,
           "paired_tests_vs_selected": tests}
    (out_dir / "holdout_metrics.json").write_text(json.dumps(_clean(out), indent=2), encoding="utf-8")
    hf.to_csv(out_dir / "holdout_predictions.csv", index=False)
    return {**out, "model_object": model, "predictions": hf}


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item"):
        o = o.item()
    if isinstance(o, float) and o != o:
        return None
    return o


def study_dir() -> Path:
    return models_dir() / f"phase_c_{datetime.now():%Y%m%d-%H%M%S}"
