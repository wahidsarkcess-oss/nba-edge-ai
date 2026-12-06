"""Controlled model improvement: market-model registry, champion/challenger gate, retrain rules, degradation.

Rules (fixed in advance - never tuned after seeing a result):
  * Retrain only when enough new information exists: >= ``min_new_games`` completed games since the
    champion's data cut-off, or a newly completed season.
  * A challenger is promoted only if, on IDENTICAL out-of-sample walk-forward games, it
      - has at least ``min_games`` scored games,
      - lowers moneyline log loss, with a paired-bootstrap probability >= ``min_prob_better`` that it is better,
      - is not worse by more than ``max_fold_regression`` log loss in any single season,
      - keeps calibration error (ECE) <= max(champion ECE + ``ece_tolerance``, ``ece_ceiling``),
      - does not worsen margin or total MAE by more than ``max_mae_regression`` points.
  * Live degradation is reported (z-test of live Brier against the reference) but never changes a model by
    itself: a handful of wrong predictions is noise, not a reason to modify parameters.
  * Every version is kept; promotion and rollback only move the champion pointer.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from nba_edge.ml import config as mlconfig


def market_models_dir() -> Path:
    override = os.environ.get("NBA_EDGE_MARKET_MODELS_DIR")
    return Path(override) if override else mlconfig.ARTIFACTS_DIR / "market_models"


# ------------------------------------------------------------------ registry

def _reg_path() -> Path:
    return market_models_dir() / "registry.json"


def load_registry() -> dict:
    p = _reg_path()
    if not p.exists():
        return {"champion": None, "versions": [], "history": []}
    return json.loads(p.read_text(encoding="utf-8"))


def _save_registry(reg: dict) -> None:
    market_models_dir().mkdir(parents=True, exist_ok=True)
    tmp = _reg_path().with_suffix(".tmp")
    tmp.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    tmp.replace(_reg_path())


def save_market_version(result: dict, evaluation: dict | None = None) -> str:
    """Persist a production fit from ``market_models.run_production``. Never changes the champion."""
    reg = load_registry()
    n = len(reg["versions"]) + 1
    version = f"m{n:03d}_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    d = market_models_dir() / version
    d.mkdir(parents=True, exist_ok=False)
    joblib.dump({"models": result["models"], "combiner": result["combiner_obj"],
                 "feature_columns": result["feature_columns"], "rating_params": result["rating_params"],
                 "config": result["config"]}, d / "bundle.joblib")
    meta = {k: result[k] for k in ("engine", "kind", "seasons", "config", "rating_params", "feature_columns",
                                   "combiner", "data_through")}
    meta.update(version=version, created_at=datetime.now(UTC).isoformat(timespec="seconds"),
                evaluation=evaluation)
    (d / "metadata.json").write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")
    result["validation_predictions"].to_csv(d / "validation_predictions.csv", index=False)
    reg["versions"].append(version)
    _save_registry(reg)
    return version


MARKETS = ("moneyline", "spread", "total")


def market_champion(market: str, reg: dict | None = None) -> str | None:
    """Version that serves ``market``: its own per-market champion, else the overall champion, else None
    (None = the market stays with the legacy production model, which this registry never touches)."""
    if market not in MARKETS:
        raise ValueError(f"unknown market {market}")
    reg = reg or load_registry()
    return (reg.get("market_champions") or {}).get(market) or reg.get("champion")


def load_market_bundle(version: str | None = None, market: str | None = None) -> tuple[dict | None, dict | None]:
    version = version or (market_champion(market) if market else load_registry()["champion"])
    if not version:
        return None, None
    d = market_models_dir() / version
    if not (d / "bundle.joblib").exists():
        return None, None
    return joblib.load(d / "bundle.joblib"), json.loads((d / "metadata.json").read_text(encoding="utf-8"))


def set_champion(version: str, reason: str) -> dict:
    reg = load_registry()
    if version not in reg["versions"]:
        raise ValueError(f"unknown market model version {version}")
    reg["history"].append({"at": datetime.now(UTC).isoformat(timespec="seconds"), "from": reg["champion"],
                           "to": version, "reason": reason})
    reg["champion"] = version
    _save_registry(reg)
    return reg


def rollback(reason: str = "manual rollback") -> dict:
    reg = load_registry()
    stack: list[str] = []                         # overall promotions push, rollbacks pop
    for h in reg["history"]:
        if h.get("market"):
            continue
        if h.get("rollback"):
            if stack:
                stack.pop()
        else:
            stack.append(h["to"])
    if len(stack) < 2 or stack[-1] != reg["champion"]:
        raise ValueError("no previous champion to roll back to")
    prev = stack[-2]
    reg["history"].append({"at": datetime.now(UTC).isoformat(timespec="seconds"), "from": reg["champion"],
                           "to": prev, "rollback": True, "reason": reason})
    reg["champion"] = prev
    _save_registry(reg)
    return reg


def set_market_champion(market: str, version: str, reason: str) -> dict:
    """Point ONE market at ``version``. Other markets keep whatever serves them now (overall champion or legacy).

    Only the pointer moves; the overall champion and every other market's pointer are left untouched."""
    if market not in MARKETS:
        raise ValueError(f"unknown market {market}")
    reg = load_registry()
    if version not in reg["versions"]:
        raise ValueError(f"unknown market model version {version}")
    mc = dict(reg.get("market_champions") or {})
    reg["history"].append({"at": datetime.now(UTC).isoformat(timespec="seconds"), "market": market,
                           "from": mc.get(market), "to": version, "reason": reason})
    mc[market] = version
    reg["market_champions"] = mc
    _save_registry(reg)
    return reg


def _market_stack(reg: dict, market: str) -> list[str]:
    stack: list[str] = []
    for h in reg["history"]:
        if h.get("market") != market:
            continue
        if h.get("rollback"):
            if stack:
                stack.pop()
        else:
            stack.append(h["to"])
    return stack


def rollback_market(market: str, reason: str = "manual rollback") -> dict:
    """Undo the latest promotion of ``market``: back to its previous per-market champion, or to none (the market
    then falls back to the overall champion / legacy model)."""
    reg = load_registry()
    mc = dict(reg.get("market_champions") or {})
    if not mc.get(market):
        raise ValueError(f"market {market} has no per-market champion to roll back")
    stack = _market_stack(reg, market)            # promotions push, rollbacks pop: repeated rollbacks walk back
    stack.pop()
    prev = stack[-1] if stack else None
    reg["history"].append({"at": datetime.now(UTC).isoformat(timespec="seconds"), "market": market,
                           "from": mc[market], "to": prev, "rollback": True, "reason": reason})
    if prev:
        mc[market] = prev
    else:
        mc.pop(market)
    reg["market_champions"] = mc
    _save_registry(reg)
    return reg


# ------------------------------------------------------------------ retrain rule

@dataclass(frozen=True)
class RetrainRules:
    min_new_games: int = 400       # ~ one third of a season


def retrain_due(team_games_last_date: str, completed_games_since: int, champion_meta: dict | None,
                newly_completed_season: bool, rules: RetrainRules | None = None) -> dict:
    rules = rules or RetrainRules()
    if champion_meta is None:
        return {"due": True, "reason": "no champion market model yet"}
    if newly_completed_season:
        return {"due": True, "reason": "a season has completed since the champion was trained"}
    if completed_games_since >= rules.min_new_games:
        return {"due": True, "reason": f"{completed_games_since} new completed games (>= {rules.min_new_games})"}
    return {"due": False, "reason": f"only {completed_games_since} new completed games since "
                                    f"{champion_meta.get('data_through')} (need {rules.min_new_games}); "
                                    "retraining on less data is not justified"}


# ------------------------------------------------------------------ acceptance gate

@dataclass(frozen=True)
class AcceptanceCriteria:
    min_games: int = 2000
    min_prob_better: float = 0.90
    max_fold_regression: float = 0.010
    ece_tolerance: float = 0.005
    ece_ceiling: float = 0.030
    max_mae_regression: float = 0.10

    def to_dict(self) -> dict:
        return asdict(self)


def _ll(y, p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _ece(y, p, bins=10):
    df = pd.DataFrame({"y": y, "p": p, "b": pd.cut(p, np.linspace(0, 1, bins + 1), include_lowest=True)})
    g = df.groupby("b", observed=True).agg(n=("y", "size"), o=("y", "mean"), e=("p", "mean"))
    return float((g["n"] * (g["o"] - g["e"]).abs()).sum() / max(g["n"].sum(), 1))


def evaluate_challenger(df: pd.DataFrame, champion: str, challenger: str,
                        criteria: AcceptanceCriteria | None = None, n_boot: int = 2000, seed: int = 0) -> dict:
    """``df``: one row per out-of-sample game with columns home_win, fold, margin, total and, for each
    model name X, p_X, margin_X, total_X (the walk-forward prediction frame)."""
    c = criteria or AcceptanceCriteria()
    y = df["home_win"].astype(float).to_numpy()
    d = _ll(y, df[f"p_{challenger}"]) - _ll(y, df[f"p_{champion}"])
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    folds = {str(f): float((_ll(g["home_win"].to_numpy(float), g[f"p_{challenger}"])
                            - _ll(g["home_win"].to_numpy(float), g[f"p_{champion}"])).mean())
             for f, g in df.groupby("fold")}
    ece_new, ece_old = _ece(y, df[f"p_{challenger}"].to_numpy()), _ece(y, df[f"p_{champion}"].to_numpy())
    mae = {t: {"challenger": float(np.mean(np.abs(df[t] - df[f"{t}_{challenger}"]))),
               "champion": float(np.mean(np.abs(df[t] - df[f"{t}_{champion}"])))} for t in ("margin", "total")}
    checks = {
        "enough_games": len(df) >= c.min_games,
        "log_loss_better": float(d.mean()) < 0 and float(np.mean(boots < 0)) >= c.min_prob_better,
        "no_season_regression": max(folds.values()) <= c.max_fold_regression,
        "calibration_ok": ece_new <= max(ece_old + c.ece_tolerance, c.ece_ceiling),
        "margin_mae_ok": mae["margin"]["challenger"] <= mae["margin"]["champion"] + c.max_mae_regression,
        "total_mae_ok": mae["total"]["challenger"] <= mae["total"]["champion"] + c.max_mae_regression,
    }
    return {"champion": champion, "challenger": challenger, "promote": all(checks.values()), "checks": checks,
            "n_games": int(len(df)), "log_loss_diff": float(d.mean()), "prob_better": float(np.mean(boots < 0)),
            "ci": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))], "per_fold": folds,
            "ece": {"challenger": ece_new, "champion": ece_old}, "mae": mae, "criteria": c.to_dict()}


# ------------------------------------------------------------------ totals-only gate

@dataclass(frozen=True)
class TotalsAcceptanceCriteria:
    """Separate gate for promoting a model for the TOTAL market only. Mirrors the overall gate's structure
    (same sample size, same 0.90 bootstrap probability, per-season and calibration guards) with total-point
    error as the primary metric. Betting ROI / CLV are reported but never gate: ~100 priced games is noise."""
    min_games: int = 2000                   # identical walk-forward games
    min_prob_better: float = 0.90           # paired bootstrap P(total MAE lower)
    max_fold_regression: float = 0.10       # total MAE points, any single season
    max_rmse_regression: float = 0.0        # RMSE must not be worse
    max_abs_bias_increase: float = 0.25     # points
    max_ou_logloss_regression: float = 0.002  # Over/Under at the proxy line
    ece_tolerance: float = 0.005
    ece_ceiling: float = 0.030
    coverage_tolerance: float = 0.03        # |80 % interval coverage - 0.80|
    live_min_games: int = 100               # the saved artifact itself on unseen live games
    live_max_prob_worse: float = 0.90       # refuse if P(artifact's live total MAE is worse) >= this

    def to_dict(self) -> dict:
        return asdict(self)


def _boot(d: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)


def proxy_total_line(rt_exp_total) -> np.ndarray:
    """Market-like line for history without stored odds: rating expectation to the nearest .5 (never whole)."""
    tl = np.round(np.asarray(rt_exp_total, float) * 2) / 2
    return np.where(np.isclose(tl % 1, 0), tl + 0.5, tl)


def prior_fold_sigma(df: pd.DataFrame, model: str) -> pd.Series:
    """Per game: SD of ``model``'s total residuals in the PREVIOUS test season (already out-of-sample and in the
    past). The first season has no predecessor -> NaN. Same rule for every model, so the O/U comparison is fair."""
    folds = sorted(df["fold"].astype(str).unique())
    sd = {f: float(np.std(df.loc[df["fold"].astype(str) == f, "total"]
                          - df.loc[df["fold"].astype(str) == f, f"total_{model}"], ddof=1)) for f in folds}
    prev = {f: sd[folds[i - 1]] if i else np.nan for i, f in enumerate(folds)}
    return df["fold"].astype(str).map(prev).astype(float)


def totals_probability_block(df: pd.DataFrame, model: str) -> dict:
    """Over probability at the proxy line from N(pred, prior-fold sigma); Brier / log loss / ECE / coverage."""
    from scipy.stats import norm
    sig = prior_fold_sigma(df, model)
    ok = sig.notna().to_numpy()
    d, s = df[ok], sig[ok].to_numpy()
    line = proxy_total_line(d["rt_exp_total"])
    p = np.clip(1 - norm.cdf((line - d[f"total_{model}"].to_numpy()) / s), 1e-6, 1 - 1e-6)
    y = (d["total"].to_numpy() > line).astype(float)
    err = d["total"].to_numpy() - d[f"total_{model}"].to_numpy()
    return {"n": int(ok.sum()), "p": p, "y": y,
            "brier": float(np.mean((p - y) ** 2)), "log_loss": float(_ll(y, p).mean()), "ece": _ece(y, p),
            "side_accuracy": float(np.mean((p > 0.5) == (y == 1))),
            "coverage80": float(np.mean(np.abs(err) <= norm.ppf(0.9) * s))}


def evaluate_totals_challenger(df: pd.DataFrame, champion: str, challenger: str, live: pd.DataFrame | None = None,
                               criteria: TotalsAcceptanceCriteria | None = None, n_boot: int = 2000,
                               seed: int = 0) -> dict:
    """``df``: walk-forward frame (total, fold, rt_exp_total, total_<model>). ``live``: optional frame of unseen
    live games with total, total_champion, total_challenger for the saved artifact (columns named exactly so).
    Decides ONLY the total market; moneyline and spread are not inspected and cannot be changed by it."""
    c = criteria or TotalsAcceptanceCriteria()
    t = df["total"].to_numpy(float)
    e_new, e_old = df[f"total_{challenger}"].to_numpy(float) - t, df[f"total_{champion}"].to_numpy(float) - t
    d = np.abs(e_new) - np.abs(e_old)
    boots = _boot(d, n_boot, seed)
    folds = {str(f): float((np.abs(g[f"total_{challenger}"] - g["total"])
                            - np.abs(g[f"total_{champion}"] - g["total"])).mean()) for f, g in df.groupby("fold")}
    rmse = {"challenger": float(np.sqrt(np.mean(e_new ** 2))), "champion": float(np.sqrt(np.mean(e_old ** 2)))}
    bias = {"challenger": float(e_new.mean()), "champion": float(e_old.mean())}
    pn, po = totals_probability_block(df, challenger), totals_probability_block(df, champion)
    ou = {k: {"challenger": pn[k], "champion": po[k]}
          for k in ("n", "brier", "log_loss", "ece", "side_accuracy", "coverage80")}
    ll_b = _boot(_ll(pn["y"], pn["p"]) - _ll(po["y"], po["p"]), n_boot, seed)
    ou["log_loss_diff_ci"] = [float(np.quantile(ll_b, 0.025)), float(np.quantile(ll_b, 0.975))]
    live_res = None
    if live is not None and len(live):
        lt = live["total"].to_numpy(float)
        dl = np.abs(live["total_challenger"].to_numpy(float) - lt) - np.abs(live["total_champion"].to_numpy(float) - lt)
        lb = _boot(dl, n_boot, seed)
        live_res = {"n": int(len(live)), "mae_diff": float(dl.mean()), "prob_worse": float(np.mean(lb > 0)),
                    "ci": [float(np.quantile(lb, 0.025)), float(np.quantile(lb, 0.975))],
                    "mae": {"challenger": float(np.mean(np.abs(live["total_challenger"] - lt))),
                            "champion": float(np.mean(np.abs(live["total_champion"] - lt)))}}
    checks = {
        "enough_games": len(df) >= c.min_games,
        "total_mae_better": float(d.mean()) < 0 and float(np.mean(boots < 0)) >= c.min_prob_better,
        "no_season_regression": max(folds.values()) <= c.max_fold_regression,
        "rmse_not_worse": rmse["challenger"] <= rmse["champion"] + c.max_rmse_regression,
        "bias_ok": abs(bias["challenger"]) <= abs(bias["champion"]) + c.max_abs_bias_increase,
        "ou_log_loss_ok": pn["log_loss"] <= po["log_loss"] + c.max_ou_logloss_regression,
        "ou_calibration_ok": pn["ece"] <= max(po["ece"] + c.ece_tolerance, c.ece_ceiling),
        "interval_coverage_ok": abs(pn["coverage80"] - 0.80) <= c.coverage_tolerance,
        "live_not_worse": bool(live_res is not None and live_res["n"] >= c.live_min_games
                               and live_res["prob_worse"] < c.live_max_prob_worse),
    }
    return {"market": "total", "champion": champion, "challenger": challenger, "promote": all(checks.values()),
            "checks": checks, "n_games": int(len(df)), "mae_diff": float(d.mean()),
            "prob_better": float(np.mean(boots < 0)),
            "ci": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
            "mae": {"challenger": float(np.abs(e_new).mean()), "champion": float(np.abs(e_old).mean())},
            "rmse": rmse, "bias": bias, "per_fold_mae_diff": folds, "over_under_proxy": ou, "live": live_res,
            "criteria": c.to_dict()}


_CONFIG_IGNORED = ("n_jobs", "rating_params", "extra")   # do not change what the model is

# Options added to MarketConfig AFTER evidence files already existed. Evidence that predates an option ran the
# behaviour its default reproduces, so a missing key means exactly that default - and nothing else. Any key not
# listed here must be present and equal on both sides.
#   lineup_features (added 2026-12-06 08:15, after walkforward_20261206-081407): False = no same-game lineup
#   features, which is what every earlier run used.
_BACKFILLED_DEFAULTS = {"lineup_features": False}


def config_mismatch(version_config: dict, evidence_config: dict | None) -> list[str]:
    """Keys whose values differ between a saved version's config and the config the walk-forward evidence
    was produced with. Evidence for one configuration is not evidence for another, so promotion requires []."""
    if not evidence_config:
        return ["evidence has no recorded market configuration"]
    v = {**_BACKFILLED_DEFAULTS, **version_config}
    e = {**_BACKFILLED_DEFAULTS, **evidence_config}
    keys = (set(v) | set(e)) - set(_CONFIG_IGNORED)
    return sorted(k for k in keys if v.get(k) != e.get(k))


# ------------------------------------------------------------------ live degradation

def degradation_check(y, p, reference_brier: float, min_n: int = 100, z_alert: float = 2.5) -> dict:
    """Is live Brier significantly worse than the out-of-sample reference? Report only - never auto-acts."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    n = len(y)
    if n < min_n:
        return {"status": "insufficient", "n": int(n), "min_n": min_n,
                "message": f"{n} settled games; at least {min_n} are needed before judging degradation."}
    se = (p - y) ** 2
    live = float(se.mean())
    z = (live - reference_brier) / (se.std(ddof=1) / np.sqrt(n))
    status = "degraded" if z > z_alert else ("watch" if z > z_alert / 2 else "ok")
    return {"status": status, "n": int(n), "live_brier": live, "reference_brier": reference_brier, "z": float(z),
            "message": {"degraded": "Live Brier is significantly worse than the reference: review data and "
                                    "features before retraining (do not retrain on the noise).",
                        "watch": "Live Brier is somewhat worse than the reference; keep monitoring.",
                        "ok": "Live performance is consistent with the out-of-sample reference."}[status]}
