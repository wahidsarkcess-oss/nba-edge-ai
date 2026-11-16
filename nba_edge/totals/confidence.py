"""Prediction Confidence Layer for totals projections (read-only research analytics).

Confidence describes how much measurable evidence supports a projection. It is NOT a probability of a result, NOT a
guarantee of future performance and NOT a betting signal. Nothing is written, predicted, settled or fetched.

Evidence (all measured, none invented)
    A  uncertainty      MODEL-LEVEL information: the 80% interval width (empirical residual quantiles, identical for
                        every prediction of a version) compared with the unconditional spread of game totals in the
                        evaluation season (q90 - q10). It does not measure per-prediction uncertainty.
    B  historical       out-of-sample evaluation of the EXACT model version: its hold-out file, located and SHA256-
                        verified through the prediction's own ``distribution_json``. MAE, RMSE, bias, sample, season;
                        paired comparison with EVERY prespecified simple baseline (SIMPLE_BASELINES); the interval
                        METHOD's coverage one season ahead (from metadata).
    C  freshness        the results-freshness summary recorded with the prediction at prediction time.
    D  model evidence   prospective settled record of the same source and version, counting only results that were
                        AVAILABLE (settled) before the prediction was made - never tipoff time, never the prediction's
                        own game; prospective interval coverage once enough settled games exist.
    E  market           totals model: ONLY the decision-time evidence stored with the prediction (E3,
                        ``details_json['market']``) - later imports can never count. Winner engine: decision-time lines
                        restricted to evidence already stored when the prediction was made. Otherwise
                        "Market evidence unavailable."

Statistics (z = CONF_Z, default 1.96; clustered standard errors, clusters = NBA_EDGE_CONF_CLUSTER week|date,
default week, because games in the same period share the league scoring environment)
    clustered SE of a mean   sqrt(sum_g (sum_{i in g} (x_i - xbar))^2) / n * sqrt(G / (G - 1))
    better than baselines    intersection-union test: for EVERY simple baseline b, mean(|e_model| - |e_b|) + z * SE_cl < 0
                             (no multiplicity correction is needed for an intersection-union test). ridge_base and the
                             winner engine are fitted models, not simple baselines, and are not part of this claim.
    bias warning             only if |mean(e)| > z * SE_cl
    adequate evaluation      n >= (z * sd(|e|) / (eval_precision * MAE))^2          (95% CI of MAE within +/- 5%)
    adequate prospective     n >= (z * sd(|e|) / (prospective_precision * MAE))^2   (within +/- 10%)
    interval method          |coverage - level| <= z * sqrt(level * (1 - level) / n)
    prospective consistency  prospective MAE <= historical MAE + z * sd(|e|) / sqrt(n_prospective), judged from
                             min_check games; passing means NO LARGE DEGRADATION WAS DETECTED (low power for small ones)
Classification
    INSUFFICIENT DATA  no exact-version evaluation, evaluation sample below the derived minimum, evidence missing or
                       changed, freshness at prediction time not recorded or incomplete, interval missing
    LOW                any measured weakness: a simple baseline not beaten, interval method miscalibrated, interval no
                       narrower than the spread of all games, prospective error or coverage significantly off
    HIGH               no weakness AND stored decision-time market evidence AND an adequate, consistent prospective
                       record
    MEDIUM             otherwise; the explanation states which evidence is missing. Missing evidence never raises it.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.config import PROJECT_ROOT
from nba_edge.totals.data import connect_readonly, read_sql_ro

HIGH, MEDIUM, LOW, INSUFFICIENT = "HIGH", "MEDIUM", "LOW", "INSUFFICIENT DATA"
MARKET_UNAVAILABLE = "Market evidence unavailable."
SIMPLE_BASELINES = ("historical_average", "last_season_average", "league_recent", "pace_ratings")
NOT_SIMPLE = ("ridge_base", "winner_model_backtest")
HIGH_NOTE = "no large degradation detected so far; not a guarantee of future performance"


@dataclass(frozen=True)
class ConfidenceConfig:
    z: float = 1.96
    eval_precision: float = 0.05
    prospective_precision: float = 0.10
    min_check: int = 30
    cluster: str = "week"

    def __post_init__(self):
        if self.cluster not in ("week", "date"):
            raise ValueError("cluster must be 'week' or 'date'")

    @classmethod
    def from_env(cls) -> ConfidenceConfig:
        def num(name, default, cast=float):
            raw = os.environ.get(name)
            if raw is None:
                return default
            v = cast(raw)
            if not (math.isfinite(v) and v > 0):
                raise ValueError(f"{name} must be a positive number")
            return v
        return cls(num("NBA_EDGE_CONF_Z", 1.96), num("NBA_EDGE_CONF_EVAL_PRECISION", 0.05),
                   num("NBA_EDGE_CONF_PROSPECTIVE_PRECISION", 0.10), num("NBA_EDGE_CONF_MIN_CHECK", 30, int),
                   os.environ.get("NBA_EDGE_CONF_CLUSTER", "week"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _has(db_path, table: str) -> bool:
    with connect_readonly(db_path) as conn:
        return bool(conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone())


def clustered_se(x, groups) -> float:
    """Cluster-robust standard error of the mean of ``x`` (CR1 small-sample factor G / (G - 1))."""
    x = pd.Series(np.asarray(x, float))
    g = pd.Series(np.asarray(groups))
    sums = (x - x.mean()).groupby(g.values).sum()
    n_groups = len(sums)
    if n_groups < 2:
        return float("inf")
    return float(math.sqrt((sums ** 2).sum()) / len(x) * math.sqrt(n_groups / (n_groups - 1)))


def cluster_labels(dates, kind: str):
    d = pd.to_datetime(pd.Series(dates), errors="coerce")
    if d.isna().any():
        return None
    return d.dt.strftime("%Y-%m-%d").values if kind == "date" else d.dt.to_period("W").astype(str).values


# ---------------------------------------------------------------- B: exact-version out-of-sample evidence

def evaluation_evidence(distribution_json: str | None, cfg: ConfidenceConfig) -> tuple[dict | None, str | None]:
    """Hold-out evidence of the exact model that produced a totals prediction, or (None, reason)."""
    try:
        d = json.loads(distribution_json or "")
        src = Path(d["residual_source"])
        want = d["residual_sha256"]
    except (ValueError, KeyError, TypeError):
        return None, "model evaluation metadata missing from the prediction"
    src = src if src.is_absolute() else PROJECT_ROOT / src
    if not src.exists():
        return None, "model evaluation file not found"
    if _sha(src) != want:
        return None, "model evaluation file changed since the prediction (SHA256 mismatch)"
    try:
        meta = json.loads((src.parent / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, "model metadata missing"
    h = pd.read_csv(src, dtype={"game_id": str})
    if "model" not in h or (h["model"] == "selected").sum() == 0:
        return None, "hold-out file has no evaluated predictions of this model"
    sel = h[h["model"] == "selected"].set_index("game_id")
    err = sel["pred_total"] - sel["total"]
    abs_e = err.abs()
    n = int(len(sel))
    groups = cluster_labels(sel["game_date"], cfg.cluster) if "game_date" in sel else None
    bias = float(err.mean())
    ev = {"n": n, "season": ", ".join(sorted(sel["season"].astype(str).unique())) if "season" in sel else "",
          "kind": meta.get("kind"), "disclosure": meta.get("disclosure"), "mae": float(abs_e.mean()),
          "rmse": float(np.sqrt((err ** 2).mean())), "bias": bias, "sd_abs_error": float(abs_e.std(ddof=1)),
          "cluster": cfg.cluster, "clusters": int(len(set(groups))) if groups is not None else None,
          "bias_se": clustered_se(err, groups) if groups is not None else None, "baselines": {}}
    for b in SIMPLE_BASELINES:
        bb = h[h["model"] == b].set_index("game_id").reindex(sel.index)
        if bb["pred_total"].isna().any() or groups is None:
            ev["baselines"][b] = None                       # missing evidence: no superiority claim possible
            continue
        diff = abs_e - (bb["pred_total"] - bb["total"]).abs()
        ev["baselines"][b] = {"mae": float((bb["pred_total"] - bb["total"]).abs().mean()),
                              "mean_diff": float(diff.mean()), "se": clustered_se(diff, groups)}
    q = np.quantile(sel["total"], [0.1, 0.9])
    rq = np.quantile(err, [0.1, 0.9])
    cov = ((meta.get("holdout_metrics") or {}).get("selected") or {}).get("interval_coverage") or {}
    ev.update(unconditional_width=float(q[1] - q[0]), model_width=float(rq[1] - rq[0]),
              method_coverage=cov.get("total"), coverage_level=cov.get("level"),
              method_coverage_source=cov.get("residual_source"), evidence_file=str(src), evidence_sha256=want)
    ev["thresholds"] = derived_thresholds(ev, cfg)
    return ev, None


def derived_thresholds(ev: dict, cfg: ConfidenceConfig) -> dict:
    z, mae, sd = cfg.z, ev["mae"], ev["sd_abs_error"]
    t = {"z": z, "min_eval_games": math.ceil((z * sd / (cfg.eval_precision * mae)) ** 2),
         "min_prospective_games": math.ceil((z * sd / (cfg.prospective_precision * mae)) ** 2),
         "min_check": cfg.min_check, "eval_precision": cfg.eval_precision,
         "prospective_precision": cfg.prospective_precision, "cluster": cfg.cluster}
    if ev.get("coverage_level") and ev.get("n"):
        p = float(ev["coverage_level"])
        t["coverage_tolerance"] = z * math.sqrt(p * (1 - p) / ev["n"])
    return t


# ---------------------------------------------------------------- loading (read-only)

def load_predictions(db_path: Path | None = None) -> pd.DataFrame:
    frames = []
    if _has(db_path, "totals_predictions"):
        settled = _has(db_path, "totals_settlements")
        frames.append(read_sql_ro(
            "SELECT 'totals_model' AS source, p.prediction_id, p.game_id, p.game_date, p.tipoff_utc, "
            "p.away_team || ' @ ' || p.home_team AS matchup, p.model_version, p.created_at_utc AS created_raw, "
            "p.pred_total, p.total_lo, p.total_hi, p.interval_level, p.distribution_json, p.details_json, "
            + ("s.actual_total, s.settled_at_utc AS settled_raw" if settled else
               "NULL AS actual_total, NULL AS settled_raw") + " FROM totals_predictions p "
            + ("LEFT JOIN totals_settlements s ON s.prediction_id = p.prediction_id AND s.outcome = 'final'"
               if settled else ""), db_path=db_path))
    if _has(db_path, "predictions"):
        frames.append(read_sql_ro(
            "SELECT 'winner_engine' AS source, prediction_id, game_id, game_date, tipoff_utc, "
            "away_team || ' @ ' || home_team AS matchup, model_version, created_at AS created_raw, pred_total, "
            "total_lo, total_hi, interval_level, NULL AS distribution_json, details_json, CASE WHEN actual_home_pts "
            "IS NOT NULL AND actual_away_pts IS NOT NULL THEN actual_home_pts + actual_away_pts END AS actual_total, "
            "settled_at AS settled_raw FROM predictions WHERE game_id IS NOT NULL", db_path=db_path))
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    p = pd.concat(frames, ignore_index=True)
    for col, raw in (("created_ts", "created_raw"), ("settled_ts", "settled_raw")):
        p[col] = pd.to_datetime(p[raw], utc=True, errors="coerce")
    return p


def prospective_record(preds: pd.DataFrame, row: dict) -> pd.DataFrame:
    """Settled predictions of the same source and version whose RESULT was available (settled) before this
    prediction was created - latest prediction per game; never the prediction's own game. Games in progress, results
    settled later and unsettled games are excluded."""
    if preds.empty or pd.isna(row.get("created_ts")):
        return preds.iloc[0:0]
    same = preds[(preds["source"] == row["source"]) & (preds["model_version"] == row["model_version"])
                 & preds["actual_total"].notna() & preds["settled_ts"].notna()
                 & (preds["settled_ts"] < row["created_ts"]) & (preds["game_id"] != row["game_id"])]
    return same.sort_values("created_ts").groupby("game_id").tail(1)


def stored_market_evidence(row: dict) -> dict | None:
    """Decision-time market evidence stored with a totals prediction (E3). Only entries observed at or before the
    prediction time count; anything else (or no stored evidence) means unavailable."""
    try:
        m = (json.loads(row.get("details_json") or "{}") or {}).get("market") or {}
    except ValueError:
        return None
    created = row.get("created_ts")
    books = []
    for b in m.get("bookmakers") or []:
        obs = pd.to_datetime(b.get("observed_at_utc"), utc=True, errors="coerce")
        if b.get("bookmaker") and b.get("snapshot_id") is not None and pd.notna(obs) and pd.notna(created) \
                and obs <= created:
            books.append((created - obs).total_seconds() / 60)
    if not books:
        return None
    return {"available": True, "bookmakers": len(books), "age_min": float(min(books)), "basis": "stored with prediction"}


# ---------------------------------------------------------------- classification

def assess(row: dict, preds: pd.DataFrame, market: dict | None, cfg: ConfidenceConfig,
           evidence_cache: dict | None = None) -> dict:
    """Classification, reasons and warnings for one prediction, from measured evidence only. ``market`` is used only
    for winner-engine rows; totals-model rows use the evidence stored with the prediction."""
    reasons, warnings, insufficient, weak = [], [], [], []
    out = {"source": row["source"], "prediction_id": int(row["prediction_id"]), "game_id": row["game_id"],
           "matchup": row.get("matchup"), "model_version": row["model_version"], "pred_total": row.get("pred_total"),
           "interval": None, "interval_width": None, "eval_n": None, "eval_period": None,
           "freshness": "not recorded", "market": MARKET_UNAVAILABLE, "prospective_n": 0, "evidence_basis": None}
    lo, hi = row.get("total_lo"), row.get("total_hi")
    width = float(hi) - float(lo) if pd.notna(lo) and pd.notna(hi) else None
    if width is not None:
        out["interval"], out["interval_width"] = f"{float(lo):.1f} - {float(hi):.1f}", width

    # B: exact-version out-of-sample evidence
    ev = None
    if row["source"] != "totals_model":
        insufficient.append("no out-of-sample totals evaluation of this exact model version")
    else:
        key = row.get("distribution_json")
        cache = evidence_cache if evidence_cache is not None else {}
        if key not in cache:
            cache[key] = evaluation_evidence(key, cfg)
        ev, why = cache[key]
        if ev is None:
            insufficient.append(why)
    hist_reason = None
    if ev is not None:
        t = ev["thresholds"]
        out.update(eval_n=ev["n"], eval_period=ev["season"], eval_mae=ev["mae"], eval_rmse=ev["rmse"],
                   eval_bias=ev["bias"], eval_bias_se=ev["bias_se"])
        if ev["n"] < t["min_eval_games"]:
            insufficient.append(f"evaluation sample {ev['n']} games is below the derived minimum "
                                f"{t['min_eval_games']}")
        else:
            hist_reason = (f"out-of-sample evaluation on {ev['n']} games ({ev['season']}): MAE {ev['mae']:.1f}, "
                           f"RMSE {ev['rmse']:.1f}")
            reasons.append(hist_reason)
        missing = [b for b, v in ev["baselines"].items() if v is None]
        failed = [b for b, v in ev["baselines"].items() if v is not None and not (v["mean_diff"] + cfg.z * v["se"] < 0)]
        if missing:
            weak.append(f"comparison with simple baseline(s) unavailable: {', '.join(missing)}")
        if failed:
            weak.append(f"not significantly more accurate than simple baseline(s): {', '.join(failed)}")
        if not missing and not failed:
            reasons.append("more accurate than every simple baseline (" + ", ".join(SIMPLE_BASELINES) + "; "
                           f"{ev['cluster']}-clustered 95% intervals exclude zero; not compared with fitted models)")
        if ev["method_coverage"] is not None and "coverage_tolerance" in t:
            text = (f"interval method covered {ev['method_coverage']:.1%} of games one season ahead "
                    f"({ev['method_coverage_source']}; nominal {ev['coverage_level']:.0%})")
            if abs(ev["method_coverage"] - ev["coverage_level"]) <= t["coverage_tolerance"]:
                reasons.append(text)
            else:
                weak.append(text + " - miscalibrated")
        else:
            weak.append("interval method coverage not evaluated")
        if ev["bias_se"] is not None and abs(ev["bias"]) > cfg.z * ev["bias_se"]:
            warnings.append(f"projections averaged {ev['bias']:+.1f} points versus actual totals in evaluation "
                            f"({ev['cluster']}-clustered SE {ev['bias_se']:.2f})")
        if ev.get("disclosure"):
            warnings.append("evaluation season disclosure: " + ev["disclosure"])
    # A: model-level interval information
    if width is None:
        insufficient.append("prediction interval missing")
    elif ev is not None:
        ratio = width / ev["unconditional_width"]
        out["interval_ratio"] = ratio
        if ratio >= 1:
            weak.append(f"model-level interval ({width:.0f} pts) is no narrower than the spread of all games "
                        f"({ev['unconditional_width']:.0f} pts)")
        else:
            warnings.append(f"model-level interval width {width:.0f} pts (the same for every prediction of this "
                            f"model) is only {1 - ratio:.0%} narrower than the spread of all games; it is not a "
                            "per-prediction uncertainty measure")
    # C: freshness recorded at prediction time
    try:
        fr = (json.loads(row.get("details_json") or "{}") or {}).get("results_freshness")
    except ValueError:
        fr = None
    if not fr:
        insufficient.append("results freshness at prediction time not recorded")
    elif fr.get("latest_complete_date") is None and fr.get("expected_games"):
        insufficient.append("results were incomplete at prediction time")
    else:
        out["freshness"] = f"complete through {fr.get('latest_complete_date') or 'season start'}"
        reasons.append(f"results were complete through {fr.get('latest_complete_date') or 'season start'} when "
                       "predicted")
    # D: prospective record (results available before the prediction)
    pr = prospective_record(preds, row)
    n_pr = int(len(pr))
    out["prospective_n"] = n_pr
    prospective_ok, prospective_reason = False, None
    if ev is not None:
        t = ev["thresholds"]
        if n_pr >= t["min_check"]:
            p_err = pr["pred_total"].astype(float) - pr["actual_total"].astype(float)
            p_mae = float(p_err.abs().mean())
            limit = ev["mae"] + cfg.z * ev["sd_abs_error"] / math.sqrt(n_pr)
            inside = ((pr["actual_total"] >= pr["total_lo"]) & (pr["actual_total"] <= pr["total_hi"])).mean()
            level = float(pr["interval_level"].iloc[0]) if pr["interval_level"].notna().any() else None
            out["prospective_mae"], out["prospective_coverage"] = p_mae, float(inside)
            if level:
                tol = cfg.z * math.sqrt(level * (1 - level) / n_pr)
                cov_text = f"prospective interval coverage {inside:.0%} on {n_pr} games (nominal {level:.0%})"
                (reasons if abs(inside - level) <= tol else weak).append(
                    cov_text if abs(inside - level) <= tol else cov_text + " - outside tolerance")
            if p_mae > limit:
                weak.append(f"prospective error is elevated: MAE {p_mae:.1f} on {n_pr} games versus "
                            f"{ev['mae']:.1f} historically")
            elif n_pr >= t["min_prospective_games"]:
                prospective_ok = True
                prospective_reason = (f"adequate prospective record: MAE {p_mae:.1f} on {n_pr} settled games "
                                      f"(>= {t['min_prospective_games']} required; {HIGH_NOTE})")
                reasons.append(prospective_reason)
        if not prospective_ok and not any(w.startswith("prospective error") for w in weak):
            warnings.append(f"prospective validation: {n_pr} settled game(s) so far; "
                            f"{t['min_prospective_games']} needed")
    # E: market evidence
    mk = stored_market_evidence(row) if row["source"] == "totals_model" else market
    market_reason = None
    if mk and mk.get("available"):
        out["market"] = (f"decision-time line {mk.get('basis', 'available')} ({mk['bookmakers']} bookmaker(s), "
                         f"observed {mk['age_min']:.0f} min before the prediction)")
        market_reason = "genuine decision-time market evidence stored with the prediction" \
            if row["source"] == "totals_model" else "genuine decision-time market evidence (stored before prediction)"
        reasons.append(market_reason)
    else:
        warnings.append(MARKET_UNAVAILABLE)

    # classification and explanation (decisive reasons are never truncated)
    if insufficient:
        cls, basis, lead = INSUFFICIENT, "insufficient evidence", insufficient
    elif weak:
        cls, basis, lead = LOW, "measured weakness", weak
    elif prospective_ok and market_reason:
        cls, basis = HIGH, "historical, prospective and market evidence"
        lead = [prospective_reason, market_reason, hist_reason]
    else:
        has_pr, has_mk = n_pr >= (ev["thresholds"]["min_prospective_games"] if ev else math.inf), bool(market_reason)
        if not has_pr and not has_mk:
            basis = "historical evidence only"
        elif has_mk:
            basis = "historical and market evidence; prospective validation incomplete"
        else:
            basis = "historical and prospective evidence; market evidence unavailable"
        cls = MEDIUM
        lead = [hist_reason] + [w for w in warnings if w.startswith("prospective validation") or w == MARKET_UNAVAILABLE]
        lead = [x for x in lead if x]
    label = f"{cls} ({basis})" if cls == MEDIUM else cls
    out.update(classification=cls, evidence_basis=basis,
               explanation=f"{label}: " + "; ".join(x.rstrip(".") for x in lead if x) + ".",
               reasons=reasons, warnings=warnings + weak + insufficient,
               thresholds=ev["thresholds"] if ev else None)
    return out


def assess_all(db_path: Path | None = None, comparisons: pd.DataFrame | None = None,
               cfg: ConfidenceConfig | None = None) -> pd.DataFrame:
    """Confidence for every stored projection. Totals-model rows use only market evidence stored with the prediction;
    ``comparisons`` (model_market.compare, restricted to evidence stored before each prediction) is used for
    winner-engine rows only."""
    cfg = cfg or ConfidenceConfig.from_env()
    preds = load_predictions(db_path)
    if preds.empty:
        return pd.DataFrame()
    mk = {}
    if comparisons is not None and len(comparisons):
        w = comparisons[comparisons["source"] == "winner_engine"]
        for pid, d in w.groupby("prediction_id"):
            mk[int(pid)] = {"available": True, "bookmakers": int(d["bookmaker"].nunique()),
                            "age_min": float(d["age_at_prediction_min"].min()), "basis": "stored before prediction"}
    cache: dict = {}
    rows = [assess(r, preds, mk.get(int(r["prediction_id"])) if r["source"] == "winner_engine" else None, cfg, cache)
            for r in preds.to_dict(orient="records")]
    return pd.DataFrame(rows)
