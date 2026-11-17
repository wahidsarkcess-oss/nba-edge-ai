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
    D  prospective      settled predictions of the same source and version whose results were AVAILABLE (settled)
                        before the prediction was made - never tipoff time, never the prediction's own game.
    E  market           totals model: ONLY the decision-time evidence stored with the prediction (E3,
                        ``details_json['market']``), re-validated independently (``markets.validate_stored_evidence``:
                        verified identity, explicit UTC timestamps, captured <= observed <= prediction, observed no more
                        than NBA_EDGE_DECISION_MAX_AGE_MINUTES (60) before it, before tipoff, valid exact-line prices).
                        Later imports can never count. Winner engine: decision-time lines restricted to evidence already
                        stored when the prediction was made. Otherwise "Market evidence unavailable."

Clustering (NBA_EDGE_CONF_CLUSTER week|date, default week)
    Games in the same week share the league scoring environment (rule emphasis, schedule density, injuries), so their
    errors are correlated. Every standard error is cluster-robust (CR1):
        SE_cl(mean x) = sqrt(sum_g (sum_{i in g} (x_i - xbar))^2) / n * sqrt(G / (G - 1))
    and every test uses the Student-t critical value with G - 1 degrees of freedom (G = number of clusters) at the
    two-sided level implied by z (NBA_EDGE_CONF_Z, default 1.96 -> 5%). An evaluation needs at least
    NBA_EDGE_CONF_MIN_CLUSTERS (default 20) clusters, because CR1 standard errors are unreliable with few clusters.
    Design effect: deff = max(1, n * SE_cl^2 / sd^2) - the factor by which correlation inflates the variance of a mean
    relative to independent games (never credited below 1). Assumption: the hold-out season's within-week correlation
    is representative of future seasons; weeks are treated as independent of each other.

Statistics
    better than baselines    intersection-union test: for EVERY simple baseline b, mean(|e_model| - |e_b|)
                             + t * SE_cl < 0 (no multiplicity correction is needed for an intersection-union test).
                             ridge_base and the winner engine are fitted models, not simple baselines.
    bias warning             only if |mean(e)| > t * SE_cl
    adequate evaluation      n >= deff_MAE * (z * sd(|e|) / (eval_precision * MAE))^2  (95% CI of MAE within +/- 5%,
                             inflated by the week-cluster design effect) and G >= min_clusters
    interval method          |coverage - level| <= t * sqrt(level * (1 - level) / n * deff_cov), deff_cov estimated
                             from the clustering of interval hits in the hold-out season
    prospective degradation  d = MAE_prospective - MAE_historical, SE_d = sqrt(SE_cl,p^2 + SE_cl,h^2) (independent
                             samples, both cluster-robust), t with min(G_p, G_h) - 1 df. Judged once >= min_check games:
                               degraded (LOW)       d - t * SE_d > 0
                               non-inferior         d + t * SE_d < margin, margin = prospective_precision * MAE_h
                                                    (default 10% of the historical MAE)
                               inconclusive         otherwise (neither degradation nor non-inferiority shown)
                             Power: the minimum detectable degradation at NBA_EDGE_CONF_POWER (default 80%) is
                             (t + z_power) * SE_d; it is reported, and is large for small prospective samples.
    adequate prospective     the sample at which non-inferiority can be shown with that power if there is no
                             degradation: SE_target = margin / (t_{min_clusters-1} + z_power),
                             n >= deff_MAE * sd(|e|)^2 / (SE_target^2 - SE_cl,h^2), plus G_p >= min_clusters
                             (unreachable if the historical MAE itself is too imprecise).
    prospective coverage     only predictions with a valid stored interval count (missing intervals are reported
                             separately, never as misses); assessed once >= min_check valid intervals:
                             |coverage - level| <= t * max(SE_cl(hits), sqrt(level * (1 - level) / n))
Classification
    INSUFFICIENT DATA  no exact-version evaluation, evaluation sample below the derived minimum or spanning too few
                       clusters, evidence missing or changed, freshness at prediction time not recorded or incomplete,
                       interval missing
    LOW                any measured weakness: a simple baseline not beaten, interval method miscalibrated, interval no
                       narrower than the spread of all games, significant prospective degradation or miscoverage
    HIGH               no weakness AND valid stored decision-time market evidence AND prospective non-inferiority on an
                       adequate sample (games and clusters) AND assessed, consistent prospective interval coverage
    MEDIUM             otherwise; the explanation lists the evidence available and the evidence missing. Missing
                       evidence never raises confidence.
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
from scipy import stats

from nba_edge.config import PROJECT_ROOT
from nba_edge.totals import markets as M
from nba_edge.totals.data import connect_readonly, read_sql_ro
from nba_edge.totals.integrity import (TRUSTED_VERSIONS, PinIntegrityError,  # noqa: F401 (TRUSTED_VERSIONS re-exported)
                                       version_pin)

HIGH, MEDIUM, LOW, INSUFFICIENT = "HIGH", "MEDIUM", "LOW", "INSUFFICIENT DATA"
MARKET_UNAVAILABLE = "Market evidence unavailable."
SIMPLE_BASELINES = ("historical_average", "last_season_average", "league_recent", "pace_ratings")
NOT_SIMPLE = ("ridge_base", "winner_model_backtest")
HIGH_NOTE = "no large degradation detected so far; not a guarantee of future performance"
RELAXED_NOTE = "relaxed confidence settings (offline analysis and tests only; never used by the dashboard)"

# Trusted version pins (``integrity.TRUSTED_VERSIONS``, keyed by exact model version): a pinned version must match its
# hold-out, metadata and model hashes, recorded and on disk; a recorded hash never overrides a pin.

# Safeguard bounds. Settings may only be made STRICTER than these; anything weaker is refused.
#   name: (default, "min" = value must be >= bound | "max" = value must be <= bound)
BOUNDS = {"z": (1.96, "min"), "eval_precision": (0.05, "max"), "prospective_precision": (0.10, "max"),
          "min_check": (30, "min"), "min_clusters": (20, "min"), "power": (0.80, "min")}
ENV_NAMES = {"z": "NBA_EDGE_CONF_Z", "eval_precision": "NBA_EDGE_CONF_EVAL_PRECISION",
             "prospective_precision": "NBA_EDGE_CONF_PROSPECTIVE_PRECISION", "min_check": "NBA_EDGE_CONF_MIN_CHECK",
             "min_clusters": "NBA_EDGE_CONF_MIN_CLUSTERS", "power": "NBA_EDGE_CONF_POWER",
             "cluster": "NBA_EDGE_CONF_CLUSTER"}


@dataclass(frozen=True)
class ConfidenceConfig:
    """Confidence settings. Values may only be stricter than the defaults (``BOUNDS``; clustering by week); a weaker
    configuration raises ValueError. ``relaxed=True`` lifts the bounds for offline analysis and synthetic tests
    only: ``from_env`` never sets it, and every assessment made with it carries ``RELAXED_NOTE``."""
    z: float = 1.96
    eval_precision: float = 0.05
    prospective_precision: float = 0.10
    min_check: int = 30
    cluster: str = "week"
    min_clusters: int = 20
    power: float = 0.80
    relaxed: bool = False

    def __post_init__(self):
        if self.cluster not in ("week", "date"):
            raise ValueError("cluster must be 'week' or 'date'")
        for name in BOUNDS:
            v = getattr(self, name)
            if not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0):
                raise ValueError(f"{name} must be a positive finite number")
        if not 0 < self.power < 1:
            raise ValueError("power must be between 0 and 1")
        if self.min_clusters < 2:
            raise ValueError("min_clusters must be at least 2")
        if not self.relaxed:
            weak = self.weakened()
            if weak:
                raise ValueError("confidence settings weaker than the safeguards are refused: " + "; ".join(weak))

    def weakened(self) -> list[str]:
        """Settings weaker than the safeguard bounds (empty for valid production settings)."""
        out = []
        for name, (bound, kind) in BOUNDS.items():
            v = getattr(self, name)
            if (kind == "min" and v < bound) or (kind == "max" and v > bound):
                out.append(f"{ENV_NAMES[name]}={v:g} ({'minimum' if kind == 'min' else 'maximum'} {bound:g})")
        if self.cluster != "week":
            out.append(f"{ENV_NAMES['cluster']}={self.cluster} (only 'week' is allowed)")
        return out

    def non_default(self) -> list[str]:
        """Valid settings that differ from the defaults (always stricter), for a visible note."""
        return [f"{ENV_NAMES[n]}={getattr(self, n):g} (default {d:g})" for n, (d, _) in BOUNDS.items()
                if getattr(self, n) != d]

    @classmethod
    def from_env(cls) -> ConfidenceConfig:
        """Settings from the environment, bounded: a weaker value raises ValueError (never relaxed)."""
        def num(name, default, cast=float):
            raw = os.environ.get(name)
            if raw is None:
                return default
            try:
                v = cast(raw)
            except ValueError as exc:
                raise ValueError(f"{name} must be a {'whole' if cast is int else ''} number") from exc
            if not (math.isfinite(v) and v > 0):
                raise ValueError(f"{name} must be a positive number")
            return v
        return cls(num("NBA_EDGE_CONF_Z", 1.96), num("NBA_EDGE_CONF_EVAL_PRECISION", 0.05),
                   num("NBA_EDGE_CONF_PROSPECTIVE_PRECISION", 0.10), num("NBA_EDGE_CONF_MIN_CHECK", 30, int),
                   os.environ.get("NBA_EDGE_CONF_CLUSTER", "week"), num("NBA_EDGE_CONF_MIN_CLUSTERS", 20, int),
                   num("NBA_EDGE_CONF_POWER", 0.80))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _has(db_path, table: str) -> bool:
    with connect_readonly(db_path) as conn:
        return bool(conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone())


# ---------------------------------------------------------------- clustered inference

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


def design_effect(x, groups) -> float:
    """Variance inflation of a mean caused by within-cluster correlation: max(1, n * SE_cl^2 / sd^2)."""
    x = np.asarray(x, float)
    if groups is None or len(x) < 2:
        return 1.0
    sd = float(np.std(x, ddof=1))
    se = clustered_se(x, groups)
    if sd == 0 or not math.isfinite(se):
        return 1.0 if sd == 0 else math.inf
    return max(1.0, len(x) * se ** 2 / sd ** 2)


def t_crit(cfg: ConfidenceConfig, clusters) -> float:
    """Two-sided Student-t critical value with clusters - 1 df at the level implied by ``cfg.z``."""
    if clusters is None or clusters < 2:
        return math.inf
    alpha = 2 * (1 - stats.norm.cdf(cfg.z))
    return float(stats.t.ppf(1 - alpha / 2, clusters - 1))


def _z_power(cfg: ConfidenceConfig) -> float:
    return float(stats.norm.ppf(cfg.power))


# ---------------------------------------------------------------- B: exact-version out-of-sample evidence

def _pinned_problem(pin: dict, d: dict, want: str, src: Path, mpath: Path, model_sha256: str | None) -> str | None:
    """For a pinned version: the recorded hashes and the files on disk must match ALL three trusted hashes."""
    if want != pin["holdout_sha256"]:
        return "recorded hold-out hash differs from the trusted version pin"
    if d.get("metadata_sha256") and d["metadata_sha256"] != pin["metadata_sha256"]:
        return "recorded model metadata hash differs from the trusted pin"
    if model_sha256 is not None and model_sha256 != pin["model_sha256"]:
        return "recorded model artifact hash differs from the trusted version pin"
    if _sha(mpath) != pin["metadata_sha256"]:
        return "model metadata changed since the prediction (SHA256 mismatch with the trusted pin)"
    model = src.parent / "model.joblib"
    if not model.exists() or _sha(model) != pin["model_sha256"]:
        return "model artifact missing or changed (SHA256 mismatch with the trusted pin)"
    return None


def evaluation_evidence(distribution_json: str | None, cfg: ConfidenceConfig, model_version: str | None = None,
                        model_sha256: str | None = None) -> tuple[dict | None, str | None]:
    """Hold-out evidence of the exact model that produced a totals prediction, or (None, reason).

    A PINNED ``model_version`` (``integrity.TRUSTED_VERSIONS``) must match all three trusted hashes - hold-out file,
    metadata.json and model.joblib - both as recorded with the prediction and on disk; a recorded hash never
    overrides a pin. An unpinned version relies on the hashes recorded with the prediction (hold-out and metadata)."""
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
    mpath = src.parent / "metadata.json"
    if not mpath.exists():
        return None, "model metadata missing"
    try:
        pin = version_pin(model_version)                # an alias of a pinned name is never treated as unpinned
    except PinIntegrityError as exc:
        return None, f"model version cannot be trusted: {exc}"
    if pin:
        why = _pinned_problem(pin, d, want, src, mpath, model_sha256)
        if why:
            return None, why
    else:
        trusted = d.get("metadata_sha256")
        if not trusted:
            return None, "model metadata has no trusted hash (cannot be verified)"
        if _sha(mpath) != trusted:
            return None, "model metadata changed since the prediction (SHA256 mismatch)"
    try:
        meta = json.loads(mpath.read_text(encoding="utf-8"))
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
    clusters = int(len(set(groups))) if groups is not None else None
    crit = t_crit(cfg, clusters)
    rq = np.quantile(err, [0.1, 0.9])
    hits = ((err >= rq[0]) & (err <= rq[1])).astype(float)
    ev = {"n": n, "season": ", ".join(sorted(sel["season"].astype(str).unique())) if "season" in sel else "",
          "kind": meta.get("kind"), "disclosure": meta.get("disclosure"), "mae": float(abs_e.mean()),
          "rmse": float(np.sqrt((err ** 2).mean())), "bias": float(err.mean()), "sd_abs_error": float(abs_e.std(ddof=1)),
          "cluster": cfg.cluster, "clusters": clusters, "t_crit": crit,
          "bias_se": clustered_se(err, groups) if groups is not None else None,
          "mae_se": clustered_se(abs_e, groups) if groups is not None else float(abs_e.std(ddof=1) / math.sqrt(n)),
          "deff_mae": design_effect(abs_e, groups), "deff_coverage": design_effect(hits, groups), "baselines": {}}
    for b in SIMPLE_BASELINES:
        bb = h[h["model"] == b].set_index("game_id").reindex(sel.index)
        if bb["pred_total"].isna().any() or groups is None:
            ev["baselines"][b] = None                       # missing evidence: no superiority claim possible
            continue
        diff = abs_e - (bb["pred_total"] - bb["total"]).abs()
        ev["baselines"][b] = {"mae": float((bb["pred_total"] - bb["total"]).abs().mean()),
                              "mean_diff": float(diff.mean()), "se": clustered_se(diff, groups)}
    q = np.quantile(sel["total"], [0.1, 0.9])
    cov = ((meta.get("holdout_metrics") or {}).get("selected") or {}).get("interval_coverage") or {}
    ev.update(unconditional_width=float(q[1] - q[0]), model_width=float(rq[1] - rq[0]),
              method_coverage=cov.get("total"), coverage_level=cov.get("level"),
              method_coverage_source=cov.get("residual_source"), evidence_file=str(src), evidence_sha256=want)
    ev["thresholds"] = derived_thresholds(ev, cfg)
    return ev, None


def derived_thresholds(ev: dict, cfg: ConfidenceConfig) -> dict:
    """Sample requirements derived from the model's own evaluation data, inflated by the week-cluster design effect."""
    z, mae, sd = cfg.z, ev["mae"], ev["sd_abs_error"]
    deff = ev.get("deff_mae", 1.0)
    n_iid_eval = (z * sd / (cfg.eval_precision * mae)) ** 2
    margin = cfg.prospective_precision * mae
    se_target = margin / (t_crit(cfg, cfg.min_clusters) + _z_power(cfg))
    se_h = ev.get("mae_se") or 0.0
    min_prosp = (math.ceil(deff * sd ** 2 / (se_target ** 2 - se_h ** 2)) if se_target > se_h and math.isfinite(deff)
                 else None)
    t = {"z": z, "min_eval_games_iid": math.ceil(n_iid_eval),
         "min_eval_games": math.ceil(n_iid_eval * deff) if math.isfinite(deff) else None,
         "min_prospective_games": min_prosp, "min_clusters": cfg.min_clusters, "design_effect": deff,
         "noninferiority_margin": margin, "power": cfg.power, "min_check": cfg.min_check,
         "eval_precision": cfg.eval_precision, "prospective_precision": cfg.prospective_precision,
         "cluster": cfg.cluster}
    if ev.get("coverage_level") and ev.get("n"):
        p = float(ev["coverage_level"])
        t["coverage_tolerance"] = ev.get("t_crit", z) * math.sqrt(p * (1 - p) / ev["n"] * ev.get("deff_coverage", 1.0))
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
            "p.model_artifact_sha256, "
            + ("s.actual_total, s.settled_at_utc AS settled_raw" if settled else
               "NULL AS actual_total, NULL AS settled_raw") + " FROM totals_predictions p "
            + ("LEFT JOIN totals_settlements s ON s.prediction_id = p.prediction_id AND s.outcome = 'final'"
               if settled else ""), db_path=db_path))
    if _has(db_path, "predictions"):
        frames.append(read_sql_ro(
            "SELECT 'winner_engine' AS source, prediction_id, game_id, game_date, tipoff_utc, "
            "away_team || ' @ ' || home_team AS matchup, model_version, created_at AS created_raw, pred_total, "
            "total_lo, total_hi, interval_level, NULL AS distribution_json, details_json, "
            "NULL AS model_artifact_sha256, CASE WHEN actual_home_pts "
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


def stored_market_evidence(row: dict, db_path: Path | None = None) -> dict:
    """Independently re-validated decision-time market evidence stored with a totals prediction (E3); every
    referenced snapshot must exist and belong to the prediction's fixture."""
    try:
        d = json.loads(row.get("details_json") or "{}") or {}
    except ValueError:
        d = {}
    chk = M.validate_stored_evidence(d.get("market") if isinstance(d, dict) else None, row.get("created_raw"),
                                     row.get("tipoff_utc"), game_id=row.get("game_id"), db_path=db_path)
    out = {"available": bool(chk["valid"]), "status": chk["status"], "rejected": chk["rejected"],
           "basis": "stored with prediction"}
    if chk["valid"]:
        out.update(bookmakers=len(chk["valid"]), age_min=float(min(e["age_min"] for e in chk["valid"])))
    return out


def _valid_intervals(pr: pd.DataFrame, level) -> pd.DataFrame:
    lo, hi = pd.to_numeric(pr["total_lo"], errors="coerce"), pd.to_numeric(pr["total_hi"], errors="coerce")
    ok = lo.notna() & hi.notna() & (lo < hi) & pr["interval_level"].notna()
    if level is not None:
        ok &= pd.to_numeric(pr["interval_level"], errors="coerce").sub(float(level)).abs() < 1e-9
    return pr[ok]


# ---------------------------------------------------------------- classification

def assess(row: dict, preds: pd.DataFrame, market: dict | None, cfg: ConfidenceConfig,
           evidence_cache: dict | None = None, db_path: Path | None = None) -> dict:
    """Classification, reasons and warnings for one prediction, from measured evidence only. ``market`` is used only
    for winner-engine rows; totals-model rows use the evidence stored with the prediction."""
    reasons, warnings, insufficient, weak = [], [], [], []
    missing_ev = []
    out = {"source": row["source"], "prediction_id": int(row["prediction_id"]), "game_id": row["game_id"],
           "matchup": row.get("matchup"), "model_version": row["model_version"], "pred_total": row.get("pred_total"),
           "interval": None, "interval_width": None, "eval_n": None, "eval_period": None,
           "freshness": "not recorded", "market": MARKET_UNAVAILABLE, "prospective_n": 0, "evidence_basis": None,
           "historical_evidence": "none", "prospective_evidence": "none"}
    lo, hi = row.get("total_lo"), row.get("total_hi")
    width = float(hi) - float(lo) if pd.notna(lo) and pd.notna(hi) else None
    if width is not None:
        out["interval"], out["interval_width"] = f"{float(lo):.1f} - {float(hi):.1f}", width

    # B: exact-version out-of-sample evidence
    ev = None
    if row["source"] != "totals_model":
        insufficient.append("no out-of-sample totals evaluation of this exact model version")
    else:
        dist, version = row.get("distribution_json"), row.get("model_version")
        model_sha = row.get("model_artifact_sha256")
        model_sha = None if model_sha is None or (isinstance(model_sha, float) and math.isnan(model_sha)) else model_sha
        key = (dist, version, model_sha)
        cache = evidence_cache if evidence_cache is not None else {}
        if key not in cache:
            cache[key] = evaluation_evidence(dist, cfg, version, model_sha)
        ev, why = cache[key]
        if ev is None:
            insufficient.append(why)
    hist_reason = None
    if ev is not None:
        t = ev["thresholds"]
        crit = ev["t_crit"]
        out.update(eval_n=ev["n"], eval_period=ev["season"], eval_mae=ev["mae"], eval_rmse=ev["rmse"],
                   eval_bias=ev["bias"], eval_bias_se=ev["bias_se"], eval_clusters=ev["clusters"],
                   design_effect=ev["deff_mae"])
        weeks = f", {ev['clusters']} {ev['cluster']} clusters" if ev["clusters"] else ""
        out["historical_evidence"] = (f"out-of-sample: {ev['n']} games{weeks} ({ev['season']}); MAE {ev['mae']:.1f}")
        if t["min_eval_games"] is None or ev["n"] < t["min_eval_games"]:
            insufficient.append(f"evaluation sample {ev['n']} games is below the cluster-adjusted minimum "
                                f"{t['min_eval_games']} (design effect {ev['deff_mae']:.2f})")
        elif ev["clusters"] is not None and ev["clusters"] < cfg.min_clusters:
            insufficient.append(f"evaluation spans only {ev['clusters']} {ev['cluster']} clusters "
                                f"(at least {cfg.min_clusters} needed for clustered inference)")
        else:
            hist_reason = (f"out-of-sample evaluation on {ev['n']} games{weeks} ({ev['season']}): MAE "
                           f"{ev['mae']:.1f}, RMSE {ev['rmse']:.1f}")
            reasons.append(hist_reason)
        missing = [b for b, v in ev["baselines"].items() if v is None]
        failed = [b for b, v in ev["baselines"].items() if v is not None and not (v["mean_diff"] + crit * v["se"] < 0)]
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
        if ev["bias_se"] is not None and abs(ev["bias"]) > crit * ev["bias_se"]:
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
    groups_p = cluster_labels(pr["game_date"], cfg.cluster) if n_pr else None
    g_p = int(len(set(groups_p))) if groups_p is not None else 0
    out.update(prospective_n=n_pr, prospective_clusters=g_p)
    prospective_ok, coverage_ok, prospective_reason = False, False, None
    if ev is not None:
        t = ev["thresholds"]
        need_n = t["min_prospective_games"]
        need = (f"{need_n} games across at least {cfg.min_clusters} {cfg.cluster}s" if need_n is not None else
                "not reachable: the historical MAE is too imprecise for a non-inferiority test")
        out["prospective_evidence"] = f"{n_pr} settled game(s) in {g_p} {cfg.cluster}(s); needed: {need}"
        if n_pr >= cfg.min_check and g_p >= 2:
            abs_p = (pr["pred_total"].astype(float) - pr["actual_total"].astype(float)).abs()
            p_mae = float(abs_p.mean())
            se_d = math.sqrt(clustered_se(abs_p, groups_p) ** 2 + (ev["mae_se"] or 0.0) ** 2)
            df_clusters = min(g_p, ev["clusters"] or g_p)
            c = t_crit(cfg, df_clusters)
            d = p_mae - ev["mae"]
            ci = (d - c * se_d, d + c * se_d)
            mdd = (c + _z_power(cfg)) * se_d
            out.update(prospective_mae=p_mae, prospective_diff=d, prospective_ci=ci, prospective_mdd=mdd)
            summary = (f"prospective MAE {p_mae:.1f} on {n_pr} games ({g_p} {cfg.cluster}s) versus "
                       f"{ev['mae']:.1f} historically (difference {d:+.1f}, 95% CI {ci[0]:+.1f} to {ci[1]:+.1f})")
            if ci[0] > 0:
                weak.append(f"prospective error is elevated: {summary}")
            elif need_n is not None and n_pr >= need_n and g_p >= cfg.min_clusters and \
                    ci[1] < t["noninferiority_margin"]:
                prospective_ok = True
                prospective_reason = (f"adequate prospective record: {summary}; upper bound below the "
                                      f"{t['noninferiority_margin']:.1f}-point margin ({HIGH_NOTE})")
                reasons.append(prospective_reason)
            else:
                warnings.append(f"prospective validation inconclusive: {summary}; degradation smaller than "
                                f"{mdd:.1f} points cannot be reliably detected yet; needed: {need}")
        else:
            warnings.append(f"prospective validation: {n_pr} settled game(s) so far; needed: {need}")
        # prospective interval coverage - valid intervals only
        level = row.get("interval_level") if pd.notna(row.get("interval_level")) else None
        vi = _valid_intervals(pr, level) if n_pr else pr
        n_missing = n_pr - int(len(vi))
        out["prospective_interval_missing"] = n_missing
        if n_missing:
            warnings.append(f"{n_missing} settled prediction(s) without a valid stored interval (excluded from "
                            "coverage, not counted as misses)")
        g_v = cluster_labels(vi["game_date"], cfg.cluster) if len(vi) else None
        n_gv = int(len(set(g_v))) if g_v is not None else 0
        if len(vi) >= cfg.min_check and n_gv >= 2 and level:
            hits = ((vi["actual_total"].astype(float) >= vi["total_lo"].astype(float))
                    & (vi["actual_total"].astype(float) <= vi["total_hi"].astype(float))).astype(float)
            inside = float(hits.mean())
            se = max(clustered_se(hits, g_v), math.sqrt(level * (1 - level) / len(vi)))
            tol = t_crit(cfg, n_gv) * se
            out["prospective_coverage"] = inside
            cov_text = f"prospective interval coverage {inside:.0%} on {len(vi)} games (nominal {level:.0%})"
            if abs(inside - level) <= tol:
                coverage_ok = True
                reasons.append(cov_text)
            else:
                weak.append(cov_text + " - outside tolerance")
        elif n_pr:
            warnings.append(f"prospective interval coverage not assessed: {len(vi)} valid interval(s) "
                            f"({cfg.min_check} needed)")
    # E: market evidence
    mk = stored_market_evidence(row, db_path) if row["source"] == "totals_model" else market
    market_reason = None
    if mk and mk.get("available"):
        out["market"] = (f"decision-time line {mk.get('basis', 'available')} ({mk['bookmakers']} bookmaker(s), "
                         f"observed {mk['age_min']:.0f} min before the prediction)")
        market_reason = "genuine decision-time market evidence stored with the prediction" \
            if row["source"] == "totals_model" else "genuine decision-time market evidence (stored before prediction)"
        reasons.append(market_reason)
    else:
        rej = (mk or {}).get("rejected") or []
        if rej:
            out["market"] = "stored market evidence rejected: " + "; ".join(sorted({r["reason"] for r in rej}))
            warnings.append(out["market"])
        warnings.append(MARKET_UNAVAILABLE)

    # classification and explanation (decisive reasons are never truncated)
    if not prospective_ok:
        missing_ev.append("prospective validation (" + out["prospective_evidence"] + ")")
    elif not coverage_ok:
        missing_ev.append("assessed prospective interval coverage")
    if not market_reason:
        missing_ev.append("market evidence (" + (out["market"] if out["market"] != MARKET_UNAVAILABLE
                                                 else "none valid stored with the prediction") + ")")
    if insufficient:
        cls, basis = INSUFFICIENT, "insufficient evidence"
        explanation = f"{cls}: " + "; ".join(x.rstrip(".") for x in insufficient)
    elif weak:
        cls, basis = LOW, "measured weakness"
        explanation = f"{cls}: " + "; ".join(x.rstrip(".") for x in weak)
    elif prospective_ok and coverage_ok and market_reason:
        cls, basis = HIGH, "historical, prospective and market evidence"
        explanation = f"{cls}: " + "; ".join(x.rstrip(".") for x in (prospective_reason, market_reason, hist_reason))
    else:
        has_pr, has_mk = prospective_ok and coverage_ok, bool(market_reason)
        basis = ("historical evidence only" if not has_pr and not has_mk else
                 "historical and market evidence; prospective validation incomplete" if has_mk else
                 "historical and prospective evidence; market evidence unavailable")
        cls = MEDIUM
        available = [x for x in (hist_reason, prospective_reason if has_pr else None, market_reason) if x]
        explanation = (f"{cls} ({basis}): available - " + "; ".join(x.rstrip(".") for x in available)
                       + ". Missing - " + "; ".join(x.rstrip(".") for x in missing_ev))
    if cfg.relaxed:
        warnings.append(RELAXED_NOTE)
    out.update(settings="relaxed" if cfg.relaxed else ("non-default (stricter)" if cfg.non_default() else "default"))
    out.update(classification=cls, evidence_basis=basis, explanation=explanation.rstrip(".") + ".",
               missing_evidence=missing_ev, reasons=reasons, warnings=warnings + weak + insufficient,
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
    rows = [assess(r, preds, mk.get(int(r["prediction_id"])) if r["source"] == "winner_engine" else None, cfg, cache,
                   db_path) for r in preds.to_dict(orient="records")]
    return pd.DataFrame(rows)
