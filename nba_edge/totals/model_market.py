"""Model vs market totals: projected game totals compared with genuine decision-time bookmaker totals lines.

Read-only analysis. Nothing is written, imported, fetched, predicted or settled; comparisons are computed on the fly
from stored records.

Projection sources (never mixed in any statistic)
    totals_model    ``totals_predictions.pred_total`` - the dedicated totals research model (e.g. t002)
    winner_engine   ``predictions.pred_total`` - the winner engine's own score models (home + away points). This is a
                    stored points projection, not a conversion of the win probability.

Timing (existing E1 rules, reused through ``markets.select_total_lines``)
    A projection is compared only with each bookmaker's DECISION-TIME totals line: the latest valid pre-tipoff snapshot
    observed at or before the prediction time and no older than NBA_EDGE_DECISION_MAX_AGE_MINUTES (default 60).
    Odds observed after the prediction, stale odds, post-tipoff odds and unverified bookmakers are never used.
    Projections made at or after tipoff, without a stored fixture, or whose teams differ from the fixture are excluded.

Difference
    model_edge = model projected total - bookmaker total line (points). Labels are neutral: "Model above market",
    "Model below market", "Model aligned with market" (|edge| <= NBA_EDGE_TOTALS_ALIGNMENT_POINTS, default 2.0 points).
    A difference is a statistical comparison, never a recommendation or a guaranteed outcome.

Historical evaluation uses only settled records of the same source (totals_settlements outcome 'final' for the totals
model; settled actual points for winner-engine predictions). Market error is computed only where a decision-time line
existed. Sample sizes are always reported.
"""

from __future__ import annotations

import math
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.markets import config as mcfg
from nba_edge.totals import market_config as mc
from nba_edge.totals import markets as M
from nba_edge.totals.data import connect_readonly, read_sql_ro

SOURCES = {"totals_model": "Totals model (research)", "winner_engine": "Winner engine score model"}
ALIGNMENT_ENV = "NBA_EDGE_TOTALS_ALIGNMENT_POINTS"
DEFAULT_ALIGNMENT_POINTS = 2.0
ABOVE, BELOW, ALIGNED = "Model above market", "Model below market", "Model aligned with market"
CURRENT, HISTORICAL = "Current", "Historical"

COMPARISON_COLUMNS = ["source", "source_label", "prediction_id", "game_id", "game_date", "matchup", "tipoff_utc",
                      "model_version", "prediction_time_utc", "pred_total", "bookmaker", "bookmaker_name", "provider",
                      "line", "over_odds", "under_odds", "observed_at_utc", "captured_at_utc", "snapshot_id",
                      "age_at_prediction_min", "model_edge", "label", "freshness", "actual_total"]


def alignment_points() -> float:
    raw = os.environ.get(ALIGNMENT_ENV, str(DEFAULT_ALIGNMENT_POINTS))
    try:
        v = float(raw)
    except ValueError as exc:
        raise ValueError(f"{ALIGNMENT_ENV} must be a number (got {raw!r})") from exc
    if not (math.isfinite(v) and v >= 0):
        raise ValueError(f"{ALIGNMENT_ENV} must be >= 0")
    return v


def classify(edge: float, threshold: float) -> str:
    if abs(edge) <= threshold:
        return ALIGNED
    return ABOVE if edge > 0 else BELOW


def _iso(t: pd.Timestamp) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _ts(value) -> pd.Timestamp | None:
    t = pd.to_datetime(value, utc=True, errors="coerce")
    return None if pd.isna(t) else t


def _has_table(db_path, name: str) -> bool:
    with connect_readonly(db_path) as conn:
        return bool(conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone())


# ---------------------------------------------------------------- projections (read-only)

def load_projections(db_path: Path | None = None) -> pd.DataFrame:
    cols = ["source", "prediction_id", "game_id", "model_version", "created_raw", "pred_total", "home_team_id",
            "away_team_id", "actual_total"]
    frames = []
    if _has_table(db_path, "totals_predictions"):
        settled = "s.actual_total" if _has_table(db_path, "totals_settlements") else "NULL"
        join = ("LEFT JOIN totals_settlements s ON s.prediction_id = p.prediction_id AND s.outcome = 'final'"
                if settled != "NULL" else "")
        frames.append(read_sql_ro(
            f"SELECT 'totals_model' AS source, p.prediction_id, p.game_id, p.model_version, p.created_at_utc AS "
            f"created_raw, p.pred_total, p.home_team_id, p.away_team_id, {settled} AS actual_total "
            f"FROM totals_predictions p {join}", db_path=db_path))
    if _has_table(db_path, "predictions"):
        frames.append(read_sql_ro(
            "SELECT 'winner_engine' AS source, prediction_id, game_id, model_version, created_at AS created_raw, "
            "pred_total, home_team_id, away_team_id, CASE WHEN actual_home_pts IS NOT NULL AND actual_away_pts IS NOT "
            "NULL THEN actual_home_pts + actual_away_pts END AS actual_total FROM predictions WHERE game_id IS NOT NULL",
            db_path=db_path))
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True)[cols] if frames else pd.DataFrame(columns=cols)


def _fixtures(db_path) -> pd.DataFrame:
    return read_sql_ro("SELECT game_id, game_date, home_team_id, away_team_id, home_team, away_team, tipoff_utc "
                       "FROM fixtures", db_path=db_path).set_index("game_id")


def _projection_problem(p: dict, fx: pd.DataFrame) -> str | None:
    v = p["pred_total"]
    if v is None or pd.isna(v) or not math.isfinite(float(v)):
        return "missing model projection"
    if not (mc.MIN_LINE <= float(v) <= mc.MAX_LINE):
        return "implausible model projection"
    created = _ts(p["created_raw"])
    if created is None:
        return "invalid prediction timestamp"
    if p["game_id"] not in fx.index:
        return "fixture not found"
    f = fx.loc[p["game_id"]]
    if (int(f["home_team_id"]), int(f["away_team_id"])) != (int(p["home_team_id"]), int(p["away_team_id"])):
        return "fixture mismatch (teams differ from the stored fixture)"
    tip = _ts(f["tipoff_utc"])
    if tip is not None and created >= tip:
        return "prediction made at or after tipoff"
    return None


# ---------------------------------------------------------------- comparison

def compare(db_path: Path | None = None, now=None, threshold: float | None = None) -> dict:
    """All valid decision-time model-vs-market comparisons, plus projections that could not be compared (with the
    reason), best prices per exact line, and the historical evaluation."""
    threshold = alignment_points() if threshold is None else float(threshold)
    now_ts = _ts(now or datetime.now(UTC))
    stale = pd.Timedelta(minutes=mcfg.stale_minutes())
    proj = load_projections(db_path)
    fx = _fixtures(db_path) if not proj.empty else pd.DataFrame()
    rows, unmatched = [], []
    for p in proj.to_dict(orient="records"):
        why = _projection_problem(p, fx)
        base = {"source": p["source"], "source_label": SOURCES[p["source"]], "prediction_id": int(p["prediction_id"]),
                "game_id": p["game_id"], "model_version": p["model_version"], "pred_total": p["pred_total"],
                "prediction_time_utc": _iso(_ts(p["created_raw"])) if _ts(p["created_raw"]) is not None else None}
        if why:
            unmatched.append({**base, "reason": why})
            continue
        f = fx.loc[p["game_id"]]
        base.update(game_date=f["game_date"], matchup=f"{f['away_team']} @ {f['home_team']}",
                    tipoff_utc=f["tipoff_utc"], actual_total=p["actual_total"])
        # only evidence already stored when the prediction was made (later imports never count)
        sel = M.select_total_lines(p["game_id"], base["prediction_time_utc"], db_path, now_ts,
                                   stored_before=base["prediction_time_utc"])
        found = []
        for key, e in sorted(sel["bookmakers"].items()):
            d = e["decision"]
            if not d["available"]:
                continue
            obs = _ts(d["observed_at_utc"])
            edge = float(p["pred_total"]) - float(d["line"])
            tip = _ts(f["tipoff_utc"])
            fresh = CURRENT if (obs is not None and now_ts - obs <= stale and (tip is None or now_ts < tip)) \
                else HISTORICAL
            found.append({**base, "bookmaker": key, "bookmaker_name": d.get("bookmaker_name"),
                          "provider": d.get("provider"), "line": float(d["line"]), "over_odds": d["over_odds"],
                          "under_odds": d["under_odds"], "observed_at_utc": d["observed_at_utc"],
                          "captured_at_utc": d["captured_at_utc"], "snapshot_id": int(d["snapshot_id"]),
                          "age_at_prediction_min": round((_ts(base["prediction_time_utc"]) - obs).total_seconds() / 60,
                                                         1) if obs is not None else None,
                          "model_edge": round(edge, 4), "label": classify(edge, threshold), "freshness": fresh})
        if found:
            rows += found
        else:
            reasons = sorted({e["decision"]["reason"] for e in sel["bookmakers"].values()
                              if not e["decision"]["available"]})
            if sel.get("stored_after"):
                reasons.append(f"{len(sel['stored_after'])} snapshot(s) stored after the prediction not used")
            unmatched.append({**base, "reason": "no decision-time bookmaker line"
                              + (f" ({'; '.join(reasons)})" if reasons else "")})
    comp = pd.DataFrame(rows, columns=COMPARISON_COLUMNS)
    return {"comparisons": comp, "unmatched": pd.DataFrame(unmatched), "best": best_prices(comp),
            "history": evaluate(proj, comp, fx), "threshold": threshold,
            "projections": int(len(proj)), "decision_max_age_minutes": mcfg.decision_max_age_minutes()}


def best_prices(comp: pd.DataFrame) -> pd.DataFrame:
    """Best OVER / UNDER per projection and EXACT line among decision-time lines (verified bookmakers only)."""
    cols = ["prediction_id", "source", "model_version", "game_id", "matchup", "line", "best_over", "best_over_by",
            "best_under", "best_under_by", "verified_bookmakers", "latest_observed_at_utc"]
    if comp.empty:
        return pd.DataFrame(columns=cols)
    out = []
    for (pid, src, line), d in comp.groupby(["prediction_id", "source", "line"], sort=True):
        bo, bu = d["over_odds"].max(), d["under_odds"].max()
        out.append({"prediction_id": pid, "source": src, "model_version": d["model_version"].iloc[0],
                    "game_id": d["game_id"].iloc[0], "matchup": d["matchup"].iloc[0], "line": line,
                    "best_over": bo, "best_over_by": ", ".join(sorted(d.loc[d["over_odds"] == bo, "bookmaker"])),
                    "best_under": bu, "best_under_by": ", ".join(sorted(d.loc[d["under_odds"] == bu, "bookmaker"])),
                    "verified_bookmakers": int(d["bookmaker"].nunique()),
                    "latest_observed_at_utc": max(d["observed_at_utc"])})
    return pd.DataFrame(out, columns=cols)


# ---------------------------------------------------------------- historical evaluation

def evaluate(proj: pd.DataFrame, comp: pd.DataFrame, fx: pd.DataFrame) -> dict:
    """Model total error per source and version from settled records; model vs market only where a decision-time
    line existed. Records failing the projection checks (fixture mismatch etc.) are excluded."""
    out = {"model": [], "model_vs_market": [], "note": "Settled records of the same source only; sample sizes shown."}
    if proj.empty:
        return out
    valid = proj[[(_projection_problem(p, fx) is None) for p in proj.to_dict(orient="records")]] if len(fx) else \
        proj.iloc[0:0]
    settled = valid[valid["actual_total"].notna()]
    for (src, ver), d in settled.groupby(["source", "model_version"], sort=True):
        err = d["pred_total"].astype(float) - d["actual_total"].astype(float)
        out["model"].append({"source": src, "source_label": SOURCES[src], "model_version": ver, "n": int(len(d)),
                             "mae": float(err.abs().mean()), "rmse": float(np.sqrt((err ** 2).mean())),
                             "bias": float(err.mean())})
    cm = comp[comp["actual_total"].notna()] if not comp.empty else comp
    for (src, ver), d in (cm.groupby(["source", "model_version"], sort=True) if len(cm) else []):
        model_err = d["pred_total"].astype(float) - d["actual_total"].astype(float)
        market_err = d["line"].astype(float) - d["actual_total"].astype(float)
        out["model_vs_market"].append({
            "source": src, "source_label": SOURCES[src], "model_version": ver, "comparisons": int(len(d)),
            "games": int(d["game_id"].nunique()), "model_mae": float(model_err.abs().mean()),
            "market_mae": float(market_err.abs().mean()), "model_rmse": float(np.sqrt((model_err ** 2).mean())),
            "market_rmse": float(np.sqrt((market_err ** 2).mean()))})
    return out
