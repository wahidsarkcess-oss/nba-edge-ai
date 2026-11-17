"""Model vs market totals: projected game totals compared with genuine decision-time bookmaker totals lines.

Read-only analysis. Nothing is written, imported, fetched, predicted or settled; comparisons are computed on the fly
from stored records.

Projection sources (never mixed in any statistic)
    totals_model    ``totals_predictions.pred_total`` - the dedicated totals research model (e.g. t002)
    winner_engine   ``predictions.pred_total`` - the winner engine's own score models (home + away points). This is a
                    stored points projection, not a conversion of the win probability.

Evidence used (decision time only; closing odds and later observations are never substitutes)
    stored with prediction   totals-model rows recorded with E3 evidence (``details_json['market']``): ONLY the
                             bookmaker entries stored when the prediction was made, each re-validated independently by
                             ``markets.validate_stored_evidence`` (verified identity, explicit UTC timestamps, captured
                             <= observed <= prediction, observed <= NBA_EDGE_DECISION_MAX_AGE_MINUTES (default 60)
                             before the prediction, before tipoff, one exact line with valid Over and Under prices).
                             Odds imported later can never be attached to such a prediction.
    re-derived               rows without stored evidence (winner engine; totals rows recorded before E3): the E1 reader
                             (``markets.select_total_lines``) restricted to snapshots and observations already STORED
                             when the prediction was made, with the same decision-time rules.
    Projections made at or after tipoff, without a stored fixture, or whose teams differ from the fixture are excluded.
    ``coverage`` lists every valid projection with its market-evidence status, the snapshots rejected for it (unique
    snapshot IDs) and the bookmaker lines that were stale at its decision time (unique game and bookmaker). The
    summary counts each rejected snapshot and each stale bookmaker line once, however many predictions share it.

Difference
    model_edge = model projected total - bookmaker total line (points). Labels are neutral: "Model above market",
    "Model below market", "Model aligned with market" (|edge| <= NBA_EDGE_TOTALS_ALIGNMENT_POINTS, default 2.0 points).
    A difference is a statistical comparison, never a recommendation or a guaranteed outcome.

Historical evaluation uses only settled records of the same source (totals_settlements outcome 'final' for the totals
model; settled actual points for winner-engine predictions). Market error is computed only where a decision-time line
existed. Sample sizes are always reported.
"""

from __future__ import annotations

import json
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
STORED, REDERIVED = "stored with prediction", "re-derived from odds stored before the prediction"
WITH_MARKET, NO_MARKET = "valid market evidence", "no valid market evidence"

COMPARISON_COLUMNS = ["source", "source_label", "prediction_id", "game_id", "game_date", "matchup", "tipoff_utc",
                      "model_version", "prediction_time_utc", "pred_total", "bookmaker", "bookmaker_name", "provider",
                      "line", "over_odds", "under_odds", "observed_at_utc", "captured_at_utc", "snapshot_id",
                      "age_at_prediction_min", "model_edge", "label", "freshness", "actual_total", "evidence_basis"]
COVERAGE_COLUMNS = ["source", "source_label", "prediction_id", "game_id", "game_date", "matchup", "model_version",
                    "prediction_time_utc", "pred_total", "status", "evidence_basis", "valid_bookmakers",
                    "rejected_snapshots", "stale_lines", "reason"]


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
            "away_team_id", "actual_total", "details_json"]
    frames = []
    if _has_table(db_path, "totals_predictions"):
        settled = "s.actual_total" if _has_table(db_path, "totals_settlements") else "NULL"
        join = ("LEFT JOIN totals_settlements s ON s.prediction_id = p.prediction_id AND s.outcome = 'final'"
                if settled != "NULL" else "")
        frames.append(read_sql_ro(
            f"SELECT 'totals_model' AS source, p.prediction_id, p.game_id, p.model_version, p.created_at_utc AS "
            f"created_raw, p.pred_total, p.home_team_id, p.away_team_id, {settled} AS actual_total, p.details_json "
            f"FROM totals_predictions p {join}", db_path=db_path))
    if _has_table(db_path, "predictions"):
        frames.append(read_sql_ro(
            "SELECT 'winner_engine' AS source, prediction_id, game_id, model_version, created_at AS created_raw, "
            "pred_total, home_team_id, away_team_id, CASE WHEN actual_home_pts IS NOT NULL AND actual_away_pts IS NOT "
            "NULL THEN actual_home_pts + actual_away_pts END AS actual_total, NULL AS details_json FROM predictions "
            "WHERE game_id IS NOT NULL",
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

def stored_market(details_json) -> dict | None:
    """The E3 evidence block stored with a totals prediction, or None if the prediction has none (pre-E3 row)."""
    try:
        d = json.loads(details_json) if details_json else {}
    except (TypeError, ValueError):
        return None
    return d.get("market") if isinstance(d, dict) and isinstance(d.get("market"), dict) else None


def _row(base: dict, e: dict, edge: float, threshold: float, fresh: str, basis: str, age) -> dict:
    return {**base, "bookmaker": e["bookmaker"], "bookmaker_name": e.get("bookmaker_name"),
            "provider": e.get("provider"), "line": float(e["line"]), "over_odds": float(e["over_odds"]),
            "under_odds": float(e["under_odds"]), "observed_at_utc": e["observed_at_utc"],
            "captured_at_utc": e["captured_at_utc"], "snapshot_id": int(e["snapshot_id"]),
            "age_at_prediction_min": age, "model_edge": round(edge, 4), "label": classify(edge, threshold),
            "freshness": fresh, "evidence_basis": basis}


def compare(db_path: Path | None = None, now=None, threshold: float | None = None) -> dict:
    """All valid decision-time model-vs-market comparisons, plus projections that could not be compared (with the
    reason), per-projection market-evidence coverage, best prices per exact line and the historical evaluation."""
    threshold = alignment_points() if threshold is None else float(threshold)
    now_ts = _ts(now or datetime.now(UTC))
    stale = pd.Timedelta(minutes=mcfg.stale_minutes())
    proj = load_projections(db_path)
    fx = _fixtures(db_path) if not proj.empty else pd.DataFrame()
    rows, unmatched, coverage = [], [], []
    all_rejected, all_stale = set(), set()

    def freshness(obs, tip):
        return CURRENT if (obs is not None and now_ts - obs <= stale and (tip is None or now_ts < tip)) else HISTORICAL

    for p in proj.to_dict(orient="records"):
        why = _projection_problem(p, fx)
        base = {"source": p["source"], "source_label": SOURCES[p["source"]], "prediction_id": int(p["prediction_id"]),
                "game_id": p["game_id"], "model_version": p["model_version"], "pred_total": p["pred_total"],
                "prediction_time_utc": _iso(_ts(p["created_raw"])) if _ts(p["created_raw"]) is not None else None}
        if why:
            unmatched.append({**base, "reason": why})
            continue
        f = fx.loc[p["game_id"]]
        tip = _ts(f["tipoff_utc"])
        base.update(game_date=f["game_date"], matchup=f"{f['away_team']} @ {f['home_team']}",
                    tipoff_utc=f["tipoff_utc"], actual_total=p["actual_total"])
        stored = stored_market(p.get("details_json")) if p["source"] == "totals_model" else None
        found, rejected, stale_lines, reasons = [], set(), set(), []
        if stored is not None:
            basis = STORED
            chk = M.validate_stored_evidence(stored, base["prediction_time_utc"], f["tipoff_utc"],
                                             game_id=p["game_id"], db_path=db_path)
            for e in chk["valid"]:
                found.append(_row(base, e, float(p["pred_total"]) - float(e["line"]), threshold,
                                  freshness(_ts(e["observed_at_utc"]), tip), basis, e["age_min"]))
            valid_sids = {int(e["snapshot_id"]) for e in chk["valid"]}
            for r in chk["rejected"]:
                if str(r["reason"]).startswith("duplicate"):
                    continue                                   # a repeated reference, not a rejected snapshot
                sid = r.get("snapshot_id")
                rejected.add(("snapshot", sid) if sid is not None and sid not in valid_sids else
                             ("entry", p["source"], base["prediction_id"], r.get("bookmaker")))
                if M.is_stale_reason(r["reason"]):
                    stale_lines.add((p["game_id"], r.get("bookmaker")))
            for i, r in enumerate(chk["recorded_rejections"]):
                rejected.add(("snapshot", int(r["snapshot_id"])) if r.get("snapshot_id") is not None else
                             ("recorded", p["source"], base["prediction_id"], i))
            stale_lines |= {(p["game_id"], b) for b, v in chk["unavailable"].items() if M.is_stale_reason(v)}
            if chk["status"] == M.EVIDENCE_NONE:
                reasons.append("no genuine decision-time totals line was stored when the prediction was made")
            reasons += sorted({f"rejected: {r['reason']}" for r in chk["rejected"]})
            reasons += sorted({str(v).rstrip(".") for v in chk["unavailable"].values()})
        else:
            basis = REDERIVED
            # only evidence already stored when the prediction was made (later imports never count)
            sel = M.select_total_lines(p["game_id"], base["prediction_time_utc"], db_path, now_ts,
                                       stored_before=base["prediction_time_utc"])
            for key, e in sorted(sel["bookmakers"].items()):
                d = e["decision"]
                if not d["available"]:
                    if M.is_stale_reason(d["reason"]):
                        stale_lines.add((p["game_id"], key))
                    reasons.append(str(d["reason"]).rstrip("."))
                    continue
                obs = _ts(d["observed_at_utc"])
                age = (round((_ts(base["prediction_time_utc"]) - obs).total_seconds() / 60, 1)
                       if obs is not None else None)
                found.append(_row(base, {**d, "bookmaker": key}, float(p["pred_total"]) - float(d["line"]), threshold,
                                  freshness(obs, tip), basis, age))
            rejected |= {("snapshot", int(r["snapshot_id"])) for r in sel["rejected"]}
            reasons = sorted(set(reasons))
            if sel.get("stored_after"):
                reasons.append(f"{len(sel['stored_after'])} snapshot(s) stored after the prediction not used")
            if p["source"] == "totals_model":
                reasons.insert(0, "no market evidence stored with this prediction (recorded before E3)")
        rows += found
        reason = None if found else ("no decision-time bookmaker line"
                                     + (f" ({'; '.join(dict.fromkeys(reasons))})" if reasons else ""))
        coverage.append({**{k: base.get(k) for k in COVERAGE_COLUMNS if k in base},
                         "status": WITH_MARKET if found else NO_MARKET, "evidence_basis": basis,
                         "valid_bookmakers": len(found), "rejected_snapshots": len(rejected),
                         "stale_lines": len(stale_lines), "reason": reason})
        all_rejected |= rejected
        all_stale |= stale_lines
        if not found:
            unmatched.append({**base, "reason": reason})
    comp = pd.DataFrame(rows, columns=COMPARISON_COLUMNS)
    cov = pd.DataFrame(coverage, columns=COVERAGE_COLUMNS)
    with_mk = int((cov["status"] == WITH_MARKET).sum()) if len(cov) else 0
    summary = {"projections": int(len(proj)), "with_market": with_mk, "without_market": int(len(proj)) - with_mk,
               "comparisons": int(len(comp)), "rejected_snapshots": len(all_rejected), "stale_lines": len(all_stale),
               "invalid_projections": int(len(proj)) - int(len(cov))}
    return {"comparisons": comp, "unmatched": pd.DataFrame(unmatched), "coverage": cov, "summary": summary,
            "best": best_prices(comp), "history": evaluate(proj, comp, fx), "threshold": threshold,
            "projections": int(len(proj)), "decision_max_age_minutes": mc.decision_max_age_minutes(),
            "decision_age_note": mc.decision_age_note()}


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
