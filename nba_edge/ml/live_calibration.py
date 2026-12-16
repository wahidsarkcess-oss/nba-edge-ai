"""Honest confidence from the model's own live record (upgrade Phase 1, fix 1).

The audit found the NBA ensemble overconfident in live use: settled picks averaged 69% confidence
but won 59%. The per-pick "reliability" band also came from the 2025-26 test season, which was
scored with lineups known after the game, so it looked better than live play.

This module does two things, both from settled live predictions of the *same model version* and
only from games played *before* the game being predicted (a strict date cut, so nothing leaks):

* ``live_calibration`` fits one number, a slope ``a`` on the log-odds scale, so the shown chance is
  ``sigmoid(a * logit(p_raw))``. ``a`` is capped at 1, so the adjustment can only pull a chance
  toward 50%, never push it further out, and it never changes which team is picked. The fit is
  shrunk toward "no change" (a ridge penalty) and is used only once ``MIN_GAMES`` picks have
  settled. Walk-forward on the live record (Nov 15 - Dec 16, 127 scored games) it lowered the
  Brier score from 0.250 to 0.240.
* ``live_band`` reports how picks at a similar confidence actually did live, in place of the
  test-season band.

The raw ensemble chance is always kept beside the adjusted one.

Upgrade part 2 (Dec 16 2026) compared four ways of adjusting the chance on the same live games, each fitted only on
games before the day it scored (``walk_forward`` / ``compare_methods``): none, this slope, Platt scaling (slope plus
an intercept, also pulled toward "no change") and isotonic regression. On 127 scored games the slope had the best
log loss; Platt was level (Brier +0.002, 95% range -0.001 to +0.005) and isotonic clearly worse (it overfits a
couple of hundred games). So ``METHOD`` stays "slope". ``choose_method`` is the rule for ever switching: another
method must beat the current one on at least ``MIN_COMPARE_GAMES`` identical walk-forward games with a 95% bootstrap
chance of a lower log loss and a lower Brier score. A switch is a code change the owner approves, never automatic.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.db import read_sql

MIN_GAMES = 100        # settled live picks needed before any adjustment is applied
RIDGE = 2.0            # pull toward slope 1 (no change); larger = more cautious
MIN_SLOPE, MAX_SLOPE = 0.25, 1.0
BAND = 0.05            # +/- confidence band for the live record of similar picks
MIN_BAND_GAMES = 15    # below this the live band is not shown as evidence
METHOD = "slope"       # chosen on the live record (see the module notes); "platt" is the tested alternative
METHODS = ("none", "slope", "platt", "isotonic")
MAX_INTERCEPT = 0.5    # Platt intercept bound on the log-odds scale
MIN_COMPARE_GAMES = 80   # walk-forward games needed before choose_method may recommend a different method


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Same formula as nba_edge.ml.evaluation.wilson_interval, kept here so this module needs no scikit-learn."""
    if n == 0:
        return (float("nan"), float("nan"))
    phat = successes / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return (float(centre - half), float(centre + half))


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def _raw_prob(row) -> float:
    """The model's own chance for a stored prediction.

    Rows saved after this change store the adjusted chance in ``home_win_prob`` and the raw one in
    ``details_json``; older rows hold the raw chance in ``home_win_prob``."""
    try:
        d = json.loads(row["details_json"] or "{}")
    except (TypeError, ValueError):
        d = {}
    raw = d.get("raw_home_win_prob")
    return float(raw) if raw is not None else float(row["home_win_prob"])


def load_live_record(model_version: str | None = None, before: str | None = None,
                     db_path: Path | None = None) -> pd.DataFrame:
    """Settled live predictions (last one per game), with the raw model chance and the result.

    ``before``: only games played strictly before this date (YYYY-MM-DD)."""
    q = ("SELECT prediction_id, game_id, game_date, model_version, home_win_prob, details_json, uncertainty, "
         "actual_home_pts, actual_away_pts FROM predictions WHERE settled_at IS NOT NULL AND game_id IS NOT NULL "
         "AND actual_home_pts IS NOT NULL AND actual_away_pts IS NOT NULL")
    params: list = []
    if model_version:
        q += " AND model_version = ?"
        params.append(model_version)
    if before:
        q += " AND game_date < ?"
        params.append(str(before)[:10])
    try:
        df = read_sql(q + " ORDER BY prediction_id", tuple(params), path=db_path)
    except Exception:
        return pd.DataFrame(columns=["game_id", "game_date", "p_raw", "home_win", "uncertainty"])
    if df.empty:
        return pd.DataFrame(columns=["game_id", "game_date", "p_raw", "home_win", "uncertainty"])
    df = df.groupby(["game_id", "model_version"]).tail(1)
    df = df[df["actual_home_pts"] != df["actual_away_pts"]].copy()
    df["p_raw"] = [_raw_prob(r) for r in df.to_dict(orient="records")]
    df["home_win"] = (df["actual_home_pts"] > df["actual_away_pts"]).astype(int)
    return df[["game_id", "game_date", "p_raw", "home_win", "uncertainty"]].reset_index(drop=True)


def fit_slope(p_raw, home_win, ridge: float = RIDGE) -> float:
    """Slope a for sigmoid(a * logit(p)), fitted by penalised maximum likelihood, kept in [MIN_SLOPE, 1]."""
    z, y = _logit(p_raw), np.asarray(home_win, dtype=float)
    if len(z) == 0:
        return 1.0
    a = 1.0
    for _ in range(50):
        s = _sigmoid(a * z)
        grad = float(np.sum((s - y) * z) + ridge * (a - 1.0))
        hess = float(np.sum(s * (1 - s) * z * z) + ridge)
        step = grad / hess
        a -= step
        if abs(step) < 1e-10:
            break
    return float(min(MAX_SLOPE, max(MIN_SLOPE, a)))


def fit_platt(p_raw, home_win, ridge: float = RIDGE) -> tuple[float, float]:
    """Slope a and intercept b for sigmoid(a * logit(p) + b), penalised toward (1, 0); a in [MIN_SLOPE, 1],
    |b| <= MAX_INTERCEPT. Unlike the slope alone, the intercept can move a chance across 50%."""
    z, y = _logit(p_raw), np.asarray(home_win, dtype=float)
    a, b = 1.0, 0.0
    if len(z) == 0:
        return a, b
    for _ in range(100):
        s = _sigmoid(a * z + b)
        r, w = s - y, s * (1 - s)
        g = np.array([np.sum(r * z) + ridge * (a - 1.0), np.sum(r) + ridge * b])
        h = np.array([[np.sum(w * z * z) + ridge, np.sum(w * z)], [np.sum(w * z), np.sum(w) + ridge]])
        step = np.linalg.solve(h, g)
        a, b = a - step[0], b - step[1]
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(min(MAX_SLOPE, max(MIN_SLOPE, a))), float(min(MAX_INTERCEPT, max(-MAX_INTERCEPT, b)))


def live_calibration(model_version: str | None, before: str | None = None, db_path: Path | None = None,
                     record: pd.DataFrame | None = None, method: str | None = None) -> dict:
    """Calibration for one model version, fitted only on games before ``before``.

    ``method``: "slope" (default, ``METHOD``) or "platt"; "none" switches the adjustment off."""
    method = method or METHOD
    if method not in ("none", "slope", "platt"):
        raise ValueError(f"live calibration method must be none, slope or platt, not {method}")
    rec = load_live_record(model_version, before, db_path) if record is None else record
    if record is not None and before is not None and len(rec):   # a passed-in record never leaks later games
        rec = rec[rec["game_date"].astype(str) < str(before)[:10]]
    n = int(len(rec))
    out = {"model_version": model_version, "games": n, "min_games": MIN_GAMES, "slope": 1.0, "intercept": 0.0,
           "method": method, "active": False, "through": str(rec["game_date"].max()) if n else None}
    if method == "none":
        out["note"] = "Live adjustment switched off."
        return out
    if n < MIN_GAMES:
        out["note"] = f"Not adjusted yet: {n} of {MIN_GAMES} settled live picks needed."
        return out
    if method == "platt":
        a, b = fit_platt(rec["p_raw"], rec["home_win"])
    else:
        a, b = fit_slope(rec["p_raw"], rec["home_win"]), 0.0
    out.update(slope=a, intercept=b, active=bool(a < MAX_SLOPE or abs(b) > 1e-9),
               hit_rate=float(np.mean((rec["p_raw"] >= 0.5) == (rec["home_win"] == 1))),
               mean_confidence_raw=float(np.mean(np.maximum(rec["p_raw"], 1 - rec["p_raw"]))))
    out["note"] = (f"Chances pulled toward 50% to match {n} settled live picks." if out["active"]
                   else f"No adjustment needed after {n} settled live picks.")
    return out


def adjust(p_home: float, cal: dict | None) -> float:
    """Apply a calibration to a raw home-win chance. The slope alone never changes the picked side; a Platt
    intercept (only if that method is ever chosen) can."""
    if not cal or not cal.get("active"):
        return float(p_home)
    return float(_sigmoid(cal["slope"] * _logit(p_home) + float(cal.get("intercept") or 0.0)))


def walk_forward(record: pd.DataFrame, method: str = METHOD, min_games: int = MIN_GAMES) -> pd.DataFrame:
    """Out-of-sample adjusted chances: each game is adjusted with a fit on games from **earlier dates only**.

    Returns the record (in date order) with ``p_cal`` (NaN until ``min_games`` earlier games exist). Methods:
    none, slope, platt, isotonic (bounded 0.01-0.99, for comparison only - it is never used live)."""
    rec = record.sort_values(["game_date", "game_id"], kind="stable").reset_index(drop=True)
    p = rec["p_raw"].to_numpy(float)
    y = rec["home_win"].to_numpy(int)
    dates = rec["game_date"].astype(str).to_numpy()
    out = np.full(len(rec), np.nan)
    for day in pd.unique(dates):
        idx = np.flatnonzero(dates == day)
        tr = dates < day
        if tr.sum() < min_games:
            continue
        if method == "none":
            out[idx] = p[idx]
        elif method == "slope":
            out[idx] = _sigmoid(fit_slope(p[tr], y[tr]) * _logit(p[idx]))
        elif method == "platt":
            a, b = fit_platt(p[tr], y[tr])
            out[idx] = _sigmoid(a * _logit(p[idx]) + b)
        elif method == "isotonic":
            from sklearn.isotonic import IsotonicRegression
            iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip").fit(p[tr], y[tr])
            out[idx] = iso.predict(p[idx])
        else:
            raise ValueError(f"unknown method {method}")
    return rec.assign(p_cal=out)


def compare_methods(record: pd.DataFrame, methods=METHODS, min_games: int = 60) -> dict:
    """Every method scored on the same walk-forward games (Brier, log loss, calibration error, average
    confidence), with a paired bootstrap of each method against the current ``METHOD``."""
    from nba_edge.experiments import paired_bootstrap, prob_metrics
    from nba_edge.ml.reliability import ece
    runs = {m: walk_forward(record, m, min_games) for m in methods}
    if METHOD not in runs:
        runs[METHOD] = walk_forward(record, METHOD, min_games)
    mask = np.ones(len(runs[METHOD]), bool)
    for r in runs.values():
        mask &= r["p_cal"].notna().to_numpy()
    y = runs[METHOD]["home_win"].to_numpy(int)[mask]
    out = {"games": int(mask.sum()), "current": METHOD, "methods": {}}
    if not mask.any():
        return out
    base = runs[METHOD]["p_cal"].to_numpy(float)[mask]
    for m, r in runs.items():
        p = r["p_cal"].to_numpy(float)[mask]
        row = prob_metrics(y, p)
        row["ece"] = ece(y, p)
        row["mean_confidence"] = float(np.mean(np.maximum(p, 1 - p)))
        if m != METHOD:
            row["vs_current"] = paired_bootstrap(y, p, base)
        out["methods"][m] = row
    out["from"] = str(runs[METHOD]["game_date"][mask].min())
    out["through"] = str(runs[METHOD]["game_date"][mask].max())
    return out


def choose_method(comparison: dict, min_games: int = MIN_COMPARE_GAMES, min_prob: float = 0.95) -> dict:
    """The rule for switching the live adjustment: a method replaces the current one only if, on at least
    ``min_games`` identical walk-forward games, its log loss is lower with bootstrap probability >= ``min_prob``
    and its Brier score is lower too. Accuracy plays no part. Returns {method, switch, reasons}."""
    cur = comparison.get("current", METHOD)
    n = int(comparison.get("games", 0))
    reasons = []
    if n < min_games:
        return {"method": cur, "switch": False,
                "reasons": [f"only {n} of {min_games} walk-forward games: keep {cur}"]}
    best, best_ll = None, None
    for m, row in (comparison.get("methods") or {}).items():
        if m == cur or "vs_current" not in row:
            continue
        c = row["vs_current"]
        if c["log_loss"]["p_new_better"] < min_prob:
            reasons.append(f"{m}: log loss not clearly better (chance {c['log_loss']['p_new_better']:.2f})")
            continue
        if c["brier"]["diff"] >= 0:
            reasons.append(f"{m}: Brier score not lower")
            continue
        if best is None or row["log_loss"] < best_ll:
            best, best_ll = m, row["log_loss"]
    if best is None:
        return {"method": cur, "switch": False, "reasons": reasons + [f"keep {cur}"]}
    return {"method": best, "switch": True, "reasons": reasons + [f"{best} beat {cur} on {n} identical games"]}


def live_band(confidence_raw: float, record: pd.DataFrame) -> dict | None:
    """How live picks with a similar raw confidence actually did (Wilson 95% range)."""
    if record is None or record.empty:
        return None
    conf = np.maximum(record["p_raw"], 1 - record["p_raw"])
    lo_b, hi_b = confidence_raw - BAND, confidence_raw + BAND
    sub = record[(conf >= lo_b) & (conf <= hi_b)]
    if len(sub) < MIN_BAND_GAMES:
        return None
    correct = int(((sub["p_raw"] >= 0.5) == (sub["home_win"] == 1)).sum())
    lo, hi = wilson_interval(correct, len(sub))
    return {"games": int(len(sub)), "correct": correct, "accuracy": correct / len(sub), "ci_low": lo, "ci_high": hi,
            "band": [lo_b, hi_b], "source": "live", "since": str(sub["game_date"].min()),
            "through": str(sub["game_date"].max()),
            "label": f"Live record {sub['game_date'].min()} to {sub['game_date'].max()}"}


def label_hit_rates(model_version: str | None = None, db_path: Path | None = None) -> dict:
    """Live won/settled counts for each confidence label as it was recorded (toss-up, lean, ...)."""
    rec = load_live_record(model_version, None, db_path)
    if rec.empty:
        return {}
    rec = rec.assign(ok=((rec["p_raw"] >= 0.5) == (rec["home_win"] == 1)).astype(int))
    out = {}
    for lab, g in rec.groupby(rec["uncertainty"].fillna("")):
        if lab:
            out[str(lab)] = {"correct": int(g["ok"].sum()), "games": int(len(g)), "rate": float(g["ok"].mean())}
    return out


def label_chip_text(label: str, rates: dict) -> str:
    """'lean' -> 'lean · 64% live (54)' when there is a live record for that label."""
    r = (rates or {}).get(label)
    if not r or r["games"] < 10:
        return label
    return f"{label} · {r['rate']:.0%} live ({r['games']})"
