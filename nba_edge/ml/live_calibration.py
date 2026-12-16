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


def live_calibration(model_version: str | None, before: str | None = None, db_path: Path | None = None,
                     record: pd.DataFrame | None = None) -> dict:
    """Calibration for one model version, fitted only on games before ``before``."""
    rec = load_live_record(model_version, before, db_path) if record is None else record
    if record is not None and before is not None and len(rec):   # a passed-in record never leaks later games
        rec = rec[rec["game_date"].astype(str) < str(before)[:10]]
    n = int(len(rec))
    out = {"model_version": model_version, "games": n, "min_games": MIN_GAMES, "slope": 1.0, "active": False,
           "through": str(rec["game_date"].max()) if n else None}
    if n < MIN_GAMES:
        out["note"] = f"Not adjusted yet: {n} of {MIN_GAMES} settled live picks needed."
        return out
    a = fit_slope(rec["p_raw"], rec["home_win"])
    out.update(slope=a, active=a < MAX_SLOPE,
               hit_rate=float(np.mean((rec["p_raw"] >= 0.5) == (rec["home_win"] == 1))),
               mean_confidence_raw=float(np.mean(np.maximum(rec["p_raw"], 1 - rec["p_raw"]))))
    out["note"] = (f"Chances pulled toward 50% to match {n} settled live picks." if out["active"]
                   else f"No adjustment needed after {n} settled live picks.")
    return out


def adjust(p_home: float, cal: dict | None) -> float:
    """Apply a calibration to a raw home-win chance. Never changes the picked side."""
    if not cal or not cal.get("active"):
        return float(p_home)
    return float(_sigmoid(cal["slope"] * _logit(p_home)))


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
