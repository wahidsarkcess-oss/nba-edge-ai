"""Engine review on the live record (part 2): how well each part of the NBA engine did on settled games it had
not seen, using only information available before each game.

Sections
  * calibration: every adjustment method (none / slope / Platt / isotonic) fitted walk-forward (earlier dates
    only) and scored on identical games, plus the switching rule's verdict and reliability tables;
  * models: each model in the ensemble, the stored ensemble, an equal-weight average and the Elo baseline
    on the same games (the stored ensemble chance before the live adjustment);
  * scores: champion score errors (mean absolute error and bias) for home, away, total and margin.

Read-only: it changes no model, setting or prediction and writes only the report files it is asked to write.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.db.connection import read_sql
from nba_edge.experiments import prob_metrics
from nba_edge.ml import live_calibration as livecal
from nba_edge.ml.reliability import ece, reliability_table


def _live_frame(db_path: Path | None, version: str | None) -> pd.DataFrame:
    q = ("SELECT prediction_id, game_id, game_date, model_version, home_win_prob, elo_home_prob, details_json, "
         "pred_home_pts, pred_away_pts, actual_home_pts, actual_away_pts FROM predictions "
         "WHERE settled_at IS NOT NULL AND actual_home_pts IS NOT NULL AND actual_away_pts IS NOT NULL")
    params: tuple = ()
    if version:
        q, params = q + " AND model_version = ?", (version,)
    try:
        d = read_sql(q + " ORDER BY prediction_id", params, path=db_path)
    except Exception:  # noqa: BLE001 - an empty or old database has no record
        return pd.DataFrame()
    if d.empty:
        return d
    d = d.groupby("game_id").tail(1)
    d = d[d["actual_home_pts"] != d["actual_away_pts"]].sort_values(["game_date", "game_id"]).reset_index(drop=True)
    det = [json.loads(j) if j else {} for j in d["details_json"]]
    d["p_raw"] = [x.get("raw_home_win_prob", p) for x, p in zip(det, d["home_win_prob"])]
    d["model_probs"] = [x.get("model_probs") or {} for x in det]
    d["home_win"] = (d["actual_home_pts"] > d["actual_away_pts"]).astype(int)
    return d.drop(columns=["details_json"])


def _metrics(y, p) -> dict:
    p = np.asarray(p, float)
    m = prob_metrics(y, p)
    m["ece"] = ece(y, p)
    m["mean_confidence"] = float(np.mean(np.maximum(p, 1 - p)))
    return m


def review(db_path: Path | None = None, version: str | None = None, min_games: int = 60) -> dict:
    if version is None:
        from nba_edge.ml import registry
        version, _ = registry.deployment_version()
    d = _live_frame(db_path, version)
    out = {"version": version, "games": int(len(d))}
    if d.empty:
        out["note"] = "No settled live predictions for this version yet."
        return out
    out["from"], out["through"] = str(d["game_date"].min()), str(d["game_date"].max())
    y = d["home_win"].to_numpy(int)

    rec = d[["game_id", "game_date", "p_raw", "home_win"]].copy()
    comp = livecal.compare_methods(rec, min_games=min_games)
    out["calibration"] = {"comparison": comp, "decision": livecal.choose_method(comp)}
    wf = livecal.walk_forward(rec, livecal.METHOD, min_games)
    k = wf["p_cal"].notna().to_numpy()
    out["reliability"] = {"raw": reliability_table(y, d["p_raw"]).to_dict(orient="records"),
                          f"{livecal.METHOD}_walk_forward": reliability_table(
                              y[k], wf["p_cal"].to_numpy(float)[k]).to_dict(orient="records")}

    models = {"ensemble (stored weights)": _metrics(y, d["p_raw"])}
    mp = pd.DataFrame(list(d["model_probs"]))
    if not mp.empty and mp.notna().all(axis=None):
        for c in mp.columns:
            models[c] = _metrics(y, mp[c])
        models["equal weights"] = _metrics(y, mp.mean(axis=1))
    if d["elo_home_prob"].notna().all():
        models["Elo baseline"] = _metrics(y, d["elo_home_prob"])
    models["coin flip (50%)"] = _metrics(y, np.full(len(y), 0.5))
    out["models"] = models

    scores = {}
    for name, pred, act in (("home", d["pred_home_pts"], d["actual_home_pts"]),
                            ("away", d["pred_away_pts"], d["actual_away_pts"]),
                            ("total", d["pred_home_pts"] + d["pred_away_pts"], d["actual_home_pts"] + d["actual_away_pts"]),
                            ("margin", d["pred_home_pts"] - d["pred_away_pts"], d["actual_home_pts"] - d["actual_away_pts"])):
        err = (pred - act).to_numpy(float)
        err = err[~np.isnan(err)]
        if len(err):
            scores[name] = {"n": int(len(err)), "mae": float(np.mean(np.abs(err))), "bias": float(np.mean(err)),
                            "residual_sd": float(np.std(err))}
    out["scores"] = scores
    return out


def to_markdown(r: dict) -> str:
    lines = [f"# Engine review: {r.get('version')}", ""]
    if not r.get("games"):
        return "\n".join(lines + [r.get("note", "No data.")])
    lines += [f"{r['games']} settled live games, {r['from']} to {r['through']}.", "", "## Calibration (walk-forward)", ""]
    comp = r["calibration"]["comparison"]
    lines += [f"{comp.get('games', 0)} identical games. Current method: {comp.get('current')}.", "",
              "| Method | Brier | Log loss | ECE | Avg confidence | Log loss vs current (95% range) |",
              "|---|---|---|---|---|---|"]
    for m, row in (comp.get("methods") or {}).items():
        vs = row.get("vs_current", {}).get("log_loss")
        vs_s = f"{vs['diff']:+.4f} [{vs['ci_low']:+.4f}, {vs['ci_high']:+.4f}]" if vs else "-"
        lines.append(f"| {m} | {row['brier']:.4f} | {row['log_loss']:.4f} | {row['ece']:.3f} | "
                     f"{row['mean_confidence']:.1%} | {vs_s} |")
    dec = r["calibration"]["decision"]
    lines += ["", f"Decision: keep **{dec['method']}**" + (" (switch)" if dec["switch"] else ""), ""]
    lines += [f"- {x}" for x in dec["reasons"]]
    lines += ["", "## Models on the same games", "", "| Model | Picks right | Brier | Log loss | ECE | Avg confidence |",
              "|---|---|---|---|---|---|"]
    for m, x in r["models"].items():
        lines.append(f"| {m} | {x['accuracy']:.1%} | {x['brier']:.4f} | {x['log_loss']:.4f} | {x['ece']:.3f} | "
                     f"{x['mean_confidence']:.1%} |")
    lines += ["", "## Scores (champion)", "", "| Target | Games | MAE | Bias | Residual spread |", "|---|---|---|---|---|"]
    for t, x in r["scores"].items():
        lines.append(f"| {t} | {x['n']} | {x['mae']:.2f} | {x['bias']:+.2f} | {x['residual_sd']:.2f} |")
    lines += ["", "## Reliability, raw chances", "", "| Band | Games | Stated | Won |", "|---|---|---|---|"]
    for b in r["reliability"]["raw"]:
        if b["count"]:
            lines.append(f"| {b['bin_low']:.1f}-{b['bin_high']:.1f} | {b['count']} | {b['mean_predicted']:.1%} | "
                         f"{b['observed']:.1%} |")
    return "\n".join(lines) + "\n"
