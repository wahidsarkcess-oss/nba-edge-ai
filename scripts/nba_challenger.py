"""Train and judge an NBA challenger model against the deployed one, without touching production.

Reads a copy of the database (read-only), trains challengers into ``--out`` (never the app's model folder or
the data-store release) and writes ``report.md`` / ``report.json`` comparing them with the deployed model on
the same live games the deployed model really predicted.

Challenger recipe (all fixed before looking at the live games):
  * no lineup features (the deployed model trained on who actually played, but predicts from injury reports),
  * recency weights: a game's weight halves every ``--half-life`` seasons back,
  * Elo home advantage picked by Elo log loss on the last three *completed* seasons only,
  * the in-progress season's finished games added to the final fit (deployable model only).

Checks:
  C0  trained on completed seasons only (like the deployed model) and scored on every live game the
      deployed model predicted and has a result for.
  C1  also trained on this season's games before ``--split-date``; scored on live games from that date on.
  C2  the deployable challenger, trained on every finished game. Saved under ``--out/models`` and NOT
      activated anywhere. It replaces the deployed model only on the owner's yes.

Usage: python scripts/nba_challenger.py --db nba_edge.db --base-models artifacts/models --out challenger
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

HCA_GRID = (40.0, 60.0, 80.0, 100.0)


def _clip(p):
    return np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)


def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), _clip(p)
    return {"games": int(len(y)),
            "brier": float(np.mean((p - y) ** 2)),
            "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
            "hit_rate": float(np.mean((p >= 0.5) == (y == 1))),
            "mean_confidence": float(np.mean(np.maximum(p, 1 - p)))}


def choose_hca(db: Path, base_cfg, seasons: list[str]) -> tuple[float, dict]:
    """Elo home advantage with the lowest Elo log loss on ``seasons`` (completed seasons only)."""
    from dataclasses import replace

    from nba_edge.ml.training import load_matchups
    scores = {}
    for hca in HCA_GRID:
        cfg = replace(base_cfg, elo_home_advantage=hca, lineup_features=False)
        m, _ = load_matchups(db, cfg)
        m = m[m["season"].isin(seasons) & m["home_win"].notna()]
        scores[hca] = metrics(m["home_win"].astype(int), m["elo_home_prob"])["log_loss"]
    best = min(scores, key=scores.get)
    return best, {str(k): round(v, 5) for k, v in scores.items()}


def ensemble_probs(res, X: pd.DataFrame) -> np.ndarray:
    w = {n: float(res.class_weights.get(n, 0.0)) for n in res.classifiers}
    names = [n for n in w if w[n] > 0] or list(w)
    tot = sum(w[n] for n in names)
    weights = {n: (w[n] / tot if tot > 0 else 1 / len(names)) for n in names}
    return sum(weights[n] * res.classifiers[n].predict_proba_home(X) for n in names)


def live_record(db: Path, version: str) -> pd.DataFrame:
    from nba_edge.ml import live_calibration as livecal
    rec = livecal.load_live_record(version, before="2999-01-01", db_path=db)
    adj = []
    for r in rec.itertuples():   # what the honest-confidence step would have shown, with only earlier games
        cal = livecal.live_calibration(version, before=r.game_date, db_path=db, record=rec)
        adj.append(livecal.adjust(r.p_raw, cal) if cal.get("active") else np.nan)
    rec = rec.copy()
    rec["p_adjusted"] = adj
    return rec


def compare(rec: pd.DataFrame, m: pd.DataFrame, X: pd.DataFrame, res, label: str) -> dict:
    rows = m.reset_index(drop=True)
    idx = rows.index[rows["game_id"].isin(rec["game_id"])]
    p = pd.Series(ensemble_probs(res, X.loc[idx]), index=rows.loc[idx, "game_id"].to_numpy())
    r = rec[rec["game_id"].isin(p.index)].copy()
    r["p_challenger"] = p.reindex(r["game_id"]).to_numpy()
    y = r["home_win"].astype(int)
    out = {"label": label, "deployed_raw": metrics(y, r["p_raw"]), "challenger": metrics(y, r["p_challenger"])}
    a = r[r["p_adjusted"].notna()]
    if len(a):
        ya = a["home_win"].astype(int)
        out["on_adjusted_games"] = {"deployed_adjusted": metrics(ya, a["p_adjusted"]),
                                    "deployed_raw": metrics(ya, a["p_raw"]),
                                    "challenger": metrics(ya, a["p_challenger"])}
    # paired bootstrap on the Brier difference (challenger minus deployed raw), by game
    rng = np.random.default_rng(7)
    d = (r["p_challenger"] - y) ** 2 - (r["p_raw"] - y) ** 2
    boots = [float(d.sample(len(d), replace=True, random_state=int(rng.integers(1e9))).mean()) for _ in range(2000)]
    out["brier_diff"] = {"mean": float(d.mean()), "ci95": [float(np.percentile(boots, 2.5)),
                                                          float(np.percentile(boots, 97.5))]}
    out["from"], out["to"] = str(r["game_date"].min()), str(r["game_date"].max())
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True, type=Path)
    ap.add_argument("--base-models", type=Path, default=None, help="folder with the deployed model (read-only)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--half-life", type=float, default=3.0)
    ap.add_argument("--split-date", default="2026-12-01")
    ap.add_argument("--quick", action="store_true", help="fewer trees (for a smoke test)")
    ap.add_argument("--save-into", type=Path, default=None,
                    help="model folder (a copy of the deployed registry) to save C2 into, so its version number "
                         "follows the deployed ones; it is never activated there")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)

    from dataclasses import replace

    from nba_edge.ml.audit import audit_database
    from nba_edge.ml.config import TrainingConfig
    from nba_edge.ml.training import _prepare, current_seasons, load_matchups, run_production

    deployed, base_cfg = None, TrainingConfig()
    if a.base_models and (a.base_models / "registry.json").exists():
        reg = json.loads((a.base_models / "registry.json").read_text())
        deployed = reg.get("active_production") or reg.get("active")
        meta = json.loads((a.base_models / deployed / "metadata.json").read_text())
        base_cfg = TrainingConfig.from_dict(meta["config"])
    if a.quick:
        base_cfg = replace(base_cfg, n_estimators=40)

    audit = audit_database(a.db, base_cfg)
    complete = sorted(audit.complete_seasons)
    current = current_seasons(audit)
    hca, hca_scores = choose_hca(a.db, base_cfg, complete[-3:])
    cfg = replace(base_cfg, lineup_features=False, season_half_life=a.half_life, elo_home_advantage=hca,
                  include_current_season=True)
    report = {"deployed_version": deployed, "complete_seasons": complete, "current_seasons": current,
              "hca_log_loss_last_3_completed": hca_scores, "chosen_hca": hca,
              "challenger_config": {k: v for k, v in cfg.to_dict().items()
                                    if k in ("lineup_features", "season_half_life", "elo_home_advantage",
                                             "include_current_season", "n_estimators")}}

    m_all, mstats = load_matchups(a.db, cfg)
    mp, Xp = _prepare(m_all, cfg)
    rec = live_record(a.db, deployed) if deployed else pd.DataFrame()
    report["live_games_with_results"] = int(len(rec))

    print("C0: completed seasons only", flush=True)
    res0 = run_production(m_all, complete, cfg)
    if len(rec):
        report["C0"] = compare(rec, mp, Xp, res0, "Trained on completed seasons only")

    print("C1: plus this season before split date", flush=True)
    early = m_all[m_all["game_date"].astype(str) < a.split_date]
    res1 = run_production(early, complete, cfg, final_extra=current)
    if len(rec):
        late = rec[rec["game_date"].astype(str) >= a.split_date]
        if len(late):
            report["C1"] = compare(late, mp, Xp, res1, f"Also trained on this season before {a.split_date}")

    print("C2: deployable challenger on every finished game", flush=True)
    res2 = run_production(m_all, complete, cfg, final_extra=current)
    os.environ["NBA_EDGE_MODELS_DIR"] = str((a.save_into or a.out / "models").resolve())
    from nba_edge.ml.registry import save_version
    report["C2_version"] = save_version(res2, cfg, audit, mstats, activate=False)
    report["C2_out_of_sample_check"] = {k: res2.validation.get(k) for k in ("ensemble", "baseline_elo")}

    (a.out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    (a.out / "report.md").write_text(to_markdown(report))
    print(to_markdown(report))
    return 0


def _row(name, mt):
    return (f"| {name} | {mt['games']} | {mt['brier']:.4f} | {mt['log_loss']:.4f} | {mt['hit_rate']:.1%} "
            f"| {mt['mean_confidence']:.1%} |")


def to_markdown(r: dict) -> str:
    head = "| Model | Games | Brier | Log loss | Picks right | Avg confidence |\n|---|---|---|---|---|---|"
    lines = [f"# NBA challenger vs {r.get('deployed_version')}", "",
             f"Elo home advantage chosen: **{r['chosen_hca']}** (Elo log loss on the last three completed "
             f"seasons: {r['hca_log_loss_last_3_completed']}).",
             f"Challenger settings: {r['challenger_config']}.", "",
             "Lower Brier and log loss are better. Avg confidence close to 'Picks right' means honest confidence.",
             ""]
    for key in ("C0", "C1"):
        c = r.get(key)
        if not c:
            continue
        lines += [f"## {key}: {c['label']} (live games {c['from']} to {c['to']})", "", head,
                  _row("Deployed (as predicted live)", c["deployed_raw"]), _row("Challenger", c["challenger"])]
        if c.get("on_adjusted_games"):
            o = c["on_adjusted_games"]
            lines += ["", "Games where the live adjustment was active:", "", head,
                      _row("Deployed raw", o["deployed_raw"]), _row("Deployed adjusted", o["deployed_adjusted"]),
                      _row("Challenger", o["challenger"])]
        b = c["brier_diff"]
        lines += ["", f"Brier difference (challenger minus deployed): {b['mean']:+.4f}, 95% range "
                      f"{b['ci95'][0]:+.4f} to {b['ci95'][1]:+.4f}. Below zero means the challenger did better.",
                  ""]
    lines += [f"Deployable challenger saved as **{r.get('C2_version')}** (not activated).", "",
              "The live adjustment is fitted per model version on that version's own settled live picks, so a "
              "newly deployed model starts unadjusted until it has its own record."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
