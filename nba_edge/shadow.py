"""Side-by-side monitoring: a challenger NBA model predicts the same games as the live model, at the same moment.

The challenger is named by the ``challenger`` pointer in the model registry (set only on the owner's say-so with
``python -m nba_edge.shadow set <version>``). Its predictions go to ``shadow_predictions``: never shown as picks,
never used by accumulators or alerts, never settled into the tracker. ``side_by_side`` scores both models on
exactly the games both predicted, so a switch is judged on identical games rather than on different stretches of
the season.

The live model's chance is the one users saw (its live adjustment applied); the challenger's chance is what it
would have shown (its own live adjustment, which needs its own settled record first). Raw chances are kept too.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.db import get_connection, init_db, read_sql
from nba_edge.experiments import MIN_TEST_ROWS, paired_bootstrap, prob_metrics, verdict

POINTER = "challenger"


def challenger_version() -> str | None:
    """The registered challenger, if one is set and its model file is present."""
    from nba_edge.ml import registry
    v = registry._read_registry().get(POINTER)
    if not v:
        return None
    return v if (registry.models_dir() / v / "models.joblib").exists() else None


def set_challenger(version: str | None) -> None:
    """Point the registry's challenger at ``version`` (None clears it). The live model is not touched."""
    from nba_edge.ml import registry
    reg = registry._read_registry()
    if version is not None and version not in reg.get("versions", []):
        raise ValueError(f"unknown model version {version}")
    if version is not None and version in (reg.get("active"), reg.get("active_production")):
        raise ValueError(f"{version} is already the live model")
    reg[POINTER] = version
    registry._write_registry(reg)


def _neutral(v) -> bool:
    try:
        return bool(int(v)) if v is not None and not pd.isna(v) else False
    except (TypeError, ValueError):
        return False


def due(db_path: Path | None = None, version: str | None = None, now: datetime | None = None) -> pd.DataFrame:
    """Live-model predictions of games not started yet that the challenger has not predicted."""
    init_db(db_path)
    now = pd.Timestamp(now or datetime.now(UTC))
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    p = read_sql("""SELECT p.prediction_id, p.game_id, p.model_version, p.game_date, p.home_team_id, p.away_team_id,
                           f.tipoff_utc, f.status, f.is_neutral
                    FROM predictions p JOIN fixtures f ON f.game_id = p.game_id
                    WHERE p.game_id IS NOT NULL ORDER BY p.created_at, p.prediction_id""", path=db_path)
    if p.empty or not version:
        return p.iloc[0:0]
    p = p.drop_duplicates("game_id")
    done = set(read_sql("SELECT game_id FROM shadow_predictions WHERE model_version = ?", (version,),
                        path=db_path)["game_id"])
    tip = pd.to_datetime(p["tipoff_utc"], utc=True, errors="coerce")
    keep = (p["status"] == "scheduled") & (tip > now) & ~p["game_id"].isin(done) & (p["model_version"] != version)
    return p[keep].reset_index(drop=True)


def predict_shadows(db_path: Path | None = None, now: datetime | None = None, version: str | None = None) -> dict:
    """Challenger predictions for every upcoming game the live model has predicted. Returns counts."""
    version = version or challenger_version()
    out = {"challenger": version, "due": 0, "saved": 0, "errors": []}
    if not version:
        return out
    todo = due(db_path, version, now)
    out["due"] = int(len(todo))
    if todo.empty:
        return out
    from nba_edge.features import load_team_games
    from nba_edge.ml.predict import predict_matchup
    tg = load_team_games(db_path)
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    rows = []
    for r in todo.itertuples():
        try:
            pred = predict_matchup(int(r.home_team_id), int(r.away_team_id), str(r.game_date), version=version,
                                   db_path=db_path, tg=tg, neutral=_neutral(r.is_neutral))
        except Exception as exc:  # noqa: BLE001 - one bad game never stops the others
            out["errors"].append({"game_id": r.game_id, "error": f"{type(exc).__name__}: {exc}"})
            continue
        rows.append((r.game_id, version, r.model_version, int(r.prediction_id), stamp, str(r.game_date),
                     int(r.home_team_id), int(r.away_team_id), float(pred["home_win_prob"]),
                     float(pred.get("raw_home_win_prob", pred["home_win_prob"])),
                     float(pred["pred_home_pts"]), float(pred["pred_away_pts"])))
    if rows:
        with get_connection(db_path) as conn:
            cur = conn.executemany("INSERT OR IGNORE INTO shadow_predictions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
            out["saved"] = cur.rowcount
    return out


def paired_games(db_path: Path | None = None, version: str | None = None) -> pd.DataFrame:
    """Settled games both models predicted: one row per game with both chances and the result."""
    init_db(db_path)
    q = """SELECT s.game_id, s.game_date, s.model_version AS challenger, s.champion_version AS champion,
                  s.home_win_prob AS p_challenger, s.raw_home_win_prob AS p_challenger_raw,
                  p.home_win_prob AS p_champion, p.details_json, p.actual_home_pts, p.actual_away_pts
           FROM shadow_predictions s JOIN predictions p ON p.prediction_id = s.champion_prediction_id
           WHERE p.settled_at IS NOT NULL AND p.actual_home_pts IS NOT NULL AND p.actual_away_pts IS NOT NULL
             AND p.actual_home_pts <> p.actual_away_pts"""
    params: tuple = ()
    if version:
        q += " AND s.model_version = ?"
        params = (version,)
    d = read_sql(q + " ORDER BY s.game_date, s.game_id", params, path=db_path)
    if d.empty:
        return d
    import json

    def raw(js, fallback):
        try:
            v = (json.loads(js) if js else {}).get("raw_home_win_prob")
        except (TypeError, ValueError):
            v = None
        return float(v) if v is not None else float(fallback)
    d["p_champion_raw"] = [raw(js, p) for js, p in zip(d["details_json"], d["p_champion"])]
    d["home_win"] = (d["actual_home_pts"] > d["actual_away_pts"]).astype(int)
    return d.drop(columns=["details_json"])


def side_by_side(db_path: Path | None = None, version: str | None = None, min_games: int = MIN_TEST_ROWS) -> dict:
    """Both models scored on identical settled games, with a paired bootstrap on the difference.

    verdict: ``better`` / ``worse`` (challenger vs live model, 95% interval of the Brier difference clear of zero),
    ``no_clear_difference``, or ``too_few_games`` below ``min_games``."""
    version = version or challenger_version()
    d = paired_games(db_path, version)
    out = {"challenger": version, "games": int(len(d)), "min_games": min_games}
    if d.empty:
        out["verdict"] = "too_few_games"
        out["note"] = "No settled game has both a live and a challenger prediction yet."
        return out
    y = d["home_win"].to_numpy()
    out["champion"] = ", ".join(sorted(d["champion"].dropna().unique()))
    out["metrics"] = {"champion": prob_metrics(y, d["p_champion"]), "challenger": prob_metrics(y, d["p_challenger"]),
                      "champion_raw": prob_metrics(y, d["p_champion_raw"]),
                      "challenger_raw": prob_metrics(y, d["p_challenger_raw"])}
    for k, col in (("champion", "p_champion"), ("challenger", "p_challenger")):
        p = d[col].to_numpy(float)
        out["metrics"][k]["mean_confidence"] = float(np.mean(np.maximum(p, 1 - p)))
    out["comparison"] = paired_bootstrap(y, d["p_challenger"], d["p_champion"])
    out["verdict"] = verdict(len(d), out["comparison"], min_rows=min_games)
    out["from"], out["through"] = str(d["game_date"].min()), str(d["game_date"].max())
    b = out["comparison"]["brier"]
    out["note"] = {"better": "The challenger beat the live model on the same games.",
                   "worse": "The challenger did worse than the live model on the same games.",
                   "no_clear_difference": "No clear difference yet on the same games.",
                   "too_few_games": f"{len(d)} of {min_games} paired games so far; too early to judge."}[out["verdict"]]
    out["brier_diff"] = b["diff"]
    from nba_edge.ml.champion_gate import evaluate as gate   # the stricter promotion checks, never automatic
    g = gate(d)
    out["gate"] = {k: g.get(k) for k in ("decision", "passed", "checks", "reasons")}
    return out


def summary_table(res: dict) -> pd.DataFrame:
    """Rows for the app: model, games, picks right, average confidence, Brier, log loss."""
    m = res.get("metrics") or {}
    rows = []
    for key, label in (("champion", f"Live model ({res.get('champion', '')})"),
                       ("challenger", f"Challenger ({res.get('challenger', '')})")):
        if key in m:
            x = m[key]
            rows.append({"Model": label, "Games": x["n"], "Picks right": f"{x['accuracy']:.1%}",
                         "Avg confidence": f"{x['mean_confidence']:.1%}", "Brier": round(x["brier"], 4),
                         "Log loss": round(x["log_loss"], 4)})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["set"] and len(argv) == 2:
        set_challenger(argv[1])
        print(f"challenger: {argv[1]}")
    elif argv == ["clear"]:
        set_challenger(None)
        print("challenger cleared")
    elif argv == ["predict"]:
        print(predict_shadows())
    elif argv == ["report"]:
        print(side_by_side())
    else:
        print("usage: python -m nba_edge.shadow {set <version>|clear|predict|report}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
