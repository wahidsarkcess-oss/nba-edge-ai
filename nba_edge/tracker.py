"""Phase 3 Module 7 - permanent prediction history.

* Every prediction is a new row and is immutable (a SQLite trigger rejects any UPDATE of
  prediction fields or DELETE).
* A fixture can be predicted only once per model version (unique index); asking again returns
  the existing prediction instead of adding or overwriting a row. A new model version may
  predict the same fixture again as a separate row. Manual predictions (no game_id) are exempt.
* ``settle`` only fills the outcome columns once the final score is known (from the
  imported team_games table or a final fixture).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.db import get_connection, init_db, read_sql


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _json_safe(o):
    if isinstance(o, dict):
        return {str(k): _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if hasattr(o, "item"):
        o = o.item()
    if isinstance(o, float) and o != o:
        return None
    return o


class DuplicatePredictionError(RuntimeError):
    def __init__(self, prediction_id: int, game_id: str, model_version: str):
        self.prediction_id = prediction_id
        super().__init__(f"Game {game_id} was already predicted by {model_version} "
                         f"(prediction #{prediction_id}); the original record is kept.")


def existing_prediction(game_id: str | None, model_version: str, db_path: Path | None = None) -> int | None:
    if not game_id:
        return None
    r = read_sql("SELECT prediction_id FROM predictions WHERE game_id=? AND model_version=?",
                 (game_id, model_version), path=db_path)
    return int(r["prediction_id"].iloc[0]) if len(r) else None


def record_prediction(pred: dict, game_id: str | None = None, tipoff_utc: str | None = None,
                      source: str = "manual", db_path: Path | None = None) -> int:
    """Append a prediction. Raises DuplicatePredictionError if this fixture already has a prediction
    from the same model version."""
    init_db(db_path)
    prior = existing_prediction(game_id, pred["version"], db_path)
    if prior is not None:
        raise DuplicatePredictionError(prior, game_id, pred["version"])
    iv = pred.get("intervals") or {}

    def ivl(k, i):
        return iv[k][i] if k in iv else None

    details = {k: pred.get(k) for k in ("model_probs", "weights", "models_agreeing", "models_total", "model_spread",
                                        "confidence_downgrades", "reliability", "inputs", "interval_source",
                                        "lineup_scenarios", "data_through", "raw_home_win_prob",
                                        "live_calibration", "neutral_site", "intervals_raw", "score_source",
                                        "champion_scores", "score_challenger", "uncertainty_report")}
    lu = pred.get("lineup") or {}
    details["lineup"] = {"uses_lineup": lu.get("uses_lineup"), "notes": lu.get("notes"),
                         "out": {s: t.get("out") for s, t in (lu.get("teams") or {}).items()},
                         "uncertain": {s: t.get("uncertain_rotation_players") for s, t in (lu.get("teams") or {}).items()},
                         "estimated_effect": lu.get("estimated_effect")}
    row = {
        "game_id": game_id, "created_at": _now(), "model_version": pred["version"],
        "model_kind": pred.get("model_kind", "research"), "game_date": pred["game_date"], "tipoff_utc": tipoff_utc,
        "home_team_id": pred["home_team_id"], "away_team_id": pred["away_team_id"],
        "home_team": pred["home_team"], "away_team": pred["away_team"],
        "home_win_prob": pred["home_win_prob"], "away_win_prob": pred["away_win_prob"],
        "pred_home_pts": pred["pred_home_pts"], "pred_away_pts": pred["pred_away_pts"],
        "pred_total": pred["pred_total"], "pred_margin": pred["pred_margin"],
        "home_pts_lo": ivl("home", 0), "home_pts_hi": ivl("home", 1), "away_pts_lo": ivl("away", 0),
        "away_pts_hi": ivl("away", 1), "total_lo": ivl("total", 0), "total_hi": ivl("total", 1),
        "margin_lo": ivl("margin", 0), "margin_hi": ivl("margin", 1), "interval_level": pred.get("interval_level"),
        "elo_home_prob": (pred.get("inputs") or {}).get("elo_home_prob"), "confidence": pred.get("confidence"),
        "uncertainty": pred.get("confidence_level") or pred.get("uncertainty"),
        "lineup_complete": int(bool(lu.get("complete"))), "lineup_notes": " ".join(lu.get("notes") or []),
        "source": source, "details_json": json.dumps(_json_safe(details)),
    }
    row = {k: _json_safe(v) for k, v in row.items()}
    with get_connection(db_path) as conn:
        cur = conn.execute(f"INSERT INTO predictions({','.join(row)}) VALUES ({','.join('?' * len(row))})",
                           tuple(row.values()))
        return int(cur.lastrowid)


def load_predictions(db_path: Path | None = None, settled_only: bool = False) -> pd.DataFrame:
    q = "SELECT * FROM predictions" + (" WHERE settled_at IS NOT NULL" if settled_only else "")
    return read_sql(q + " ORDER BY prediction_id", path=db_path)


def latest_per_game(df: pd.DataFrame) -> pd.DataFrame:
    """The last prediction made before tipoff for each game (for one-pick-per-game scoring)."""
    if df.empty:
        return df
    keyed = df.assign(_k=df["game_id"].fillna("manual-" + df["prediction_id"].astype(str)))
    return keyed.sort_values("prediction_id").groupby(["_k", "model_version"]).tail(1).drop(columns="_k")


PENDING_REASONS = ("not started", "in progress", "awaiting results import", "postponed", "cancelled",
                   "no fixture or result found", "game id mismatch", "result conflict", "incomplete result")


def _team_game_result(rows: pd.DataFrame) -> tuple[dict | None, str | None]:
    """Final score from the imported results table, or (None, reason) if it is not a verified final."""
    if len(rows) != 2 or rows["team_id"].nunique() != 2:
        return None, "incomplete result"
    if rows["pts"].isna().any():
        return None, "incomplete result"
    wl = set(rows["wl"].dropna())
    pts = dict(zip(rows["team_id"].astype(int), rows["pts"].astype(float)))
    if wl != {"W", "L"} or len(set(pts.values())) != 2:
        return None, "incomplete result"   # in-progress or malformed rows are never settled
    winner_by_wl = int(rows.loc[rows["wl"] == "W", "team_id"].iloc[0])
    if pts[winner_by_wl] != max(pts.values()):
        return None, "result conflict"
    return pts, None


def evaluate_settlement(db_path: Path | None = None) -> pd.DataFrame:
    """Decide, for every unsettled prediction, whether it can be settled and why not otherwise.

    Matching rules
    * A prediction with a game_id is matched ONLY by that game_id; the result's two team ids must equal the
      prediction's, otherwise it is a 'game id mismatch' (it is never re-matched by team names).
    * Manual predictions without a game_id are matched by (game date, both team ids) only if exactly one
      imported game fits.
    * Sources: the imported results table (both rows present, W/L set, scores differ) or a fixture whose
      official status is 'final' with both scores. If both exist and disagree -> 'result conflict'.
    """
    init_db(db_path)
    cols = ["prediction_id", "game_id", "matched_game_id", "home_team", "away_team", "decision", "reason",
            "home_pts", "away_pts", "source"]
    open_ = read_sql("SELECT prediction_id, game_id, home_team_id, away_team_id, game_date, home_team, away_team "
                     "FROM predictions WHERE settled_at IS NULL ORDER BY prediction_id", path=db_path)
    if open_.empty:
        return pd.DataFrame(columns=cols)
    tg = read_sql("SELECT game_id, team_id, game_date, pts, wl FROM team_games", path=db_path)
    fx = read_sql("SELECT game_id, status, home_team_id, away_team_id, home_score, away_score, tipoff_utc "
                  "FROM fixtures", path=db_path).set_index("game_id")
    tg_by_game = dict(tuple(tg.groupby("game_id")))
    out = []
    for r in open_.itertuples():
        rec = {"prediction_id": r.prediction_id, "game_id": r.game_id, "matched_game_id": None,
               "home_team": r.home_team, "away_team": r.away_team, "decision": "pending", "reason": None,
               "home_pts": None, "away_pts": None, "source": None}
        teams = {int(r.home_team_id), int(r.away_team_id)}
        gid = r.game_id
        if not gid:  # manual prediction: unique (date, teams) match only
            cands = [g for g, d in tg_by_game.items()
                     if d["game_date"].iloc[0] == r.game_date and set(d["team_id"].astype(int)) == teams]
            if len(cands) != 1:
                rec["reason"] = "awaiting results import" if not cands else "result conflict"
                out.append(rec)
                continue
            gid = cands[0]
        rec["matched_game_id"] = gid
        f = fx.loc[gid] if gid in fx.index else None
        if f is not None and {int(f["home_team_id"]), int(f["away_team_id"])} != teams:
            rec["reason"] = "game id mismatch"
            out.append(rec)
            continue
        res, why = None, None
        if gid in tg_by_game:
            rows = tg_by_game[gid]
            if set(rows["team_id"].astype(int)) != teams:
                rec["reason"] = "game id mismatch"
                out.append(rec)
                continue
            res, why = _team_game_result(rows)
        fx_res = None
        if f is not None and f["status"] == "final" and pd.notna(f["home_score"]) and pd.notna(f["away_score"]):
            fx_res = {int(f["home_team_id"]): float(f["home_score"]), int(f["away_team_id"]): float(f["away_score"])}
        if res is not None and fx_res is not None and res != fx_res:
            rec["reason"] = "result conflict"
            out.append(rec)
            continue
        final = res or fx_res
        if final is None:
            if why:
                rec["reason"] = why
            elif f is None:
                rec["reason"] = "no fixture or result found"
            elif f["status"] in ("postponed", "cancelled"):
                rec["reason"] = f["status"]
            elif f["status"] == "live":
                rec["reason"] = "in progress"
            elif f["status"] == "final":
                rec["reason"] = "incomplete result"   # official final but scores missing
            else:
                tip = pd.to_datetime(f["tipoff_utc"], utc=True, errors="coerce")
                started = pd.notna(tip) and tip <= pd.Timestamp.now(tz="UTC")
                rec["reason"] = "awaiting results import" if started else "not started"
            out.append(rec)
            continue
        rec.update(decision="settle", home_pts=final[int(r.home_team_id)], away_pts=final[int(r.away_team_id)],
                   source="results table" if res is not None else "official final fixture")
        out.append(rec)
    return pd.DataFrame(out, columns=cols)


def settle_detailed(db_path: Path | None = None) -> dict:
    """Settle every eligible prediction; return counts and the per-prediction decisions."""
    ev = evaluate_settlement(db_path)
    todo = ev[ev["decision"] == "settle"]
    settled = 0
    with get_connection(db_path) as conn:
        for r in todo.itertuples():
            h, a = float(r.home_pts), float(r.away_pts)
            winner = r.home_team if h > a else r.away_team
            cur = conn.execute(
                """UPDATE predictions SET actual_home_pts=?, actual_away_pts=?, actual_winner=?,
                       correct = CASE WHEN (home_win_prob >= 0.5) = (? > ?) THEN 1 ELSE 0 END, settled_at=?,
                       settlement_source=?
                   WHERE prediction_id=? AND settled_at IS NULL""",
                (h, a, winner, h, a, _now(), r.source, int(r.prediction_id)))
            settled += cur.rowcount
    pending = ev[ev["decision"] == "pending"]
    return {"evaluated": int(len(ev)), "eligible": int(len(todo)), "settled": settled,
            "pending": int(len(pending)), "pending_by_reason": pending["reason"].value_counts().to_dict(),
            "details": ev}


def settle(db_path: Path | None = None) -> int:
    """Fill outcome columns for unsettled predictions whose games have verified final scores."""
    return settle_detailed(db_path)["settled"]
