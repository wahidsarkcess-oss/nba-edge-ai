"""Pregame re-check: re-run each saved fixture prediction once, shortly before tipoff, with fresh injuries.

Predictions are usually saved a day or more ahead and are immutable, so an injury announced on game day never
reaches them. Within ``NBA_EDGE_PREGAME_MINUTES`` (default 90) of tipoff, the earliest saved prediction of each
scheduled game is predicted again - after refreshing the ESPN injury report - with the same model version when
it is still available (otherwise the current deployment model). The result goes to ``pregame_updates``; the
original prediction stays the scored record (settlement, ROI, CLV and market evidence are unchanged).
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from nba_edge.db import get_connection, init_db, read_sql


def window_minutes() -> int:
    raw = os.environ.get("NBA_EDGE_PREGAME_MINUTES", "").strip()
    try:
        return max(0, int(raw)) if raw else 90
    except ValueError:
        return 90


def _ts(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _neutral(v) -> bool:
    try:
        return bool(int(v)) if v is not None and not pd.isna(v) else False
    except (TypeError, ValueError):
        return False


def due_predictions(db_path: Path | None = None, now=None) -> pd.DataFrame:
    """Earliest saved prediction per scheduled game tipping off within the window and not re-checked yet."""
    init_db(db_path)
    now = _ts(now or datetime.now(UTC))
    minutes = window_minutes()
    p = read_sql("""SELECT p.prediction_id, p.game_id, p.created_at, p.model_version, p.home_team_id,
                           p.away_team_id, p.game_date, f.tipoff_utc, f.status, f.is_neutral
                    FROM predictions p JOIN fixtures f ON f.game_id = p.game_id
                    WHERE p.game_id IS NOT NULL ORDER BY p.created_at, p.prediction_id""", path=db_path)
    if p.empty or minutes == 0:
        return p.iloc[0:0]
    p = p.drop_duplicates("game_id")
    done = set(read_sql("SELECT prediction_id FROM pregame_updates", path=db_path)["prediction_id"])
    tip = p["tipoff_utc"].map(lambda x: _ts(x) if x else pd.NaT)
    keep = (p["status"] == "scheduled") & (tip > now) & (tip <= now + timedelta(minutes=minutes)) \
        & ~p["prediction_id"].isin(done)
    return p[keep].reset_index(drop=True)


def run_updates(db_path: Path | None = None, now=None, refresh_injuries: bool = True) -> dict:
    """Re-check every due prediction. Returns counts and per-game details (empty when nothing is due)."""
    from nba_edge.features import load_team_games
    from nba_edge.ml import registry
    from nba_edge.ml.predict import predict_matchup
    due = due_predictions(db_path, now)
    out = {"due": len(due), "updated": 0, "errors": [], "injuries": None, "games": []}
    if due.empty:
        return out
    if refresh_injuries:
        try:
            from nba_edge.players.availability import fetch_espn_injuries
            r = fetch_espn_injuries(db_path)
            out["injuries"] = f"{r['matched']} matched"
        except Exception as exc:  # noqa: BLE001 - re-check with the stored report; it is flagged as stale
            out["injuries"] = f"refresh failed: {type(exc).__name__}"
    tg = load_team_games(db_path)
    deployed, _ = registry.deployment_version()
    for r in due.itertuples():
        version = r.model_version if registry.load_bundle(r.model_version) is not None else deployed
        try:
            pred = predict_matchup(int(r.home_team_id), int(r.away_team_id), str(r.game_date), version=version,
                                   db_path=db_path, tg=tg, neutral=_neutral(getattr(r, "is_neutral", 0)))
        except Exception as exc:  # noqa: BLE001 - one bad game never stops the others
            out["errors"].append({"game_id": r.game_id, "error": f"{type(exc).__name__}: {exc}"})
            continue
        lu = pred.get("lineup") or {}
        outs = {s: t.get("out") for s, t in (lu.get("teams") or {}).items()}
        details = {"estimated_effect": lu.get("estimated_effect"), "notes": lu.get("notes"),
                   "uncertain": {s: t.get("uncertain_rotation_players") for s, t in (lu.get("teams") or {}).items()},
                   "injuries": out["injuries"], "raw_home_win_prob": pred.get("raw_home_win_prob"),
                   "live_calibration": pred.get("live_calibration")}
        row = (int(r.prediction_id), r.game_id, datetime.now(UTC).isoformat(timespec="seconds"), pred["version"],
               r.tipoff_utc, float(pred["home_win_prob"]), float(pred["pred_home_pts"]), float(pred["pred_away_pts"]),
               float(pred["pred_total"]), float(pred["pred_margin"]), int(bool(lu.get("complete"))),
               json.dumps(outs), json.dumps(details, default=str))
        with get_connection(db_path) as conn:
            conn.execute("""INSERT OR IGNORE INTO pregame_updates(prediction_id, game_id, created_at, model_version,
                                tipoff_utc, home_win_prob, pred_home_pts, pred_away_pts, pred_total, pred_margin,
                                lineup_complete, out_json, details_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""", row)
        out["updated"] += 1
        out["games"].append({"game_id": r.game_id, "prediction_id": int(r.prediction_id),
                             "home_win_prob": float(pred["home_win_prob"])})
    return out


def load_updates(db_path: Path | None = None, since_iso: str | None = None) -> pd.DataFrame:
    """Pregame updates joined with their original prediction."""
    init_db(db_path)
    q = """SELECT u.*, p.home_team, p.away_team, p.home_win_prob AS orig_home_win_prob, p.pred_margin AS orig_margin,
                  p.pred_total AS orig_total, p.details_json AS orig_details, p.created_at AS orig_created_at
           FROM pregame_updates u JOIN predictions p ON p.prediction_id = u.prediction_id"""
    params: tuple = ()
    if since_iso:
        q, params = q + " WHERE u.created_at >= ?", (since_iso,)
    return _same_scale(read_sql(q + " ORDER BY u.tipoff_utc, u.update_id", params, path=db_path))


def _same_scale(df: pd.DataFrame) -> pd.DataFrame:
    """Put the original chance on the same scale as the re-check.

    Since the live-record adjustment (``ml.live_calibration``) a re-check holds the adjusted chance, while a
    prediction saved before that change holds the raw one; comparing the two would show a move that no injury
    caused. For such rows the original chance is adjusted with the re-check's own calibration."""
    if df.empty:
        return df
    from nba_edge.ml.live_calibration import adjust
    out = df.copy()
    for i, r in out.iterrows():
        try:
            orig = json.loads(r["orig_details"] or "{}")
            upd = json.loads(r["details_json"] or "{}")
        except (TypeError, ValueError):
            continue
        cal = upd.get("live_calibration")
        if orig.get("raw_home_win_prob") is None and cal and cal.get("active"):
            out.at[i, "orig_home_win_prob"] = adjust(float(r["orig_home_win_prob"]), cal)
    return out


def lineup_changes(row) -> dict:
    """{"out": {side: [...]}, "back": {side: [...]}}: players out now who were not out at the original prediction,
    and players out then who are no longer out."""
    now = json.loads(row["out_json"] or "{}")
    try:
        before = (json.loads(row["orig_details"] or "{}").get("lineup") or {}).get("out") or {}
    except ValueError:
        before = {}
    sides = ("home", "away")
    return {"out": {s: [n for n in (now.get(s) or []) if n not in set(before.get(s) or [])] for s in sides},
            "back": {s: [n for n in (before.get(s) or []) if n not in set(now.get(s) or [])] for s in sides}}
