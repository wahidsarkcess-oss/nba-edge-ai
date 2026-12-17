"""Prediction revisions (master prompt 3): recalculate when player availability changes or a confirmed lineup
arrives, without ever touching the original pre-match prediction.

Each saved fixture prediction keeps its original record in ``predictions`` (the scored, settled, audited number)
and its one 90-minute re-check in ``pregame_updates`` (unchanged). On top of that, from ``REVISION_HOURS`` before
tipoff, every monitor run re-predicts the game with the same model version and works out an availability
fingerprint (the class of every rotation player and whether both lineups are confirmed, ``players.lineups``).
When the fingerprint differs from the last recorded one, a new row is appended to ``prediction_revisions`` with
what triggered it:

* ``confirmed_lineup``     both teams' lineups became confirmed
* ``availability_change``  a rotation player's class changed (e.g. questionable -> confirmed_out)
* ``scheduled_recheck``    the first revision of a game (nothing to compare with yet)

At most ``MAX_REVISIONS`` per game. Revisions are records for auditing and display; settlement, ROI, CLV and
the model's live record keep using the original prediction.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from nba_edge.db import get_connection, init_db, read_sql

MAX_REVISIONS = 6


def revision_hours() -> float:
    raw = os.environ.get("NBA_EDGE_REVISION_HOURS", "").strip()
    try:
        return max(0.0, float(raw)) if raw else 6.0
    except ValueError:
        return 6.0


def _ts(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def revisions(db_path: Path | None = None, sport: str = "nba", game_id: str | None = None) -> pd.DataFrame:
    init_db(db_path)
    q, params = "SELECT * FROM prediction_revisions WHERE sport = ?", [sport]
    if game_id is not None:
        q, params = q + " AND game_id = ?", params + [str(game_id)]
    return read_sql(q + " ORDER BY game_id, revision_no", tuple(params), path=db_path)


def decide_trigger(previous: dict | None, fingerprint: str, confirmed: bool) -> str | None:
    """Trigger for a new revision, or None when nothing changed since the last one."""
    if previous is None:
        return "confirmed_lineup" if confirmed else "scheduled_recheck"
    if previous["fingerprint"] == fingerprint:
        return None
    if confirmed and not previous.get("confirmed"):
        return "confirmed_lineup"
    return "availability_change"


def record_revision(db_path: Path | None, *, sport: str, league: str, prediction_id: int, game_id: str, trigger: str,
                    fingerprint: str, model_version: str | None = None, home_win_prob: float | None = None,
                    draw_prob: float | None = None, away_win_prob: float | None = None,
                    pred_home_pts: float | None = None, pred_away_pts: float | None = None,
                    lineup_complete: bool | None = None, confidence_level: str | None = None,
                    details: dict | None = None, now: datetime | None = None) -> int | None:
    """Append one revision (returns its number), or None when the game already has ``MAX_REVISIONS``."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        n = conn.execute("SELECT COALESCE(MAX(revision_no), 0) FROM prediction_revisions WHERE sport = ? AND "
                         "prediction_id = ?", (sport, int(prediction_id))).fetchone()[0]
        if n >= MAX_REVISIONS:
            return None
        conn.execute("""INSERT INTO prediction_revisions(sport, league, prediction_id, game_id, revision_no, created_at,
                            trigger, model_version, home_win_prob, draw_prob, away_win_prob, pred_home_pts, pred_away_pts,
                            lineup_complete, confidence_level, fingerprint, details_json)
                        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                     (sport, league, int(prediction_id), str(game_id), n + 1,
                      (now or datetime.now(UTC)).isoformat(timespec="seconds"), trigger, model_version,
                      home_win_prob, draw_prob, away_win_prob, pred_home_pts, pred_away_pts,
                      None if lineup_complete is None else int(bool(lineup_complete)), confidence_level, fingerprint,
                      json.dumps(details or {}, default=str)))
    return n + 1


def _last(db_path, sport: str, prediction_id: int) -> dict | None:
    r = read_sql("SELECT fingerprint, details_json FROM prediction_revisions WHERE sport = ? AND prediction_id = ? "
                 "ORDER BY revision_no DESC LIMIT 1", (sport, int(prediction_id)), path=db_path)
    if r.empty:
        return None
    d = json.loads(r["details_json"].iloc[0] or "{}")
    return {"fingerprint": r["fingerprint"].iloc[0], "confirmed": bool(d.get("lineup_confirmed"))}


def due_games(db_path: Path | None = None, now=None) -> pd.DataFrame:
    """Earliest saved prediction per scheduled game tipping off within ``revision_hours()``."""
    init_db(db_path)
    now = _ts(now or datetime.now(UTC))
    p = read_sql("""SELECT p.prediction_id, p.game_id, p.model_version, p.home_team_id, p.away_team_id, p.game_date,
                           f.tipoff_utc, f.status, f.is_neutral
                    FROM predictions p JOIN fixtures f ON f.game_id = p.game_id
                    WHERE p.game_id IS NOT NULL ORDER BY p.created_at, p.prediction_id""", path=db_path)
    if p.empty or revision_hours() == 0:
        return p.iloc[0:0]
    p = p.drop_duplicates("game_id")
    tip = p["tipoff_utc"].map(lambda x: _ts(x) if x else pd.NaT)
    keep = (p["status"] == "scheduled") & (tip > now) & (tip <= now + timedelta(hours=revision_hours()))
    return p[keep].reset_index(drop=True)


def run_revisions(db_path: Path | None = None, now=None, predict=None) -> dict:
    """Re-predict due games and append a revision where availability changed. ``predict`` is injectable for tests
    (defaults to ``ml.predict.predict_matchup``)."""
    from nba_edge.pregame import _neutral
    due = due_games(db_path, now)
    out = {"due": len(due), "revised": 0, "unchanged": 0, "errors": [], "games": []}
    if due.empty:
        return out
    from nba_edge.features import load_team_games
    tg = load_team_games(db_path)
    if predict is None:
        from nba_edge.ml import registry
        from nba_edge.ml.predict import predict_matchup as predict
        deployed, _ = registry.deployment_version()
        have = lambda v: registry.load_bundle(v) is not None  # noqa: E731
    else:
        deployed, have = None, (lambda v: True)
    for r in due.itertuples():
        version = r.model_version if have(r.model_version) else deployed
        try:
            pred = predict(int(r.home_team_id), int(r.away_team_id), str(r.game_date), version=version,
                           db_path=db_path, tg=tg, neutral=_neutral(getattr(r, "is_neutral", 0)))
        except Exception as exc:  # noqa: BLE001 - one bad game never stops the others
            out["errors"].append({"game_id": r.game_id, "error": f"{type(exc).__name__}: {exc}"})
            continue
        lu = pred.get("lineup") or {}
        av = lu.get("availability") or {}
        fp = av.get("fingerprint")
        if not fp:
            out["errors"].append({"game_id": r.game_id, "error": av.get("error") or "no availability fingerprint"})
            continue
        teams = av.get("teams") or {}
        confirmed = bool(teams) and all(t["summary"]["lineup_confirmed"] for t in teams.values())
        trig = decide_trigger(_last(db_path, "nba", r.prediction_id), fp, confirmed)
        if trig is None:
            out["unchanged"] += 1
            continue
        details = {"lineup_confirmed": confirmed, "raw_home_win_prob": pred.get("raw_home_win_prob"),
                   "lineup_scenarios": pred.get("lineup_scenarios"), "key_players": lu.get("key_players"),
                   "information_range": lu.get("information_range"),
                   "classes": {s: {p["player"]: p["class"] for p in t["players"] if p.get("rotation")}
                               for s, t in teams.items()},
                   "conflicts": {s: t["summary"]["conflicts"] for s, t in teams.items()},
                   "sources": {s: t["summary"]["sources"] for s, t in teams.items()},
                   "confidence_downgrades": pred.get("confidence_downgrades")}
        n = record_revision(db_path, sport="nba", league="nba", prediction_id=int(r.prediction_id), game_id=r.game_id,
                            trigger=trig, fingerprint=fp, model_version=pred.get("version"),
                            home_win_prob=float(pred["home_win_prob"]), pred_home_pts=float(pred["pred_home_pts"]),
                            pred_away_pts=float(pred["pred_away_pts"]), lineup_complete=lu.get("complete"),
                            confidence_level=pred.get("confidence_level"), details=details)
        if n is None:
            out["unchanged"] += 1
            continue
        out["revised"] += 1
        out["games"].append({"game_id": r.game_id, "revision": n, "trigger": trig,
                             "home_win_prob": float(pred["home_win_prob"])})
    return out
