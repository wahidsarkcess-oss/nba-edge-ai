"""Correct a stored final score that differs from the official one.

The importer never overwrites a stored row. That is right for files, but a CDN box score downloaded in the seconds
around the final buzzer can miss the last basket (WAS @ MIA, Dec 3 2026: stored 123, official 125). The game then
stays a "result conflict" for good, because later imports skip games that are already stored.

``repair_stale_results`` downloads the box score of such a game again (never from the disk cache) and replaces the
stored rows only when every check passes:

* the official fixture is final, and a stored team score differs from it;
* the fresh box score is final, is for the same two teams and shows exactly the official score;
* its rows pass the normal import validation.

Otherwise nothing changes and the conflict stays visible. Every correction is recorded in ``imports`` and
``validation_issues`` with the old and new score. Predictions are never touched here: normal settlement picks the
game up afterwards.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from nba_edge.db import get_connection, init_db, read_sql

log = logging.getLogger("nba_edge.ingestion")

MAX_GAMES = 10   # box scores downloaded per run

_STALE = """
SELECT f.game_id, f.home_team_id, f.away_team_id, f.home_score, f.away_score, h.pts AS home_stored, a.pts AS away_stored
FROM fixtures f
JOIN team_games h ON h.game_id = f.game_id AND h.team_id = f.home_team_id
JOIN team_games a ON a.game_id = f.game_id AND a.team_id = f.away_team_id
WHERE f.status = 'final' AND f.home_score IS NOT NULL AND f.away_score IS NOT NULL
  AND f.home_score <> f.away_score AND (h.pts <> f.home_score OR a.pts <> f.away_score)
ORDER BY f.game_date DESC, f.game_id
"""


def stale_results(db_path: Path | None = None) -> pd.DataFrame:
    """Stored games whose score differs from the official final fixture."""
    return read_sql(_STALE, path=db_path)


def _fresh_boxscore(game_id: str, timeout: int) -> dict:
    """Straight from the CDN: the disk cache may hold the same early copy."""
    from nba_edge.ingestion import cdn_source
    return cdn_source._get_json(cdn_source.BOXSCORE_URL.format(game_id=game_id), timeout)["game"]


def _problem(game: dict, g) -> str | None:
    """Why this box score may not replace the stored rows (None = it may)."""
    if int(game.get("gameStatus") or 0) != 3:
        return "box score is not final"
    if str(game.get("gameId")).zfill(10) != g.game_id:
        return "box score is for another game"
    home, away = game["homeTeam"], game["awayTeam"]
    if (int(home["teamId"]), int(away["teamId"])) != (int(g.home_team_id), int(g.away_team_id)):
        return "box score teams differ"
    pts = (home["statistics"].get("points"), away["statistics"].get("points"))
    if pts != (int(g.home_score), int(g.away_score)):
        return f"box score still shows {pts[0]}-{pts[1]}, official is {int(g.home_score)}-{int(g.away_score)}"
    return None


def _replace(game: dict, g, db_path: Path | None) -> None:
    """Write one checked correction (team rows, player rows if they are stale too, audit) in one transaction."""
    from nba_edge.db.schema import TEAM_GAME_COLUMNS
    from nba_edge.ingestion import cdn_source
    from nba_edge.ingestion.csv_importer import (
        _row_hashes,
        _to_db_value,
        file_sha256,
        prepare,
        read_csv_bytes,
    )
    from nba_edge.players.ingest import INSERT_COLS, normalise_player_frame

    data = pd.DataFrame(cdn_source.team_rows(game), columns=cdn_source.TEAM_COLUMNS).to_csv(index=False).encode()
    result, missing = prepare(read_csv_bytes(data))
    if missing or len(result.valid) != 2:
        raise ValueError("fresh box score failed validation")
    rows = result.valid.assign(row_hash=_row_hashes(result.valid))

    raw_players = pd.DataFrame(cdn_source.player_rows(game), columns=cdn_source.PLAYER_COLUMNS)
    players, bad, _ = normalise_player_frame(raw_players)
    source = f"nba_cdn_correction:{g.game_id}"
    official = {int(g.home_team_id): float(g.home_score), int(g.away_team_id): float(g.away_score)}
    message = (f"Score corrected to the official final: home {g.home_stored:g} -> {int(g.home_score)}, "
               f"away {g.away_stored:g} -> {int(g.away_score)}")

    with get_connection(db_path) as conn:
        stored = {int(t): float(p) for t, p in conn.execute(
            "SELECT team_id, SUM(pts) FROM player_games WHERE game_id=? GROUP BY team_id", (g.game_id,))}
        import_id = conn.execute(
            "INSERT INTO imports(source_name, file_hash, imported_at, status, rows_total, rows_inserted, rows_invalid, "
            "rows_duplicate_file, rows_duplicate_db, rows_conflict, warnings, message) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (source, file_sha256(data), datetime.now(UTC).isoformat(timespec="seconds"), "success", 2, 0, 0, 0, 0, 2,
             1, message)).lastrowid
        conn.execute("INSERT INTO validation_issues(import_id, game_id, severity, rule, message) VALUES (?,?,?,?,?)",
                     (import_id, g.game_id, "warning", "score_corrected", message))
        cols = [c for c in TEAM_GAME_COLUMNS if c not in ("game_id", "team_id", "import_id")]
        for r in rows.to_dict(orient="records"):
            conn.execute(f"UPDATE team_games SET {', '.join(f'{c}=?' for c in cols)}, import_id=? "
                         "WHERE game_id=? AND team_id=?",
                         (*[_to_db_value(r[c]) for c in cols], import_id, g.game_id, int(r["team_id"])))
        # player rows normally arrive later and are complete; replace them only if they missed the basket too
        fresh = players.groupby("team_id")["pts"].sum()
        fresh_ok = not bad.any() and {int(t): float(p) for t, p in fresh.items()} == official
        if stored and stored != official and fresh_ok:
            conn.execute("DELETE FROM player_games WHERE game_id=?", (g.game_id,))
            conn.executemany(
                f"INSERT INTO player_games({','.join(INSERT_COLS)}) VALUES ({','.join('?' * len(INSERT_COLS))})",
                [tuple(_to_db_value(v) for v in rec) for rec in
                 players.assign(source=source)[list(INSERT_COLS)].itertuples(index=False, name=None)])


def repair_stale_results(db_path: Path | None = None, timeout: int = 30, limit: int = MAX_GAMES) -> dict:
    """Correct stored scores that disagree with the official final. One bad game never blocks the others."""
    init_db(db_path)
    stale = stale_results(db_path)
    out = {"found": len(stale), "corrected": [], "skipped": {}}
    for g in stale.head(limit).itertuples(index=False):
        try:
            game = _fresh_boxscore(g.game_id, timeout)
            why = _problem(game, g)
            if why is None:
                _replace(game, g, db_path)
                out["corrected"].append(g.game_id)
                log.info("Corrected stored score of %s to the official final", g.game_id)
        except Exception as exc:
            why = f"{type(exc).__name__}: {exc}"
        if why:
            out["skipped"][g.game_id] = why
    return out
