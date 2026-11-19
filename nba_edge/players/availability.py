"""Player availability tracking (append-only history).

Statuses: available, questionable, doubtful, out, unknown.

* Nothing is assumed in storage: a player with no recorded status is "unknown", never "available". (When a
  fresh ESPN pull exists, predictions treat a player who is not on it as not on the injury report - see
  ``nba_edge.ml.lineup.lineup_values_from_statuses(unlisted_available=True)``.)
* Every update is a new row (source, raw status text, source timestamp, recorded time),
  so the full history is kept. The current status is the latest row that applies to
  the requested date.
* Sources: "manual" (entered in the app) and "espn" (ESPN's public injury feed).
* The ESPN feed lists only injured players. When a player previously listed by ESPN disappears
  from a new snapshot, a new row with status "unknown" is recorded (he is *not* assumed available).
* Status age is tracked; an ESPN pull older than STALE_HOURS is flagged as stale.
  Feed entries whose player cannot be matched to a stored player are recorded with
  player_id NULL and reported as unmatched - they are never guessed.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from nba_edge.db import get_connection, init_db, read_sql

STATUSES = ("available", "questionable", "doubtful", "out", "unknown")
STALE_HOURS = 24
ESPN_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
# ESPN wording -> our status. "Day-To-Day" means the player's availability is uncertain
# game to game, which is what "questionable" denotes; the raw text is stored alongside.
ESPN_STATUS_MAP = {"out": "out", "doubtful": "doubtful", "questionable": "questionable",
                   "day-to-day": "questionable", "probable": "questionable", "suspension": "out",
                   "available": "available", "active": "available"}


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def record_status(player_name: str, status: str, *, player_id: int | None = None, team_id: int | None = None,
                  source: str = "manual", raw_status: str | None = None, reason: str | None = None,
                  source_updated_at: str | None = None, effective_date: str | None = None,
                  note: str | None = None, db_path: Path | None = None) -> int:
    status = status.lower().strip()
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO player_status(player_id, player_name, team_id, status, raw_status, reason, source, "
            "source_updated_at, effective_date, recorded_at, note) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (player_id, player_name, team_id, status, raw_status or status, reason, source, source_updated_at,
             effective_date, _now(), note))
        return int(cur.lastrowid)


def status_history(db_path: Path | None = None, team_id: int | None = None) -> pd.DataFrame:
    q = "SELECT * FROM player_status" + (" WHERE team_id = ?" if team_id else "") + " ORDER BY status_id DESC"
    return read_sql(q, (team_id,) if team_id else (), path=db_path)


def current_statuses(db_path: Path | None = None, as_of: str | None = None) -> pd.DataFrame:
    """Latest status per matched player that applies on date ``as_of`` (YYYY-MM-DD).

    A row applies if its effective_date is NULL (open-ended) or equals ``as_of``.
    Rows dated for a different game day are ignored.
    """
    h = read_sql("SELECT * FROM player_status WHERE player_id IS NOT NULL ORDER BY status_id", path=db_path)
    if h.empty:
        return h
    if as_of:
        h = h[h["effective_date"].isna() | (h["effective_date"] == as_of)]
    return h.groupby("player_id").tail(1).reset_index(drop=True)


def _norm(name: str) -> str:
    n = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    n = re.sub(r"[.'`-]", "", n)
    n = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", n)
    return re.sub(r"\s+", " ", n).strip()


def roster_index(db_path: Path | None = None) -> pd.DataFrame:
    """Each player's most recent team (from stored player box scores)."""
    df = read_sql("""SELECT p.player_id, p.player_name, p.team_id, p.game_date, t.team_name
                     FROM player_games p JOIN (SELECT player_id, MAX(game_date) d FROM player_games GROUP BY player_id) l
                       ON l.player_id = p.player_id AND l.d = p.game_date
                     LEFT JOIN (SELECT team_id, MAX(team_name) team_name FROM team_games GROUP BY team_id) t
                       ON t.team_id = p.team_id""", path=db_path)
    df["key"] = df["player_name"].map(_norm)
    return df.drop_duplicates("player_id")


def match_player(name: str, team_name: str | None, roster: pd.DataFrame) -> int | None:
    """Exact normalised-name match, disambiguated by team name; None if not unique."""
    hits = roster[roster["key"] == _norm(name)]
    if len(hits) > 1 and team_name:
        hits = hits[hits["team_name"].fillna("").str.lower() == team_name.lower()]
    return int(hits["player_id"].iloc[0]) if len(hits) == 1 else None


def fetch_espn_injuries(db_path: Path | None = None, timeout: int = 20, payload: dict | None = None) -> dict:
    """Pull ESPN's public NBA injury feed and append statuses. ``payload`` injects a response (tests)."""
    if payload is None:
        import requests
        try:
            r = requests.get(ESPN_URL, timeout=timeout, headers={"User-Agent": "nba-edge-ai/0.3"})
            r.raise_for_status()
            payload = r.json()
        except Exception as exc:
            raise RuntimeError(f"ESPN injury feed unavailable: {type(exc).__name__}: {exc}") from exc
    roster = roster_index(db_path)
    team_ids = read_sql("SELECT team_id, MAX(team_name) team_name FROM team_games GROUP BY team_id", path=db_path)
    team_lookup = {str(n).lower(): int(t) for t, n in zip(team_ids["team_id"], team_ids["team_name"])}
    matched, unmatched, skipped = 0, [], 0
    listed: set[int] = set()
    for team in payload.get("injuries", []):
        tname = team.get("displayName")
        tid = team_lookup.get(str(tname).lower())
        for inj in team.get("injuries", []):
            name = (inj.get("athlete") or {}).get("displayName")
            raw = str(inj.get("status") or "").strip()
            status = ESPN_STATUS_MAP.get(raw.lower())
            if not name or status is None:
                skipped += 1
                continue
            pid = match_player(name, tname, roster)
            record_status(name, status, player_id=pid, team_id=tid, source="espn", raw_status=raw,
                          reason=inj.get("shortComment") or (inj.get("details") or {}).get("type"),
                          source_updated_at=inj.get("date"), db_path=db_path)
            if pid is None:
                unmatched.append(f"{name} ({tname})")
            else:
                matched += 1
                listed.add(pid)
    # players whose latest status came from ESPN (and was not 'unknown') but who are no longer listed
    cur = current_statuses(db_path)
    if cur.empty:
        delisted = cur
    else:
        delisted = cur[(cur["source"] == "espn") & (cur["status"] != "unknown") & ~cur["player_id"].isin(listed)]
    for r in delisted.itertuples():
        record_status(r.player_name, "unknown", player_id=int(r.player_id),
                      team_id=None if pd.isna(r.team_id) else int(r.team_id), source="espn",
                      raw_status="no longer listed by ESPN",
                      reason=f"previously '{r.raw_status}'; removal from the injury list does not confirm availability",
                      source_updated_at=payload.get("timestamp"), db_path=db_path)
    fetched = _now()
    with get_connection(db_path) as conn:  # remember the pull even when the feed lists nobody
        conn.execute("INSERT OR REPLACE INTO schema_meta(key, value) VALUES ('espn_last_pull', ?)", (fetched,))
    return {"matched": matched, "unmatched": unmatched, "skipped": skipped, "delisted": int(len(delisted)),
            "fetched_at": fetched, "feed_timestamp": payload.get("timestamp")}


def unmatched_listed(db_path: Path | None = None) -> dict[int, list[str]]:
    """{team_id: [names]} of players in the LATEST ESPN pull that could not be matched to a stored player."""
    meta = read_sql("SELECT value FROM schema_meta WHERE key='espn_last_pull'", path=db_path)
    if meta.empty:
        return {}
    since = (pd.Timestamp(meta["value"].iloc[0]) - pd.Timedelta(minutes=15)).isoformat()
    r = read_sql("SELECT team_id, player_name FROM player_status WHERE source='espn' AND player_id IS NULL "
                 "AND team_id IS NOT NULL AND recorded_at >= ? AND recorded_at <= ?",
                 (since, meta["value"].iloc[0]), path=db_path)
    out: dict[int, list[str]] = {}
    for t, n in zip(r["team_id"], r["player_name"]):
        out.setdefault(int(t), []).append(n)
    return out


def injury_freshness(db_path: Path | None = None, now: datetime | None = None) -> dict:
    """Age of the most recent ESPN pull."""
    now = now or datetime.now(UTC)
    init_db(db_path)
    meta = read_sql("SELECT value FROM schema_meta WHERE key='espn_last_pull'", path=db_path)
    last = meta["value"].iloc[0] if len(meta) else         read_sql("SELECT MAX(recorded_at) t FROM player_status WHERE source='espn'", path=db_path)["t"].iloc[0]
    age = None if last is None else (now - pd.Timestamp(last).to_pydatetime()).total_seconds() / 3600
    stale = age is None or age > STALE_HOURS
    if last is None:
        msg = "No injury report has been pulled yet."
    else:
        msg = f"Injury report last pulled {age:.1f} h ago ({last} UTC)"
        msg += " - STALE, refresh before predicting." if stale else "."
    return {"last_pull": last, "age_hours": age, "stale": stale, "message": msg}
