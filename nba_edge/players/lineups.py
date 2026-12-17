"""NBA player availability intelligence (master prompt 3).

Every player of a game gets ONE of six classes, worked out from the sources stored for him, with the source,
its own time stamp, when it was retrieved, how old it is and whether the sources disagree:

    confirmed_available · confirmed_out · questionable · doubtful · probable · unknown

Sources, strongest first when they are equally recent:

1. ``nba_lineups``  nba.com's daily lineups data (expected / confirmed starters, roster status), when it can be
                    read. A *confirmed* lineup makes its starters and active players confirmed_available and its
                    inactive players confirmed_out. An *expected* lineup is only recorded, never used as a status.
2. ``nba_report``   the NBA's official injury report (``injury_report_entries``): Out, Doubtful, Questionable,
                    Probable, Available.
3. ``espn``         ESPN's injury feed (``player_status``): Out, Doubtful, Questionable/Day-To-Day, Probable.
4. ``manual``       entered in the app.

Rules (nothing is invented):

* The most recent source decides; for equally recent sources (within ``TIE_MINUTES``) the stronger source decides.
* A player no source mentions is ``unknown``. Unknown is NEVER treated as absent: for the prediction he counts as
  playing, and when he is a rotation player and no fresh report covers his team, the lineup is marked incomplete.
* Sources disagree ("conflict") when one says he plays (available / probable / active) and another, also fresh,
  says he is out or doubtful. The conflict is recorded and shown; it lowers confidence, it is not resolved by guess.
* A reported minutes restriction ("minutes restriction", "minutes limit", "limited minutes", "N minutes") is
  recorded as a flag with the number when the text gives one. It is never invented.
* Freshness: a source older than ``STALE_HOURS`` is stale; a game within ``LATE_MINUTES`` of tipoff without a
  confirmed lineup is marked "lineup not confirmed yet".
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from nba_edge.db import get_connection, init_db, read_sql

CLASSES = ("confirmed_available", "confirmed_out", "questionable", "doubtful", "probable", "unknown")
PLAYS = {"confirmed_available", "probable"}
SOURCE_RANK = {"nba_lineups": 0, "nba_report": 1, "espn": 2, "manual": 3}
STALE_HOURS = 24.0
TIE_MINUTES = 30
LATE_MINUTES = 90
NBA_LINEUPS_URL = "https://stats.nba.com/js/data/leaders/00_daily_lineups_{ymd}.json"

REPORT_CLASS = {"out": "confirmed_out", "doubtful": "doubtful", "questionable": "questionable",
                "probable": "probable", "available": "confirmed_available"}
ESPN_CLASS = {"out": "confirmed_out", "suspension": "confirmed_out", "doubtful": "doubtful",
              "questionable": "questionable", "day-to-day": "questionable", "probable": "probable",
              "available": "confirmed_available", "active": "confirmed_available"}
_RESTRICT = re.compile(r"minutes?\s+(restriction|limit|cap)|limited\s+minutes|restricted\s+minutes", re.I)
_RESTRICT_N = re.compile(r"(\d{1,2})\s*(?:-|to)?\s*(?:\d{1,2}\s*)?minutes?", re.I)


def _now() -> datetime:
    return datetime.now(UTC)


def _ts(x) -> pd.Timestamp | None:
    if x is None or (isinstance(x, float) and pd.isna(x)) or x == "":
        return None
    t = pd.to_datetime(x, utc=True, errors="coerce")
    return None if pd.isna(t) else t


def minutes_restriction(*texts) -> dict | None:
    """{'flag': True, 'minutes': N or None, 'text': ...} when a source mentions a minutes restriction."""
    for t in texts:
        if t and isinstance(t, str) and _RESTRICT.search(t):
            m = _RESTRICT_N.search(t)
            n = int(m.group(1)) if m and 5 <= int(m.group(1)) <= 40 else None
            return {"flag": True, "minutes": n, "text": t[:160]}
    return None


# ---------------------------------------------------------------- nba.com daily lineups (confirmed starters)

def parse_nba_lineups(payload: dict, fetched_at: str) -> list[dict]:
    """nba.com daily lineups JSON -> one row per listed player. Tolerant of missing fields: a game or player
    without the fields needed is skipped, never filled in. ``starter`` = the feed gives the player a position."""
    rows = []
    for g in (payload or {}).get("games") or []:
        gid = str(g.get("gameId") or "")
        if not gid:
            continue
        for side_key, side in (("homeTeam", "home"), ("awayTeam", "away")):
            t = g.get(side_key) or {}
            team = t.get("teamAbbreviation") or t.get("teamTricode")
            if not team:
                continue
            for p in t.get("players") or []:
                name = p.get("playerName") or " ".join(x for x in (p.get("firstName"), p.get("lastName")) if x)
                if not name:
                    continue
                status = str(p.get("lineupStatus") or "").strip().lower()
                roster = str(p.get("rosterStatus") or "").strip().lower() or None
                rows.append({"sport": "nba", "league": "nba", "game_id": gid, "team": str(team), "side": side,
                             "player_id": str(p["personId"]) if p.get("personId") is not None else None,
                             "player_name": name, "position": p.get("position") or None,
                             "starter": 1 if p.get("position") else 0,
                             "lineup_status": "confirmed" if status == "confirmed" else "expected",
                             "roster_status": roster, "formation": None, "source": "nba_lineups",
                             "source_ts": p.get("timestamp") or None, "fetched_at": fetched_at})
    return rows


def fetch_nba_lineups(day, fetch=None, timeout: int = 20) -> list[dict]:
    """Rows for one US Eastern game day; [] when the feed cannot be read (never raises)."""
    url = NBA_LINEUPS_URL.format(ymd=day.strftime("%Y%m%d"))
    fetched = _now().isoformat(timespec="seconds")
    try:
        if fetch is None:
            import requests
            r = requests.get(url, timeout=timeout, headers={"User-Agent": "nba-edge-ai/0.4",
                                                           "Referer": "https://www.nba.com/"})
            if not r.ok:
                return []
            payload = r.json()
        else:
            payload = fetch(url)
    except Exception:  # noqa: BLE001 - an unreadable feed means no lineup information, never an error
        return []
    return parse_nba_lineups(payload or {}, fetched)


def store_lineups(rows: list[dict], db_path: Path | None = None) -> int:
    """Append a snapshot. Rows identical to the latest stored snapshot of that game and team are skipped."""
    if not rows:
        return 0
    init_db(db_path)
    cols = ["sport", "league", "game_id", "team", "side", "player_id", "player_name", "position", "starter",
            "lineup_status", "roster_status", "formation", "source", "source_ts", "fetched_at"]
    new = pd.DataFrame(rows)
    stored = 0
    with get_connection(db_path) as conn:
        for (sport, gid, team), grp in new.groupby(["sport", "game_id", "team"]):
            last = conn.execute("""SELECT player_name, starter, lineup_status, roster_status FROM lineup_snapshots
                                   WHERE sport=? AND game_id=? AND team=? AND fetched_at = (
                                     SELECT MAX(fetched_at) FROM lineup_snapshots WHERE sport=? AND game_id=? AND team=?)
                                   ORDER BY player_name""", (sport, gid, team, sport, gid, team)).fetchall()
            now = sorted((r.player_name, int(r.starter), r.lineup_status, r.roster_status)
                         for r in grp.itertuples())
            if [tuple(x) for x in last] == now:
                continue
            conn.executemany(f"INSERT INTO lineup_snapshots({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                             [tuple(r.get(c) for c in cols) for r in grp.to_dict("records")])
            stored += len(grp)
    return stored


def latest_lineup(game_id: str, db_path: Path | None = None, sport: str = "nba") -> pd.DataFrame:
    """Latest stored snapshot per team for a game."""
    df = read_sql("SELECT * FROM lineup_snapshots WHERE sport = ? AND game_id = ? ORDER BY snapshot_id",
                  (sport, str(game_id)), path=db_path)
    if df.empty:
        return df
    last = df.groupby("team")["fetched_at"].transform("max")
    return df[df["fetched_at"] == last].reset_index(drop=True)


# ---------------------------------------------------------------- classification

def _source_rows(team: str, game_date: str, team_id: int | None, game_id: str | None, now: datetime,
                 db_path: Path | None) -> list[dict]:
    """Every stored availability statement for a team's game, newest report only per source."""
    from nba_edge.players.injury_impact import norm_name
    out: list[dict] = []
    nowk = now.astimezone(_et()).strftime("%Y-%m-%d %H:%M")
    rep = read_sql("""SELECT * FROM injury_report_entries WHERE game_date = ? AND team = ? AND report_ts_et = (
                        SELECT MAX(report_ts_et) FROM injury_report_entries WHERE game_date = ? AND team = ?
                        AND report_ts_et <= ?)""", (game_date, team, game_date, team, nowk), path=db_path)
    files = read_sql("SELECT report_ts_et, fetched_at_utc FROM injury_report_files", path=db_path)
    fetched = dict(zip(files["report_ts_et"], files["fetched_at_utc"]))
    for r in rep.itertuples():
        if not r.player_name or r.status not in REPORT_CLASS:
            continue
        src_ts = pd.Timestamp(r.report_ts_et).tz_localize(_et()).tz_convert(UTC)
        out.append({"key": norm_name(r.player_name), "name": _display(r.player_name), "source": "nba_report",
                    "raw": r.status, "cls": REPORT_CLASS[r.status], "reason": r.reason, "source_ts": src_ts,
                    "fetched_at": _ts(fetched.get(r.report_ts_et))})
    if team_id is not None:
        st = read_sql("""SELECT * FROM player_status WHERE team_id = ? AND recorded_at <= ?
                         AND (effective_date IS NULL OR effective_date = ?) ORDER BY status_id""",
                      (int(team_id), now.isoformat(), game_date), path=db_path)
        if not st.empty:
            st = st.assign(k=st["player_id"].fillna(-1).astype(int).astype(str) + "|" + st["player_name"])
            for r in st.groupby("k").tail(1).itertuples():
                raw = str(r.raw_status or r.status).strip().lower()
                cls = ESPN_CLASS.get(raw)
                if cls is None:
                    cls = {"out": "confirmed_out", "doubtful": "doubtful", "questionable": "questionable",
                           "available": "confirmed_available"}.get(r.status)
                if cls is None:      # 'unknown' rows (e.g. dropped from ESPN's list) state nothing
                    continue
                out.append({"key": norm_name(r.player_name), "name": r.player_name,
                            "source": r.source if r.source in SOURCE_RANK else "manual", "raw": r.raw_status,
                            "cls": cls, "reason": r.reason, "source_ts": _ts(r.source_updated_at) or _ts(r.recorded_at),
                            "fetched_at": _ts(r.recorded_at)})
    if game_id:
        lu = latest_lineup(game_id, db_path)
        lu = lu[(lu["team"] == team) & (lu["lineup_status"] == "confirmed")] if not lu.empty else lu
        for r in lu.itertuples():
            if r.roster_status == "inactive":
                cls = "confirmed_out"
            elif r.starter or r.roster_status == "active":
                cls = "confirmed_available"
            else:
                continue
            out.append({"key": norm_name(r.player_name), "name": r.player_name, "source": "nba_lineups",
                        "raw": f"{'starter' if r.starter else 'listed'}, {r.roster_status or 'status not given'}",
                        "cls": cls, "reason": None, "source_ts": _ts(r.source_ts) or _ts(r.fetched_at),
                        "fetched_at": _ts(r.fetched_at), "starter": bool(r.starter)})
    return out


def _et():
    from nba_edge.players.injury_impact import ET
    return ET


def _display(report_name: str) -> str:
    if "," in report_name:
        last, first = report_name.split(",", 1)
        return f"{first.strip()} {last.strip()}"
    return report_name


def classify(statements: list[dict], now: datetime) -> dict:
    """Combine one player's statements into a class, with sources, freshness and conflicts."""
    if not statements:
        return {"class": "unknown", "sources": [], "conflict": None, "stale": None, "restriction": None,
                "decided_by": None}
    for s in statements:
        s["age_hours"] = None if s["source_ts"] is None else (now - s["source_ts"].to_pydatetime()).total_seconds() / 3600
        s["stale"] = s["age_hours"] is None or s["age_hours"] > STALE_HOURS
    fresh = [s for s in statements if not s["stale"]] or statements
    newest = max(s["source_ts"] or pd.Timestamp.min.tz_localize(UTC) for s in fresh)
    tie = [s for s in fresh if s["source_ts"] is not None and (newest - s["source_ts"]) <= timedelta(minutes=TIE_MINUTES)]
    best = min(tie or fresh, key=lambda s: SOURCE_RANK.get(s["source"], 9))
    plays = {s["source"] for s in fresh if s["cls"] in PLAYS}
    sits = {s["source"] for s in fresh if s["cls"] in ("confirmed_out", "doubtful")}
    conflict = None
    if plays and sits and plays != sits:
        conflict = ("; ".join(f"{s['source']} says {s['raw']}" for s in fresh if s["cls"] in PLAYS | {"confirmed_out", "doubtful"}))
    return {"class": best["cls"], "decided_by": best["source"], "conflict": conflict,
            "stale": all(s["stale"] for s in statements),
            "restriction": minutes_restriction(*[s.get("reason") for s in statements]),
            "sources": [{"source": s["source"], "status": s["raw"], "class": s["cls"], "reason": s.get("reason"),
                         "source_time": None if s["source_ts"] is None else s["source_ts"].isoformat(),
                         "retrieved_at": None if s.get("fetched_at") is None else s["fetched_at"].isoformat(),
                         "age_hours": None if s["age_hours"] is None else round(s["age_hours"], 1),
                         "stale": s["stale"]} for s in sorted(statements, key=lambda s: SOURCE_RANK.get(s["source"], 9))]}


def team_availability(team: str, game_date: str, team_id: int | None = None, game_id: str | None = None,
                      tipoff_utc: str | None = None, roster: pd.DataFrame | None = None,
                      feed_fresh: bool | None = None, db_path: Path | None = None,
                      now: datetime | None = None) -> dict:
    """Class of every player for one team's game.

    ``roster``: the expected lineup (``ml.lineup.expected_lineup``) so players no source mentions still appear,
    as ``unknown``. ``feed_fresh``: ESPN's league-wide injury list was pulled recently, so a player it does not
    list is at least not on the injury report (he stays ``unknown``, but is not flagged as missing information).
    Returns players (sorted by expected value), a summary and data-quality notes."""
    from nba_edge.players.injury_impact import _loose, norm_name
    now = now or _now()
    statements = _source_rows(team, game_date, team_id, game_id, now, db_path)
    by_key: dict[str, list[dict]] = {}
    for s in statements:
        by_key.setdefault(s["key"], []).append(s)
    players = []
    seen = set()
    if roster is not None and not roster.empty:
        for r in roster.itertuples():
            k = norm_name(r.player_name)
            sts = by_key.get(k) or by_key.get(_loose(k)) or []
            seen.update({k, _loose(k)})
            c = classify(sts, now)
            players.append({"player": r.player_name, "key": k,
                            "player_id": int(r.player_id) if hasattr(r, "player_id") else None,
                            "on_injury_report": any(s["source"] in ("nba_report", "espn") for s in sts),
                            "expected_minutes": round(float(r.expected_minutes), 1),
                            "expected_value": round(float(r.expected_value), 2), "rotation": bool(r.rotation), **c})
    for k, sts in by_key.items():
        if k in seen or _loose(k) in seen:
            continue
        c = classify(sts, now)
        players.append({"player": sts[0]["name"], "key": k, "player_id": None,
                        "on_injury_report": any(s["source"] in ("nba_report", "espn") for s in sts),
                        "expected_minutes": 0.0, "expected_value": 0.0,
                        "rotation": False, **c})
    sources = {}
    for s in statements:
        cur = sources.get(s["source"])
        if s["source_ts"] is not None and (cur is None or s["source_ts"] > cur["ts"]):
            sources[s["source"]] = {"ts": s["source_ts"], "fetched": s.get("fetched_at")}
    tip = _ts(tipoff_utc)
    confirmed = any(s["source"] == "nba_lineups" for s in statements)
    late = tip is not None and not confirmed and timedelta(0) < (tip - now) <= timedelta(minutes=LATE_MINUTES)
    report_fresh = "nba_report" in sources and (now - sources["nba_report"]["ts"].to_pydatetime()) <= timedelta(hours=STALE_HOURS)
    covered = report_fresh or bool(feed_fresh)
    key_unknown = [p["player"] for p in players if p["rotation"] and p["class"] == "unknown" and not covered]
    uncertain = [p["player"] for p in players if p["rotation"] and p["class"] in ("questionable", "doubtful")]
    conflicts = [{"player": p["player"], "detail": p["conflict"]} for p in players if p["conflict"]]
    summary = {
        "team": team, "lineup_confirmed": confirmed, "lineup_not_confirmed_near_tip": late,
        "official_report_fresh": report_fresh, "injury_feed_fresh": feed_fresh,
        "sources": {k: {"source_time": v["ts"].isoformat(),
                        "retrieved_at": None if v["fetched"] is None else v["fetched"].isoformat(),
                        "age_hours": round((now - v["ts"].to_pydatetime()).total_seconds() / 3600, 1)}
                    for k, v in sources.items()},
        "counts": {c: sum(p["class"] == c for p in players) for c in CLASSES},
        "uncertain_rotation_players": uncertain, "unknown_rotation_players": key_unknown,
        "conflicts": conflicts,
        "restricted": [{"player": p["player"], **p["restriction"]} for p in players if p["restriction"]],
    }
    players.sort(key=lambda p: -p["expected_value"])
    return {"players": players, "summary": summary}


def statuses_for_model(avail: dict, team_id: int) -> pd.DataFrame:
    """player_id / status rows for ``ml.lineup.lineup_values_from_statuses`` from the classes (needs the roster's
    player_id, which ``team_availability`` keeps in key order). confirmed_out -> out; questionable / doubtful keep
    their status; everything else (incl. unknown) -> available, so no unknown player is ever treated as absent."""
    rows = []
    for p in avail["players"]:
        if p.get("player_id") is None:
            continue
        st = {"confirmed_out": "out", "questionable": "questionable", "doubtful": "doubtful"}.get(p["class"], "available")
        rows.append({"player_id": p["player_id"], "status": st})
    return pd.DataFrame(rows, columns=["player_id", "status"])


def fingerprint(*teams: dict) -> str:
    """Short hash of the classes of rotation players and whether lineups are confirmed: a revision is recorded
    only when this changes."""
    parts = []
    for t in teams:
        s = t["summary"]
        parts.append([s["team"], s["lineup_confirmed"],
                      sorted((p["key"], p["class"]) for p in t["players"] if p["rotation"] or p["expected_minutes"] >= 10)])
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def collect(day, db_path: Path | None = None, fetch=None) -> dict:
    """Fetch and store today's nba.com lineups (pipeline step). Never raises."""
    rows = fetch_nba_lineups(day, fetch=fetch)
    try:
        stored = store_lineups(rows, db_path)
    except Exception as exc:  # noqa: BLE001
        return {"rows": len(rows), "stored": 0, "error": f"{type(exc).__name__}: {exc}"}
    return {"rows": len(rows), "stored": stored,
            "confirmed_games": len({r["game_id"] for r in rows if r["lineup_status"] == "confirmed"})}
