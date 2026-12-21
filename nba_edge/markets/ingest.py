"""Odds ingestion: provider -> validated, immutable, de-duplicated snapshots + quotes.

* Each refresh is logged in odds_refresh_log (success or failure, with counts).
* A snapshot is one (provider, bookmaker, event) payload. An identical payload seen again is skipped
  (UNIQUE on payload hash) - repeat imports never create duplicates and never overwrite older odds.
* Invalid quotes (decimal odds <= 1, non-numeric) are rejected and reported; nothing is invented.
* Unmapped / ambiguous events are stored (game_id NULL) and listed in market_mapping_issues.
* A provider failure only writes a 'failed' log row; existing snapshots are untouched.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from nba_edge.db import get_connection, init_db, read_sql
from nba_edge.markets import config
from nba_edge.markets.mapping import TeamIndex, load_fixture_frame, load_manual_mappings, map_event
from nba_edge.markets.odds_math import InvalidOdds, implied_probability, parse_decimal_odds
from nba_edge.markets.providers.base import OddsProvider, ProviderError


class RateLimited(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _payload_hash(ev) -> str:
    body = {"provider": ev.provider, "event": ev.external_event_id, "book": ev.bookmaker, "payload": ev.raw_payload}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def check_rate_limit(provider_name: str, db_path: Path | None = None) -> None:
    last = read_sql("SELECT started_at_utc FROM odds_refresh_log WHERE provider=? ORDER BY refresh_id DESC LIMIT 1",
                    (provider_name,), path=db_path)
    if last.empty:
        return
    age = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(last["started_at_utc"].iloc[0])).total_seconds()
    if age < config.min_refresh_interval_seconds():
        raise RateLimited(f"{provider_name} was refreshed {age:.0f}s ago; wait at least "
                          f"{config.min_refresh_interval_seconds()}s between refreshes.")


def ingest(provider: OddsProvider, db_path: Path | None = None, enforce_rate_limit: bool = False) -> dict:
    init_db(db_path)
    name = provider.info.name
    if enforce_rate_limit:
        check_rate_limit(name, db_path)
    with get_connection(db_path) as conn:
        refresh_id = int(conn.execute("INSERT INTO odds_refresh_log(provider, started_at_utc, status) "
                                      "VALUES (?,?, 'running')", (name, _now())).lastrowid)
    rep = {"refresh_id": refresh_id, "provider": name, "status": "success", "events_received": 0, "events_mapped": 0,
           "events_unmapped": 0, "snapshots_inserted": 0, "duplicates_skipped": 0, "quotes_inserted": 0,
           "quotes_rejected": 0, "error": None, "row_errors": []}
    try:
        events = provider.fetch()
    except ProviderError as exc:
        rep.update(status="failed", error=str(exc))
        _finish(refresh_id, rep, db_path)
        return rep
    rep["row_errors"] = list(getattr(provider, "row_errors", []))

    fixtures = load_fixture_frame(db_path)
    teams = TeamIndex(db_path)
    manual = load_manual_mappings(db_path)
    mapped_events, unmapped_events = set(), set()
    created = _now()
    with get_connection(db_path) as conn:
        for ev in events:
            m = map_event(ev, fixtures, teams, manual)
            (mapped_events if m.game_id else unmapped_events).add(ev.external_event_id)
            valid, rejected = [], []
            for q in ev.quotes:
                try:
                    odds = parse_decimal_odds(q.decimal_odds)
                    valid.append((q, odds, implied_probability(odds)))
                except InvalidOdds as exc:
                    rejected.append(f"{q.market_key}/{q.selection}: {exc}")
            status = ("rejected" if not valid else "unmapped" if not m.game_id
                      else "partial" if rejected else "mapped")
            pre = None
            if m.game_id and m.commence_time_utc:
                pre = int(pd.Timestamp(ev.captured_at_utc) < pd.Timestamp(m.commence_time_utc))
            payload = dict(ev.raw_payload)
            if rejected:
                payload["_rejected_quotes"] = rejected
            cur = conn.execute(
                """INSERT OR IGNORE INTO odds_snapshots(refresh_id, provider, bookmaker, external_event_id, game_id,
                       captured_at_utc, commence_time_utc, pre_tipoff, raw_payload, payload_hash, import_status,
                       created_at_utc) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (refresh_id, name, ev.bookmaker, ev.external_event_id, m.game_id, ev.captured_at_utc,
                 m.commence_time_utc, pre, json.dumps(payload, default=str), _payload_hash(ev), status, created))
            if cur.rowcount == 0:
                # unchanged payload: no new snapshot, but record that the existing one was re-confirmed now
                rep["duplicates_skipped"] += 1
                prior = conn.execute("SELECT snapshot_id FROM odds_snapshots WHERE provider=? AND bookmaker=? AND "
                                     "external_event_id=? AND payload_hash=?",
                                     (name, ev.bookmaker, ev.external_event_id, _payload_hash(ev))).fetchone()
                if prior:
                    conn.execute("INSERT OR IGNORE INTO odds_observations(snapshot_id, refresh_id, observed_at_utc, "
                                 "kind) VALUES (?,?,?, 'reconfirmed')", (int(prior[0]), refresh_id, ev.captured_at_utc))
                continue
            sid = int(cur.lastrowid)
            conn.execute("INSERT OR IGNORE INTO odds_observations(snapshot_id, refresh_id, observed_at_utc, kind) "
                         "VALUES (?,?,?, 'first_capture')", (sid, refresh_id, ev.captured_at_utc))
            rep["snapshots_inserted"] += 1
            rep["quotes_rejected"] += len(rejected)
            for q, odds, p in valid:
                ins = conn.execute(
                    """INSERT OR IGNORE INTO market_quotes(snapshot_id, game_id, bookmaker, market_key, market_name,
                           selection, provider_selection, line, decimal_odds, implied_probability, captured_at_utc,
                           source_event_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (sid, m.game_id, ev.bookmaker, q.market_key, q.market_name, q.selection, q.provider_selection,
                     q.line, odds, p, ev.captured_at_utc, ev.external_event_id))
                rep["quotes_inserted"] += ins.rowcount
            issues = list(m.issues) + ([("invalid_odds", "; ".join(rejected))] if rejected else [])
            for itype, details in issues:
                conn.execute(
                    """INSERT OR IGNORE INTO market_mapping_issues(provider, external_event_id, home_team, away_team,
                           commence_time_utc, issue_type, issue_details, created_at_utc) VALUES (?,?,?,?,?,?,?,?)""",
                    (name, ev.external_event_id, teams.abbr.get(m.home_team_id, ev.home_team),
                     teams.abbr.get(m.away_team_id, ev.away_team), m.commence_time_utc or ev.commence_time_utc,
                     itype, f"[{ev.bookmaker}] {details}", created))
            if m.game_id:  # an event that now maps cleanly closes its earlier mapping issues
                conn.execute("""UPDATE market_mapping_issues SET resolved_at_utc=?, resolution='mapped on later import',
                                    resolved_game_id=? WHERE provider=? AND external_event_id=? AND resolved_at_utc IS NULL
                                    AND issue_type <> 'invalid_odds'""", (created, m.game_id, name, ev.external_event_id))
    rep["events_received"] = len({ev.external_event_id for ev in events})
    rep["events_mapped"] = len(mapped_events)
    rep["events_unmapped"] = len(unmapped_events - mapped_events)
    _finish(refresh_id, rep, db_path)
    return rep


def _finish(refresh_id: int, rep: dict, db_path) -> None:
    with get_connection(db_path) as conn:
        conn.execute("""UPDATE odds_refresh_log SET finished_at_utc=?, status=?, events_received=?, events_mapped=?,
                            events_unmapped=?, snapshots_inserted=?, duplicates_skipped=?, quotes_inserted=?,
                            quotes_rejected=?, error=? WHERE refresh_id=?""",
                     (_now(), rep["status"], rep["events_received"], rep["events_mapped"], rep["events_unmapped"],
                      rep["snapshots_inserted"], rep["duplicates_skipped"], rep["quotes_inserted"],
                      rep["quotes_rejected"], rep["error"], refresh_id))


def refresh_provider(name: str = "nba_cdn", db_path: Path | None = None, enforce_rate_limit: bool = True) -> dict:
    from nba_edge.markets.providers import PROVIDERS
    if name not in PROVIDERS:
        raise ValueError(f"Unknown odds provider '{name}'. Configured: {', '.join(PROVIDERS)}")
    return ingest(PROVIDERS[name](), db_path, enforce_rate_limit=enforce_rate_limit)


def import_csv(data: bytes, source_name: str, db_path: Path | None = None) -> dict:
    from nba_edge.markets.providers import CsvOddsProvider
    return ingest(CsvOddsProvider(data, source_name), db_path)


def confirm_mapping(provider: str, external_event_id: str, game_id: str, home_team: str, away_team: str,
                    game_date: str, note: str | None = None, db_path: Path | None = None) -> None:
    """Record a user-confirmed mapping. The confirmed teams and date must equal the fixture's, and the
    event's own home/away (as recorded in its issue) must not be reversed relative to the fixture."""
    fx = read_sql("SELECT * FROM fixtures WHERE game_id=?", (game_id,), path=db_path)
    if fx.empty:
        raise ValueError(f"Fixture {game_id} does not exist.")
    f = fx.iloc[0]
    if (home_team, away_team, game_date) != (f["home_team"], f["away_team"], f["game_date"]):
        raise ValueError(f"Confirmation does not match fixture {game_id}: it is {f['away_team']} @ {f['home_team']} "
                         f"on {f['game_date']}.")
    iss = read_sql("SELECT home_team, away_team FROM market_mapping_issues WHERE provider=? AND external_event_id=? "
                   "ORDER BY issue_id DESC LIMIT 1", (provider, external_event_id), path=db_path)
    if not iss.empty and (iss["home_team"].iloc[0], iss["away_team"].iloc[0]) == (f["away_team"], f["home_team"]):
        raise ValueError("The provider lists these teams with home and away reversed relative to the fixture; "
                         "mapping would swap selections and is refused.")
    now = _now()
    with get_connection(db_path) as conn:
        conn.execute("""INSERT OR REPLACE INTO market_event_mappings(provider, external_event_id, game_id,
                            confirmed_home_team, confirmed_away_team, confirmed_game_date, confirmed_at_utc, note)
                        VALUES (?,?,?,?,?,?,?,?)""",
                     (provider, external_event_id, game_id, home_team, away_team, game_date, now, note))
        conn.execute("""UPDATE market_mapping_issues SET resolved_at_utc=?, resolution='manual mapping confirmed',
                            resolved_game_id=? WHERE provider=? AND external_event_id=? AND resolved_at_utc IS NULL""",
                     (now, game_id, provider, external_event_id))


# ---------------------------------------------------------------- read helpers

QUOTES_SQL = """
SELECT q.*, s.provider, s.pre_tipoff, s.commence_time_utc, s.import_status, s.snapshot_id AS sid,
       COALESCE(s.game_id, mm.game_id) AS effective_game_id,
       CASE WHEN s.game_id IS NOT NULL THEN 'automatic' WHEN mm.game_id IS NOT NULL THEN 'manual' END AS mapping
FROM market_quotes q
JOIN odds_snapshots s ON s.snapshot_id = q.snapshot_id
LEFT JOIN market_event_mappings mm ON mm.provider = s.provider AND mm.external_event_id = s.external_event_id
"""


# The snapshots that can belong to one game: matched automatically, or (no automatic match) through a manual
# mapping. It only narrows the rows SQLite reads (through the snapshot indexes) - the COALESCE test that follows
# decides the result, so the rows are exactly the ones that test alone returns. Without it every per-game call
# read the whole quotes table, and the Performance page makes one call per prediction.
GAME_SNAPSHOTS_SQL = """q.snapshot_id IN (
    SELECT snapshot_id FROM odds_snapshots WHERE game_id = ?
    UNION ALL
    SELECT s2.snapshot_id FROM market_event_mappings m2
    JOIN odds_snapshots s2 ON s2.provider = m2.provider AND s2.external_event_id = m2.external_event_id
    WHERE m2.game_id = ? AND s2.game_id IS NULL)"""


def load_quotes(db_path: Path | None = None, game_id: str | None = None) -> pd.DataFrame:
    if game_id:
        q = QUOTES_SQL + f" WHERE {GAME_SNAPSHOTS_SQL} AND COALESCE(s.game_id, mm.game_id) = ?"
        params: tuple = (game_id, game_id, game_id)
    else:
        q, params = QUOTES_SQL, ()
    return read_sql(q + " ORDER BY q.captured_at_utc, q.quote_id", params, path=db_path)


def open_issues(db_path: Path | None = None) -> pd.DataFrame:
    return read_sql("SELECT * FROM market_mapping_issues WHERE resolved_at_utc IS NULL ORDER BY issue_id DESC",
                    path=db_path)


def refresh_status(db_path: Path | None = None) -> dict:
    log = read_sql("SELECT * FROM odds_refresh_log ORDER BY refresh_id DESC", path=db_path)
    ok, bad = log[log["status"] == "success"], log[log["status"] == "failed"]
    last_capture = read_sql("SELECT MAX(captured_at_utc) t FROM odds_snapshots", path=db_path)["t"].iloc[0]
    age = None if last_capture is None else (
        pd.Timestamp.now(tz="UTC") - pd.Timestamp(last_capture)).total_seconds() / 60
    latest = log.iloc[0].to_dict() if len(log) else None
    return {
        "last_success": ok.iloc[0].to_dict() if len(ok) else None,
        "last_failure": bad.iloc[0].to_dict() if len(bad) else None,
        "latest": latest,
        "latest_failed": bool(latest and latest["status"] == "failed"),
        "last_capture_utc": last_capture, "capture_age_minutes": age,
        "stale": age is None or age > config.stale_minutes(), "stale_threshold_minutes": config.stale_minutes(),
    }
