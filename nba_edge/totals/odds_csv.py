"""Manual CSV workflow for genuine bookmaker TOTAL markets (Phase E2).

    validate_csv(data, name, db)   read-only: every row accepted or rejected with reasons + a summary
    import_csv(...)                guarded write through the EXISTING ingestion (markets.ingest.ingest)

Template: docs/totals_odds_template.csv. One row per side (over / under) per bookmaker per capture time.

Import guards
    * a validation report for the identical file (sha256) with zero rejected rows;
    * explicit confirmation: the first 12 hex characters of the file's sha256;
    * the pipeline lock (refused while a scheduled job holds it);
    * the file is re-validated inside the lock and must give the identical result;
    * a file whose sha256 was already imported is refused (also under another name);
    * ingestion itself never overwrites (immutable snapshots / quotes / observations).
Provenance: a ``pipeline_runs`` row (job 'totals_odds_import') and one ``pipeline_operations`` row (source
'manual_odds') hold the file name, sha256, report sha256, validation summary, the odds refresh id and the
ingestion counts. The stored snapshot payload keeps every CSV column, including source / source_url /
collected_by / notes.

A bookmaker name on the allowlist is a CLAIM made by whoever filled in the CSV, not proof that the prices came
from that bookmaker. Provenance rests on the recorded source description / URL and on the person collecting.
"""

from __future__ import annotations

import hashlib
import io
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from nba_edge.config import get_db_path
from nba_edge.markets.odds_math import InvalidOdds, parse_decimal_odds
from nba_edge.markets.providers.csv_provider import CsvOddsProvider
from nba_edge.totals import market_config as mc
from nba_edge.totals.data import read_sql_ro
from nba_edge.totals.markets import TimestampError, no_vig_total, parse_utc

COLUMNS = ("event_id", "game_id", "commence_time_utc", "home_team", "away_team", "bookmaker", "market", "selection",
           "line", "decimal_odds", "captured_at_utc", "source", "source_url", "collected_by", "notes")
REQUIRED = ("home_team", "away_team", "commence_time_utc", "bookmaker", "market", "selection", "line", "decimal_odds",
            "captured_at_utc", "source")
EXTRA = ("source_url", "collected_by", "notes")
PROVIDER = "manual_csv"
TIPOFF_TOLERANCE_HOURS = 3.0
IDENTITY_NOTE = ("Bookmaker names are claims recorded by the person filling in the CSV; an allowlisted name is not "
                 "proof of origin. Provenance rests on the source description / URL.")


def file_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _iso(t: pd.Timestamp) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _mapping_context(db_path):
    """Existing mapping helpers (SELECT-only)."""
    from nba_edge.markets.mapping import TeamIndex, load_fixture_frame, load_manual_mappings
    return load_fixture_frame(db_path), TeamIndex(db_path), load_manual_mappings(db_path)


def validate_csv(data: bytes, source_name: str, db_path: Path | None = None, now=None) -> dict:
    """Read-only validation of a totals CSV. Nothing is written to the database."""
    from nba_edge.markets.ingest import _payload_hash
    from nba_edge.markets.mapping import map_event
    from nba_edge.markets.providers.base import ProviderEvent

    db_path = Path(db_path or get_db_path())
    now_ts = pd.Timestamp(now or datetime.now(UTC)).tz_convert("UTC")
    report = {"file": source_name, "file_sha256": file_sha256(data), "validated_at_utc": _iso(now_ts),
              "database": str(db_path.resolve()), "ok": False, "rows": [], "snapshots": [], "summary": {},
              "file_errors": [], "bookmaker_identity": IDENTITY_NOTE}
    try:
        df = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
    except Exception as exc:
        report["file_errors"].append(f"unreadable CSV: {exc}")
        return _finish(report)
    df.columns = [c.strip().lower() for c in df.columns]
    missing_cols = [c for c in REQUIRED if c not in df.columns]
    unknown_cols = [c for c in df.columns if c not in COLUMNS]
    if missing_cols:
        report["file_errors"].append("missing column(s): " + ", ".join(missing_cols))
    if unknown_cols:
        report["file_errors"].append("unexpected column(s): " + ", ".join(unknown_cols))
    if df.empty:
        report["file_errors"].append("no data rows")
    if report["file_errors"]:
        return _finish(report)
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = ""
    df = df.apply(lambda s: s.str.strip())

    fixtures, teams, manual = _mapping_context(db_path)
    rows = []
    for i, r in df.iterrows():
        rec = {"line": int(i) + 2, "reasons": [], "game_id": None, "bookmaker": r["bookmaker"], "canonical_bookmaker":
               None, "selection": r["selection"].lower(), "total_line": None, "decimal_odds": None,
               "captured_at_utc": None, "commence_time_utc": None, "group": None}
        for c in REQUIRED:
            if r[c] == "":
                rec["reasons"].append(f"missing {c}")
        if r["market"] and r["market"].lower() != "total":
            rec["reasons"].append(f"market must be 'total' (got '{r['market']}')")
        if rec["selection"] and rec["selection"] not in ("over", "under"):
            rec["reasons"].append(f"selection must be over or under (got '{r['selection']}')")
        if r["bookmaker"]:
            rec["canonical_bookmaker"] = mc.canonical_bookmaker(r["bookmaker"])
            if rec["canonical_bookmaker"] is None:
                rec["reasons"].append(f"unverified bookmaker '{r['bookmaker']}' (not on the allowlist; review "
                                      "before adding)")
        if r["line"]:
            try:
                ln = float(r["line"])
                rec["total_line"] = ln
                if not (mc.MIN_LINE <= ln <= mc.MAX_LINE) or abs(ln / mc.LINE_STEP - round(ln / mc.LINE_STEP)) > 1e-9:
                    rec["reasons"].append(f"implausible total line {r['line']}")
            except ValueError:
                rec["reasons"].append(f"line '{r['line']}' is not a number")
        if r["decimal_odds"]:
            try:
                o = parse_decimal_odds(r["decimal_odds"])
                rec["decimal_odds"] = o
                if o > mc.MAX_DECIMAL_ODDS:
                    rec["reasons"].append(f"invalid price {r['decimal_odds']} (above {mc.MAX_DECIMAL_ODDS:g})")
            except InvalidOdds as exc:
                rec["reasons"].append(f"invalid price: {exc}")
        cap = com = None
        for col, key in (("captured_at_utc", "cap"), ("commence_time_utc", "com")):
            if r[col]:
                try:
                    t = parse_utc(r[col])
                    if key == "cap":
                        cap = t
                    else:
                        com = t
                except TimestampError as exc:
                    rec["reasons"].append(f"{col}: {exc}")
        if cap is not None:
            rec["captured_at_utc"] = _iso(cap)
            if cap > now_ts + pd.Timedelta(minutes=mc.CLOCK_SKEW_MINUTES):
                rec["reasons"].append("captured_at_utc is in the future")
        if com is not None:
            rec["commence_time_utc"] = _iso(com)
        gid = r["game_id"] or None
        if gid and gid.isdigit():
            gid = gid.zfill(10)
        # game mapping with the existing mapper (same rules as ingestion)
        if r["home_team"] and r["away_team"] and com is not None:
            ev = ProviderEvent(provider=PROVIDER, external_event_id=r["event_id"] or gid or
                               f"{r['away_team']}@{r['home_team']}@{_iso(com)}", bookmaker=r["bookmaker"],
                               captured_at_utc=rec["captured_at_utc"] or "", raw_payload={}, game_id=gid,
                               home_team=r["home_team"], away_team=r["away_team"], commence_time_utc=_iso(com))
            m = map_event(ev, fixtures, teams, manual)
            if not m.game_id:
                rec["reasons"] += [f"game mapping: {t} - {d}" for t, d in m.issues] or ["game mapping failed"]
            else:
                rec["game_id"] = m.game_id
                tip = pd.to_datetime(fixtures.loc[m.game_id, "tipoff_utc"], utc=True, errors="coerce")
                if pd.isna(tip):
                    rec["reasons"].append(f"fixture {m.game_id} has no tipoff time")
                else:
                    if abs(tip - com) > pd.Timedelta(hours=TIPOFF_TOLERANCE_HOURS):
                        rec["reasons"].append(f"commence_time_utc {_iso(com)} disagrees with fixture tipoff "
                                              f"{_iso(tip)}")
                    if cap is not None and cap >= tip:
                        rec["reasons"].append(f"late odds: captured {_iso(cap)} at or after tipoff {_iso(tip)}")
            ext = ev.external_event_id
            rec["group"] = (ext, r["bookmaker"], rec["captured_at_utc"])
        rows.append(rec)

    # exact duplicate rows
    first = {}
    for rec, (_, r) in zip(rows, df.iterrows()):
        key = tuple(r[c] for c in COLUMNS)
        if key in first:
            rec["reasons"].append(f"duplicate of line {first[key]}")
        else:
            first[key] = rec["line"]

    # pairs per (event, bookmaker, capture time) - the same grouping the CSV provider uses
    groups: dict = {}
    for rec in rows:
        if rec["group"] is not None and rec["captured_at_utc"]:
            groups.setdefault(rec["group"], []).append(rec)
    snapshots = []
    for key, recs in groups.items():
        live = [x for x in recs if not any(s.startswith("duplicate of") for s in x["reasons"])]
        sels = [x["selection"] for x in live]
        problem = None
        if sels.count("over") > 1 or sels.count("under") > 1:
            problem = "ambiguous: several over/under rows for one bookmaker, game and capture time"
        elif set(sels) != {"over", "under"}:
            problem = "incomplete over/under pair (missing " + " and ".join(sorted({"over", "under"} - set(sels))) + ")"
        elif len({x["total_line"] for x in live}) != 1:
            problem = "mismatched lines between over and under"
        elif len({x["game_id"] for x in live}) != 1:
            problem = "rows of one snapshot map to different games"
        elif all(x["decimal_odds"] for x in live):
            nv = no_vig_total(*[next(x["decimal_odds"] for x in live if x["selection"] == s) for s in ("over", "under")],
                              live[0]["total_line"])
            if not (mc.MIN_OVERROUND <= nv["overround"] <= mc.MAX_OVERROUND):
                problem = f"implausible overround {nv['overround']:.3f}"
        if problem:
            for x in recs:
                x["reasons"].append(problem)
        snapshots.append({"event": key[0], "bookmaker": key[1], "captured_at_utc": key[2],
                          "game_id": live[0]["game_id"] if live else None, "lines": [x["line"] for x in recs],
                          "problem": problem})

    # already stored? (identical payload, or the same bookmaker / game / capture time from any earlier file)
    provider = CsvOddsProvider(data, source_name, extra_columns=EXTRA)
    try:
        events = provider.fetch()
    except Exception as exc:  # pragma: no cover - validation above is stricter
        report["file_errors"].append(f"CSV provider could not parse the file: {exc}")
        events = []
    by_key = {(e.external_event_id, e.bookmaker, e.captured_at_utc): e for e in events}
    for s in snapshots:
        e = by_key.get((s["event"], s["bookmaker"], s["captured_at_utc"]))
        if e is None or s["game_id"] is None:
            continue
        hit = read_sql_ro("SELECT snapshot_id FROM odds_snapshots WHERE (provider=? AND bookmaker=? AND "
                          "external_event_id=? AND payload_hash=?) OR (game_id=? AND bookmaker=? AND "
                          "captured_at_utc=?)", (PROVIDER, e.bookmaker, e.external_event_id, _payload_hash(e),
                                                 s["game_id"], e.bookmaker, e.captured_at_utc), db_path=db_path)
        if len(hit):
            why = f"already stored (snapshot {int(hit['snapshot_id'].iloc[0])}); not imported twice"
            s["problem"] = s["problem"] or why
            for rec in rows:
                if rec["line"] in s["lines"]:
                    rec["reasons"].append(why)
    if provider.row_errors:
        report["file_errors"] += [f"CSV provider: {e}" for e in provider.row_errors]

    for rec in rows:
        rec["status"] = "rejected" if rec["reasons"] else "accepted"
        rec.pop("group", None)
    report["rows"], report["snapshots"] = rows, snapshots
    report["imported_before"] = _already_imported(report["file_sha256"], db_path)
    if report["imported_before"]:
        report["file_errors"].append(f"this file (sha256 {report['file_sha256'][:12]}) was already imported "
                                     f"(run {report['imported_before']})")
    return _finish(report)


def _finish(report: dict) -> dict:
    rows = report["rows"]
    rej = [r for r in rows if r["status"] == "rejected"] if rows else []
    reasons: dict[str, int] = {}
    for r in rej:
        for x in r["reasons"]:
            k = x.split(":")[0].split(" (")[0]
            reasons[k] = reasons.get(k, 0) + 1
    accepted_lines = {r["line"] for r in rows if r["status"] == "accepted"}
    good_snaps = [s for s in report["snapshots"] if not s["problem"] and set(s["lines"]) <= accepted_lines]
    report["summary"] = {"rows": len(rows), "accepted": len(rows) - len(rej), "rejected": len(rej),
                         "snapshots": len(report["snapshots"]), "valid_snapshots": len(good_snaps),
                         "games": len({s["game_id"] for s in good_snaps}),
                         "bookmakers": sorted({r["canonical_bookmaker"] for r in rows if r.get("canonical_bookmaker")}),
                         "rejection_reasons": reasons, "file_errors": len(report["file_errors"])}
    report["ok"] = bool(rows) and not rej and not report["file_errors"]
    return report


def _already_imported(sha: str, db_path, operation: str = "totals_odds_import", field: str = "file_sha256") -> int | None:
    ops = read_sql_ro("SELECT run_id, details_json FROM pipeline_operations WHERE operation=? AND status='success'",
                      (operation,), db_path=db_path)
    for r in ops.itertuples():
        try:
            if json.loads(r.details_json or "{}").get(field) == sha:
                return int(r.run_id)
        except ValueError:
            continue
    return None


def report_digest(report: dict) -> str:
    """Stable digest of a validation outcome (ignores the validation timestamp)."""
    core = {k: report[k] for k in ("file_sha256", "ok", "rows", "snapshots", "file_errors")}
    return hashlib.sha256(json.dumps(core, sort_keys=True, default=str).encode()).hexdigest()


def write_report(report: dict, path: Path) -> Path:
    path = Path(path)
    path.write_text(json.dumps({**report, "report_digest": report_digest(report)}, indent=2, default=str),
                    encoding="utf-8")
    return path


# ---------------------------------------------------------------- guarded import

class ImportRefused(RuntimeError):
    pass


def import_csv(data: bytes, source_name: str, report_path: Path, confirm: str, db_path: Path | None = None,
               now=None, log=print) -> dict:
    from nba_edge.markets.ingest import ingest
    from nba_edge.totals.locks import pipeline_lock

    db_path = Path(db_path or get_db_path())
    sha = file_sha256(data)
    rp = Path(report_path)
    if not rp.exists():
        raise ImportRefused("validation report not found; run odds-validate first")
    saved = json.loads(rp.read_text(encoding="utf-8"))
    if saved.get("file_sha256") != sha:
        raise ImportRefused("the validation report belongs to a different file (sha256 mismatch)")
    if not saved.get("ok"):
        raise ImportRefused("the validation report is not successful; fix every rejected row first")
    if saved.get("report_digest") != report_digest(saved):
        raise ImportRefused("the validation report has been altered")
    if (confirm or "").lower() != sha[:12]:
        raise ImportRefused(f"explicit confirmation required: pass --confirm {sha[:12]}")

    with pipeline_lock(db_path, "totals_odds_import", log):
        fresh = validate_csv(data, source_name, db_path, now)
        if not fresh["ok"] or report_digest(fresh) != saved["report_digest"]:
            raise ImportRefused("re-validation inside the lock differs from the saved report; validate again")
        started = _iso(pd.Timestamp(datetime.now(UTC)))
        details = {"file": source_name, "file_sha256": sha, "report_file": str(rp.resolve()),
                   "report_digest": saved["report_digest"], "validated_at_utc": saved["validated_at_utc"],
                   "validation_summary": fresh["summary"], "bookmaker_identity": IDENTITY_NOTE}
        run_id = _start_run(db_path, started)
        try:
            rep = ingest(CsvOddsProvider(data, source_name, extra_columns=EXTRA), db_path)
            if rep["status"] != "success" or rep["row_errors"] or rep["events_unmapped"] or rep["quotes_rejected"]:
                raise ImportRefused(f"ingestion reported problems: {rep}")
            details.update(refresh_id=rep["refresh_id"], ingest={k: v for k, v in rep.items() if k != "row_errors"})
            _finish_run(db_path, run_id, started, "success", details, None, rep["snapshots_inserted"])
            log(f"[import] {rep['snapshots_inserted']} snapshot(s), {rep['quotes_inserted']} quote(s); "
                f"refresh #{rep['refresh_id']}, provenance run #{run_id}")
            return {"run_id": run_id, **rep}
        except Exception as exc:
            details["error"] = f"{type(exc).__name__}: {exc}"
            _close_dangling_refresh(db_path, started, details["error"])
            _finish_run(db_path, run_id, started, "failed", details, details["error"], 0)
            raise


def _close_dangling_refresh(db_path, started, error, provider: str = PROVIDER) -> None:
    """If ingestion raised mid-way, its snapshot transaction rolled back but its refresh-log row (written first)
    would stay 'running'; record it as failed so the attempt is visible and nothing looks in progress."""
    from nba_edge.db import get_connection
    with get_connection(db_path) as conn:
        conn.execute("UPDATE odds_refresh_log SET status='failed', finished_at_utc=?, error=? WHERE provider=? AND "
                     "status='running' AND started_at_utc >= ?",
                     (_iso(pd.Timestamp(datetime.now(UTC))), error, provider, started))


def _start_run(db_path, started, job: str = "totals_odds_import") -> int:
    from nba_edge.db import get_connection
    with get_connection(db_path) as conn:
        return int(conn.execute("INSERT INTO pipeline_runs(job, trigger, started_at_utc, status) VALUES "
                                "(?, 'cli', ?, 'running')", (job, started)).lastrowid)


def _finish_run(db_path, run_id, started, status, details, error, processed, operation: str = "totals_odds_import",
                source: str = "manual_odds") -> None:
    from nba_edge.db import get_connection
    done = _iso(pd.Timestamp(datetime.now(UTC)))
    with get_connection(db_path) as conn:
        conn.execute("""INSERT INTO pipeline_operations(run_id, seq, operation, source, started_at_utc, completed_at_utc,
                        status, attempts, records_received, records_processed, records_rejected, error, details_json)
                        VALUES (?, 1, ?, ?, ?, ?, ?, 1, ?, ?, 0, ?, ?)""",
                     (run_id, operation, source, started, done, status, details.get("validation_summary", {}).get("rows"), processed,
                      error, json.dumps(details, default=str)))
        conn.execute("UPDATE pipeline_runs SET completed_at_utc=?, status=?, summary_json=? WHERE run_id=?",
                     (done, status, json.dumps({operation: {"status": status, "error": error}}), run_id))
