"""Historical NBA CSV import pipeline.

    read -> map columns -> coerce types -> validate -> de-duplicate -> insert

Duplicate handling
------------------
* Whole file already imported (same SHA-256)  -> import skipped (unless force=True).
* Same (game_id, team_id) repeated inside file -> later copies dropped
  ("duplicate_in_file" warning if identical, "conflict_in_file" error if not).
* Key already in database, identical content    -> skipped, counted as duplicate.
* Key already in database, different content    -> NOT overwritten; recorded as
  a conflict warning so a human can decide.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from nba_edge.config import MAX_IMPORT_BYTES, RAW_DIR, get_db_path
from nba_edge.db.connection import get_connection, init_db
from nba_edge.db.schema import TEAM_GAME_COLUMNS
from nba_edge.ingestion.schema_map import REQUIRED_COLUMNS, coerce_types, map_columns
from nba_edge.utils.logging import get_logger
from nba_edge.validation.validator import ISSUE_COLUMNS, validate

log = get_logger("ingestion")

HASH_COLUMNS = [c for c in TEAM_GAME_COLUMNS if c not in ("row_hash", "import_id")]


class ImportError_(Exception):
    """Raised for unreadable files (kept distinct from builtin ImportError)."""


@dataclass
class ImportReport:
    source_name: str
    status: str
    import_id: int | None = None
    rows_total: int = 0
    rows_inserted: int = 0
    rows_invalid: int = 0
    rows_duplicate_file: int = 0
    rows_duplicate_db: int = 0
    rows_conflict: int = 0
    warnings: int = 0
    message: str = ""
    issues: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=ISSUE_COLUMNS))

    def as_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "issues"}
        return d


def file_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _row_hashes(df: pd.DataFrame) -> pd.Series:
    def canon(v) -> str:
        if v is None or (not isinstance(v, str) and pd.isna(v)):
            return ""
        if isinstance(v, float):
            return f"{v:.6g}"
        return str(v)

    joined = df[HASH_COLUMNS].apply(lambda r: "|".join(canon(v) for v in r), axis=1)
    return joined.map(lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest()[:32])


def read_csv_bytes(data: bytes) -> pd.DataFrame:
    if len(data) == 0:
        raise ImportError_("File is empty")
    if len(data) > MAX_IMPORT_BYTES:
        raise ImportError_(f"File exceeds {MAX_IMPORT_BYTES // (1024 * 1024)} MB limit")
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False,
                               na_values=["", "NA", "N/A", "NaN", "null", "None"], encoding=enc)
        except UnicodeDecodeError:
            continue
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise ImportError_(f"Could not parse CSV: {exc}") from exc
    raise ImportError_("Could not decode file (tried UTF-8 and Latin-1)")


def prepare(raw: pd.DataFrame, today: date | None = None):
    """Map, coerce and validate. Returns (validation_result, missing_required)."""
    mapped, missing = map_columns(raw)
    if missing:
        return None, missing
    present = set(mapped.columns)
    df = coerce_types(mapped)
    df.insert(0, "row_number", range(1, len(df) + 1))
    return validate(df, today=today, present_columns=present), []


def import_csv_bytes(
    data: bytes,
    source_name: str,
    *,
    force: bool = False,
    db_path: Path | None = None,
    today: date | None = None,
) -> ImportReport:
    """Import one CSV payload into the database and return a report."""
    db_path = db_path or get_db_path()
    init_db(db_path)
    fhash = file_sha256(data)
    now = datetime.now(UTC).isoformat(timespec="seconds")

    with get_connection(db_path) as conn:
        prior = conn.execute(
            "SELECT import_id, imported_at FROM imports WHERE file_hash=? AND status IN ('success','partial') "
            "ORDER BY import_id DESC LIMIT 1",
            (fhash,),
        ).fetchone()
    if prior and not force:
        report = ImportReport(
            source_name, "skipped",
            message=f"Identical file already imported (import #{prior['import_id']} at {prior['imported_at']}).",
        )
        report.import_id = _record_import(db_path, report, fhash, now, pd.DataFrame(columns=ISSUE_COLUMNS))
        return report

    try:
        raw = read_csv_bytes(data)
    except ImportError_ as exc:
        report = ImportReport(source_name, "rejected", message=str(exc))
        report.import_id = _record_import(db_path, report, fhash, now, pd.DataFrame(columns=ISSUE_COLUMNS))
        return report

    result, missing = prepare(raw, today=today)
    if missing:
        report = ImportReport(
            source_name, "rejected", rows_total=len(raw),
            message="Missing required column(s): " + ", ".join(m.upper() for m in missing)
            + f". Required: {', '.join(c.upper() for c in REQUIRED_COLUMNS)}.",
        )
        report.import_id = _record_import(db_path, report, fhash, now, pd.DataFrame(columns=ISSUE_COLUMNS))
        return report

    issues = [result.issues]
    valid = result.valid
    valid = valid.assign(row_hash=_row_hashes(valid)) if len(valid) else valid.assign(row_hash=pd.Series(dtype=str))

    # --- duplicates inside the file ---
    dup_mask = valid.duplicated(subset=["game_id", "team_id"], keep="first")
    first = valid[~dup_mask].set_index(["game_id", "team_id"])["row_hash"]
    dups = valid[dup_mask]
    n_dup_file = 0
    conflict_rows = []
    for _, r in dups.iterrows():
        same = first.get((r["game_id"], r["team_id"])) == r["row_hash"]
        n_dup_file += 1
        conflict_rows.append({
            "row_number": int(r["row_number"]), "game_id": r["game_id"],
            "severity": "warning" if same else "error",
            "rule": "duplicate_in_file" if same else "conflict_in_file",
            "message": f"Duplicate of an earlier row for team {r['team_abbreviation']}"
            + ("" if same else " with different values; later row dropped"),
        })
    if conflict_rows:
        issues.append(pd.DataFrame(conflict_rows, columns=ISSUE_COLUMNS))
    valid = valid[~dup_mask]

    # --- duplicates against the database ---
    existing = _existing_hashes(db_path, valid)
    n_dup_db = n_conflict = 0
    to_insert = valid
    if not existing.empty and len(valid):
        merged = valid.merge(existing, on=["game_id", "team_id"], how="left", suffixes=("", "_db"))
        in_db = merged["row_hash_db"].notna()
        identical = in_db & (merged["row_hash_db"] == merged["row_hash"])
        conflict = in_db & ~identical
        n_dup_db, n_conflict = int(identical.sum()), int(conflict.sum())
        if n_conflict:
            issues.append(_conflict_issues(db_path, merged[conflict]))
        to_insert = valid[~in_db.to_numpy()]

    all_issues = pd.concat([i for i in issues if len(i)], ignore_index=True) if any(len(i) for i in issues) \
        else pd.DataFrame(columns=ISSUE_COLUMNS)
    rows_invalid = len(result.error_rows)
    n_warn = int((all_issues["severity"] == "warning").sum()) if len(all_issues) else 0

    if len(raw) == 0:
        status, msg = "rejected", "File contains a header but no data rows."
    elif len(to_insert) == 0 and rows_invalid == len(raw):
        status, msg = "rejected", "Every row failed validation."
    elif rows_invalid or n_conflict:
        status, msg = "partial", f"Inserted {len(to_insert)} new rows; some rows were rejected or conflicted."
    else:
        status, msg = "success", f"Inserted {len(to_insert)} new rows."

    report = ImportReport(
        source_name=source_name, status=status, rows_total=len(raw),
        rows_inserted=len(to_insert), rows_invalid=rows_invalid,
        rows_duplicate_file=n_dup_file, rows_duplicate_db=n_dup_db,
        rows_conflict=n_conflict, warnings=n_warn, message=msg, issues=all_issues,
    )
    report.import_id = _record_import(db_path, report, fhash, now, all_issues, to_insert)
    log.info("Import %s: %s (%s)", source_name, status, msg)
    return report


def import_csv_file(path: Path | str, *, force: bool = False, db_path: Path | None = None) -> ImportReport:
    path = Path(path)
    return import_csv_bytes(path.read_bytes(), path.name, force=force, db_path=db_path)


def import_directory(directory: Path | str = RAW_DIR, *, force: bool = False,
                     db_path: Path | None = None) -> list[ImportReport]:
    directory = Path(directory)
    return [import_csv_file(p, force=force, db_path=db_path) for p in sorted(directory.glob("*.csv"))]


def _existing_hashes(db_path: Path, df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["game_id", "team_id", "row_hash"])
    ids = sorted(set(df["game_id"].astype(str)))
    frames = []
    with get_connection(db_path) as conn:
        for i in range(0, len(ids), 900):  # stay under SQLite's variable limit
            chunk = ids[i:i + 900]
            q = f"SELECT game_id, team_id, row_hash FROM team_games WHERE game_id IN ({','.join('?' * len(chunk))})"
            frames.append(pd.read_sql_query(q, conn, params=chunk))
    out = pd.concat(frames, ignore_index=True)
    out["game_id"] = out["game_id"].astype("string")
    out["team_id"] = out["team_id"].astype("Int64")
    return out


def _fmt(v) -> str:
    v = _to_db_value(v)
    return "NULL" if v is None else (f"{v:g}" if isinstance(v, float) else str(v))


def _conflict_issues(db_path: Path, incoming: pd.DataFrame) -> pd.DataFrame:
    """Audit record for rows that differ from the stored record. The stored record is never overwritten, but every
    differing field is written to the issue message (stored -> incoming) so a legitimate correction is visible and
    can be applied deliberately. A stored row that is itself an incomplete snapshot is flagged separately."""
    from nba_edge.validation.validator import MIN_COMPLETE_TEAM_MINUTES
    keys = sorted(set(incoming["game_id"].astype(str)))
    with get_connection(db_path) as conn:
        stored = pd.read_sql_query(
            f"SELECT * FROM team_games WHERE game_id IN ({','.join('?' * len(keys))})", conn, params=keys)
    stored.index = pd.MultiIndex.from_arrays([stored["game_id"].astype(str), stored["team_id"].astype(int)])
    cols = [c for c in HASH_COLUMNS if c not in ("game_id", "team_id")]
    recs = []
    for r in incoming.to_dict(orient="records"):
        key = (str(r["game_id"]), int(r["team_id"]))
        old = stored.loc[key] if key in stored.index else None
        diffs = [] if old is None else [f"{c} {_fmt(old[c])}->{_fmt(r[c])}" for c in cols if _fmt(old[c]) != _fmt(r[c])]
        incomplete = old is not None and (pd.isna(old["wl"]) or
                                          (pd.notna(old["min"]) and old["min"] < MIN_COMPLETE_TEAM_MINUTES))
        src = f"#{_fmt(old['import_id'])}" if old is not None else "?"
        head = (f"Stored record for team {r['team_abbreviation']} is an incomplete (in-progress) snapshot from import "
                f"{src}; incoming row differs - review and correct; stored record kept" if incomplete else
                f"Row for team {r['team_abbreviation']} differs from the stored record (import {src}); "
                "stored record kept")
        recs.append({"row_number": int(r["row_number"]), "game_id": str(r["game_id"]), "severity": "warning",
                     "rule": "conflict_stored_incomplete" if incomplete else "conflict_with_db",
                     "message": head + ". Differences (stored->incoming): " + ("; ".join(diffs) or "none")})
    return pd.DataFrame(recs, columns=ISSUE_COLUMNS)


def _to_db_value(v):
    if v is None or v is pd.NA or (isinstance(v, float) and pd.isna(v)):
        return None
    if hasattr(v, "item"):  # numpy scalar
        return v.item()
    return v


def _record_import(db_path: Path, report: ImportReport, fhash: str, now: str,
                   issues: pd.DataFrame, rows: pd.DataFrame | None = None) -> int:
    """Write the audit row, issues and data rows in a single transaction."""
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """INSERT INTO imports(source_name, file_hash, imported_at, status, rows_total, rows_inserted,
                   rows_invalid, rows_duplicate_file, rows_duplicate_db, rows_conflict, warnings, message)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (report.source_name, fhash, now, report.status, report.rows_total, report.rows_inserted,
             report.rows_invalid, report.rows_duplicate_file, report.rows_duplicate_db,
             report.rows_conflict, report.warnings, report.message),
        )
        import_id = int(cur.lastrowid)
        if len(issues):
            conn.executemany(
                "INSERT INTO validation_issues(import_id, row_number, game_id, severity, rule, message) "
                "VALUES (?,?,?,?,?,?)",
                [(import_id, _to_db_value(r.row_number), _to_db_value(r.game_id), r.severity, r.rule, r.message)
                 for r in issues.itertuples(index=False)],
            )
        if rows is not None and len(rows):
            cols = [c for c in TEAM_GAME_COLUMNS if c != "import_id"]
            payload = [
                tuple(_to_db_value(v) for v in rec) + (import_id,)
                for rec in rows[cols].itertuples(index=False, name=None)
            ]
            conn.executemany(
                f"INSERT INTO team_games({','.join(cols)}, import_id) VALUES ({','.join('?' * (len(cols) + 1))})",
                payload,
            )
    return import_id
