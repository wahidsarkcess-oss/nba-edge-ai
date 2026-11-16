"""The Odds API capture -> validation -> confirmed import workflow (Phase E5b). OFFLINE: no HTTP code, no API key.

Capture (library only; NOT reachable from the CLI, and no real transport exists in this stage)
    ``capture(transport, request, ...)`` checks the credit budget (odds_quota), calls an injected transport
    (``.get(endpoint, params) -> (status, headers, body_bytes)``; tests use a simulated one), stamps OUR retrieval
    time immediately after the response arrives, and ``write_capture`` archives two files in the capture directory
    (default <project>/data/odds_captures/the_odds_api, override NBA_EDGE_ODDS_CAPTURE_DIR):
        <capture_id>.response.json   the response bytes exactly as received
        <capture_id>.meta.json       schema/version, capture_id, provider, endpoint, request parameters (credential-like
                                     names removed and listed), retrieval time, HTTP status, quota headers only,
                                     raw file name, raw sha256 and size, transport name
    capture_id = "oddsapi_<retrieval time YYYYMMDDTHHMMSSZ>_<first 12 hex of raw sha256>" (safe characters only).
    Files are created exclusively: an existing capture is never overwritten (CaptureConflict).

Validation (read-only; ``odds-api-validate``)
    file level: metadata format, capture_id <-> file names <-> raw sha256/size, provider, endpoint, request
    parameters (NBA, markets=totals, decimal, iso, explicit regions XOR bookmakers, known regions), no credentials,
    HTTP 200, retrieval time explicit-timezone and not in the future.
    content: the E5a adapter's structural rules (NBA, full-game totals only, one Over + one Under on one line, decimal
    prices, allowlisted bookmakers, exact team names, duplicates) plus, per (event, bookmaker): bookmaker requested and
    titled; provider ``last_update`` present, explicit-timezone, not more than PROVIDER_FUTURE_TOLERANCE_SECONDS after
    our retrieval time and not older than NBA_EDGE_ODDS_API_MAX_PROVIDER_AGE_MINUTES (default 5) before it; the
    shared E1 pair rules (line range/step, price bounds, overround); mapping to a stored fixture with the existing
    ``map_event`` (orientation, tipoff tolerance, ambiguity); retrieval before tipoff.
    Eligible for import only with no file error, no rejected item and at least one accepted totals market.

Import (``odds-api-import``): explicit --confirm with the first 12 hex of the raw sha256; the validation report must
    be untampered, from this validator version, for this exact capture (capture_id, raw sha256 AND metadata sha256)
    and eligible; then under the pipeline lock the capture is validated again and must give the same result, and the
    EXISTING ingestion stores it. A capture already imported is reported as such and nothing is written.

Timestamps: provider ``last_update`` = when the provider last saw the market; our retrieval time = when our process
received the response. Neither is the bookmaker's quote time, and the retrieval time is never used as proof that a
price changed then. Prediction-time observation rules belong to E3/E4.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from nba_edge.config import PROJECT_ROOT, get_db_path
from nba_edge.markets.providers import the_odds_api as T
from nba_edge.markets.providers.base import ProviderError
from nba_edge.markets.providers.odds_api_transport import CATEGORIES as TRANSPORT_CATEGORIES
from nba_edge.totals import market_config as mc
from nba_edge.totals import markets as M
from nba_edge.totals import odds_csv as E2
from nba_edge.totals import odds_quota as Q

CAPTURE_SCHEMA = "nba_edge.odds_api_capture"
CAPTURE_VERSION = 1
VALIDATOR_VERSION = "e5b-1"
PROVIDER = T.PROVIDER
ENDPOINT = "GET /v4/sports/basketball_nba/odds"
SPORT = T.SPORT_KEY
JOB = OPERATION = "totals_odds_api_import"
OPERATION_SOURCE = "odds_api_capture"
KNOWN_REGIONS = frozenset({"us", "us2", "uk", "eu", "au", "ca", "fr", "se", "fi"})   # documented region keys
PROVIDER_FUTURE_TOLERANCE_SECONDS = 60
TIMESTAMP_NOTE = ("provider_last_update = when the provider last saw the market; retrieved_at_utc = when our process "
                  "received the response. Neither is the bookmaker's quote time.")
CAPTURE_ID = re.compile(r"^oddsapi_\d{8}T\d{6}Z_[0-9a-f]{12}$")
_SECRET = re.compile(r"(api[_-]?key|apikey|^key$|token|secret|passw|auth|signature|session|cookie|credential)", re.I)
_ALLOWED_PARAMS = {"sport", "markets", "regions", "bookmakers", "oddsFormat", "dateFormat", "commenceTimeFrom",
                   "commenceTimeTo", "eventIds"}


class CaptureError(RuntimeError):
    pass


class CaptureConflict(CaptureError):
    pass


class ImportRefused(RuntimeError):
    pass


def capture_dir() -> Path:
    override = os.environ.get("NBA_EDGE_ODDS_CAPTURE_DIR")
    return Path(override) if override else PROJECT_ROOT / "data" / "odds_captures" / PROVIDER


def max_provider_age_minutes() -> float:
    raw = os.environ.get("NBA_EDGE_ODDS_API_MAX_PROVIDER_AGE_MINUTES", "5")
    v = float(raw)
    if not v > 0:
        raise ValueError("NBA_EDGE_ODDS_API_MAX_PROVIDER_AGE_MINUTES must be > 0")
    return v


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _utc(value, what: str) -> pd.Timestamp:
    if not isinstance(value, str) and hasattr(value, "isoformat"):
        value = value.isoformat()
    try:
        return T._utc(value)
    except ValueError as exc:
        raise ValueError(f"{what}: {exc}") from exc


def _iso(t: pd.Timestamp) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def sanitise_request(params: dict) -> tuple[dict, list[str]]:
    """Request parameters as text without credential-like names (values are never kept or logged)."""
    clean, redacted = {}, []
    for k, v in dict(params or {}).items():
        if _SECRET.search(str(k)):
            redacted.append(str(k))
        else:
            clean[str(k)] = str(v)
    return dict(sorted(clean.items())), sorted(redacted)


def sanitise_headers(headers) -> dict:
    low = {str(k).lower(): str(v) for k, v in dict(headers or {}).items()}
    return {h: low[h] for h in Q.QUOTA_HEADERS if h in low}


# ---------------------------------------------------------------- capture (library only)

def write_capture(raw: bytes, retrieved_at_utc, request: dict, http_status: int, headers=None,
                  directory: Path | None = None, transport: str = "simulated", secret_check=None) -> Path:
    """Archive one response immutably; returns the metadata path. Never overwrites an existing capture.
    ``secret_check(data) -> bool`` (from the transport) refuses to write anything that contains the credential."""
    if not isinstance(raw, (bytes, bytearray)):
        raise CaptureError("raw response must be bytes")
    raw = bytes(raw)
    retrieved = _utc(retrieved_at_utc, "retrieval time")
    digest = sha256(raw)
    cid = f"oddsapi_{retrieved:%Y%m%dT%H%M%SZ}_{digest[:12]}"
    clean, redacted = sanitise_request(request)
    d = Path(directory or capture_dir())
    d.mkdir(parents=True, exist_ok=True)
    raw_path, meta_path = d / f"{cid}.response.json", d / f"{cid}.meta.json"
    if raw_path.resolve().parent != d.resolve() or meta_path.resolve().parent != d.resolve():
        raise CaptureError("capture path escapes the capture directory")
    if raw_path.exists() or meta_path.exists():
        raise CaptureConflict(f"capture {cid} already exists in {d}; the original is preserved")
    meta = {"schema": CAPTURE_SCHEMA, "schema_version": CAPTURE_VERSION, "capture_id": cid, "provider": PROVIDER,
            "endpoint": ENDPOINT, "request": clean, "redacted_params": redacted,
            "retrieved_at_utc": _iso(retrieved), "http_status": int(http_status),
            "quota_headers": sanitise_headers(headers), "raw_file": raw_path.name, "raw_sha256": digest,
            "raw_size_bytes": len(raw), "transport": str(transport)}
    meta_text = json.dumps(meta, indent=2, sort_keys=True)
    if secret_check is not None and (secret_check(raw) or secret_check(meta_text)):
        raise CaptureError("capture contains the configured credential; nothing written (fail closed)")
    try:
        with open(raw_path, "xb") as fh:
            fh.write(raw)
    except FileExistsError as exc:
        raise CaptureConflict(f"capture {cid} already exists; the original is preserved") from exc
    try:
        with open(meta_path, "x", encoding="utf-8") as fh:
            fh.write(meta_text)
    except FileExistsError as exc:
        raise CaptureConflict(f"capture metadata {cid} already exists; the original is preserved") from exc
    return meta_path


def capture(transport, request: dict, *, ledger: Q.Ledger, budget: Q.Budget, directory: Path | None = None,
            clock=None, rule: Q.CreditRule = Q.CreditRule()) -> dict:
    """Budget check -> reservation -> transport call -> archive -> settle. ``transport`` is injected (no default)."""
    clock = clock or (lambda: datetime.now(UTC))
    clean, redacted = sanitise_request(request)
    if redacted:
        raise CaptureError(f"credentials must not be passed as request parameters ({', '.join(redacted)})")
    problems = _request_problems(clean)
    if problems:
        raise CaptureError("; ".join(problems))
    estimate = Q.estimate_credits(clean, rule)
    secret_check = getattr(transport, "contains_secret", None)
    rid = ledger.reserve(estimate, budget, now=clock(), note=ENDPOINT)
    try:
        status, headers, body = transport.get(ENDPOINT, dict(clean))
        retrieved = clock()
    except Exception as exc:                 # never store or re-raise the original message (it may hold secrets)
        code = classify_error(exc)
        ledger.settle(rid, None, None, now=clock(), error=code)
        raise CaptureError(f"request failed ({code}); nothing archived") from None
    quota = sanitise_headers(headers)
    if secret_check is not None and (secret_check(body) or secret_check(json.dumps(quota))):
        ledger.settle(rid, None, None, now=clock(), error="credential_in_response")
        raise CaptureError("the response contains the configured credential; capture refused (fail closed)")
    try:
        meta_path = write_capture(body, retrieved, clean, status, quota, directory,
                                  getattr(transport, "name", "custom"), secret_check=secret_check)
    except Exception as exc:
        ledger.settle(rid, quota, None, now=clock(), error=f"archive_error:{classify_error(exc).split(':')[-1]}")
        raise
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    settle = ledger.settle(rid, quota, meta["capture_id"], now=clock())
    return {"meta_path": meta_path, "capture_id": meta["capture_id"], "http_status": int(status), "estimate": estimate,
            "settle": settle}


def capture_once(bookmakers, *, approve: bool, capture_directory=None, ledger_file=None, window_hours: float = 36,
                 transport=None, budget: Q.Budget | None = None, clock=None) -> dict:
    """The single approved genuine request (``odds-api-capture-once``). Refuses - before any network access - unless
    explicitly approved, paths are configured explicitly, the bookmaker list is 1-10 allowlisted keys, the
    commencement window is valid and the key variable is set; then exactly one ``capture`` (quota-guarded, no retry)."""
    if approve is not True:
        raise CaptureError("refused: network access requires --approve-one-request")
    cdir = capture_directory or os.environ.get("NBA_EDGE_ODDS_CAPTURE_DIR")
    lpath = ledger_file or os.environ.get("NBA_EDGE_ODDS_QUOTA_LEDGER")
    if not cdir or not lpath:
        raise CaptureError("refused: set the capture directory and quota ledger explicitly (--capture-dir/--ledger or "
                           "NBA_EDGE_ODDS_CAPTURE_DIR/NBA_EDGE_ODDS_QUOTA_LEDGER); there is no default location")
    books = [b.strip() for b in (bookmakers.split(",") if isinstance(bookmakers, str) else list(bookmakers or []))]
    try:
        T.request_params(books)
    except ValueError as exc:
        raise CaptureError(f"refused: bookmakers: {exc}") from None
    unlisted = [b for b in books if mc.bookmaker_identity(PROVIDER, b) is None]
    if unlisted:
        raise CaptureError(f"refused: bookmakers not on the allowlist: {unlisted}")
    try:
        hours = float(window_hours)
    except (TypeError, ValueError):
        raise CaptureError("refused: window hours must be a number") from None
    if not 1 <= hours <= MAX_WINDOW_HOURS:
        raise CaptureError(f"refused: window hours must be between 1 and {MAX_WINDOW_HOURS}")
    clock = clock or (lambda: datetime.now(UTC))
    start = _utc(clock(), "current time").floor("s")
    request = {"sport": SPORT, **T.request_params(books), "commenceTimeFrom": _iso(start),
               "commenceTimeTo": _iso(start + pd.Timedelta(hours=hours))}
    problems = _request_problems(request)
    if problems:
        raise CaptureError("refused: " + "; ".join(problems))
    if transport is None:
        from nba_edge.markets.providers.odds_api_transport import OddsApiHttpTransport
        transport = OddsApiHttpTransport()
    if not transport.key_present():
        raise CaptureError("refused: the API key variable NBA_EDGE_ODDS_API_KEY is not set")
    return capture(transport, request, ledger=Q.Ledger(Path(lpath)), budget=budget or Q.Budget.from_env(),
                   directory=Path(cdir), clock=clock)


_TRANSPORT_CATEGORIES = TRANSPORT_CATEGORIES
_TYPE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,59}$")


def classify_error(exc: BaseException) -> str:
    """A safe error code: the transport category, else the exception TYPE name. The message is never used."""
    cat = getattr(exc, "category", None)
    if isinstance(cat, str) and cat in _TRANSPORT_CATEGORIES:
        return f"transport_error:{cat}"
    name = type(exc).__name__
    return f"unexpected_error:{name}" if _TYPE_NAME.match(name) else "unexpected_error"


# ---------------------------------------------------------------- loading and file-level checks

def _request_problems(req) -> list[str]:
    if not isinstance(req, dict):
        return ["request parameters missing"]
    p = []
    secret = [k for k in req if _SECRET.search(str(k))]
    if secret:
        p.append(f"request contains credential-like parameters {secret}")
    extra = sorted(set(req) - _ALLOWED_PARAMS - set(secret))
    if extra:
        p.append(f"unexpected request parameters {extra}")
    if req.get("sport") != SPORT:
        p.append(f"sport must be {SPORT!r} (got {req.get('sport')!r})")
    if req.get("markets") != T.MARKET_KEY:
        p.append(f"markets must be exactly 'totals' (got {req.get('markets')!r})")
    if req.get("oddsFormat") != "decimal":
        p.append(f"oddsFormat must be 'decimal' (got {req.get('oddsFormat')!r})")
    if req.get("dateFormat") != "iso":
        p.append(f"dateFormat must be 'iso' (got {req.get('dateFormat')!r})")
    regions, books = Q._split(req.get("regions")), Q._split(req.get("bookmakers"))
    if bool(regions) == bool(books):
        p.append("exactly one of regions or bookmakers is required")
    unknown = sorted(set(regions) - KNOWN_REGIONS)
    if unknown:
        p.append(f"unknown region(s) {unknown}")
    if books:
        try:
            T.request_params(books)
        except ValueError as exc:
            p.append(f"bookmakers: {exc}")
    p += _window_problems(req.get("commenceTimeFrom"), req.get("commenceTimeTo"))
    return p


_ISO_Z = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")      # documented example: 2023-09-09T00:00:00Z
MAX_WINDOW_HOURS = 72


def _window_problems(start, end) -> list[str]:
    p, ts = [], {}
    for name, v in (("commenceTimeFrom", start), ("commenceTimeTo", end)):
        if v is None:
            continue
        if not _ISO_Z.match(str(v)):
            p.append(f"{name} must be formatted YYYY-MM-DDTHH:MM:SSZ (got {v!r})")
            continue
        try:
            ts[name] = pd.Timestamp(str(v))
        except ValueError:
            p.append(f"{name} is not a valid time ({v!r})")
    if len(ts) == 2:
        if ts["commenceTimeFrom"] >= ts["commenceTimeTo"]:
            p.append("commenceTimeFrom must be before commenceTimeTo")
        elif ts["commenceTimeTo"] - ts["commenceTimeFrom"] > pd.Timedelta(hours=MAX_WINDOW_HOURS):
            p.append(f"commencement window longer than {MAX_WINDOW_HOURS} h")
    return p


def load_capture(meta_path) -> tuple[dict | None, bytes | None, list[str]]:
    """(metadata, raw bytes, file errors). Raw bytes are returned only if they match the metadata's hash."""
    meta_path = Path(meta_path)
    errors: list[str] = []
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, None, [f"metadata unreadable: {exc}"]
    if not isinstance(meta, dict):
        return None, None, ["metadata is not an object"]
    if meta.get("schema") != CAPTURE_SCHEMA or meta.get("schema_version") != CAPTURE_VERSION:
        errors.append(f"unsupported capture schema {meta.get('schema')!r} v{meta.get('schema_version')!r}")
    cid = meta.get("capture_id")
    if not isinstance(cid, str) or not CAPTURE_ID.match(cid):
        return meta, None, errors + [f"invalid capture_id {cid!r}"]
    if meta_path.name != f"{cid}.meta.json":
        errors.append("metadata file name does not match its capture_id")
    if meta.get("raw_file") != f"{cid}.response.json":
        return meta, None, errors + ["raw_file must be '<capture_id>.response.json' in the same folder"]
    raw_path = meta_path.parent / meta["raw_file"]
    try:
        raw = raw_path.read_bytes()
    except OSError as exc:
        return meta, None, errors + [f"raw response unreadable: {exc}"]
    digest = sha256(raw)
    if meta.get("raw_sha256") != digest or meta.get("raw_size_bytes") != len(raw):
        return meta, None, errors + ["raw response sha256/size does not match the metadata (modified or substituted)"]
    if not cid.endswith(digest[:12]):
        errors.append("capture_id does not carry the raw sha256 prefix")
    if meta.get("provider") != PROVIDER:
        errors.append(f"provider must be {PROVIDER!r}")
    if meta.get("endpoint") != ENDPOINT:
        errors.append(f"endpoint must be {ENDPOINT!r}")
    errors += _request_problems(meta.get("request"))
    if meta.get("http_status") != 200:
        errors.append(f"HTTP status {meta.get('http_status')!r} (only 200 responses can be imported)")
    qh = meta.get("quota_headers")
    if not isinstance(qh, dict) or set(qh) - set(Q.QUOTA_HEADERS):
        errors.append("quota_headers may only contain the documented x-requests-* headers")
    try:
        retrieved = _utc(meta.get("retrieved_at_utc"), "retrieved_at_utc")
        if cid.split("_")[1] != f"{retrieved:%Y%m%dT%H%M%SZ}":
            errors.append("capture_id does not carry the retrieval time")
    except ValueError as exc:
        errors.append(str(exc))
    return meta, raw, errors


# ---------------------------------------------------------------- validation

def _core(report: dict) -> dict:
    """Everything that decides import eligibility (excludes the validation time and import status)."""
    return {k: report[k] for k in ("validator_version", "capture_id", "raw_sha256", "meta_sha256", "settings",
                                   "file_errors", "events", "pairs", "rejected", "summary", "eligible")}


def report_digest(report: dict) -> str:
    return sha256(json.dumps(_core(report), sort_keys=True, default=str).encode())


def validate_capture(meta_path, db_path: Path | None = None, now=None, max_age_minutes: float | None = None) -> dict:
    """Read-only validation of one archived capture. Writes nothing."""
    from nba_edge.markets.mapping import map_event
    meta_path = Path(meta_path)
    now_ts = _utc(now or datetime.now(UTC), "validation time")
    max_age = float(max_age_minutes if max_age_minutes is not None else max_provider_age_minutes())
    meta, raw, file_errors = load_capture(meta_path)
    meta_bytes = meta_path.read_bytes() if meta_path.exists() else b""
    report = {"validator_version": VALIDATOR_VERSION, "validated_at_utc": _iso(now_ts),
              "capture_id": (meta or {}).get("capture_id"), "raw_sha256": sha256(raw) if raw is not None else None,
              "meta_sha256": sha256(meta_bytes), "meta_file": meta_path.name,
              "settings": {"max_provider_age_minutes": max_age,
                           "provider_future_tolerance_seconds": PROVIDER_FUTURE_TOLERANCE_SECONDS,
                           "tipoff_tolerance_hours": E2.TIPOFF_TOLERANCE_HOURS},
              "retrieved_at_utc": (meta or {}).get("retrieved_at_utc"), "request": (meta or {}).get("request"),
              "quota": {"headers": (meta or {}).get("quota_headers"), "estimate": None},
              "file_errors": list(file_errors), "events": [], "pairs": [], "rejected": [],
              "already_imported_run_id": None, "timestamp_note": TIMESTAMP_NOTE}
    if meta and isinstance(meta.get("request"), dict):
        try:
            report["quota"]["estimate"] = Q.estimate_credits(meta["request"])
        except ValueError as exc:
            report["quota"]["estimate"] = {"error": str(exc)}
    if raw is None or file_errors:
        return _finish(report)
    retrieved = _utc(meta["retrieved_at_utc"], "retrieved_at_utc")
    if retrieved > now_ts + pd.Timedelta(minutes=mc.CLOCK_SKEW_MINUTES):
        report["file_errors"].append("retrieval time is in the future")
        return _finish(report)
    req = meta["request"]
    prov = T.TheOddsApiProvider(raw, meta["retrieved_at_utc"], source_file=meta["raw_file"],
                                request={k: v for k, v in req.items() if k != "sport"},
                                capture={"capture_id": meta["capture_id"], "raw_sha256": meta["raw_sha256"],
                                         "endpoint": ENDPOINT, "retrieved_at_utc": meta["retrieved_at_utc"],
                                         "http_status": meta["http_status"]})
    try:
        events = prov.fetch()
    except ProviderError as exc:
        report["file_errors"].append(f"response: {exc}")
        return _finish(report)
    report["rejected"] = [{**r, "stage": "parse"} for r in prov.rejected]
    requested = set(Q._split(req.get("bookmakers")))
    fixtures, teams, manual = E2._mapping_context(db_path)
    by_event: dict[str, dict] = {}
    for ev in events:
        if ev.external_event_id not in by_event:
            m = map_event(ev, fixtures, teams, manual)
            by_event[ev.external_event_id] = {
                "event_id": ev.external_event_id, "home_team": ev.home_team, "away_team": ev.away_team,
                "commence_time_utc": ev.commence_time_utc, "game_id": m.game_id, "mapping_method": m.method,
                "mapping_issues": [f"{t}: {d}" for t, d in m.issues],
                "fixture_tipoff_utc": m.commence_time_utc if m.game_id else None}
        e = by_event[ev.external_event_id]
        ident = mc.bookmaker_identity(PROVIDER, ev.bookmaker)
        mk, bk = ev.raw_payload["market"], ev.raw_payload["bookmaker"]
        q = {x.selection: x for x in ev.quotes}
        pair = {"event_id": ev.external_event_id, "bookmaker": ev.bookmaker, "title": bk.get("title"),
                "identity": ident["key"], "region": ident["region"], "line": q["over"].line,
                "over_odds": q["over"].decimal_odds, "under_odds": q["under"].decimal_odds,
                "provider_last_update": mk.get("last_update"), "provider_age_seconds": None, "game_id": e["game_id"],
                "reasons": []}
        r = pair["reasons"]
        if requested and ev.bookmaker not in requested:
            r.append("bookmaker was not requested")
        if not isinstance(bk.get("title"), str) or not bk["title"].strip():
            r.append("bookmaker title missing")
        try:
            last = _utc(mk.get("last_update"), "provider last_update")
            age = (retrieved - last).total_seconds()
            pair["provider_age_seconds"] = age
            if age < -PROVIDER_FUTURE_TOLERANCE_SECONDS:
                r.append(f"provider timestamp in the future ({-age:.0f}s after our retrieval; tolerance "
                         f"{PROVIDER_FUTURE_TOLERANCE_SECONDS}s)")
            elif age > max_age * 60:
                r.append(f"stale provider timestamp (age {age:.0f}s > {max_age * 60:.0f}s)")
        except ValueError as exc:
            r.append(f"invalid timestamp: {exc}")
        _, why = M.check_total_pair(pair["line"], pair["over_odds"], pair["under_odds"])
        if why:
            r.append(why)
        if not e["game_id"]:
            r.append("game mapping: " + ("; ".join(e["mapping_issues"]) or "no stored fixture"))
        else:
            tip = _utc(str(e["fixture_tipoff_utc"]), "fixture tipoff")
            if retrieved >= tip:
                r.append("captured at or after tipoff")
        pair["status"] = "rejected" if r else "accepted"
        report["pairs"].append(pair)
        if r:
            report["rejected"].append({"event_id": pair["event_id"], "bookmaker": pair["bookmaker"],
                                       "reason": "; ".join(r), "stage": "validate"})
    seen = set(by_event)
    for r in prov.rejected:
        if r["bookmaker"] is None and r["event_id"] not in seen:
            by_event.setdefault(str(r["event_id"]), {"event_id": r["event_id"], "game_id": None,
                                                    "mapping_issues": [], "event_rejected": r["reason"]})
    report["events"] = sorted(by_event.values(), key=lambda x: str(x["event_id"]))
    report["already_imported_run_id"] = E2._already_imported(report["raw_sha256"], db_path, operation=OPERATION,
                                                             field="raw_sha256")
    return _finish(report)


def _finish(report: dict) -> dict:
    pairs = report["pairs"]
    acc = [p for p in pairs if p["status"] == "accepted"]
    ev_rej = {str(r["event_id"]) for r in report["rejected"]}
    ev_ok = {p["event_id"] for p in acc} - ev_rej
    reasons: dict[str, int] = {}
    for r in report["rejected"]:
        for part in str(r["reason"]).split("; "):
            k = part.split(" (")[0].split(":")[0]
            reasons[k] = reasons.get(k, 0) + 1
    report["summary"] = {"events": len(report["events"]), "accepted_events": len(ev_ok),
                         "rejected_events": len({str(e["event_id"]) for e in report["events"]} - ev_ok),
                         "accepted_pairs": len(acc), "rejected_items": len(report["rejected"]),
                         "rejection_reasons": reasons, "file_errors": len(report["file_errors"]),
                         "identities": sorted({p["identity"] for p in acc})}
    report["eligible"] = not report["file_errors"] and not report["rejected"] and bool(acc)
    report["report_digest"] = report_digest(report)
    return report


def write_report(report: dict, path) -> Path:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8")
    os.replace(tmp, path)
    return path


def default_report_path(meta_path) -> Path:
    meta_path = Path(meta_path)
    return meta_path.with_name(meta_path.name.replace(".meta.json", ".validation.json"))


# ---------------------------------------------------------------- confirmed import

def import_capture(meta_path, report_path, confirm, db_path: Path | None = None, now=None, log=print) -> dict:
    from nba_edge.markets.ingest import ingest
    from nba_edge.totals.locks import pipeline_lock

    db = Path(db_path or get_db_path())
    meta_path = Path(meta_path)
    if not confirm:
        raise ImportRefused("explicit confirmation required (--confirm <first 12 hex of the raw sha256>)")
    meta, raw, errors = load_capture(meta_path)
    if raw is None or errors:
        raise ImportRefused("capture failed its integrity checks: " + "; ".join(errors or ["unreadable"]))
    digest = sha256(raw)
    if str(confirm).lower() != digest[:12]:
        raise ImportRefused(f"confirmation does not match this capture: pass --confirm {digest[:12]}")
    rp = Path(report_path)
    try:
        saved = json.loads(rp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ImportRefused(f"validation report unreadable: {exc}") from exc
    if saved.get("report_digest") != report_digest(saved):
        raise ImportRefused("the validation report has been altered")
    if saved.get("validator_version") != VALIDATOR_VERSION:
        raise ImportRefused(f"the validation report is from validator {saved.get('validator_version')!r}; "
                            f"validate again with {VALIDATOR_VERSION}")
    if (saved.get("capture_id"), saved.get("raw_sha256")) != (meta["capture_id"], digest):
        raise ImportRefused("the validation report belongs to a different capture")
    if saved.get("meta_sha256") != sha256(meta_path.read_bytes()):
        raise ImportRefused("the capture metadata changed since validation")
    if not saved.get("eligible") or saved["summary"]["rejected_items"] or not saved["summary"]["accepted_pairs"]:
        raise ImportRefused("the validation report is not eligible for import")
    prior = E2._already_imported(digest, db, operation=OPERATION, field="raw_sha256")
    if prior:
        log(f"[import] capture {meta['capture_id']} was already imported (run #{prior}); nothing written")
        return {"status": "already_imported", "run_id": prior, "snapshots_inserted": 0, "quotes_inserted": 0}

    with pipeline_lock(db, JOB, log):
        prior = E2._already_imported(digest, db, operation=OPERATION, field="raw_sha256")
        if prior:
            return {"status": "already_imported", "run_id": prior, "snapshots_inserted": 0, "quotes_inserted": 0}
        fresh = validate_capture(meta_path, db, now, saved["settings"]["max_provider_age_minutes"])
        if not fresh["eligible"] or fresh["report_digest"] != saved["report_digest"]:
            raise ImportRefused("validation inside the lock differs from the saved report; validate again")
        started = _iso(pd.Timestamp(datetime.now(UTC)))
        lu = sorted(p["provider_last_update"] for p in fresh["pairs"])
        details = {"capture_id": meta["capture_id"], "raw_sha256": digest, "meta_sha256": saved["meta_sha256"],
                   "provider": PROVIDER, "endpoint": ENDPOINT, "request": meta["request"],
                   "retrieved_at_utc": meta["retrieved_at_utc"], "provider_last_update_range": [lu[0], lu[-1]],
                   "quota_headers": meta["quota_headers"], "report_file": str(rp.resolve()),
                   "report_digest": saved["report_digest"], "validated_at_utc": saved["validated_at_utc"],
                   "validation_summary": {**fresh["summary"], "rows": fresh["summary"]["accepted_pairs"]},
                   "bookmaker_identity": E2.IDENTITY_NOTE}
        run_id = E2._start_run(db, started, job=JOB)
        try:
            rep = ingest(T.TheOddsApiProvider(raw, meta["retrieved_at_utc"], source_file=meta["raw_file"],
                                              request={k: v for k, v in meta["request"].items() if k != "sport"},
                                              capture={"capture_id": meta["capture_id"], "raw_sha256": digest,
                                                       "endpoint": ENDPOINT,
                                                       "retrieved_at_utc": meta["retrieved_at_utc"],
                                                       "http_status": meta["http_status"]}), db)
            if rep["status"] != "success" or rep["row_errors"] or rep["events_unmapped"] or rep["quotes_rejected"]:
                raise ImportRefused(f"ingestion reported problems: {rep}")
            details.update(refresh_id=rep["refresh_id"], ingest={k: v for k, v in rep.items() if k != "row_errors"})
            E2._finish_run(db, run_id, started, "success", details, None, rep["snapshots_inserted"],
                           operation=OPERATION, source=OPERATION_SOURCE)
            log(f"[import] {rep['snapshots_inserted']} snapshot(s), {rep['quotes_inserted']} quote(s); refresh "
                f"#{rep['refresh_id']}, provenance run #{run_id}")
            return {**rep, "ingest_status": rep["status"], "status": "imported", "run_id": run_id}
        except Exception as exc:
            details["error"] = f"{type(exc).__name__}: {exc}"
            E2._close_dangling_refresh(db, started, details["error"], provider=PROVIDER)
            E2._finish_run(db, run_id, started, "failed", details, details["error"], 0, operation=OPERATION,
                           source=OPERATION_SOURCE)
            raise
