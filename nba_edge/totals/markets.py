"""Provider-independent reader for genuine stored bookmaker TOTAL markets (Phase E1, research use).

Reads only what ingestion already stored (``odds_snapshots`` / ``market_quotes`` / ``odds_observations``, plus
user-confirmed ``market_event_mappings``) over a READ-ONLY SQLite connection. Nothing is written and no line is
ever derived from a model projection.

Per snapshot (one bookmaker payload) the total market is accepted only if:
    bookmaker is on the explicit allowlist                      else "unverified bookmaker"
    capture timestamp is explicit UTC, parseable, not in future  else "invalid timestamp" / "timestamp in the future"
    captured before the fixture's tipoff                        else "captured at or after tipoff"
    exactly one Over and one Under quote                        else "ambiguous: multiple total lines" /
                                                                     "incomplete over/under pair"
    both sides carry the same, plausible half-point line         else "line missing" / "mismatched lines" /
                                                                     "implausible line"
    both prices are valid decimal odds                          else "invalid price"
    over + under implied probabilities form a plausible margin   else "implausible overround"
    observations are valid timestamps not earlier than capture   else "observation precedes capture"

Valid snapshots are grouped per bookmaker IDENTITY (``market_config.bookmaker_identity``: provider + region +
canonical name, key "provider:region:Name"; the ``bookmaker`` field of every snapshot / selection entry is that key
and ``bookmaker_name`` the canonical brand) so the same brand from another source or region is never merged. Each
identity's snapshots are passed to the existing observation-aware selector
(``markets.intelligence.select_aligned``) so decision-time and closing prices follow exactly the rules already
used for moneyline evidence:
    decision  latest valid pre-tipoff snapshot OBSERVED at or before the prediction time, no older than
              NBA_EDGE_DECISION_MAX_AGE_MINUTES (default 60) at that moment
    closing   latest valid pre-tipoff snapshot, only once tipoff has passed, observed within
              NBA_EDGE_CLOSING_MAX_GAP_MINUTES (default 60) of tipoff
No-vig probabilities come from ``markets.odds_math.market_summary`` (implied / overround).
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from nba_edge.markets import config as mcfg
from nba_edge.markets.ingest import QUOTES_SQL
from nba_edge.markets.intelligence import select_aligned
from nba_edge.markets.odds_math import InvalidOdds, market_summary, parse_decimal_odds
from nba_edge.totals import market_config as mc
from nba_edge.totals.data import read_sql_ro

MARKET_KEY = "total"


class TimestampError(ValueError):
    pass


def parse_utc(value) -> pd.Timestamp:
    """Strict timestamp parser: explicit timezone required (naive values are ambiguous and rejected)."""
    if value is None or (isinstance(value, float) and math.isnan(value)) or str(value).strip() == "":
        raise TimestampError("timestamp missing")
    try:
        t = pd.Timestamp(str(value).strip())
    except (ValueError, TypeError) as exc:
        raise TimestampError(f"unparseable timestamp {value!r}") from exc
    if pd.isna(t):
        raise TimestampError(f"unparseable timestamp {value!r}")
    if t.tzinfo is None:
        raise TimestampError(f"timestamp {value!r} has no timezone")
    return t.tz_convert("UTC")


def _iso(t: pd.Timestamp) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _now_ts(now=None) -> pd.Timestamp:
    """'now' as a UTC timestamp (the real clock unless a test or caller supplies one)."""
    return parse_utc(now) if now is not None and not isinstance(now, datetime) else \
        pd.Timestamp(now or datetime.now(UTC)).tz_convert("UTC")


def no_vig_total(over_odds, under_odds, line) -> dict:
    """Implied, overround and no-vig probabilities for one complete over/under pair (existing odds maths)."""
    s = market_summary(MARKET_KEY, {"over": {"decimal_odds": over_odds, "line": line},
                                    "under": {"decimal_odds": under_odds, "line": line}})
    if s["status"] != "complete":
        raise ValueError(f"total market not complete: {s['problem']}")
    return {"implied_over": s["implied"]["over"], "implied_under": s["implied"]["under"],
            "overround": s["overround"], "no_vig_over": s["no_vig"]["over"], "no_vig_under": s["no_vig"]["under"]}


def check_total_pair(line, over_odds, under_odds) -> tuple[dict | None, str | None]:
    """Plausibility rules for one complete over/under pair (shared by the reader and the provider validators).
    Returns ({over_odds, under_odds, no_vig}, None) or (None, reason)."""
    line = float(line)
    if not (mc.MIN_LINE <= line <= mc.MAX_LINE) or abs(line / mc.LINE_STEP - round(line / mc.LINE_STEP)) > 1e-9:
        return None, "implausible line"
    try:
        odds = {"over": parse_decimal_odds(over_odds), "under": parse_decimal_odds(under_odds)}
    except InvalidOdds:
        return None, "invalid price"
    if any(o > mc.MAX_DECIMAL_ODDS for o in odds.values()):
        return None, "invalid price"
    nv = no_vig_total(odds["over"], odds["under"], line)
    if not (mc.MIN_OVERROUND <= nv["overround"] <= mc.MAX_OVERROUND):
        return None, "implausible overround"
    return {"over_odds": odds["over"], "under_odds": odds["under"], "no_vig": nv}, None


# ---------------------------------------------------------------- loading + validation

def _fixture_tipoff(game_id: str, db_path) -> pd.Timestamp | None:
    f = read_sql_ro("SELECT tipoff_utc FROM fixtures WHERE game_id=?", (game_id,), db_path=db_path)
    if f.empty:
        return None
    try:
        return parse_utc(f["tipoff_utc"].iloc[0])
    except TimestampError:
        return None


def _observations(sids: list[int], db_path) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    for i in range(0, len(sids), 500):
        chunk = sids[i:i + 500]
        df = read_sql_ro(f"SELECT snapshot_id, observed_at_utc FROM odds_observations WHERE snapshot_id IN "
                         f"({','.join('?' * len(chunk))}) ORDER BY observed_at_utc", tuple(chunk), db_path=db_path)
        for r in df.itertuples():
            out.setdefault(int(r.snapshot_id), []).append(r.observed_at_utc)
    return out


def _validate_snapshot(d: pd.DataFrame, tipoff: pd.Timestamp, now: pd.Timestamp, observed: list[str]):
    """Return (snapshot dict, None) if valid, else (None, reason)."""
    source_book = d["bookmaker"].iloc[0]
    ident = mc.bookmaker_identity(d["provider"].iloc[0], source_book)
    if ident is None:
        return None, "unverified bookmaker"
    try:
        cap = parse_utc(d["captured_at_utc"].iloc[0])
    except TimestampError as exc:
        return None, f"invalid timestamp: {exc}"
    if cap > now + pd.Timedelta(minutes=mc.CLOCK_SKEW_MINUTES):
        return None, "timestamp in the future"
    if d["captured_at_utc"].nunique() != 1:
        return None, "invalid timestamp: quotes of one snapshot carry different capture times"
    if cap >= tipoff or (d["pre_tipoff"] == 0).any():
        return None, "captured at or after tipoff"
    counts = d["selection"].value_counts()
    if (counts > 1).any():          # several over (or under) quotes = several lines in one payload
        return None, "ambiguous: multiple total lines"
    if not {"over", "under"} <= set(counts.index):
        return None, "incomplete over/under pair"
    sel = d.set_index("selection")
    lo, lu = sel.loc["over", "line"], sel.loc["under", "line"]
    if pd.isna(lo) or pd.isna(lu):
        return None, "line missing"
    if float(lo) != float(lu):
        return None, "mismatched lines"
    line = float(lo)
    checked, why = check_total_pair(line, sel.loc["over", "decimal_odds"], sel.loc["under", "decimal_odds"])
    if why:
        return None, why
    odds, nv = {"over": checked["over_odds"], "under": checked["under_odds"]}, checked["no_vig"]
    obs = set()
    for o in observed:
        try:
            t = parse_utc(o)
        except TimestampError:
            return None, "invalid timestamp: observation"
        if t < cap:
            return None, "observation precedes capture"
        if t <= now + pd.Timedelta(minutes=mc.CLOCK_SKEW_MINUTES):
            obs.add(_iso(t))
    obs.add(_iso(cap))
    quotes = {s: {"decimal_odds": odds[s], "line": line} for s in ("over", "under")}
    return {"snapshot_id": int(d["sid"].iloc[0]), "bookmaker": ident["key"], "bookmaker_name": ident["bookmaker_name"],
            "region": ident["region"], "source_bookmaker": source_book,
            "provider": d["provider"].iloc[0], "captured_at_utc": _iso(cap), "observed": sorted(obs),
            "quotes": quotes, "summary": market_summary(MARKET_KEY, quotes), "line": line,
            "over_odds": odds["over"], "under_odds": odds["under"], **nv}, None


def _stored_by(q: pd.DataFrame, stored_before: pd.Timestamp, db_path) -> tuple[pd.DataFrame, list[int]]:
    """Keep only snapshots STORED (ingested) at or before ``stored_before``; return (kept quotes, excluded ids)."""
    sids = sorted({int(s) for s in q["sid"]})
    s = read_sql_ro(f"SELECT snapshot_id, created_at_utc FROM odds_snapshots WHERE snapshot_id IN "
                    f"({','.join('?' * len(sids))})", tuple(sids), db_path=db_path)
    stored = pd.to_datetime(s["created_at_utc"], utc=True, errors="coerce")
    ok = set(s.loc[stored.notna() & (stored <= stored_before), "snapshot_id"].astype(int))
    return q[q["sid"].astype(int).isin(ok)], [i for i in sids if i not in ok]


def _observations_stored_by(sids: list[int], stored_before: pd.Timestamp, db_path) -> dict[int, list[str]]:
    """Observations recorded by refreshes that ran at or before ``stored_before`` (an observation without a
    refresh record has no known storage time and is not used)."""
    out: dict[int, list[str]] = {}
    for i in range(0, len(sids), 500):
        chunk = sids[i:i + 500]
        df = read_sql_ro(f"SELECT o.snapshot_id, o.observed_at_utc, r.started_at_utc FROM odds_observations o "
                         f"JOIN odds_refresh_log r ON r.refresh_id = o.refresh_id WHERE o.snapshot_id IN "
                         f"({','.join('?' * len(chunk))}) ORDER BY o.observed_at_utc", tuple(chunk), db_path=db_path)
        started = pd.to_datetime(df["started_at_utc"], utc=True, errors="coerce")
        for r in df[started.notna() & (started <= stored_before)].itertuples():
            out.setdefault(int(r.snapshot_id), []).append(r.observed_at_utc)
    return out


def load_total_snapshots(game_id: str, db_path: Path | None = None, now=None, stored_before=None) -> dict:
    """All stored total-market snapshots for one game, split into valid (per bookmaker) and rejected (+ reason).

    ``stored_before`` (optional) restricts the evidence to what was already IN the database at that time: snapshots
    ingested later, and observations recorded by later refreshes, are ignored whatever their capture / observation
    timestamps say (e.g. an odds file imported after a prediction). Default None keeps the original behaviour."""
    now = _now_ts(now)
    tipoff = _fixture_tipoff(game_id, db_path)
    q = read_sql_ro(QUOTES_SQL + " WHERE COALESCE(s.game_id, mm.game_id) = ? AND q.market_key = ? "
                    "ORDER BY q.captured_at_utc, q.quote_id", (game_id, MARKET_KEY), db_path=db_path)
    out = {"game_id": game_id, "tipoff_utc": _iso(tipoff) if tipoff is not None else None, "valid": {},
           "rejected": [], "stored_after": []}
    if q.empty:
        return out
    if stored_before is not None:
        cutoff = _now_ts(stored_before)
        q, out["stored_after"] = _stored_by(q, cutoff, db_path)
        if q.empty:
            return out
        obs = _observations_stored_by(sorted({int(s) for s in q["sid"]}), cutoff, db_path)
    else:
        obs = _observations(sorted({int(s) for s in q["sid"]}), db_path)
    for sid, d in q.groupby("sid", sort=True):
        if tipoff is None:
            snap, why = None, "tipoff unknown"
        else:
            snap, why = _validate_snapshot(d, tipoff, now, obs.get(int(sid), []))
        if snap is None:
            out["rejected"].append({"snapshot_id": int(sid), "provider": d["provider"].iloc[0],
                                    "bookmaker": d["bookmaker"].iloc[0],
                                    "captured_at_utc": d["captured_at_utc"].iloc[0], "reason": why})
        else:
            out["valid"].setdefault(snap["bookmaker"], []).append(snap)
    for snaps in out["valid"].values():
        snaps.sort(key=lambda s: (s["captured_at_utc"], s["snapshot_id"]))
    return out


# ---------------------------------------------------------------- decision-time and closing selection

_ENTRY_FIELDS = ("snapshot_id", "provider", "bookmaker_name", "region", "source_bookmaker", "captured_at_utc", "line",
                 "over_odds",
                 "under_odds", "implied_over", "implied_under", "overround", "no_vig_over", "no_vig_under")


def _entry(choice: dict) -> dict:
    s = choice.get("snapshot")
    if s is None:
        return {"available": False, "reason": choice.get("reason")}
    return {"available": True, "reason": None, "observed_at_utc": choice.get("observed_at_utc"),
            **{k: s[k] for k in _ENTRY_FIELDS}}


def select_total_lines(game_id: str, prediction_created_at, db_path: Path | None = None, now=None,
                       stored_before=None) -> dict:
    """Decision-time and closing total lines per allowlisted bookmaker, selected independently. With
    ``stored_before`` only evidence already stored at that time is considered (see ``load_total_snapshots``)."""
    created = parse_utc(prediction_created_at)
    loaded = load_total_snapshots(game_id, db_path, now, stored_before=stored_before)
    out = {"game_id": game_id, "tipoff_utc": loaded["tipoff_utc"], "prediction_created_at_utc": _iso(created),
           "bookmakers": {}, "rejected": loaded["rejected"], "stored_after": loaded["stored_after"]}
    if loaded["tipoff_utc"] is None:
        return out
    tip = parse_utc(loaded["tipoff_utc"])
    now_ts = _now_ts(now)
    for book, snaps in sorted(loaded["valid"].items()):
        chosen = select_aligned(snaps, created, tip, now_ts)
        decision = _entry(chosen["decision"])
        if created >= tip:
            decision = {"available": False, "reason": "prediction made at or after tipoff"}
        out["bookmakers"][book] = {"decision": decision, "closing": _entry(chosen["closing"])}
    return out


def snapshot_provenance(snapshot_ids, db_path: Path | None = None) -> dict[int, dict]:
    """Where each stored snapshot came from (read-only): ingestion record plus the source fields the provider kept
    in its raw payload (manual CSV: file name, source description, and per-row source URL / collector)."""
    ids = sorted({int(s) for s in snapshot_ids})
    if not ids:
        return {}
    df = read_sql_ro(f"SELECT snapshot_id, provider, bookmaker, external_event_id, refresh_id, payload_hash, "
                     f"import_status, created_at_utc, raw_payload FROM odds_snapshots WHERE snapshot_id IN "
                     f"({','.join('?' * len(ids))})", tuple(ids), db_path=db_path)
    out = {}
    for r in df.to_dict(orient="records"):
        try:
            payload = json.loads(r.pop("raw_payload") or "{}")
        except (TypeError, ValueError):
            payload = {}
        payload = payload if isinstance(payload, dict) else {}
        rows = [x for x in payload.get("rows", []) if isinstance(x, dict)
                and str(x.get("market", "")).strip().lower() in ("total", "totals")]
        out[int(r["snapshot_id"])] = {
            **{k: r[k] for k in ("provider", "bookmaker", "external_event_id", "refresh_id", "payload_hash",
                                 "import_status")}, "stored_at_utc": r["created_at_utc"],
            "source_file": payload.get("source_file"), "source": payload.get("source"),
            **{k: sorted({str(x[k]) for x in rows if x.get(k) not in (None, "")}) for k in ("source_url",
                                                                                          "collected_by")}}
    return out


# ---------------------------------------------------------------- independent check of evidence stored with a prediction

EVIDENCE_VALID, EVIDENCE_NONE, EVIDENCE_REJECTED, EVIDENCE_NOT_RECORDED = (
    "valid", "none stored", "all rejected", "not recorded")


def _stored_entry_problem(b, created: pd.Timestamp, tip: pd.Timestamp | None, max_age: float) -> str | None:
    """Why one stored bookmaker entry is not valid decision-time evidence, or None."""
    if not isinstance(b, dict):
        return "malformed entry"
    key = b.get("bookmaker")
    if not key:
        return "bookmaker missing"
    ident = mc.bookmaker_identity(b.get("provider"), b.get("source_bookmaker"))
    if ident is None or ident["key"] != key:
        return "unverified or inconsistent bookmaker identity"
    if b.get("snapshot_id") is None:
        return "snapshot reference missing"
    try:
        cap = parse_utc(b.get("captured_at_utc"))
    except TimestampError:
        return "invalid capture timestamp"
    try:
        obs = parse_utc(b.get("observed_at_utc"))
    except TimestampError:
        return "invalid observation timestamp"
    if obs < cap:
        return "observation precedes capture"
    if obs > created:
        return "observed after the prediction"
    age = (created - obs).total_seconds() / 60
    if age > max_age:
        return f"stale: observed {age:.0f} min before the prediction (max {max_age:g})"
    if tip is not None and (obs >= tip or cap >= tip):
        return "observed at or after tipoff"
    if b.get("line") is None:
        return "line missing"
    try:
        _, why = check_total_pair(b.get("line"), b.get("over_odds"), b.get("under_odds"))
    except (TypeError, ValueError):
        why = "invalid line or price"
    return why


def _snapshot_fixtures(ids: list[int], db_path) -> dict[int, str | None] | None:
    """Fixture of each stored snapshot, resolved exactly as the reader does (``COALESCE(snapshot.game_id, confirmed
    event mapping)``); None if the odds tables cannot be read."""
    if not ids:
        return {}
    try:
        df = read_sql_ro("SELECT s.snapshot_id, COALESCE(s.game_id, mm.game_id) AS game_id FROM odds_snapshots s "
                         "LEFT JOIN market_event_mappings mm ON mm.provider = s.provider AND "
                         f"mm.external_event_id = s.external_event_id WHERE s.snapshot_id IN ({','.join('?' * len(ids))})",
                         tuple(ids), db_path=db_path)
    except Exception:
        return None
    return {int(r.snapshot_id): (None if pd.isna(r.game_id) else str(r.game_id)) for r in df.itertuples()}


def _snapshot_int(b) -> int | None:
    try:
        return int(b.get("snapshot_id")) if isinstance(b, dict) and b.get("snapshot_id") is not None else None
    except (TypeError, ValueError):
        return None


def validate_stored_evidence(market, prediction_created_at, tipoff=None, max_age_minutes=None, game_id=None,
                             db_path: Path | None = None) -> dict:
    """Independent re-check of the decision-time evidence stored with a prediction (``details_json['market']``).

    Nothing is re-selected from the odds tables: only what was stored at prediction time is examined, and each
    bookmaker entry must still satisfy every rule on its own - verified identity, explicit UTC timestamps, captured
    <= observed <= prediction time, observed no more than ``max_age_minutes`` (default
    NBA_EDGE_DECISION_MAX_AGE_MINUTES, 60) before the prediction, before tipoff, one exact line with a valid Over and
    Under price. A bookmaker and a snapshot may each appear only once. Evidence whose recorded prediction time differs
    from the prediction's own timestamp is rejected as inconsistent. With ``game_id`` every referenced snapshot is
    resolved in the database (``db_path``) and must exist and belong to that fixture.

    Returns {"status", "valid": [entries + age_min], "rejected": [{"bookmaker", "reason"}], "recorded_rejections":
    snapshots the reader rejected at prediction time, "unavailable": bookmakers without a decision-time line then}."""
    out = {"status": EVIDENCE_NOT_RECORDED, "valid": [], "rejected": [], "recorded_rejections": [], "unavailable": {}}
    if not isinstance(market, dict):
        return out
    out["recorded_rejections"] = [r for r in market.get("rejected_snapshots") or [] if isinstance(r, dict)]
    out["unavailable"] = dict(market.get("unavailable") or {})
    entries = market.get("bookmakers") or []
    out["status"] = EVIDENCE_NONE
    if not entries:
        return out
    max_age = float(mcfg.decision_max_age_minutes() if max_age_minutes is None else max_age_minutes)
    try:
        created = parse_utc(prediction_created_at)
    except TimestampError:
        created, common = None, "invalid prediction timestamp"
    else:
        common = None
        if market.get("prediction_created_at_utc") is not None:
            try:
                if parse_utc(market["prediction_created_at_utc"]) != created:
                    common = "evidence timestamp differs from the prediction time"
            except TimestampError:
                common = "invalid evidence timestamp"
    tip = None
    raw_tip = tipoff if tipoff is not None else market.get("tipoff_utc")
    if raw_tip is not None:
        try:
            tip = parse_utc(raw_tip)
        except TimestampError:
            common = common or "invalid tipoff timestamp"
    fixtures = None
    if game_id is not None:
        fixtures = _snapshot_fixtures(sorted({s for s in map(_snapshot_int, entries) if s is not None}), db_path)
    seen, seen_snaps = set(), set()
    for b in entries:
        key = b.get("bookmaker") if isinstance(b, dict) else None
        sid = _snapshot_int(b)
        why = common or _stored_entry_problem(b, created, tip, max_age)
        if why is None and sid is None:
            why = "invalid snapshot reference"
        if why is None and key in seen:
            why = "duplicate bookmaker entry"
        if why is None and sid in seen_snaps:
            why = "duplicate snapshot reference"
        if why is None and game_id is not None:
            if fixtures is None or sid not in fixtures:
                why = "referenced snapshot not found"
            elif fixtures[sid] != str(game_id):
                why = f"snapshot belongs to another fixture ({fixtures[sid] or 'unmapped'}, not {game_id})"
        if why:
            out["rejected"].append({"bookmaker": key, "reason": why})
            continue
        seen.add(key)
        seen_snaps.add(sid)
        age = (created - parse_utc(b["observed_at_utc"])).total_seconds() / 60
        out["valid"].append({**b, "line": float(b["line"]), "over_odds": float(b["over_odds"]),
                             "under_odds": float(b["under_odds"]), "age_min": round(age, 1)})
    out["status"] = EVIDENCE_VALID if out["valid"] else EVIDENCE_REJECTED
    return out


def is_stale_reason(reason) -> bool:
    return "stale" in str(reason or "").lower()


def reference_line(selection: dict, kind: str = "decision") -> dict | None:
    """First available bookmaker in ``REFERENCE_ORDER`` (tie-break only; all bookmakers remain in ``selection``)."""
    books = selection["bookmakers"]
    for key in sorted(books, key=mc.reference_rank):         # brand order, then identity key (deterministic)
        e = books[key].get(kind)
        if e and e["available"] and e.get("bookmaker_name") in mc.REFERENCE_ORDER:
            return {**e, "bookmaker": key}
    return None
