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


def reference_line(selection: dict, kind: str = "decision") -> dict | None:
    """First available bookmaker in ``REFERENCE_ORDER`` (tie-break only; all bookmakers remain in ``selection``)."""
    books = selection["bookmakers"]
    for key in sorted(books, key=mc.reference_rank):         # brand order, then identity key (deterministic)
        e = books[key].get(kind)
        if e and e["available"] and e.get("bookmaker_name") in mc.REFERENCE_ORDER:
            return {**e, "bookmaker": key}
    return None
