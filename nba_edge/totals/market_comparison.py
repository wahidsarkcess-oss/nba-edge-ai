"""Decision-time vs closing bookmaker evidence for totals research predictions (Phase E4).

One comparison row per (prediction, bookmaker). Nothing is averaged across bookmakers, nothing is inferred when
evidence is missing, and nothing here measures profit, ROI or an edge: line and price movement are descriptive.

Decision evidence = exactly what the prediction recorded at prediction time (E3, ``details_json['market']``),
re-verified against the stored snapshot (same snapshot, bookmaker, line, prices, capture time; the recorded
observation exists, is at or before the prediction and before tipoff). Odds stored only after the prediction are
never promoted to decision evidence - they are listed as "retrospective" and not used.

Closing evidence = the E1 reader's closing selection per bookmaker: the latest valid snapshot observed strictly
before tipoff and no more than NBA_EDGE_CLOSING_MAX_GAP_MINUTES (default 60) before it. Snapshots captured at or
after tipoff are rejected by the reader; observations at or after tipoff are ignored.

Timing: a prediction is compared only once ``tipoff + FINALISE_AFTER_MINUTES`` has passed (late pre-tipoff refreshes
are in), its fixture still has the tipoff the prediction was made for, and it was not postponed or cancelled.

Idempotency: rows are keyed by (prediction_id, bookmaker) and carry ``evidence_sha256``. A re-run inserts only new
keys; an existing key with identical evidence is "unchanged"; different evidence is a "conflict" that is reported
and NEVER overwritten (table triggers forbid UPDATE / DELETE anyway).
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from nba_edge.config import get_db_path
from nba_edge.db import get_connection
from nba_edge.markets import config as mcfg
from nba_edge.totals import comparison_schema
from nba_edge.totals import market_config as mc
from nba_edge.totals import markets as M
from nba_edge.totals.data import connect_readonly, read_sql_ro
from nba_edge.totals.locks import pipeline_lock

EVIDENCE_VERSION = "e4-1"
FINALISE_AFTER_MINUTES = 30
NOTE = ("Descriptive market evidence only. Line and price movement between decision time and close is not a "
        "measure of profit, ROI or edge; no betting result is calculated.")
_SIDE = ("snapshot_id", "payload_hash", "line", "over_odds", "under_odds", "captured_at_utc", "observed_at_utc",
         "implied_over", "implied_under", "overround", "no_vig_over", "no_vig_under")
_NV = ("implied_over", "implied_under", "overround", "no_vig_over", "no_vig_under")


def _ts(x) -> pd.Timestamp:
    return M._now_ts(x)


def _iso(t) -> str:
    return M._iso(_ts(t))


def _close(a, b) -> bool:
    return abs(float(a) - float(b)) < 1e-9


# ---------------------------------------------------------------- evidence for one prediction

def _verify_decision(e: dict, valid_by_id: dict, created: str, tip: str) -> str | None:
    """None if the recorded decision evidence still matches the stored snapshot, else the reason."""
    s = valid_by_id.get(int(e["snapshot_id"]))
    if s is None:
        return "recorded snapshot is no longer a valid stored total market"
    if s["bookmaker"] != e["bookmaker"]:
        return "recorded snapshot belongs to another bookmaker"
    if not (_close(s["line"], e["line"]) and _close(s["over_odds"], e["over_odds"])
            and _close(s["under_odds"], e["under_odds"]) and s["captured_at_utc"] == e["captured_at_utc"]):
        return "recorded line, prices or capture time differ from the stored snapshot"
    if e["observed_at_utc"] not in s["observed"]:
        return "recorded observation not found for the snapshot"
    if not (e["captured_at_utc"] <= e["observed_at_utc"] <= created and e["observed_at_utc"] < tip):
        return "recorded observation is not at or before the prediction / before tipoff"
    return None


def _side(prefix: str, entry: dict | None, prov: dict) -> dict:
    if entry is None:
        return {f"{prefix}_{c}": None for c in _SIDE}
    p = prov.get(int(entry["snapshot_id"]), {})
    nv = entry.get("bookmaker_no_vig", entry)
    return {f"{prefix}_snapshot_id": int(entry["snapshot_id"]), f"{prefix}_payload_hash": p.get("payload_hash"),
            f"{prefix}_line": float(entry["line"]), f"{prefix}_over_odds": float(entry["over_odds"]),
            f"{prefix}_under_odds": float(entry["under_odds"]), f"{prefix}_captured_at_utc": entry["captured_at_utc"],
            f"{prefix}_observed_at_utc": entry["observed_at_utc"], **{f"{prefix}_{k}": float(nv[k]) for k in _NV}}


def evidence_hash(row: dict) -> str:
    keys = sorted(k for k in row if k not in ("comparison_id", "created_at_utc", "evidence_sha256", "details_json"))
    return hashlib.sha256(json.dumps({k: row[k] for k in keys}, sort_keys=True, default=str).encode()).hexdigest()


def build_comparisons(pred: dict, db_path: Path | None = None, now=None) -> dict:
    """Read-only. Comparison rows (not yet stored) for one prediction row, plus its category and reasons."""
    from nba_edge.totals.tracking import _distribution_from_json
    now_ts = _ts(now or datetime.now(UTC))
    created, tip = pred["created_at_utc"], pred["tipoff_utc"]
    out = {"prediction_id": int(pred["prediction_id"]), "game_id": pred["game_id"], "state": "ready",
           "category": None, "reason": None, "rows": [], "decision_unavailable": {}, "closing_unavailable": {},
           "rejected_snapshots": [], "retrospective_decision": [], "decision_not_verified": {}}
    fx = read_sql_ro("SELECT tipoff_utc, status FROM fixtures WHERE game_id=?", (pred["game_id"],), db_path=db_path)
    if fx.empty:
        return {**out, "state": "not_comparable", "reason": "fixture missing"}
    f = fx.iloc[0]
    if f["status"] in ("postponed", "cancelled"):
        return {**out, "state": "not_comparable", "reason": f"fixture {f['status']}"}
    try:
        cur_tip = _iso(f["tipoff_utc"])
    except M.TimestampError:
        return {**out, "state": "not_comparable", "reason": "fixture tipoff invalid"}
    if cur_tip != _iso(tip):
        return {**out, "state": "not_comparable", "reason": f"tipoff changed since the prediction ({tip} -> {cur_tip})"}
    if now_ts < _ts(tip) + pd.Timedelta(minutes=FINALISE_AFTER_MINUTES):
        return {**out, "state": "awaiting_closing_window",
                "reason": f"comparisons are generated from tipoff + {FINALISE_AFTER_MINUTES} min"}

    recorded = (json.loads(pred["details_json"] or "{}") or {}).get("market")
    loaded = M.load_total_snapshots(pred["game_id"], db_path, now_ts)
    valid_by_id = {s["snapshot_id"]: s for snaps in loaded["valid"].values() for s in snaps}
    sel = M.select_total_lines(pred["game_id"], created, db_path, now_ts)
    out["rejected_snapshots"] = sel["rejected"]

    decision: dict[str, dict] = {}
    if recorded is None:
        out["decision_not_verified"]["*"] = "prediction recorded no decision-time market evidence"
    else:
        out["decision_unavailable"] = dict(recorded.get("unavailable") or {})
        for e in recorded.get("bookmakers", []):
            why = _verify_decision(e, valid_by_id, created, tip)
            if why:
                out["decision_not_verified"][e["bookmaker"]] = why
            else:
                decision[e["bookmaker"]] = e
    closing = {}
    for book, d in sel["bookmakers"].items():
        c = d["closing"]
        if c["available"]:
            closing[book] = c
        else:
            out["closing_unavailable"][book] = c["reason"]
        retro = d["decision"]
        if retro["available"] and (book not in decision or decision[book]["snapshot_id"] != retro["snapshot_id"]):
            out["retrospective_decision"].append({
                "bookmaker": book, "snapshot_id": retro["snapshot_id"], "observed_at_utc": retro["observed_at_utc"],
                "note": "selectable now but not recorded at prediction time - not used as decision evidence"})
    for book in decision:
        if book not in sel["bookmakers"]:
            out["closing_unavailable"][book] = "no valid stored snapshot for this bookmaker"

    ids = [e["snapshot_id"] for e in decision.values()] + [c["snapshot_id"] for c in closing.values()]
    prov = M.snapshot_provenance(ids, db_path)
    dist = _distribution_from_json(pred["distribution_json"])
    for book in sorted(set(decision) | set(closing)):
        d, c = decision.get(book), closing.get(book)
        row = {"prediction_id": int(pred["prediction_id"]), "game_id": pred["game_id"], "bookmaker": book,
               "evidence_version": EVIDENCE_VERSION,
               "status": "complete" if d and c else ("decision_only" if d else "closing_only"),
               "prediction_created_at_utc": created, "tipoff_utc": _iso(tip),
               "decision_max_age_minutes": int((recorded or {}).get("decision_max_age_minutes")
                                               or mc.decision_max_age_minutes()),
               "closing_max_gap_minutes": mcfg.closing_max_gap_minutes(), "pred_total": float(pred["pred_total"]),
               **_side("decision", d, prov), **_side("closing", c, prov)}
        mp = d["model_probabilities"] if d else {}
        row.update({f"model_prob_{k}_at_decision": (float(mp[k]) if d else None) for k in ("over", "under", "push")})
        cm = dist.over_under(float(pred["pred_total"]), c["line"]) if (c and dist is not None) else None
        row.update({f"model_prob_{k}_at_closing": (float(cm[k]) if cm else None) for k in ("over", "under", "push")})
        both = d is not None and c is not None
        row.update({
            "line_move": row["closing_line"] - row["decision_line"] if both else None,
            "over_odds_move": row["closing_over_odds"] - row["decision_over_odds"] if both else None,
            "under_odds_move": row["closing_under_odds"] - row["decision_under_odds"] if both else None,
            "no_vig_over_move": row["closing_no_vig_over"] - row["decision_no_vig_over"] if both else None,
            "same_snapshot": int(row["closing_snapshot_id"] == row["decision_snapshot_id"]) if both else None,
            "provenance_json": json.dumps({"decision": prov.get(int(d["snapshot_id"])) if d else None,
                                           "closing": prov.get(int(c["snapshot_id"])) if c else None},
                                          sort_keys=True, default=str),
            "details_json": json.dumps({
                "closing_reason": None if c else out["closing_unavailable"].get(book),
                "decision_reason": None if d else (out["decision_not_verified"].get(book)
                                                   or out["decision_unavailable"].get(book)
                                                   or "no decision-time line recorded for this bookmaker"),
                "model_at_closing": None if (not c or dist is not None) else
                "residual distribution unavailable or changed - model probabilities at closing left empty",
                "note": NOTE}, sort_keys=True)})
        row["evidence_sha256"] = evidence_hash(row)
        out["rows"].append(row)
    st = {r["status"] for r in out["rows"]}
    out["category"] = ("complete" if "complete" in st else "decision_without_closing" if "decision_only" in st
                       else "no_valid_decision_odds")
    return out


# ---------------------------------------------------------------- planning, generation, report

def _existing(db_path) -> dict:
    df = read_sql_ro("SELECT prediction_id, bookmaker, evidence_sha256 FROM totals_market_comparisons",
                     db_path=db_path)
    return {(int(r.prediction_id), r.bookmaker): r.evidence_sha256 for r in df.itertuples()}


def plan(db_path: Path | None = None, now=None) -> dict:
    """Read-only: what generation would insert, and what is unchanged / conflicting / not reproduced."""
    with connect_readonly(db_path) as conn:
        comparison_schema.require(conn)
    preds = read_sql_ro("SELECT * FROM totals_predictions ORDER BY prediction_id", db_path=db_path)
    existing = _existing(db_path)
    res = {"predictions": [], "new": [], "unchanged": 0, "conflicts": [], "stored_not_reproduced": []}
    for p in preds.to_dict(orient="records"):
        b = build_comparisons(p, db_path, now)
        res["predictions"].append(b)
        if b["state"] != "ready":
            continue
        keys = set()
        for r in b["rows"]:
            k = (r["prediction_id"], r["bookmaker"])
            keys.add(k)
            if k not in existing:
                res["new"].append(r)
            elif existing[k] == r["evidence_sha256"]:
                res["unchanged"] += 1
            else:
                res["conflicts"].append({"prediction_id": k[0], "bookmaker": k[1], "stored_sha256": existing[k],
                                         "recomputed_sha256": r["evidence_sha256"]})
        res["stored_not_reproduced"] += [{"prediction_id": k[0], "bookmaker": k[1]} for k in existing
                                         if k[0] == b["prediction_id"] and k not in keys]
    return res


def generate(db_path: Path | None = None, now=None, apply: bool = False, log=print) -> dict:
    """Plan; with ``apply`` insert only NEW rows in one transaction under the pipeline lock. Existing rows are never
    modified; conflicts are reported."""
    db = Path(db_path or get_db_path())
    if not apply:
        return {**plan(db, now), "applied": False, "inserted": 0}
    stamp = _iso(now or datetime.now(UTC))
    with pipeline_lock(db, "totals_market_compare", log):
        res = plan(db, now)
        with get_connection(db) as conn:          # one transaction: all new rows or none
            for r in res["new"]:
                row = {**r, "created_at_utc": stamp}
                conn.execute(f"INSERT INTO totals_market_comparisons({','.join(row)}) "
                             f"VALUES ({','.join('?' * len(row))})", tuple(row.values()))
    return {**res, "applied": True, "inserted": len(res["new"])}


def report(db_path: Path | None = None, now=None) -> dict:
    """Read-only summary separating: awaiting close / not comparable / no valid decision odds / decision odds without
    closing odds / complete evidence, plus rejected and stale snapshots. Descriptive only."""
    p = plan(db_path, now)
    stored = read_sql_ro("SELECT * FROM totals_market_comparisons ORDER BY comparison_id", db_path=db_path)
    cats: dict[str, int] = {}
    rejected: dict[str, int] = {}
    dec_unavail: dict[str, int] = {}
    close_unavail: dict[str, int] = {}
    per_prediction = []
    for b in p["predictions"]:
        cat = b["category"] if b["state"] == "ready" else b["state"]
        cats[cat] = cats.get(cat, 0) + 1
        for r in b["rejected_snapshots"]:
            rejected[r["reason"]] = rejected.get(r["reason"], 0) + 1
        for why in list(b["decision_unavailable"].values()) + list(b["decision_not_verified"].values()):
            key = "stale" if "stale" in str(why) else str(why)
            dec_unavail[key] = dec_unavail.get(key, 0) + 1
        for why in b["closing_unavailable"].values():
            close_unavail[str(why)] = close_unavail.get(str(why), 0) + 1
        per_prediction.append({"prediction_id": b["prediction_id"], "game_id": b["game_id"], "category": cat,
                               "reason": b["reason"],
                               "bookmakers": {r["bookmaker"]: r["status"] for r in b["rows"]},
                               "retrospective_decision": len(b["retrospective_decision"])})
    comp = stored[stored["status"] == "complete"] if len(stored) else stored
    movement = None
    if len(comp):
        movement = {"rows": int(len(comp)), "line_unchanged_share": float((comp["line_move"] == 0).mean()),
                    "mean_line_move": float(comp["line_move"].mean()),
                    "mean_abs_line_move": float(comp["line_move"].abs().mean()),
                    "mean_no_vig_over_move": float(comp["no_vig_over_move"].mean())}
    return {"note": NOTE, "prediction_categories": cats,
            "stored_rows_by_status": stored["status"].value_counts().to_dict() if len(stored) else {},
            "pending_new_rows": len(p["new"]), "unchanged_rows": p["unchanged"], "conflicts": p["conflicts"],
            "stored_not_reproduced": p["stored_not_reproduced"], "rejected_snapshots_by_reason": rejected,
            "decision_unavailable_by_reason": dec_unavail, "closing_unavailable_by_reason": close_unavail,
            "stored_movement_descriptive": movement, "predictions": per_prediction}
