"""Time-aligned model-vs-market engine, expected value and disagreement classification.

For every saved prediction and every bookmaker, three snapshots are selected independently:

decision         latest valid pre-tipoff snapshot captured AT OR BEFORE the prediction's created_at,
                 and no older than decision_max_age at that moment (otherwise it was stale)
closing          latest valid pre-tipoff snapshot, defined only once tipoff has passed and only if it
                 was captured within closing_max_gap before tipoff
post_prediction  latest valid snapshot captured AFTER created_at and BEFORE tipoff

"Valid" = mapped to the prediction's game (automatic or confirmed manual mapping), captured before
tipoff, decimal odds > 1 (enforced at ingestion). Nothing is substituted: a missing decision-time
snapshot is reported as unavailable, never filled with closing or later odds.

Only the moneyline is assessed against the model, because only it is equivalent to the saved model
probability (home team wins the game, overtime included). Spread / total prices have no model
probability yet and are shown without any value assessment.

Expected value per unit stake:  EV = p_model * decimal_odds - 1   (arithmetic only - not a forecast
of profit; it inherits every error in p_model).
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from nba_edge.db import get_connection, init_db, read_sql
from nba_edge.markets import config
from nba_edge.markets.ingest import load_quotes
from nba_edge.markets.markets import MODEL_COMPARABLE
from nba_edge.markets.odds_math import InvalidOdds, market_summary, parse_decimal_odds

METHOD_VERSION = "mi-1.0"
MARKET = MODEL_COMPARABLE["home_win_prob"]  # moneyline
COMPARISON_TYPES = ("decision", "closing", "post_prediction")
LABEL = {"decision": "Decision-time", "closing": "Closing", "post_prediction": "Post-prediction (pre-tipoff)"}


def _ts(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _iso(t) -> str:
    return _ts(t).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------- pure calculations

def expected_value(model_probability: float, decimal_odds) -> float:
    """EV per unit stake for a binary outcome. Rejects odds <= 1 and probabilities outside [0, 1]."""
    odds = parse_decimal_odds(decimal_odds)
    if not 0.0 <= float(model_probability) <= 1.0:
        raise ValueError(f"model probability must be in [0, 1], got {model_probability}")
    return float(model_probability) * odds - 1.0


def classify_disagreement(diff_pp: float | None, thresholds: tuple[float, float, float] | None = None) -> str | None:
    if diff_pp is None:
        return None
    a, b, c = thresholds or config.disagreement_thresholds()
    d = abs(diff_pp)
    return "small" if d < a else "moderate" if d < b else "large" if d < c else "very large"


def load_observations(snapshot_ids, db_path: Path | None = None) -> dict[int, list[str]]:
    """snapshot_id -> sorted UTC times at which a refresh saw that exact payload (first capture + re-confirmations)."""
    ids = sorted({int(i) for i in snapshot_ids})
    out: dict[int, list[str]] = {}
    for i in range(0, len(ids), 500):
        chunk = ids[i:i + 500]
        df = read_sql(f"SELECT snapshot_id, observed_at_utc FROM odds_observations WHERE snapshot_id IN "
                      f"({','.join('?' * len(chunk))}) ORDER BY observed_at_utc", tuple(chunk), path=db_path)
        for r in df.itertuples():
            out.setdefault(int(r.snapshot_id), []).append(r.observed_at_utc)
    return out


def snapshots_by_bookmaker(quotes: pd.DataFrame, market_key: str = MARKET,
                           observations: dict[int, list[str]] | None = None) -> dict[str, list[dict]]:
    """Group one game's quotes into per-bookmaker, time-ordered snapshots (pre-tipoff only). Each snapshot
    carries ``observed``: every time a refresh saw that payload (falls back to its first capture)."""
    q = quotes[(quotes["market_key"] == market_key) & (quotes["pre_tipoff"] == 1)]
    out: dict[str, list[dict]] = {}
    if q.empty:
        return out
    # Plain-list grouping, same result as q.groupby(["bookmaker", "sid"]): keys in sorted order, rows with a
    # missing key dropped, rows in their original order inside a group. Called once per game and market, so the
    # pandas groupby/itertuples version dominated the Market Intelligence page's first load.
    col = {c: q[c].tolist() for c in ("bookmaker", "sid", "selection", "decimal_odds", "line",
                                      "captured_at_utc", "provider")}
    groups: dict[tuple, list[int]] = {}
    for i, key in enumerate(zip(col["bookmaker"], col["sid"], strict=True)):
        if not (pd.isna(key[0]) or pd.isna(key[1])):
            groups.setdefault(key, []).append(i)
    for book, sid in sorted(groups):
        rows = groups[(book, sid)]
        sels = {col["selection"][i]: {"decimal_odds": float(col["decimal_odds"][i]), "line": col["line"][i]}
                for i in rows}
        cap = col["captured_at_utc"][rows[0]]
        out.setdefault(book, []).append({
            "snapshot_id": int(sid), "bookmaker": book, "provider": col["provider"][rows[0]],
            "captured_at_utc": cap, "observed": sorted(set((observations or {}).get(int(sid), [])) | {cap}),
            "quotes": sels, "summary": market_summary(market_key, sels)})
    for snaps in out.values():
        snaps.sort(key=lambda s: (s["captured_at_utc"], s["snapshot_id"]))
    return out


def select_aligned(snaps: list[dict], created_at, tipoff, now=None) -> dict:
    """Choose decision / closing / post-prediction snapshots for one bookmaker. Each entry is
    {"snapshot": dict|None, "reason": str|None}."""
    created, now = _ts(created_at), _ts(now or datetime.now(UTC))
    tip = _ts(tipoff) if tipoff is not None and not pd.isna(tipoff) else None
    # one (observed time, snapshot) pair per time a refresh saw the payload; the snapshot that was
    # current at time t is the one with the latest observation <= t
    pairs = sorted(((_ts(o), s) for s in snaps for o in (s.get("observed") or [s["captured_at_utc"]])),
                   key=lambda x: (x[0], x[1]["captured_at_utc"], x[1]["snapshot_id"]))
    pre = [(t, s) for t, s in pairs if tip is None or t < tip]
    out = {}

    def pick(t, s):
        return {"snapshot": s, "reason": None, "observed_at_utc": _iso(t)}

    before = [(t, s) for t, s in pre if t <= created]
    if not before:
        out["decision"] = {"snapshot": None, "reason": "Decision-time odds unavailable."}
    else:
        t, s = before[-1]
        age = (created - t).total_seconds() / 60
        if age > config.decision_max_age_minutes():
            out["decision"] = {"snapshot": None, "reason": f"Decision-time odds unavailable (latest odds confirmed "
                                                           f"{age:.0f} min before the prediction - stale)."}
        else:
            out["decision"] = pick(t, s)

    if tip is None:
        out["closing"] = {"snapshot": None, "reason": "Tipoff time unknown."}
    elif now < tip:
        out["closing"] = {"snapshot": None, "reason": "Game has not started; closing price not yet known."}
    elif not pre:
        out["closing"] = {"snapshot": None, "reason": "No pre-tipoff odds were captured."}
    else:
        t, s = pre[-1]
        gap = (tip - t).total_seconds() / 60
        if gap > config.closing_max_gap_minutes():
            out["closing"] = {"snapshot": None, "reason": f"Closing odds unavailable (last pre-tipoff odds were "
                                                          f"confirmed {gap / 60:.1f} h before tipoff)."}
        else:
            out["closing"] = pick(t, s)

    after = [(t, s) for t, s in pre if t > created]
    out["post_prediction"] = (pick(*after[-1]) if after else
                              {"snapshot": None, "reason": "No odds captured between prediction and tipoff."})
    return out


def assess(pred: dict, snap: dict, comparison_type: str, tipoff) -> list[dict]:
    """One assessment row per selection (home, away) for a moneyline snapshot."""
    s = snap["summary"]
    rows = []
    for sel in ("home", "away"):
        q = snap["quotes"].get(sel)
        if q is None:
            continue  # missing selection: nothing invented
        p_model = pred["home_win_prob"] if sel == "home" else 1.0 - pred["home_win_prob"]
        try:
            ev = expected_value(p_model, q["decimal_odds"])
        except InvalidOdds:
            continue
        nv = s["no_vig"][sel] if s["no_vig"] else None
        diff = (p_model - nv) * 100 if nv is not None else None
        inputs = {"prediction_id": int(pred["prediction_id"]), "model_version": pred["model_version"],
                  "model_probability": round(p_model, 12), "snapshot_id": snap["snapshot_id"], "selection": sel,
                  "comparison_type": comparison_type, "market_key": MARKET, "decimal_odds": q["decimal_odds"],
                  "method_version": METHOD_VERSION}
        rows.append({
            "calc_key": hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest(),
            "method_version": METHOD_VERSION, "prediction_id": int(pred["prediction_id"]),
            "model_version": pred["model_version"], "game_id": pred["game_id"], "snapshot_id": snap["snapshot_id"],
            "provider": snap["provider"], "bookmaker": snap["bookmaker"], "market_key": MARKET, "selection": sel,
            "comparison_type": comparison_type, "model_probability": p_model, "decimal_odds": q["decimal_odds"],
            "implied_probability": 1.0 / q["decimal_odds"], "no_vig_probability": nv, "overround": s["overround"],
            "prob_diff_pp": diff, "expected_value": ev, "disagreement_class": classify_disagreement(diff),
            "market_status": s["status"], "odds_captured_at_utc": snap["captured_at_utc"],
            "prediction_created_at_utc": _iso(pred["created_at"]),
            "tipoff_utc": _iso(tipoff) if tipoff is not None and not pd.isna(tipoff) else None,
            "inputs_json": json.dumps(inputs, sort_keys=True)})
    return rows


# ---------------------------------------------------------------- engine

def load_predictions_for_markets(db_path: Path | None = None) -> pd.DataFrame:
    """Saved predictions (read-only) with the fixture's authoritative tipoff and US-Eastern game date."""
    return read_sql("""SELECT p.prediction_id, p.game_id, p.game_date, p.created_at, p.model_version, p.model_kind,
                              p.home_team, p.away_team, p.home_win_prob, p.away_win_prob, p.settled_at,
                              p.actual_home_pts, p.actual_away_pts,
                              COALESCE(f.tipoff_utc, p.tipoff_utc) AS tipoff_utc, f.status AS fixture_status
                       FROM predictions p LEFT JOIN fixtures f ON f.game_id = p.game_id
                       WHERE p.game_id IS NOT NULL ORDER BY p.prediction_id""", path=db_path)


def build_alignment(db_path: Path | None = None, now=None, persist: bool = True) -> dict:
    """Run the time-aligned engine for every saved prediction.

    Returns {"assessments": DataFrame (one row per prediction x bookmaker x type x selection),
             "availability": DataFrame (one row per prediction x bookmaker x type, incl. reasons)}.
    Assessments are persisted append-only; identical inputs map to the same stored row.
    """
    init_db(db_path)
    preds = load_predictions_for_markets(db_path)
    rows, avail = [], []
    for p in preds.to_dict(orient="records"):
        quotes = load_quotes(db_path, p["game_id"])
        books = (snapshots_by_bookmaker(quotes, observations=load_observations(quotes["sid"], db_path))
                 if not quotes.empty else {})
        if not books:
            for t in COMPARISON_TYPES:
                avail.append({"prediction_id": p["prediction_id"], "bookmaker": None, "comparison_type": t,
                              "available": False, "snapshot_id": None, "captured_at_utc": None,
                              "reason": "Decision-time odds unavailable." if t == "decision" else
                              "No pre-tipoff moneyline odds stored for this game."})
            continue
        for book, snaps in books.items():
            sel = select_aligned(snaps, p["created_at"], p["tipoff_utc"], now)
            for t in COMPARISON_TYPES:
                s = sel[t]["snapshot"]
                avail.append({"prediction_id": p["prediction_id"], "bookmaker": book, "comparison_type": t,
                              "available": s is not None, "snapshot_id": s["snapshot_id"] if s else None,
                              # time the selected price was confirmed current (latest observation used)
                              "captured_at_utc": sel[t].get("observed_at_utc") if s else None,
                              "first_captured_at_utc": s["captured_at_utc"] if s else None,
                              "reason": sel[t]["reason"]})
                if s is not None:
                    rows += assess(p, s, t, p["tipoff_utc"])
    df = pd.DataFrame(rows)
    if persist and len(df):
        df = persist_assessments(df, db_path)
    return {"assessments": df, "availability": pd.DataFrame(avail), "predictions": preds}


def persist_assessments(df: pd.DataFrame, db_path: Path | None = None) -> pd.DataFrame:
    """Insert new assessments (INSERT OR IGNORE on calc_key); return the stored rows for these keys,
    so a repeated calculation returns exactly the originally stored values and timestamp."""
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    cols = [c for c in df.columns]
    with get_connection(db_path) as conn:
        for r in df.to_dict(orient="records"):
            vals = {k: (None if isinstance(v, float) and pd.isna(v) else v) for k, v in r.items()}
            vals["calculated_at_utc"] = now
            conn.execute(f"INSERT OR IGNORE INTO market_assessments({','.join(vals)}) "
                         f"VALUES ({','.join('?' * len(vals))})", tuple(vals.values()))
    keys = tuple(df["calc_key"])
    stored = []
    for i in range(0, len(keys), 500):
        chunk = keys[i:i + 500]
        stored.append(read_sql(f"SELECT * FROM market_assessments WHERE calc_key IN ({','.join('?' * len(chunk))})",
                               chunk, path=db_path))
    out = pd.concat(stored, ignore_index=True)
    return out[[c for c in out.columns if c in cols or c in ("assessment_id", "calculated_at_utc")]]


def summary_counts(result: dict) -> dict:
    a, av = result["assessments"], result["availability"]
    preds = result["predictions"]

    def n_preds(t):
        return int(av[(av["comparison_type"] == t) & av["available"]]["prediction_id"].nunique()) if len(av) else 0
    dis = a[(a["selection"] == "home") & a["disagreement_class"].isin(["moderate", "large", "very large"])] \
        if len(a) else a
    return {"predictions": int(len(preds)),
            "with_decision_odds": n_preds("decision"),
            "missing_decision_odds": int(len(preds)) - n_preds("decision"),
            "with_closing_odds": n_preds("closing"),
            "with_post_prediction_odds": n_preds("post_prediction"),
            "assessments": int(len(a)),
            "ev_calculations": int(a["expected_value"].notna().sum()) if len(a) else 0,
            "disagreements_moderate_plus": int(len(dis))}
