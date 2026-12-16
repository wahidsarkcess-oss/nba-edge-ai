"""Market settlement: one immutable outcome record per prediction x market, written after a verified final.

The performance ledger (``performance.build_ledger``) already decides, for every prediction and market, the
selection, the verified decision-time price, the closing price, units and CLV. This module freezes those
outcomes into ``market_settlements`` once the game is final, so live monitoring has an auditable, idempotent
record and nothing has to be recomputed (or can silently change) later.

Rules
* Sources: legacy predictions (``predictions``: moneyline winner, implied spread side, implied total side) and
  market predictions (``market_predictions``, e.g. the m001 totals champion). Every row keeps the
  ``model_version`` that made the prediction; predictions themselves are never modified.
* Final scores: ``performance.verified_finals`` (imported results with W/L, or an official final fixture; a
  disagreement between the two is never settled).
* Void: only when the fixture is cancelled - the same games the tracker and the ledger never settle. Postponed
  games stay pending until they are played or cancelled, because a void can never be undone. A game played on
  a different date than predicted (rescheduled) is settled like everywhere else (tracker, ledger) and flagged
  by ``integrity`` (``played_on_different_date``), so every page reports the same outcome.
* Pending (not written, reported with a reason): not started, in progress, awaiting results import,
  incomplete result, result conflict, postponed, no fixture or result found.
* Result: win / loss / push via ``performance.settle_selection`` (a total or spread equal to the line is a
  push). A spread/total prediction without a decision-time line has no selection: it is still settled for
  forecast error (predicted vs actual value) but has no result.
* Money: only rows the ledger staked (a verified decision-time price; v2 NO BET rows are never staked) carry
  decimal odds, units and CLV. Prices are never filled in later.
* Idempotent: the unique (prediction_ref, market) index plus INSERT OR IGNORE; already-settled rows are skipped
  before anything is computed, and a second run writes nothing.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from nba_edge.db import get_connection, init_db, read_sql

METHOD_VERSION = "settle-1.0"
COLUMNS = ["prediction_ref", "source", "game_id", "game_date", "market", "model_version", "tier",
           "prediction_created_at", "status", "void_reason", "predicted_value", "actual_value", "selection", "line",
           "model_prob", "result", "decimal_odds", "closing_odds", "units", "clv", "home_pts", "away_pts",
           "result_source", "settled_at", "method_version"]


def _num(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) or pd.isna(x) else float(x)


def interval_sigma(lo, hi, level) -> float | None:
    """SD of a normal distribution fitted to a central interval (the legacy score intervals)."""
    lo, hi = _num(lo), _num(hi)
    if lo is None or hi is None or hi <= lo:
        return None
    return (hi - lo) / (2 * norm.ppf(0.5 + float(level or 0.8) / 2))


def selection_prob(market: str, selection: str, line, mean, sigma) -> float | None:
    """P(selection wins) for a spread/total selection from a normal forecast (push probability ignored)."""
    line, mean, sigma = _num(line), _num(mean), _num(sigma)
    if None in (line, mean, sigma) or sigma <= 0 or selection is None:
        return None
    if market == "spread":                                 # line is the HOME line: home covers if margin > -line
        p_home = 1 - norm.cdf((-line - mean) / sigma)
        return float(p_home if selection == "home" else 1 - p_home)
    if market == "total":
        p_over = 1 - norm.cdf((line - mean) / sigma)
        return float(p_over if selection == "over" else 1 - p_over)
    raise ValueError(market)


# ------------------------------------------------------------------ game states

def game_states(db_path: Path | None = None, now=None) -> dict[str, dict]:
    """game_id -> {"state": final|void|pending, "reason", "home_pts", "away_pts", "result_source", "game_date"}
    for every game that has a prediction of either engine."""
    from nba_edge.performance import verified_finals
    now = pd.Timestamp(now or datetime.now(UTC))
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    games = read_sql("""SELECT DISTINCT game_id FROM predictions WHERE game_id IS NOT NULL
                        UNION SELECT DISTINCT game_id FROM market_predictions""", path=db_path)["game_id"]
    fx = read_sql("SELECT game_id, game_date, status, home_score, away_score, tipoff_utc FROM fixtures",
                  path=db_path).set_index("game_id")
    finals = verified_finals(db_path, game_ids=set(games)).set_index("game_id")
    tg = set(read_sql("SELECT DISTINCT game_id FROM team_games", path=db_path)["game_id"])
    out = {}
    for gid in games:
        f = fx.loc[gid] if gid in fx.index else None
        rec = {"state": "pending", "reason": None, "home_pts": None, "away_pts": None, "result_source": None,
               "game_date": None if f is None else f["game_date"]}
        if f is not None and f["status"] == "cancelled":
            rec.update(state="void", reason="cancelled")
        elif gid in finals.index:
            r = finals.loc[gid]
            rec.update(state="final", home_pts=float(r["home_pts"]), away_pts=float(r["away_pts"]),
                       result_source=r["result_source"])
        elif f is None:
            rec["reason"] = "no fixture or result found"
        elif f["status"] == "postponed":
            rec["reason"] = "postponed"
        elif f["status"] == "live":
            rec["reason"] = "in progress"
        elif f["status"] == "final":
            # official final but not a verified result: scores missing, or the results table disagrees
            both = pd.notna(f["home_score"]) and pd.notna(f["away_score"])
            rec["reason"] = "result conflict" if both and gid in tg else "incomplete result"
        else:
            tip = pd.to_datetime(f["tipoff_utc"], utc=True, errors="coerce")
            rec["reason"] = "awaiting results import" if pd.notna(tip) and tip <= now else "not started"
        out[gid] = rec
    return out


# ------------------------------------------------------------------ candidates

def _existing(db_path) -> set[tuple[str, str]]:
    s = read_sql("SELECT prediction_ref, market FROM market_settlements", path=db_path)
    return set(zip(s["prediction_ref"], s["market"]))


def evaluate(db_path: Path | None = None, now=None) -> dict:
    """What a settlement run would write (nothing is written): new rows, pending rows with reasons, and the
    number already settled."""
    from nba_edge.performance import build_ledger
    init_db(db_path)
    now = now or datetime.now(UTC)
    done = _existing(db_path)
    states = game_states(db_path, now)
    pend_cols = ["prediction_ref", "market", "game_id", "model_version", "reason"]
    # every (prediction, market) that can ever be settled - cheap, no prices needed
    refs = [(f"P{r.prediction_id}", m, r.game_id, r.model_version)
            for r in read_sql("SELECT prediction_id, game_id, model_version FROM predictions WHERE game_id IS NOT NULL",
                              path=db_path).itertuples() for m in ("moneyline", "spread", "total")]
    refs += [(f"M{r.mp_id}", r.market, r.game_id, r.model_version)
             for r in read_sql("SELECT mp_id, game_id, market, model_version FROM market_predictions",
                               path=db_path).itertuples()]
    already = sum((ref, m) in done for ref, m, _, _ in refs)
    todo = [x for x in refs if (x[0], x[1]) not in done]
    pending = [{"prediction_ref": ref, "market": m, "game_id": g, "model_version": v,
                "reason": (states.get(g) or {"reason": "no fixture or result found"})["reason"]}
               for ref, m, g, v in todo if (states.get(g) or {"state": "pending"})["state"] == "pending"]
    ready = {g for _, _, g, _ in todo if (states.get(g) or {"state": "pending"})["state"] in ("final", "void")}
    if not ready:                                      # nothing newly final: no ledger build at all
        return {"rows": pd.DataFrame(columns=COLUMNS), "pending": pd.DataFrame(pending, columns=pend_cols),
                "already_settled": already}
    lg = build_ledger(db_path, now=now, game_ids=ready, sources=("legacy", "v2"))  # P and M refs only
    lg = lg.assign(key=list(zip(lg["prediction_ref"], lg["market"])))
    lg = lg[~lg["key"].isin(done)]
    legacy = read_sql("""SELECT prediction_id, game_date, created_at, home_win_prob, pred_margin, pred_total,
                                margin_lo, margin_hi, total_lo, total_hi, interval_level FROM predictions""",
                      path=db_path).set_index("prediction_id")
    mp = read_sql("SELECT mp_id, game_date, created_at, pred_value, sigma, model_prob FROM market_predictions",
                  path=db_path).set_index("mp_id")
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    rows = []
    for r in lg.to_dict(orient="records"):
        st = states.get(r["game_id"]) or {"state": "pending", "reason": "no fixture or result found"}
        ref, market = r["prediction_ref"], r["market"]
        if ref.startswith("P"):
            p = legacy.loc[int(ref[1:])]
            pred_date, created = p["game_date"], p["created_at"]
            predicted = {"moneyline": p["home_win_prob"], "spread": p["pred_margin"], "total": p["pred_total"]}[market]
            sigma = (interval_sigma(p["margin_lo"], p["margin_hi"], p["interval_level"]) if market == "spread" else
                     interval_sigma(p["total_lo"], p["total_hi"], p["interval_level"]) if market == "total" else None)
            stored_prob = None
        else:
            p = mp.loc[int(ref[1:])]
            pred_date, created, predicted, sigma, stored_prob = (p["game_date"], p["created_at"], p["pred_value"],
                                                                 p["sigma"], p["model_prob"])
        base = {"prediction_ref": ref, "source": r["source"], "game_id": r["game_id"], "game_date": pred_date,
                "market": market, "model_version": r["model_version"], "tier": r["tier"],
                "prediction_created_at": created, "predicted_value": _num(predicted), "settled_at": stamp,
                "method_version": METHOD_VERSION}
        if st["state"] == "void":
            rows.append({**base, "status": "void", "void_reason": st["reason"]})
            continue
        h, a = st["home_pts"], st["away_pts"]
        sel, line = r["selection"], _num(r["line"])
        has_sel = sel is not None and not (isinstance(sel, float) and np.isnan(sel)) and \
            (market == "moneyline" or line is not None)
        from nba_edge.performance import settle_selection
        if market == "moneyline":
            prob = _num(r["model_prob"])
        else:
            prob = _num(stored_prob) if stored_prob is not None and pd.notna(stored_prob) else \
                (selection_prob(market, sel, line, predicted, sigma) if has_sel else None)
        staked = r["status"] == "settled"                    # the ledger staked it at a verified price
        rows.append({**base, "status": "settled", "void_reason": None,
                     "actual_value": {"moneyline": float(h > a), "spread": h - a, "total": h + a}[market],
                     "selection": sel if has_sel else None, "line": line if has_sel else None,
                     "model_prob": prob if has_sel else None,
                     "result": settle_selection(market, sel, line, h, a) if has_sel else None,
                     "decimal_odds": _num(r["decimal_odds"]) if staked else None,
                     "closing_odds": _num(r["closing_odds"]) if staked else None,
                     "units": _num(r["units"]) if staked else None, "clv": _num(r["clv"]) if staked else None,
                     "home_pts": h, "away_pts": a, "result_source": st["result_source"]})
    return {"rows": pd.DataFrame(rows, columns=COLUMNS), "pending": pd.DataFrame(pending, columns=pend_cols),
            "already_settled": already}


# ------------------------------------------------------------------ write + integrity

def settle_markets(db_path: Path | None = None, now=None) -> dict:
    """Write every new settlement (idempotent) and report what is still pending and why."""
    ev = evaluate(db_path, now)
    rows = ev["rows"]
    inserted = 0
    if len(rows):
        cols = ", ".join(COLUMNS)
        marks = ", ".join("?" * len(COLUMNS))
        with get_connection(db_path) as conn:
            for rec in rows.astype(object).where(rows.notna(), None).itertuples(index=False):
                cur = conn.execute(f"INSERT OR IGNORE INTO market_settlements({cols}) VALUES ({marks})", tuple(rec))
                inserted += cur.rowcount
    pend = ev["pending"]
    return {"evaluated": int(len(rows) + len(pend) + ev["already_settled"]),
            "written": inserted, "duplicates_ignored": int(len(rows) - inserted),
            "settled": int((rows["status"] == "settled").sum()) if len(rows) else 0,
            "void": int((rows["status"] == "void").sum()) if len(rows) else 0,
            "already_settled": ev["already_settled"], "pending": int(len(pend)),
            "pending_by_reason": pend["reason"].value_counts().to_dict() if len(pend) else {},
            "integrity": integrity(db_path)}


def integrity(db_path: Path | None = None) -> dict:
    """Checks run after every settlement: duplicates, disagreement with the tracker's winner settlement, scores
    that changed after settlement (a corrected result is reported, never rewritten - the ledger recomputes from
    the corrected score, these records and the tracker keep the original), and games played on a different
    date than predicted (settled everywhere, flagged here)."""
    from nba_edge.performance import verified_finals
    s = read_sql("SELECT * FROM market_settlements", path=db_path)
    out = {"rows": int(len(s)), "duplicates": 0, "tracker_disagreements": [], "score_changed_after_settlement": [],
           "played_on_different_date": []}
    if s.empty:
        return out
    out["duplicates"] = int(s.duplicated(["prediction_ref", "market"]).sum())
    ml = s[(s["source"] == "legacy") & (s["market"] == "moneyline") & (s["status"] == "settled")]
    if len(ml):
        tr = read_sql("SELECT prediction_id, correct FROM predictions WHERE settled_at IS NOT NULL", path=db_path)
        tr["prediction_ref"] = "P" + tr["prediction_id"].astype(str)
        m = ml.merge(tr, on="prediction_ref")
        bad = m[(m["result"] == "win").astype(int) != m["correct"].astype(int)]
        out["tracker_disagreements"] = bad["prediction_ref"].tolist()
    fin = verified_finals(db_path, game_ids=set(s["game_id"])).set_index("game_id")
    st = s[s["status"] == "settled"].drop_duplicates("game_id")
    changed = [g for g, h, a in zip(st["game_id"], st["home_pts"], st["away_pts"])
               if g in fin.index and (fin.loc[g, "home_pts"], fin.loc[g, "away_pts"]) != (h, a)]
    out["score_changed_after_settlement"] = changed
    fx = read_sql("SELECT game_id, game_date FROM fixtures", path=db_path).set_index("game_id")["game_date"]
    moved = st[st["game_id"].isin(fx.index)]
    out["played_on_different_date"] = sorted(
        g for g, d in zip(moved["game_id"], moved["game_date"]) if d is not None and str(fx.loc[g]) != str(d))
    return out


def load_settlements(db_path: Path | None = None) -> pd.DataFrame:
    init_db(db_path)
    s = read_sql("SELECT * FROM market_settlements ORDER BY settlement_id", path=db_path)
    if len(s):
        s["game_date"] = pd.to_datetime(s["game_date"])
    return s
