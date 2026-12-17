"""NBA selections for the market intelligence layer: one candidate per prediction x market x bookmaker x selection.

Prices come from the stored odds snapshots (nba.com feed and ESPN), chosen by the app's time-aligned rules
(``markets.intelligence.select_aligned``):
  decision  latest price confirmed at or before the prediction and no older than the decision window
  closing   last price confirmed before tipoff within the closing window (known only after tipoff)
  latest    for upcoming games: the latest pre-tipoff price confirmed so far (its age is checked against the
            stale limit)

Market probability, in order of preference:
  1. Pinnacle's no-vig price at the same line, quoted at or before the reference time and not stale
  2. the median no-vig price of at least 3 bookmakers at the same line at that time
  3. the same bookmaker's own no-vig price (margin removed), labelled as single-book
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.db import read_sql
from nba_edge.market_intel import config
from nba_edge.market_intel.distributions import nba_distributions
from nba_edge.market_intel.evaluate import model_shares
from nba_edge.market_intel.settlement import settle
from nba_edge.markets.intelligence import load_observations, select_aligned, snapshots_by_bookmaker

MARKETS = ("moneyline", "spread", "total")
FIRST = {"moneyline": "home", "spread": "home", "total": "over"}
SOURCE = {"pinnacle": "Pinnacle (margin removed)", "consensus": "median of {n} bookmakers (margin removed)",
          "single": "this bookmaker only (margin removed)"}


def _ts(x) -> pd.Timestamp | None:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    t = pd.Timestamp(x)
    if pd.isna(t):
        return None
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def model_spread(details_json) -> float | None:
    try:
        v = json.loads(details_json or "{}").get("model_spread")
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def line_key(market: str, snap: dict) -> float | None:
    """The line that identifies a two-way market: none for the moneyline, the home line for a spread, the total."""
    if market == "moneyline":
        return None
    q = snap["quotes"].get(FIRST[market])
    return None if q is None or q.get("line") is None else float(q["line"])



def consensus(entries: list[dict], market: str) -> dict:
    """{line: (median no-vig chance of the first side, number of books)} over complete markets."""
    by: dict = {}
    for e in entries:
        s = e["snap"]["summary"]
        if s["status"] != "complete" or not s["no_vig"]:
            continue
        by.setdefault(line_key(market, e["snap"]), []).append(s["no_vig"][FIRST[market]])
    return {k: (float(np.median(v)), len(v)) for k, v in by.items()}


def load_sharp_quotes(db_path: Path | None = None) -> pd.DataFrame:
    try:
        return read_sql("SELECT * FROM sharp_quotes", path=db_path)
    except Exception:  # noqa: BLE001 - older database without the table
        return pd.DataFrame()


def load_sharp_closes(db_path: Path | None = None) -> pd.DataFrame:
    from nba_edge.markets.sharp import load_closes
    try:
        return load_closes(db_path)
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


def _no_vig(a: float, b: float) -> float:
    x, y = 1 / float(a), 1 / float(b)
    return x / (x + y)


def pinnacle_fair(sq: pd.DataFrame, game_id: str, market: str, line, ref: pd.Timestamp) -> float | None:
    """Pinnacle's no-vig chance of the first side at ``line`` from its latest quote at or before ``ref``, if fresh."""
    if sq is None or sq.empty:
        return None
    d = sq[(sq["game_id"] == game_id) & (sq["market"] == market)]
    if line is not None:
        d = d[np.isclose(d["line"].astype(float), float(line))] if len(d) else d
    if d.empty:
        return None
    t = pd.to_datetime(d["quoted_at_utc"], utc=True, errors="coerce")
    ok = d[(t <= ref) & ((ref - t).dt.total_seconds() / 60 <= config.stale_minutes())]
    if ok.empty:
        return None
    r = ok.loc[pd.to_datetime(ok["quoted_at_utc"], utc=True).idxmax()]
    return _no_vig(r["first_odds"], r["second_odds"])


def sharp_close(closes: pd.DataFrame, game_id: str, market: str, line) -> float | None:
    if closes is None or closes.empty:
        return None
    c = closes[(closes["game_id"] == game_id) & (closes["market"] == market)]
    if line is not None and len(c):
        c = c[np.isclose(c["line"].astype(float), float(line))]
    if c.empty:
        return None
    r = c.iloc[0]
    return _no_vig(r["first_odds"], r["second_odds"])


def model_inputs(pred: dict, p_home: float | None = None) -> dict:
    return {"p_home": float(pred["home_win_prob"]) if p_home is None else float(p_home),
            "dists": nba_distributions(pred)}


def latest_choice(snaps: list[dict], tipoff, now) -> dict:
    """Latest pre-tipoff price confirmed at or before ``now``."""
    tip, now = _ts(tipoff), _ts(now)
    pairs = sorted(((_ts(o), s) for s in snaps for o in (s.get("observed") or [s["captured_at_utc"]])),
                   key=lambda x: (x[0], x[1]["snapshot_id"]))
    pairs = [(t, s) for t, s in pairs if t <= now and (tip is None or t < tip)]
    if not pairs:
        return {"snapshot": None, "reason": "No pre-tipoff price captured."}
    t, s = pairs[-1]
    return {"snapshot": s, "reason": None, "observed_at_utc": t.strftime("%Y-%m-%dT%H:%M:%SZ")}


def candidates(pred: dict, quotes: pd.DataFrame, observations: dict, model: dict, mode: str = "decision",
               now=None, sharp_q: pd.DataFrame | None = None, sharp_c: pd.DataFrame | None = None) -> list[dict]:
    """Candidates (unassessed) for one prediction. ``mode``: "decision" (prices the prediction could use) or
    "latest" (current prices for an upcoming game)."""
    now = _ts(now or datetime.now(UTC))
    created, tip = _ts(pred["created_at"]), _ts(pred.get("tipoff_utc"))
    ref = created if mode == "decision" else now
    settled = pred.get("actual_home_pts") is not None and not pd.isna(pred.get("actual_home_pts"))
    out = []
    for market in MARKETS:
        books = snapshots_by_bookmaker(quotes, market, observations) if not quotes.empty else {}
        entries = []
        for book, snaps in books.items():
            sel = select_aligned(snaps, created, tip, now)
            choice = sel["decision"] if mode == "decision" else latest_choice(snaps, tip, now)
            if choice["snapshot"] is None:
                continue
            age = (ref - _ts(choice["observed_at_utc"])).total_seconds() / 60
            entries.append({"book": book, "snap": choice["snapshot"], "observed": choice["observed_at_utc"],
                            "age": age, "closing": sel["closing"]["snapshot"],
                            "closing_observed": sel["closing"].get("observed_at_utc")})
        cons = consensus(entries, market)
        for e in entries:
            s, snap = e["snap"]["summary"], e["snap"]
            lk = line_key(market, snap)
            pin = pinnacle_fair(sharp_q, pred["game_id"], market, lk, ref) if sharp_q is not None else None
            cfirst, cn = cons.get(lk, (None, 0))
            own = s["no_vig"][FIRST[market]] if s["no_vig"] else None
            if pin is not None:
                first, src = pin, SOURCE["pinnacle"]
            elif cfirst is not None and cn >= config.MIN_CONSENSUS_BOOKS:
                first, src = cfirst, SOURCE["consensus"].format(n=cn)
            elif own is not None:
                first, src = own, SOURCE["single"]
            else:
                first, src = None, None
            close_snap = e["closing"]
            close_lk = line_key(market, close_snap) if close_snap else None
            for selection, q in snap["quotes"].items():
                line = q.get("line")
                sh = model_shares("nba", market, selection, line, model)
                mprob = None if first is None else (first if selection == FIRST[market] else 1 - first)
                row = {"sport": "nba", "league": "nba", "game_id": pred["game_id"],
                       "prediction_id": int(pred["prediction_id"]), "model_version": pred.get("model_version"),
                       "game_date": str(pred.get("game_date"))[:10], "tipoff_utc": pred.get("tipoff_utc"),
                       "matchup": f"{pred.get('away_team')} @ {pred.get('home_team')}", "market": market,
                       "selection": selection, "line": None if line is None else float(line),
                       "bookmaker": e["book"], "provider": snap.get("provider"), "odds": float(q["decimal_odds"]),
                       "odds_time_utc": e["observed"], "odds_age_minutes": e["age"],
                       "fair_book": None if own is None else (own if selection == FIRST[market] else 1 - own),
                       "overround": s.get("overround"), "market_complete": s["status"] == "complete",
                       "mapping_ok": s["status"] != "inconsistent", "shares": sh, "market_prob": mprob,
                       "market_prob_source": src, "model_spread": model_spread(pred.get("details_json"))
                       if market == "moneyline" else None,
                       "closing_odds": None, "closing_note": None, "clv_price": None, "clv_fair_pp": None,
                       "sharp_close_prob": None, "sharp_clv": None, "result": None, "profit": None}
                if mode == "decision":
                    if close_snap is None:
                        row["closing_note"] = "no closing price"
                    elif close_lk != lk or selection not in close_snap["quotes"]:
                        row["closing_note"] = "closing line differs"
                    else:
                        co = float(close_snap["quotes"][selection]["decimal_odds"])
                        row["closing_odds"] = co
                        row["clv_price"] = row["odds"] / co - 1
                        cnv = close_snap["summary"].get("no_vig")
                        if cnv and row["fair_book"] is not None:
                            row["clv_fair_pp"] = (cnv[selection] - row["fair_book"]) * 100
                    sc = sharp_close(sharp_c, pred["game_id"], market, lk) if sharp_c is not None else None
                    if sc is not None:
                        p_sel = sc if selection == FIRST[market] else 1 - sc
                        row["sharp_close_prob"] = p_sel
                        row["sharp_clv"] = row["odds"] * p_sel - 1
                if settled:
                    st = settle(market, selection, line, row["odds"], float(pred["actual_home_pts"]),
                                float(pred["actual_away_pts"]))
                    row["result"], row["profit"] = st["result"], st["profit"]
                out.append(row)
    return out


def team_total_rows(pred: dict, model: dict) -> list[dict]:
    """Model-only team totals (no free price) at the half point nearest each projection."""
    out = []
    for market, key in (("team_total_home", "pred_home_pts"), ("team_total_away", "pred_away_pts")):
        mu = pred.get(key)
        if mu is None or pd.isna(mu):
            continue
        line = math.floor(float(mu)) + 0.5
        for selection in ("over", "under"):
            sh = model_shares("nba", market, selection, line, model)
            out.append({"sport": "nba", "league": "nba", "game_id": pred["game_id"],
                        "prediction_id": int(pred["prediction_id"]), "model_version": pred.get("model_version"),
                        "game_date": str(pred.get("game_date"))[:10], "tipoff_utc": pred.get("tipoff_utc"),
                        "matchup": f"{pred.get('away_team')} @ {pred.get('home_team')}", "market": market,
                        "selection": selection, "line": line, "bookmaker": None, "provider": None, "odds": None,
                        "odds_time_utc": None, "odds_age_minutes": None, "fair_book": None, "overround": None,
                        "market_complete": False, "mapping_ok": True, "shares": sh, "market_prob": None,
                        "market_prob_source": None, "model_spread": None})
    return out
