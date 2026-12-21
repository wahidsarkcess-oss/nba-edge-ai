"""Performance ledger: one row per settled selection, used by EVERY performance statistic.

Audit 3.8 / §2: a win rate means nothing without the price. Records, units, ROI and CLV are all computed
from this one ledger with one set of assumptions, so they can never disagree:

* Stake: flat 1 unit per selection. Win pays (decimal_odds - 1); loss -1; push 0 (stake returned, still
  counted as staked). ROI = units / units staked.
* Price: the decision-time quote (latest price confirmed at or before the prediction, within the decision
  window - the same rule as the market-intelligence engine, ``select_aligned``). No decision-time price ->
  the row is listed as "unpriced" and excluded from units/ROI, never filled with a later price.
  For legacy predictions (which stored no price) the reference quote is the bookmaker whose decision-time
  line is the modal line, at the median price among those (no cherry-picking of the best price).
* Settlement: verified final scores only (imported results with W/L, or an official final fixture; a
  disagreement between the two excludes the game) - the tracker's rules.
* CLV: decision odds x closing no-vig probability of the same selection at the same bookmaker - 1, only when
  the closing line equals the decision line; line movement in points is reported separately.
  Exception, price-rule bets ("ml_value"): the entry is judged against the market's fair chance (median no-vig of
  3+ bookmakers), so CLV uses the same yardstick at the close: decision odds x the market's closing fair chance
  (``closing_fair_prob``, the same median over the bookmakers' closing prices) - 1. Against the bookmaker's own
  close, a price that never moved scored about minus that bookmaker's margin (selection audit, Dec 18 2026).

Sources: "legacy" = the original engine's saved winner predictions, with the implied spread/total sides
(every game, no filter - what the old system effectively showed). "v2" = three-market predictions with tiers.
"ml_value" = moneyline bets under the price rule (``nba_edge.markets.moneyline_rule``): the side and price come from
a bookmaker whose decision-time price beats the market's fair price, so the legacy winner pick is a lean, not a bet.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.db import init_db, read_sql
from nba_edge.markets.ingest import load_quotes
from nba_edge.markets.intelligence import load_observations, select_aligned, snapshots_by_bookmaker

MARKET_KEYS = {"moneyline": "moneyline", "spread": "spread", "total": "total"}
SIDES = {"moneyline": ("home", "away"), "spread": ("home", "away"), "total": ("over", "under")}


# ------------------------------------------------------------------ pure settlement / value maths

def settle_selection(market: str, selection: str, line: float | None, home_pts: float, away_pts: float) -> str:
    """'win' / 'loss' / 'push' for one selection given a verified final score."""
    margin, total = home_pts - away_pts, home_pts + away_pts
    if market == "moneyline":
        won_home = margin > 0
        return "win" if (selection == "home") == won_home else "loss"
    if market == "spread":
        x = margin + float(line)                        # line is the HOME line
        if x == 0:
            return "push"
        return "win" if (x > 0) == (selection == "home") else "loss"
    if market == "total":
        x = total - float(line)
        if x == 0:
            return "push"
        return "win" if (x > 0) == (selection == "over") else "loss"
    raise ValueError(f"unknown market {market}")


def units(result: str, decimal_odds: float) -> float:
    return {"win": decimal_odds - 1.0, "loss": -1.0, "push": 0.0}[result]


def clv(decimal_odds: float, closing_sel_odds: float | None, closing_other_odds: float | None,
        same_line: bool) -> float | None:
    """EV of the taken price at the closing fair price: odds x closing no-vig prob - 1 (None if not comparable)."""
    if not same_line or closing_sel_odds is None or closing_other_odds is None:
        return None
    a, b = 1 / closing_sel_odds, 1 / closing_other_odds
    return decimal_odds * (a / (a + b)) - 1.0


def line_move(market: str, selection: str, decision_line, closing_line) -> float | None:
    """Points the line moved in the selection's favour after it was taken (positive = beat the closing line)."""
    if market == "moneyline" or decision_line is None or closing_line is None:
        return None
    d, c = float(decision_line), float(closing_line)
    if market == "spread":
        return (d - c) if selection == "home" else (c - d)
    return (c - d) if selection == "over" else (d - c)


def max_drawdown(pnl: pd.Series) -> float:
    """Largest peak-to-trough fall of cumulative units (0 when it never falls)."""
    if pnl.empty:
        return 0.0
    cum = pnl.cumsum()
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum.to_numpy()]))[1:]
    return float((peak - cum.to_numpy()).max())


# ------------------------------------------------------------------ verified results

def verified_finals(db_path: Path | None = None, game_ids=None) -> pd.DataFrame:
    """game_id, home_pts, away_pts, source - the tracker's settlement rules applied to every game (or only to
    ``game_ids``)."""
    from nba_edge.tracker import _team_game_result
    tg = read_sql("SELECT game_id, team_id, pts, wl FROM team_games", path=db_path)
    fx = read_sql("SELECT game_id, status, home_team_id, away_team_id, home_score, away_score FROM fixtures",
                  path=db_path).set_index("game_id")
    if game_ids is not None:
        ids = set(game_ids)
        tg, fx = tg[tg["game_id"].isin(ids)], fx[fx.index.isin(ids)]
    rows = {}
    for gid, g in tg.groupby("game_id"):
        res, _ = _team_game_result(g)
        if res is not None:
            rows[gid] = (res, "results table")
    out = []
    for gid, f in fx.iterrows():
        fres = None
        if f["status"] == "final" and pd.notna(f["home_score"]) and pd.notna(f["away_score"]):
            fres = {int(f["home_team_id"]): float(f["home_score"]), int(f["away_team_id"]): float(f["away_score"])}
        res, src = rows.pop(gid, (None, None))
        if res is not None and fres is not None and res != fres:
            continue                                     # conflicting sources: never settled
        final = res or fres
        if final is None or set(final) != {int(f["home_team_id"]), int(f["away_team_id"])}:
            continue
        out.append({"game_id": gid, "home_pts": final[int(f["home_team_id"])],
                    "away_pts": final[int(f["away_team_id"])], "result_source": src or "official final fixture"})
    return pd.DataFrame(out, columns=["game_id", "home_pts", "away_pts", "result_source"])


# ------------------------------------------------------------------ quotes

class _GameQuotes:
    """One game's stored quotes and their observation times, read once per ledger build: the legacy, v2 and
    moneyline-rule rows ask for the same games again and again (one read per prediction before)."""

    def __init__(self, db_path: Path | None):
        self.db_path, self._quotes, self._obs = db_path, {}, {}

    def quotes(self, game_id) -> pd.DataFrame:
        if game_id not in self._quotes:
            self._quotes[game_id] = load_quotes(self.db_path, game_id)
        return self._quotes[game_id]

    def observations(self, game_id) -> dict:
        if game_id not in self._obs:
            q = self.quotes(game_id)
            self._obs[game_id] = load_observations(q["sid"], self.db_path) if not q.empty else {}
        return self._obs[game_id]


def _aligned(quotes: pd.DataFrame, market: str, created_at, tipoff, obs, now) -> list[dict]:
    """Per bookmaker: complete decision-time and closing snapshots for one market."""
    books = snapshots_by_bookmaker(quotes, MARKET_KEYS[market], obs)
    out = []
    for book, snaps in books.items():
        sel = select_aligned(snaps, created_at, tipoff, now)
        d, c = sel["decision"]["snapshot"], sel["closing"]["snapshot"]
        if d is None or d["summary"]["status"] != "complete":
            continue
        out.append({"bookmaker": book, "decision": d, "decision_observed": sel["decision"].get("observed_at_utc"),
                    "closing": c if (c is not None and c["summary"]["status"] == "complete") else None})
    return out


def reference_quote(aligned: list[dict], market: str, selection: str) -> dict | None:
    """Modal decision-time line, then the median price for ``selection`` among bookmakers at that line."""
    if not aligned:
        return None
    a_sel, b_sel = SIDES[market]
    other = b_sel if selection == a_sel else a_sel
    lines = [x["decision"]["summary"]["line"] for x in aligned]
    if market != "moneyline":
        vals = pd.Series([float(v) for v in lines])
        modal = vals.mode().sort_values().iloc[0]
        aligned = [x for x, v in zip(aligned, vals) if v == modal]
    aligned = sorted(aligned, key=lambda x: (x["decision"]["quotes"][selection]["decimal_odds"], x["bookmaker"]))
    x = aligned[(len(aligned) - 1) // 2]                # lower median: never the best available price
    return _quote_row(x, selection, other)


def _quote_row(x: dict, selection: str, other: str) -> dict:
    d, c = x["decision"], x["closing"]
    row = {"bookmaker": x["bookmaker"], "snapshot_id": d["snapshot_id"], "decision_observed_utc": x["decision_observed"],
           "decimal_odds": d["quotes"][selection]["decimal_odds"], "other_odds": d["quotes"][other]["decimal_odds"],
           "line": d["summary"]["line"], "closing_odds": None, "closing_other_odds": None, "closing_line": None}
    if c is not None:
        row.update(closing_odds=c["quotes"][selection]["decimal_odds"],
                   closing_other_odds=c["quotes"][other]["decimal_odds"], closing_line=c["summary"]["line"])
    return row


def _home_line(market: str, line):
    """Snapshots store the spread line of the first selection (home); totals carry one line."""
    return None if line is None else float(line)


# ------------------------------------------------------------------ ledger

LEDGER_COLS = ["source", "tier", "prediction_ref", "game_id", "game_date", "tipoff_utc", "created_at", "model_version",
               "home_team", "away_team", "market", "selection", "line", "model_prob", "bookmaker", "decimal_odds",
               "other_odds", "fair_prob", "expected_value", "closing_odds", "closing_line", "status", "result",
               "units", "staked", "clv", "line_move", "home_pts", "away_pts", "closing_fair_prob"]


def _has(x) -> bool:
    """True for a real value; False for None and for missing values read from the database (NaN / NA).

    ``x is not None`` alone is not enough: a missing selection read through pandas is NaN, which is not None, and
    used to be settled as if it were a pick (Phase 4 audit D6: NO BET rows shown as wins)."""
    if x is None:
        return False
    try:
        return not bool(pd.isna(x))
    except (TypeError, ValueError):
        return True


def _finish(row: dict, finals: dict) -> dict:
    """Attach settlement, units and CLV to a ledger row."""
    f = finals.get(row["game_id"])
    for k in ("selection", "line", "decimal_odds", "other_odds", "closing_odds", "closing_other_odds", "closing_line"):
        if k in row and not _has(row[k]):
            row[k] = None                                  # NaN from the database means "missing", never a value
    priced = row.get("decimal_odds") is not None and row.get("selection") is not None
    if row.get("decimal_odds") is not None and row.get("other_odds") is not None:
        a, b = 1 / row["decimal_odds"], 1 / row["other_odds"]
        row.setdefault("fair_prob", a / (a + b))
    if f is None:
        row["status"] = "pending" if priced else "unpriced"
        return row
    row["home_pts"], row["away_pts"] = f
    if not priced:
        row["status"] = "unpriced"
        if row.get("selection") is not None and (row["market"] == "moneyline" or row.get("line") is not None):
            row["result"] = settle_selection(row["market"], row["selection"], row.get("line"), *f)
        return row
    row["status"] = "settled"
    row["result"] = settle_selection(row["market"], row["selection"], row["line"], *f)
    row["units"] = units(row["result"], row["decimal_odds"])
    row["staked"] = 1.0
    same = row["market"] == "moneyline" or (row.get("closing_line") is not None and row.get("line") is not None
                                             and float(row["closing_line"]) == float(row["line"]))
    row["clv"] = clv(row["decimal_odds"], row.get("closing_odds"), row.get("closing_other_odds"), same)
    row["line_move"] = line_move(row["market"], row["selection"], row.get("line"), row.get("closing_line"))
    return row


def legacy_rows(db_path: Path | None, finals: dict, now, game_ids=None, book: _GameQuotes | None = None) -> list[dict]:
    """Original engine: winner pick every game, plus the implied spread and total sides (no filter)."""
    preds = read_sql("""SELECT p.prediction_id, p.game_id, p.game_date, p.created_at, p.model_version, p.home_team,
                               p.away_team, p.home_win_prob, p.pred_margin, p.pred_total,
                               COALESCE(f.tipoff_utc, p.tipoff_utc) tipoff_utc
                        FROM predictions p LEFT JOIN fixtures f ON f.game_id = p.game_id
                        WHERE p.game_id IS NOT NULL ORDER BY p.prediction_id""", path=db_path)
    if game_ids is not None:
        preds = preds[preds["game_id"].isin(set(game_ids))]
    book, rows = book or _GameQuotes(db_path), []
    for p in preds.to_dict(orient="records"):
        quotes = book.quotes(p["game_id"])
        obs = book.observations(p["game_id"])
        base = {"source": "legacy", "tier": "LEGACY (every game)", "prediction_ref": f"P{p['prediction_id']}",
                "game_id": p["game_id"], "game_date": p["game_date"], "tipoff_utc": p["tipoff_utc"],
                "created_at": p["created_at"], "model_version": p["model_version"], "home_team": p["home_team"],
                "away_team": p["away_team"]}
        for market in ("moneyline", "spread", "total"):
            al = _aligned(quotes, market, p["created_at"], p["tipoff_utc"], obs, now) if not quotes.empty else []
            if market == "moneyline":
                sel = "home" if p["home_win_prob"] >= 0.5 else "away"
                prob = p["home_win_prob"] if sel == "home" else 1 - p["home_win_prob"]
                q = reference_quote(al, market, sel)
            else:
                prob = None
                ref = reference_quote(al, market, SIDES[market][0])
                if ref is None:
                    rows.append(_finish({**base, "market": market, "selection": None}, finals))
                    continue
                line = _home_line(market, ref["line"])
                if market == "spread":
                    sel = "home" if p["pred_margin"] + line > 0 else "away"
                else:
                    sel = "over" if p["pred_total"] > line else "under"
                q = reference_quote(al, market, sel)
            row = {**base, "market": market, "selection": sel, "model_prob": prob}
            if q is not None:
                row.update({k: q[k] for k in ("bookmaker", "decimal_odds", "other_odds", "closing_odds",
                                              "closing_other_odds", "closing_line")})
                row["line"] = _home_line(market, q["line"])
            rows.append(_finish(row, finals))
    return rows


def market_closing_fair(aligned: list[dict], side: str) -> float | None:
    """The market's closing fair chance of ``side`` ("home"/"away"): the moneyline rule's fair price
    (``moneyline_rule.fair_home``, median no-vig of at least ``MIN_BOOKS`` bookmakers) over the bookmakers' closing
    snapshots. None when fewer than ``MIN_BOOKS`` bookmakers have a closing price."""
    from nba_edge.markets import moneyline_rule as ML
    books = {x["bookmaker"]: (x["closing"]["quotes"]["home"]["decimal_odds"],
                              x["closing"]["quotes"]["away"]["decimal_odds"])
             for x in aligned if x.get("closing") is not None
             and {"home", "away"} <= set(x["closing"]["quotes"])}
    f = ML.fair_home(books)["fair_home"]
    if f is None:
        return None
    return f if side == "home" else 1 - f


def ml_value_rows(db_path: Path | None, finals: dict, now, game_ids=None,
                  book: _GameQuotes | None = None) -> list[dict]:
    """The moneyline rule (``markets.moneyline_rule``) applied at each legacy prediction's decision time: a bet only
    where one bookmaker's decision-time price beats the median no-vig chance of at least three bookmakers. The side
    and price come from the market, not from the model's pick; the model's chance for that side is kept for
    reference. Games where no price passes the rule have no row (no bet)."""
    from nba_edge.markets import moneyline_rule as ML
    preds = read_sql("""SELECT p.prediction_id, p.game_id, p.game_date, p.created_at, p.model_version, p.home_team,
                               p.away_team, p.home_win_prob, COALESCE(f.tipoff_utc, p.tipoff_utc) tipoff_utc
                        FROM predictions p LEFT JOIN fixtures f ON f.game_id = p.game_id
                        WHERE p.game_id IS NOT NULL ORDER BY p.prediction_id""", path=db_path)
    if game_ids is not None:
        preds = preds[preds["game_id"].isin(set(game_ids))]
    book, rows = book or _GameQuotes(db_path), []
    for p in preds.to_dict(orient="records"):
        quotes = book.quotes(p["game_id"])
        if quotes.empty:
            continue
        al = _aligned(quotes, "moneyline", p["created_at"], p["tipoff_utc"], book.observations(p["game_id"]), now)
        books = {x["bookmaker"]: (x["decision"]["quotes"]["home"]["decimal_odds"],
                                  x["decision"]["quotes"]["away"]["decimal_odds"]) for x in al}
        a = ML.assess(books)
        if a is None or not a["is_value"]:
            continue
        x = next(x for x in al if x["bookmaker"] == a["bookmaker"])
        other, c = ("away" if a["side"] == "home" else "home"), x["closing"]
        q = {"bookmaker": a["bookmaker"], "decimal_odds": a["odds"], "other_odds": a["other_odds"],
             "closing_odds": c["quotes"][a["side"]]["decimal_odds"] if c else None,
             "closing_other_odds": c["quotes"][other]["decimal_odds"] if c else None}
        prob = p["home_win_prob"] if a["side"] == "home" else 1 - p["home_win_prob"]
        row = {"source": "ml_value", "tier": "VALUE PRICE", "prediction_ref": f"V{p['prediction_id']}",
               "game_id": p["game_id"], "game_date": p["game_date"], "tipoff_utc": p["tipoff_utc"],
               "created_at": p["created_at"], "model_version": p["model_version"], "home_team": p["home_team"],
               "away_team": p["away_team"], "market": "moneyline", "selection": a["side"], "line": None,
               "model_prob": prob,
               "fair_prob": a["fair"], "expected_value": a["value"],
               "closing_fair_prob": market_closing_fair(al, a["side"]),
               **q}
        row = _finish(row, finals)
        if row.get("status") == "settled":
            # same yardstick as the entry (the market's fair chance), not this bookmaker's own closing price
            cf = row["closing_fair_prob"]
            row["clv"] = None if cf is None else row["decimal_odds"] * cf - 1.0
        rows.append(row)
    return rows


def v2_rows(db_path: Path | None, finals: dict, now, game_ids=None, book: _GameQuotes | None = None) -> list[dict]:
    mp = read_sql("SELECT * FROM market_predictions ORDER BY mp_id", path=db_path)
    if game_ids is not None:
        mp = mp[mp["game_id"].isin(set(game_ids))]
    book, rows = book or _GameQuotes(db_path), []
    for r in mp.to_dict(orient="records"):
        row = {"source": "v2", "tier": r["tier"], "prediction_ref": f"M{r['mp_id']}", "game_id": r["game_id"],
               "game_date": r["game_date"], "tipoff_utc": r["tipoff_utc"], "created_at": r["created_at"],
               "model_version": r["model_version"], "home_team": r["home_team"], "away_team": r["away_team"],
               "market": r["market"], "selection": r["selection"], "line": r["line"], "model_prob": r["model_prob"],
               "bookmaker": r["bookmaker"], "decimal_odds": r["decimal_odds"], "other_odds": r["other_odds"],
               "fair_prob": r["fair_prob"], "expected_value": r["expected_value"]}
        if r["bookmaker"] and r["selection"]:
            quotes = book.quotes(r["game_id"])
            if not quotes.empty:
                al = [x for x in _aligned(quotes, r["market"], r["created_at"], r["tipoff_utc"],
                                          book.observations(r["game_id"]), now)
                      if x["bookmaker"] == r["bookmaker"] and x["closing"] is not None]
                if al:
                    other = [s for s in SIDES[r["market"]] if s != r["selection"]][0]
                    c = al[0]["closing"]
                    row.update(closing_odds=c["quotes"][r["selection"]]["decimal_odds"],
                               closing_other_odds=c["quotes"][other]["decimal_odds"],
                               closing_line=c["summary"]["line"])
        if r["tier"] == "NO BET":
            row["decimal_odds"] = None                   # not a selection: never staked
        rows.append(_finish(row, finals))
    return rows


def build_ledger(db_path: Path | None = None, now=None, sources=("legacy", "v2", "ml_value"),
                 game_ids=None) -> pd.DataFrame:
    """``game_ids``: only these games (None = every game). Sources: "legacy" (the old winner pick, every game),
    "v2" (market engine with tiers), "ml_value" (the moneyline price rule, ``ml_value_rows``)."""
    init_db(db_path)
    now = now or datetime.now(UTC)
    finals = {r.game_id: (float(r.home_pts), float(r.away_pts)) for r in verified_finals(db_path).itertuples()}
    rows, book = [], _GameQuotes(db_path)
    if "legacy" in sources:
        rows += legacy_rows(db_path, finals, now, game_ids, book)
    if "v2" in sources:
        rows += v2_rows(db_path, finals, now, game_ids, book)
    if "ml_value" in sources:
        rows += ml_value_rows(db_path, finals, now, game_ids, book)
    df = pd.DataFrame(rows).reindex(columns=LEDGER_COLS)
    if len(df):
        # cancelled games are void (never settled, never staked) - the same rule as market_settlements
        cancelled = set(read_sql("SELECT game_id FROM fixtures WHERE status = 'cancelled'", path=db_path)["game_id"])
        df.loc[df["game_id"].isin(cancelled) & (df["status"] != "settled"), "status"] = "void"
        df["game_date"] = pd.to_datetime(df["game_date"])
        df = df.sort_values(["game_date", "tipoff_utc", "prediction_ref"]).reset_index(drop=True)
    return df


# ------------------------------------------------------------------ summaries

PERIODS = {"daily": "D", "weekly": "W-SUN", "monthly": "M", "all-time": None}


def summarize(ledger: pd.DataFrame, by: tuple[str, ...] = ("source", "tier", "market")) -> pd.DataFrame:
    """Record, win %, stated vs realised probability, units, ROI, CLV and drawdown per group (settled only)."""
    s = ledger[ledger["status"] == "settled"]
    out = []
    for key, g in s.groupby(list(by), dropna=False, sort=True):
        g = g.sort_values(["game_date", "tipoff_utc"])
        w, l, p = (g["result"] == "win").sum(), (g["result"] == "loss").sum(), (g["result"] == "push").sum()
        prob = g["model_prob"].dropna()
        decided = g[g["result"] != "push"]
        out.append({**dict(zip(by, key if isinstance(key, tuple) else (key,))),
                    "selections": int(len(g)), "wins": int(w), "losses": int(l), "pushes": int(p),
                    "win_pct": float(w / (w + l)) if w + l else None,
                    "avg_stated_prob": float(prob.mean()) if len(prob) else None,
                    "realised_rate_with_prob": float((decided.loc[decided["model_prob"].notna(), "result"] == "win")
                                                     .mean()) if decided["model_prob"].notna().any() else None,
                    "avg_odds": float(g["decimal_odds"].mean()),
                    "break_even_pct": float((1 / g["decimal_odds"]).mean()),
                    "units": float(g["units"].sum()), "staked": float(g["staked"].sum()),
                    "roi": float(g["units"].sum() / g["staked"].sum()),
                    "clv_mean": float(g["clv"].mean()) if g["clv"].notna().any() else None,
                    "clv_n": int(g["clv"].notna().sum()),
                    "beat_close_pct": float((g["clv"].dropna() > 0).mean()) if g["clv"].notna().any() else None,
                    "max_drawdown": max_drawdown(g["units"]),
                    **_ranges(g, int(w), int(w + l))})
    return pd.DataFrame(out)


def _ranges(g: pd.DataFrame, wins: int, decided: int) -> dict:
    """95 % ranges for win %, ROI and CLV, and the plain verdict on ROI (``nba_edge.record_ranges``)."""
    from nba_edge import record_ranges as R
    win = R.wilson(wins, decided) if decided >= R.MIN_BETS else None
    roi = R.roi_range(g["units"], g["staked"])
    clv = R.mean_range(g["clv"].dropna())
    return {"win_pct_low": win[0] if win else None, "win_pct_high": win[1] if win else None,
            "roi_low": roi[0] if roi else None, "roi_high": roi[1] if roi else None,
            "clv_low": clv[0] if clv else None, "clv_high": clv[1] if clv else None,
            "roi_verdict": R.verdict(roi, len(g)), "bets_to_tell": R.bets_to_tell(g["units"], g["staked"])}


def by_period(ledger: pd.DataFrame, period: str, by: tuple[str, ...] = ("source", "tier", "market")) -> pd.DataFrame:
    """Same statistics per day / week (Mon-Sun, US-Eastern game date) / month / all-time."""
    freq = PERIODS[period]
    if freq is None:
        return summarize(ledger, by).assign(period="all-time")
    lg = ledger.copy()
    lg["period"] = lg["game_date"].dt.to_period(freq).astype(str)
    return summarize(lg, ("period", *by)).sort_values("period", ascending=False).reset_index(drop=True)


def track_record(ledger: pd.DataFrame, market: str) -> dict:
    """What the selection filter needs: settled v2 selections (MODERATE/HIGH) in a market and their mean CLV."""
    s = ledger[(ledger["source"] == "v2") & (ledger["market"] == market) & (ledger["status"] == "settled")
               & ledger["tier"].isin(["HIGH", "MODERATE"])]
    c = s["clv"].dropna()
    return {"n": int(len(s)), "mean_clv": float(c.mean()) if len(c) else None, "clv_n": int(len(c))}


def counts(ledger: pd.DataFrame) -> dict:
    return json.loads(ledger.groupby(["source", "market", "status"]).size().rename("n").reset_index()
                      .to_json(orient="records"))
