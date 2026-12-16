"""Logic behind the simple "Today's Edge" page: today's bets (often none), the price worth taking, a price check
for your own bookmaker, and the record that says whether any of it works. No Streamlit here, so it is testable.

* Bets = market-champion selections in the HIGH or MODERATE tier (the same rows the Performance Ledger stakes).
* Fair price = 1 / model probability. Worth taking at = (1 + minimum edge) / model probability, so a price at or
  above it has at least the minimum expected value BY THE MODEL'S NUMBERS (which are not yet proven).
* Leans = the legacy winner pick for every game: shown apart, because that engine has no filter and lost money.
* Moneyline bets = prices that beat the market's fair price (``markets.moneyline_rule``), never the model alone.
"""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import pandas as pd

from nba_edge import record_ranges as R
from nba_edge.db import read_sql
from nba_edge.teams import full_name

BET_TIERS = ("HIGH", "MODERATE")


def min_edge() -> float:
    """Smallest expected value worth taking (NBA_EDGE_MIN_EDGE, default 0.03 = 3%)."""
    return float(os.environ.get("NBA_EDGE_MIN_EDGE", "0.03"))


def fair_odds(prob) -> float | None:
    try:
        p = float(prob)
    except (TypeError, ValueError):
        return None
    return round(1 / p, 2) if 0 < p < 1 else None


def worth_taking_at(prob, edge: float | None = None) -> float | None:
    """Lowest decimal price with at least ``edge`` expected value at probability ``prob``."""
    edge = min_edge() if edge is None else edge
    f = fair_odds(prob)
    return None if f is None else round((1 + edge) / float(prob), 2)


def price_check(price, prob, edge: float | None = None) -> dict:
    """Verdict for one price you were offered: 'take' when it reaches the worth-taking price, else 'skip'."""
    need = worth_taking_at(prob, edge)
    try:
        price = float(price)
    except (TypeError, ValueError):
        return {"verdict": None, "ev": None, "need": need}
    if need is None or price <= 1:
        return {"verdict": None, "ev": None, "need": need}
    ev = price * float(prob) - 1
    return {"verdict": "take" if price >= need else "skip", "ev": ev, "need": need}


def pick_label(r: dict) -> str:
    """'Detroit Pistons -5.5', 'Over 221.5', 'Boston Celtics to win'."""
    m, sel, line = r.get("market"), r.get("selection"), r.get("line")
    if m == "total":
        return f"{str(sel).title()} {float(line):g}" if line is not None and not pd.isna(line) else str(sel).title()
    team = r.get("home_team") if sel == "home" else r.get("away_team")
    if m == "spread" and line is not None and not pd.isna(line):
        team_line = float(line) if sel == "home" else -float(line)
        return f"{full_name(team)} {team_line:+g}"
    return f"{full_name(team)} to win"


def todays_bets(day: date, db_path: Path | None = None) -> pd.DataFrame:
    """Market-champion selections for ``day`` (US Eastern), latest model version per game and market, bets first."""
    mp = read_sql("""SELECT game_id, game_date, tipoff_utc, home_team, away_team, model_version, market, selection,
                            line, model_prob, tier, bookmaker, decimal_odds, fair_prob, expected_value, created_at
                     FROM market_predictions WHERE game_date = ? ORDER BY created_at""",
                  (day.isoformat(),), path=db_path)
    if mp.empty:
        return mp.assign(is_bet=pd.Series(dtype=bool), pick=pd.Series(dtype=str))
    mp = mp.drop_duplicates(["game_id", "market"], keep="last")
    mp["is_bet"] = mp["tier"].isin(BET_TIERS) & mp["selection"].notna()
    mp["pick"] = [pick_label(r) if r["selection"] else "" for r in mp.to_dict(orient="records")]
    mp["fair_odds"] = mp["model_prob"].map(fair_odds)
    mp["worth_taking_at"] = mp["model_prob"].map(worth_taking_at)
    return mp.sort_values(["is_bet", "tipoff_utc"], ascending=[False, True]).reset_index(drop=True)


def todays_leans(day: date, db_path: Path | None = None) -> pd.DataFrame:
    """The legacy winner pick for every game that day (no filter): team, chance, fair price."""
    p = read_sql("""SELECT game_id, game_date, tipoff_utc, home_team, away_team, home_win_prob, model_version, created_at
                    FROM predictions WHERE game_date = ? AND game_id IS NOT NULL ORDER BY prediction_id""",
                 (day.isoformat(),), path=db_path)
    if p.empty:
        return p
    p = p.drop_duplicates("game_id", keep="last").copy()
    home = p["home_win_prob"] >= 0.5
    p["lean"] = [full_name(h if hm else a) for h, a, hm in zip(p["home_team"], p["away_team"], home)]
    p["chance"] = p["home_win_prob"].where(home, 1 - p["home_win_prob"])
    p["fair_odds"] = p["chance"].map(fair_odds)
    return p.sort_values("tipoff_utc").reset_index(drop=True)


def staked_rows(ledger: pd.DataFrame) -> pd.DataFrame:
    """Ledger rows the app would have you bet: the current champion's rows, tiers HIGH/MODERATE for the filtered
    engine, moneyline bets under the price rule ("ml_value") and the legacy engine's spread and total sides (it has
    no filter). The legacy winner pick is a lean, not a bet, since the moneyline rule (Dec 2026). Needs
    ``active_for_market`` (annotate_ledger)."""
    if ledger.empty:
        return ledger
    lg = ledger
    if "active_for_market" in lg.columns:
        lg = lg[lg["active_for_market"].astype(bool)]
    keep = (((lg["source"] == "legacy") & (lg["market"] != "moneyline")) | (lg["source"] == "ml_value")
            | ((lg["source"] == "v2") & lg["tier"].isin(BET_TIERS)))
    return lg[keep]


def todays_moneyline_value(day: date, db_path: Path | None = None) -> pd.DataFrame:
    """Moneyline prices for ``day`` that pass the price rule (``markets.moneyline_rule``): one row per game whose
    best price beats the market's fair price. Columns: game_id, tipoff_utc, team, bookmaker, odds, fair_odds,
    value, model_chance, fair_source."""
    cols = ["game_id", "tipoff_utc", "team", "bookmaker", "odds", "fair_odds", "value", "model_chance", "fair_source"]
    p = read_sql("""SELECT prediction_id, game_id, game_date, tipoff_utc, home_team, away_team, home_win_prob
                    FROM predictions WHERE game_date = ? AND game_id IS NOT NULL ORDER BY prediction_id""",
                 (day.isoformat(),), path=db_path)
    if p.empty:
        return pd.DataFrame(columns=cols)
    p = p.drop_duplicates("game_id", keep="last")
    from nba_edge.cloud.notify import moneyline_edges
    edges = moneyline_edges(p, db_path)
    out = []
    for r in p.itertuples():
        e = edges.get(r.prediction_id)
        if not e or not e.get("is_value"):
            continue
        home = e["value_side"] == "home"
        out.append({"game_id": r.game_id, "tipoff_utc": r.tipoff_utc,
                    "team": full_name(r.home_team if home else r.away_team), "bookmaker": e["value_book"],
                    "odds": e["value_odds"], "fair_odds": round(1 / e["fair"], 2), "value": e["value"],
                    "model_chance": r.home_win_prob if home else 1 - r.home_win_prob,
                    "fair_source": e["fair_source"]})
    return pd.DataFrame(out, columns=cols)


def record_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Per market: settled bets, units, ROI, average CLV against the soft close and against Pinnacle's close."""
    s = rows[rows["status"] == "settled"] if not rows.empty else rows
    out = []
    for market in ("moneyline", "spread", "total"):
        g = s[s["market"] == market] if not s.empty else s
        if g.empty:
            continue
        sc = g["sharp_clv"] if "sharp_clv" in g.columns else pd.Series(dtype=float)
        sc = pd.to_numeric(sc, errors="coerce").dropna()
        clv = pd.to_numeric(g["clv"], errors="coerce").dropna()
        roi = R.roi_range(g["units"], g["staked"])
        out.append({"Market": market.title(), "Bets": len(g),
                    "Won": int((g["result"] == "win").sum()), "Lost": int((g["result"] == "loss").sum()),
                    "Units": round(float(g["units"].sum()), 2),
                    "ROI": float(g["units"].sum() / g["staked"].sum()) if g["staked"].sum() else None,
                    "ROI range (95%)": R.fmt(roi), "Verdict": R.verdict(roi, len(g)),
                    "CLV vs soft books": float(clv.mean()) if len(clv) else None,
                    "CLV vs Pinnacle": float(sc.mean()) if len(sc) else None,
                    "CLV vs Pinnacle range": R.fmt(R.mean_range(sc)),
                    "Compared with Pinnacle": int(len(sc))})
    return pd.DataFrame(out)
