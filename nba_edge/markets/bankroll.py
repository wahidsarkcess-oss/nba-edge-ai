"""Closing-line value (CLV) and bankroll simulation for saved moneyline predictions. Read-only.

Built on the market-evidence engine (``evidence.build_evidence``), so decision-time and closing prices are
chosen by exactly the same time-aligned rules as everywhere else: the decision price is the latest one
confirmed at or before the prediction, the closing price is the last pre-tipoff one, and a closing price is
never used in place of a missing decision price.

Bet selection (one simulated bet per game, the earliest prediction of that game):
    "lean"   bet the side the model favours (home if P(home) >= 0.5)
    "value"  bet the side with the higher expected value, only when EV >= ``min_ev``
    EV = p_model x decimal_odds - 1                 (per unit staked)
    ``bookmaker`` = "best" takes the highest decision-time price across bookmakers, else that bookmaker only.

Closing-line value of a bet (needs that bookmaker's complete closing price):
    CLV (price)  = decision_odds / closing_odds - 1     (> 0: the bet was placed at a better price than close)
    CLV (no-vig) = closing no-vig P(side) - decision no-vig P(side), in percentage points
                   (> 0: the market moved toward the bet after it was made)

Staking (settled bets in game-date order; bets on the same date are sized from the bankroll at the start of
that date because they run at the same time):
    "flat"   1 unit per bet
    "kelly"  stake = bankroll x fraction x max(0, (p x o - 1) / (o - 1)), capped at ``max_stake_pct`` of the
             bankroll. A bet with no model edge gets stake 0.
Postponed / cancelled games and result-data warnings are never bets.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.markets import evidence as E

STRATEGIES = ("lean", "value")
STAKING = ("flat", "kelly")
BET_COLUMNS = ["prediction_id", "game_id", "game_date", "tipoff_utc", "matchup", "model_version", "bookmaker",
               "side", "team", "model_prob", "decision_odds", "decision_no_vig", "ev", "edge_pp", "closing_odds",
               "closing_no_vig", "clv_price_pct", "clv_no_vig_pp", "beat_close", "settled", "won"]


def _candidates(ev: dict) -> pd.DataFrame:
    """One row per prediction x bookmaker x side with a complete decision-time moneyline."""
    preds = ev["predictions"]
    if preds.empty:
        return pd.DataFrame(columns=BET_COLUMNS)
    rows = []
    for p in preds.to_dict(orient="records"):
        if p["evidence_status"] == E.STATUS_WARNING:
            continue
        settled = bool(p["settled"]) and p["home_won"] is not None and not pd.isna(p["home_won"])
        for bi in ev["book_detail"].get(int(p["prediction_id"]), []):
            dec, clo = bi["dec"], bi["clo"]
            if not dec or not dec["complete"]:
                continue
            clo_ok = bool(clo and clo["complete"])
            for side in ("home", "away"):
                prob = float(p["home_win_prob"]) if side == "home" else 1 - float(p["home_win_prob"])
                d_odds, d_nv = float(dec[f"{side}_odds"]), float(dec[f"{side}_nv"])
                c_odds = float(clo[f"{side}_odds"]) if clo_ok else np.nan
                c_nv = float(clo[f"{side}_nv"]) if clo_ok else np.nan
                rows.append({
                    "prediction_id": int(p["prediction_id"]), "game_id": p["game_id"], "game_date": p["game_date"],
                    "tipoff_utc": p["tipoff_utc"], "created_at": p["created_at"], "matchup": p["matchup"],
                    "model_version": p["model_version"], "bookmaker": bi["bookmaker"], "side": side,
                    "team": p["home_team"] if side == "home" else p["away_team"], "model_prob": prob,
                    "decision_odds": d_odds, "decision_no_vig": d_nv, "ev": prob * d_odds - 1,
                    "edge_pp": (prob - d_nv) * 100, "closing_odds": c_odds, "closing_no_vig": c_nv,
                    "clv_price_pct": (d_odds / c_odds - 1) * 100 if clo_ok else np.nan,
                    "clv_no_vig_pp": (c_nv - d_nv) * 100 if clo_ok else np.nan,
                    "beat_close": (d_odds > c_odds) if clo_ok else None,
                    "settled": settled,
                    "won": (int(p["home_won"]) if side == "home" else 1 - int(p["home_won"])) if settled else None,
                })
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=BET_COLUMNS)


def select_bets(ev: dict, strategy: str = "lean", bookmaker: str = "best", min_ev: float = 0.0,
                model_version: str | None = None) -> pd.DataFrame:
    """The simulated bets: at most one per game (see module docstring)."""
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    c = _candidates(ev)
    if c.empty:
        return pd.DataFrame(columns=BET_COLUMNS)
    if model_version:
        c = c[c["model_version"] == model_version]
    if bookmaker != "best":
        c = c[c["bookmaker"] == bookmaker]
    if strategy == "lean":
        lean = np.where(c["model_prob"] > 0.5, True, np.where(c["model_prob"] < 0.5, False, c["side"] == "home"))
        c = c[lean]
    else:
        c = c[c["ev"] >= min_ev]
    if c.empty:
        return pd.DataFrame(columns=BET_COLUMNS)
    # earliest prediction per game, then the best decision price for that prediction
    first = c.sort_values(["created_at", "prediction_id"]).drop_duplicates("game_id")["prediction_id"]
    c = c[c["prediction_id"].isin(first)]
    c = c.sort_values(["prediction_id", "ev", "decision_odds"], ascending=[True, False, False])
    out = c.drop_duplicates("prediction_id").sort_values(["game_date", "tipoff_utc", "prediction_id"])
    return out[BET_COLUMNS].reset_index(drop=True)


def kelly_fraction(prob: float, odds: float) -> float:
    """Full-Kelly fraction of bankroll for a bet at decimal ``odds`` with win probability ``prob`` (>= 0)."""
    if odds <= 1:
        return 0.0
    return max(0.0, (prob * odds - 1) / (odds - 1))


def simulate(bets: pd.DataFrame, staking: str = "flat", start_bankroll: float = 100.0,
             kelly_mult: float = 0.25, max_stake_pct: float = 5.0) -> pd.DataFrame:
    """Settled bets with stake, profit and bankroll after each bet (units)."""
    if staking not in STAKING:
        raise ValueError(f"staking must be one of {STAKING}")
    s = bets[bets["settled"].astype(bool)].copy() if len(bets) else bets.copy()
    cols = list(bets.columns) + ["stake", "profit", "bankroll"]
    if s.empty:
        return pd.DataFrame(columns=cols)
    s = s.sort_values(["game_date", "tipoff_utc", "prediction_id"]).reset_index(drop=True)
    bank = float(start_bankroll)
    stakes, profits, banks = [], [], []
    for _, day in s.groupby("game_date", sort=True):
        day_start = bank
        for r in day.itertuples():
            if staking == "flat":
                stake = 1.0
            else:
                f = min(kelly_mult * kelly_fraction(r.model_prob, r.decision_odds), max_stake_pct / 100)
                stake = max(0.0, day_start) * f
            profit = stake * (r.decision_odds - 1) if int(r.won) == 1 else -stake
            bank += profit
            stakes.append(stake)
            profits.append(profit)
            banks.append(bank)
    s = s.assign(stake=stakes, profit=profits, bankroll=banks)
    return s[cols]


def summarize(bets: pd.DataFrame, sim: pd.DataFrame, start_bankroll: float = 100.0) -> dict:
    """Headline numbers. CLV uses every bet with a closing price (settled or not)."""
    out = {"bets": len(bets), "settled": len(sim), "placed": 0, "wins": 0, "losses": 0,
           "staked": 0.0, "profit": 0.0, "roi_pct": None, "hit_rate": None, "max_drawdown": 0.0,
           "max_drawdown_pct": None, "final_bankroll": start_bankroll, "avg_odds": None,
           "clv_bets": 0, "avg_clv_price_pct": None, "avg_clv_no_vig_pp": None, "beat_close_rate": None}
    if len(bets):
        cl = bets.dropna(subset=["clv_price_pct"])
        if len(cl):
            out.update(clv_bets=len(cl), avg_clv_price_pct=float(cl["clv_price_pct"].mean()),
                       avg_clv_no_vig_pp=float(cl["clv_no_vig_pp"].mean()),
                       beat_close_rate=float(cl["beat_close"].astype(bool).mean()))
    if len(sim):
        placed = sim[sim["stake"] > 0]
        out["placed"] = len(placed)
        out["wins"] = int((placed["won"].astype(int) == 1).sum())
        out["losses"] = int(len(placed) - out["wins"])
        out["staked"] = float(placed["stake"].sum())
        out["profit"] = float(sim["profit"].sum())
        out["roi_pct"] = 100 * out["profit"] / out["staked"] if out["staked"] > 0 else None
        out["hit_rate"] = out["wins"] / out["placed"] if out["placed"] else None
        out["avg_odds"] = float(placed["decision_odds"].mean()) if len(placed) else None
        curve = np.concatenate([[start_bankroll], sim["bankroll"].to_numpy(float)])
        peak = np.maximum.accumulate(curve)
        dd = peak - curve
        i = int(dd.argmax())
        out["max_drawdown"] = float(dd[i])
        out["max_drawdown_pct"] = float(100 * dd[i] / peak[i]) if peak[i] > 0 else None
        out["final_bankroll"] = float(curve[-1])
    return out


def run(db_path: Path | None = None, strategy: str = "lean", bookmaker: str = "best", min_ev: float = 0.0,
        staking: str = "flat", start_bankroll: float = 100.0, kelly_mult: float = 0.25,
        max_stake_pct: float = 5.0, model_version: str | None = None, ev: dict | None = None) -> dict:
    """Build evidence (unless given), select bets, simulate and summarize."""
    ev = ev or E.build_evidence(db_path)
    bets = select_bets(ev, strategy, bookmaker, min_ev, model_version)
    sim = simulate(bets, staking, start_bankroll, kelly_mult, max_stake_pct)
    return {"bets": bets, "simulation": sim, "summary": summarize(bets, sim, start_bankroll)}
