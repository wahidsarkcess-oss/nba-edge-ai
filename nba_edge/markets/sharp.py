"""Closing-line value against Pinnacle's close (the "sharp" benchmark) and the evidence rules that use it.

For every settled, priced ledger row: sharp CLV = decision odds x Pinnacle's closing no-vig probability of the same
selection at the same line - 1. Moneyline always compares; a spread or total compares only when Pinnacle closed a
market at exactly the line that was taken (otherwise the row says why and is left out - no interpolation).

Evidence rules (from the upgrade plan, fixed before looking at results):
1. CLV first: mean sharp CLV >= 0 over at least ``MIN_PICKS`` compared picks.
2. Probability quality (moneyline): the model's log loss <= Pinnacle's closing log loss on the same games.
3. Profit last: ROI is shown but never used as proof on its own.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.db import read_sql

FIRST_SIDE = {"moneyline": "home", "spread": "home", "total": "over"}
MIN_PICKS = int(os.environ.get("NBA_EDGE_SHARP_MIN_PICKS", "300"))
SHARP_COLS = ["sharp_line", "sharp_fair_prob", "sharp_clv", "sharp_note"]


def no_vig(first_odds: float, second_odds: float) -> tuple[float, float]:
    a, b = 1.0 / float(first_odds), 1.0 / float(second_odds)
    return a / (a + b), b / (a + b)


def load_closes(db_path: Path | None = None) -> pd.DataFrame:
    try:
        df = read_sql("SELECT * FROM sharp_closes", path=db_path)
    except Exception:  # noqa: BLE001 - older database without the table
        return pd.DataFrame()
    if df.empty:
        return df
    # one row per (game, market, line): prefer the slug listed first in the configured order
    from nba_edge.markets.oddspapi import bookmakers
    pref = {b: i for i, b in enumerate(bookmakers())}
    df = df.assign(_p=df["bookmaker"].map(lambda b: pref.get(b, 99))).sort_values("_p")
    return df.drop_duplicates(["game_id", "market", "line_key"]).drop(columns="_p")


def main_line(rows: pd.DataFrame) -> pd.Series | None:
    """The line Pinnacle priced closest to 50/50 (its main line) among one game's rows of one market."""
    if rows.empty:
        return None
    gap = (1 / rows["first_odds"] - 1 / rows["second_odds"]).abs()
    return rows.loc[gap.idxmin()]


def _compare(row: dict, closes: pd.DataFrame) -> dict:
    out = dict.fromkeys(SHARP_COLS)
    if row.get("status") != "settled" or row.get("decimal_odds") is None or pd.isna(row.get("decimal_odds")):
        return out
    c = closes[(closes["game_id"] == row["game_id"]) & (closes["market"] == row["market"])]
    if c.empty:
        out["sharp_note"] = "no Pinnacle close stored"
        return out
    if row["market"] == "moneyline":
        hit = c
    else:
        line = row.get("line")
        if line is None or pd.isna(line):
            out["sharp_note"] = "no line on the pick"
            return out
        hit = c[np.isclose(c["line"].astype(float), float(line))]
        if hit.empty:
            ml = main_line(c)
            out["sharp_line"] = float(ml["line"])
            out["sharp_note"] = f"Pinnacle closed at {float(ml['line']):g}, not {float(line):g}"
            return out
    h = hit.iloc[0]
    p_first, p_second = no_vig(h["first_odds"], h["second_odds"])
    p = p_first if row["selection"] == FIRST_SIDE[row["market"]] else p_second
    out.update(sharp_line=None if row["market"] == "moneyline" else float(h["line"]), sharp_fair_prob=p,
               sharp_clv=float(row["decimal_odds"]) * p - 1.0, sharp_note="compared")
    return out


def attach(ledger: pd.DataFrame, closes: pd.DataFrame | None = None, db_path: Path | None = None) -> pd.DataFrame:
    """The ledger with sharp_line, sharp_fair_prob, sharp_clv and sharp_note columns."""
    closes = load_closes(db_path) if closes is None else closes
    if ledger.empty:
        return ledger.assign(**{c: pd.Series(dtype=object) for c in SHARP_COLS})
    if closes is None or closes.empty:
        return ledger.assign(sharp_line=None, sharp_fair_prob=None, sharp_clv=None,
                             sharp_note=np.where(ledger["status"] == "settled", "no Pinnacle close stored", None))
    extra = pd.DataFrame([_compare(r, closes) for r in ledger.to_dict(orient="records")], index=ledger.index)
    return pd.concat([ledger.drop(columns=[c for c in SHARP_COLS if c in ledger.columns]), extra], axis=1)


def _logloss(p: pd.Series, won: pd.Series) -> float | None:
    p = pd.to_numeric(p, errors="coerce").clip(1e-6, 1 - 1e-6)
    ok = p.notna() & won.notna()
    if not ok.any():
        return None
    y = won[ok].astype(float)
    return float(-(y * np.log(p[ok]) + (1 - y) * np.log(1 - p[ok])).mean())


def summary(ledger: pd.DataFrame, by: tuple[str, ...] = ("source", "market")) -> pd.DataFrame:
    """Per group: settled picks, picks compared with Pinnacle, mean sharp CLV, share beating Pinnacle's close,
    and (moneyline) model vs Pinnacle log loss on the same picks."""
    if ledger.empty or "sharp_clv" not in ledger.columns:
        return pd.DataFrame()
    s = ledger[ledger["status"] == "settled"]
    rows = []
    for key, g in s.groupby(list(by), dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        cmp_ = g[g["sharp_clv"].notna()]
        clv = pd.to_numeric(cmp_["sharp_clv"], errors="coerce")
        row = dict(zip(by, key))
        row.update(settled=len(g), compared=len(cmp_),
                   sharp_clv_mean=float(clv.mean()) if len(clv) else None,
                   beat_close_pct=float((clv > 0).mean()) if len(clv) else None,
                   model_logloss=None, pinnacle_logloss=None)
        if row.get("market", g["market"].iloc[0]) == "moneyline" and len(cmp_):
            won = cmp_["result"].map({"win": 1.0, "loss": 0.0})
            row["model_logloss"] = _logloss(cmp_["model_prob"], won)
            row["pinnacle_logloss"] = _logloss(cmp_["sharp_fair_prob"], won)
        rows.append(row)
    return pd.DataFrame(rows)


def verdict(sharp_summary: pd.DataFrame, min_picks: int = MIN_PICKS, clv_values=None) -> dict:
    """One plain verdict for the whole app from the CLV rule: 'no data', 'too early', 'passing' or 'failing'.
    With ``clv_values`` (each pick's CLV against Pinnacle) the text also gives the 95 % range of the average."""
    if sharp_summary is None or sharp_summary.empty or int(sharp_summary["compared"].sum()) == 0:
        return {"state": "no data", "compared": 0, "needed": min_picks, "mean": None,
                "text": "No Pinnacle closing lines yet, so the app can't tell a real edge from luck.",
                "clv_low": None, "clv_high": None}
    n = int(sharp_summary["compared"].sum())
    w = sharp_summary["compared"].astype(float)
    mean = float((sharp_summary["sharp_clv_mean"].fillna(0).astype(float) * w).sum() / w.sum())
    if n < min_picks:
        state = "too early"
        text = (f"{n} of {min_picks} picks compared with Pinnacle's close so far. Average {mean:+.1%}; "
                "too few to call yet.")
    elif mean >= 0:
        state = "passing"
        text = f"Across {n} picks the prices taken beat Pinnacle's close on average ({mean:+.1%}). That's the sign of an edge."
    else:
        state = "failing"
        text = (f"Across {n} picks the prices taken were worse than Pinnacle's close on average ({mean:+.1%}). "
                "No edge so far.")
    rng = None
    if clv_values is not None:
        from nba_edge import record_ranges as R
        rng = R.mean_range(pd.to_numeric(pd.Series(clv_values), errors="coerce").dropna())
        if rng:
            sure = ("above zero, so luck alone is unlikely" if rng[0] > 0 else "below zero" if rng[1] < 0
                    else "on both sides of zero, so luck can't be ruled out yet")
            text += f" The 95% range of the average is {rng[0]:+.1%} to {rng[1]:+.1%}, {sure}."
    return {"state": state, "compared": n, "needed": min_picks, "mean": mean, "text": text,
            "clv_low": rng[0] if rng else None, "clv_high": rng[1] if rng else None}


def fmt_pct(x) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.1%}"
