"""The model's pick for a league prediction: two-way (home / away) or three-way (home / draw / away, soccer)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _num(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if v != v else v


def pick_of(r: dict) -> tuple[str, float, str, float | None]:
    """(side, probability, label, price at prediction) for one prediction row."""
    ph = float(r["home_win_prob"])
    pd_ = _num(r.get("draw_prob"))
    if pd_ is None:
        side = "home" if ph >= 0.5 else "away"
        prob = ph if side == "home" else 1 - ph
    else:
        pa = 1 - ph - pd_
        side, prob = max((("home", ph), ("draw", pd_), ("away", pa)), key=lambda x: x[1])
    label = {"home": r.get("home_abbr"), "away": r.get("away_abbr"), "draw": "Draw"}[side]
    return side, float(prob), str(label), _num(r.get(f"ml_{side}"))


def add_pick(p: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    """Add pick_side, pick_prob and pick_label columns; ``prefix`` reads prices from ``{prefix}ml_<side>``."""
    p = p.copy()
    if p.empty:
        for c in ("pick_side", "pick_prob", "pick_label"):
            p[c] = pd.Series(dtype=object)
        return p
    ph = p["home_win_prob"].astype(float)
    pdraw = p["draw_prob"].astype(float) if "draw_prob" in p else pd.Series(np.nan, index=p.index)
    pa = np.where(pdraw.notna(), 1 - ph - pdraw.fillna(0), 1 - ph)
    two = pdraw.isna()
    side = np.where(two, np.where(ph >= 0.5, "home", "away"),
                    np.where((pdraw >= ph) & (pdraw >= pa), "draw", np.where(ph >= pa, "home", "away")))
    p["pick_side"] = side
    p["pick_prob"] = np.where(side == "home", ph, np.where(side == "draw", pdraw, pa))
    p["pick_label"] = np.where(side == "home", p["home_abbr"], np.where(side == "draw", "Draw", p["away_abbr"]))
    return p


def price_for(p: pd.DataFrame, prefix: str = "") -> pd.Series:
    """Price of the pick side from ``{prefix}ml_home / ml_draw / ml_away`` columns (NaN when missing)."""
    out = pd.Series(np.nan, index=p.index)
    for side in ("home", "draw", "away"):
        col = f"{prefix}ml_{side}" if prefix else f"ml_{side}"
        if col in p:
            out = out.where(p["pick_side"] != side, p[col])
    return out
