"""Accumulator evaluation (upgrade part 5): how saved accumulators did, and how the app's own accumulator rules
would have done on past days.

Read-only. Saved accumulators and saved mixed slips are graded with the existing ``accumulator.grade`` and
``mixed_slip.settle`` and are never changed. Every figure is hypothetical: a 1-unit stake on the combined price,
counted only where every leg had a stored price. Nothing here suggests an accumulator will win.

Tracked for each accumulator: number of legs, each leg's result (leg accuracy), combined probability, combined odds,
expected value (combined probability x combined odds - 1), the correlation adjustment (combined probability against
the plain product of the legs), the settled result, return on the hypothetical stake and the maximum drawdown of the
running profit.

The replay (``replay``) rebuilds, for each past day, the accumulator of the most likely legs, whatever they pay: legs
kicking off that day (the 1-day window), each at or above the minimum leg probability, one leg per match (the most
likely), mixing NBA and football, the strongest first. The Accumulator Builder starts with picks worth 1.25 or more
since December 2026 (docs/audit/10_MONTH_AHEAD.md has their replay). Leg probabilities are the ones the pool would
have shown before kick-off: NBA chances live-adjusted with only games settled earlier (as part 4 did), soccer
model chances as saved, goals-market estimates from the screener's pre-kick-off statistics.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from nba_edge import accumulator as A

ET = ZoneInfo("America/New_York")
SLIP_COLS = ["id", "name", "created_at", "legs", "legs_settled", "legs_won", "leg_accuracy", "avg_leg_prob", "prob",
             "independent_prob", "correlation_adjustment", "price", "ev", "status", "profit"]


def _num(x) -> float | None:
    if x is None or isinstance(x, bool):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def max_drawdown(profits) -> float:
    """Largest fall of the running profit from its highest point so far, in units (0 when it never falls)."""
    run, peak, worst = 0.0, 0.0, 0.0
    for p in profits:
        run += float(p)
        peak = max(peak, run)
        worst = max(worst, peak - run)
    return worst


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n <= 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def slip_profit(status: str, price: float | None, legs: list[dict] | None = None, stake: float = 1.0) -> float | None:
    """Profit on a hypothetical stake at the combined price: won = stake x (price - 1), lost = -stake. Only slips
    whose every leg had a stored price get one. Slips with a void leg get none (bookmakers' void rules differ and are
    not verified); pending slips get none."""
    if price is None:
        return None
    if status == "lost":
        return -stake
    if status != "won":
        return None
    if legs and any(x.get("status") == "void" for x in legs):
        return None
    return stake * (price - 1)


def evaluate_slips(graded: list[dict], stake: float = 1.0) -> pd.DataFrame:
    """One row per graded accumulator (output of ``accumulator.grade``)."""
    rows = []
    for s in graded:
        legs = s.get("legs") or []
        st = [x.get("status") for x in legs]
        won, lost = st.count("won"), st.count("lost")
        probs = [p for p in (_num(x.get("prob")) for x in legs) if p is not None]
        indep = float(np.prod(probs)) if probs else None
        prob = _num(s.get("prob"))
        price = _num(s.get("price"))
        rows.append({"id": s.get("id"), "name": s.get("name"), "created_at": s.get("created_at"), "legs": len(legs),
                     "legs_settled": won + lost, "legs_won": won,
                     "leg_accuracy": won / (won + lost) if won + lost else None,
                     "avg_leg_prob": float(np.mean(probs)) if probs else None, "prob": prob,
                     "independent_prob": indep,
                     "correlation_adjustment": prob / indep if prob is not None and indep else None,
                     "price": price, "ev": prob * price - 1 if prob is not None and price else None,
                     "status": s.get("status"), "profit": slip_profit(s.get("status"), price, legs, stake)})
    return pd.DataFrame(rows, columns=SLIP_COLS)


def summarize(df: pd.DataFrame, graded: list[dict] | None = None) -> dict:
    """Totals over evaluated accumulators: counts, leg accuracy against the legs' stated chances, the combined
    probability against how often accumulators won, hypothetical units, ROI and maximum drawdown."""
    out = {"slips": len(df), "settled": 0, "won": 0, "lost": 0, "void": 0, "pending": 0, "legs": 0,
           "legs_settled": 0, "legs_won": 0, "leg_accuracy": None, "avg_settled_leg_prob": None,
           "avg_combined_prob": None, "hit_rate": None, "hit_rate_range": None, "brier": None, "priced": 0,
           "units": None, "roi": None, "max_drawdown": None, "avg_ev": None}
    if df.empty:
        return out
    counts = df["status"].value_counts()
    for k in ("won", "lost", "void", "pending"):
        out[k] = int(counts.get(k, 0))
    out["settled"] = out["won"] + out["lost"]
    out["legs"] = int(df["legs"].sum())
    out["legs_settled"], out["legs_won"] = int(df["legs_settled"].sum()), int(df["legs_won"].sum())
    if out["legs_settled"]:
        out["leg_accuracy"] = out["legs_won"] / out["legs_settled"]
    if graded:
        lp = [_num(x.get("prob")) for s in graded for x in s.get("legs") or [] if x.get("status") in ("won", "lost")]
        lp = [p for p in lp if p is not None]
        out["avg_settled_leg_prob"] = float(np.mean(lp)) if lp else None
    s = df[df["status"].isin(["won", "lost"]) & df["prob"].notna()]
    if len(s):
        y = (s["status"] == "won").to_numpy(float)
        p = s["prob"].to_numpy(float)
        out["avg_combined_prob"], out["hit_rate"] = float(p.mean()), float(y.mean())
        out["hit_rate_range"] = wilson(int(y.sum()), len(y))
        out["brier"] = float(np.mean((p - y) ** 2))
    pr = df[df["profit"].notna()].sort_values("created_at")
    out["priced"] = len(pr)
    if len(pr):
        out["units"] = float(pr["profit"].sum())
        out["roi"] = out["units"] / len(pr)
        out["max_drawdown"] = max_drawdown(pr["profit"])
        ev = pr["ev"].dropna()
        out["avg_ev"] = float(ev.mean()) if len(ev) else None
    return out


def saved_accumulators(slips: list[dict] | None = None, db_path: Path | None = None,
                       include_removed: bool = False) -> tuple[pd.DataFrame, dict]:
    """Evaluate saved accumulators (default: the ones in storage, without those the user removed). Read-only."""
    if slips is None:
        slips = A.load_slips(include_deleted=include_removed)
    elif not include_removed:
        slips = [s for s in slips if not s.get("deleted")]
    graded = A.grade(slips, db_path)
    df = evaluate_slips(graded)
    return df, summarize(df, graded)


def saved_mixed_slips(records: list[dict], db_path: Path | None = None) -> tuple[pd.DataFrame, dict]:
    """Evaluate saved mixed SportyBet slips: the combined SportyBet odds the user typed are the price, and the stake
    and return are the user's own when entered (``mixed_slip.settle``). Removed slips are left out."""
    from nba_edge import mixed_slip as M
    live = [r for r in records if not r.get("removed_at")]
    settled = M.settle(live, db_path)
    rows = []
    for s in settled:
        legs = s.get("legs") or []
        st = [x.get("status") for x in legs]
        won, lost = st.count("won"), st.count("lost")
        probs = [p for p in (_num(x.get("model_prob")) for x in legs) if p is not None]
        prob = _num(s.get("model_prob"))
        price = _num(s.get("sportybet_odds"))
        rows.append({"id": s.get("id"), "name": s.get("booking_code"), "created_at": s.get("created_at"),
                     "legs": len(legs), "legs_settled": won + lost, "legs_won": won,
                     "leg_accuracy": won / (won + lost) if won + lost else None,
                     "avg_leg_prob": float(np.mean(probs)) if probs else None, "prob": prob,
                     "independent_prob": float(np.prod(probs)) if probs else None, "correlation_adjustment": 1.0,
                     "price": price, "ev": prob * price - 1 if prob is not None and price else None,
                     "status": s.get("status"), "profit": slip_profit(s.get("status"), price, legs)})
    df = pd.DataFrame(rows, columns=SLIP_COLS)
    graded = [{**s, "legs": [{**x, "prob": x.get("model_prob")} for x in s.get("legs") or []]} for s in settled]
    return df, summarize(df, graded)


# ---------------------------------------------------------------- replay of the app's rules on past days
HIST_COLS = [*A.COLS, "status", "day"]


def _graded_legs(legs: pd.DataFrame, db_path) -> pd.DataFrame:
    """Each leg's result through ``accumulator.grade`` (one single-leg slip each, so grading is the app's own)."""
    if legs.empty:
        return legs.assign(status=pd.Series(dtype=object))
    recs = [{"id": k, "legs": [{"key": k, "side": s}]} for k, s in zip(legs["key"], legs["side"])]
    st = {g["id"]: g["legs"][0]["status"] for g in A.grade(recs, db_path)}
    return legs.assign(status=legs["key"].map(st))


def history_legs(db_path: Path | None = None, since=None, until=None, goals_df: pd.DataFrame | None = None,
                 sports=("NBA", "Soccer")) -> pd.DataFrame:
    """Settled legs as the pool would have offered them before kick-off, graded. NBA: the model's pick with the
    walk-forward live-adjusted chance and the best decision-time moneyline price; soccer: result and double
    chance from the saved prediction (DraftKings prices on home / draw / away), goals markets from the screener
    (price on Over 2.5 / Under 3.5 at the posted line, as the pool)."""
    since = pd.Timestamp(since or "2026-11-15", tz="UTC")
    until = pd.Timestamp(until, tz="UTC") if until is not None else pd.Timestamp(datetime.now(UTC))
    parts = []
    if "NBA" in sports:
        parts.append(_nba_history(db_path, since, until))
    if "Soccer" in sports:
        parts.append(_soccer_model_history(db_path, since, until))
        parts.append(_goals_history(db_path, since, until, goals_df))
    parts = [p for p in parts if p is not None and not p.empty]
    if not parts:
        return pd.DataFrame(columns=HIST_COLS)
    legs = pd.concat(parts, ignore_index=True)
    legs["price"] = pd.to_numeric(legs["price"], errors="coerce")
    legs = _graded_legs(legs, db_path)
    legs = legs[legs["status"].isin(["won", "lost", "void"])].copy()
    legs["day"] = pd.to_datetime(legs["t"], utc=True).dt.tz_convert(ET).dt.date
    return legs[HIST_COLS].reset_index(drop=True)


def _nba_history(db_path, since, until) -> pd.DataFrame | None:
    from nba_edge.market_intel import engine as E
    from nba_edge.teams import full_name
    try:
        preds = E.load_nba_predictions(db_path)
    except Exception:  # noqa: BLE001
        return None
    if preds.empty:
        return None
    preds["t"] = pd.to_datetime(preds["tipoff_utc"], utc=True, errors="coerce")
    preds["c"] = pd.to_datetime(preds["created_at"], utc=True, errors="coerce")
    preds = preds[(preds["c"] < preds["t"]) & preds["actual_home_pts"].notna()]
    preds = preds.sort_values("prediction_id").drop_duplicates("game_id", keep="last")   # last before tip-off
    preds = preds[(preds["t"] >= since) & (preds["t"] < until)]
    if preds.empty:
        return None
    adj = E.nba_adjusted_probs(preds, db_path)
    try:
        cands = E.nba_candidates(preds, db_path, "decision", p_adj=adj)
    except Exception:  # noqa: BLE001 - prices are optional
        cands = []
    best: dict = {}
    for c in cands:
        if c["market"] == "moneyline" and c.get("odds"):
            k = (c["game_id"], c["selection"])
            best[k] = max(best.get(k, 0.0), float(c["odds"]))
    rows = []
    for r in preds.to_dict(orient="records"):
        ph = adj.get(int(r["prediction_id"]))
        if ph is None or (isinstance(ph, float) and math.isnan(ph)):
            continue
        home = ph >= 0.5
        side = "home" if home else "away"
        team = r["home_team"] if home else r["away_team"]
        rows.append({"key": f"nba:{r['game_id']}:pick", "match_key": f"nba:{r['game_id']}", "sport": "NBA",
                     "competition": "NBA", "match": f"{full_name(r['away_team'])} @ {full_name(r['home_team'])}",
                     "t": r["t"], "market": f"{full_name(team)} to win", "side": side,
                     "prob": float(ph if home else 1 - ph), "price": best.get((r["game_id"], side), np.nan),
                     "source": "model"})
    return pd.DataFrame(rows, columns=A.COLS)


def _soccer_model_history(db_path, since, until) -> pd.DataFrame | None:
    from nba_edge.db import read_sql
    from nba_edge.leagues import LEAGUES
    try:
        p = read_sql("SELECT * FROM league_predictions WHERE draw_prob IS NOT NULL ORDER BY prediction_id",
                     path=db_path)
    except Exception:  # noqa: BLE001
        return None
    if p.empty:
        return None
    p["t"] = pd.to_datetime(p["tipoff_utc"], utc=True, errors="coerce")
    p["c"] = pd.to_datetime(p["created_at"], utc=True, errors="coerce")
    p = p[(p["c"] < p["t"]) & (p["t"] >= since) & (p["t"] < until)]
    p = p.drop_duplicates(["league", "game_id"], keep="last")
    rows = []
    for r in p.to_dict(orient="records"):
        mk = f"{r['league']}:{r['game_id']}"
        h, a = r.get("home_name") or r["home_abbr"], r.get("away_name") or r["away_abbr"]
        ph, d = float(r["home_win_prob"]), float(r["draw_prob"])
        pa = 1 - ph - d
        for k, label, prob, price in (("home", f"{h} to win", ph, r.get("ml_home")), ("draw", "Draw", d, r.get("ml_draw")),
                                      ("away", f"{a} to win", pa, r.get("ml_away")),
                                      ("dc1x", f"{h} or draw (1X)", ph + d, np.nan), ("dc12", "No draw (12)", ph + pa, np.nan),
                                      ("dcx2", f"{a} or draw (X2)", d + pa, np.nan)):
            rows.append({"key": f"{mk}:{k}", "match_key": mk, "sport": "Soccer",
                         "competition": LEAGUES.get(r["league"], {}).get("label", r["league"]),
                         "match": f"{h} vs {a}", "t": r["t"], "market": label, "side": k, "prob": prob,
                         "price": price, "source": "model"})
    return pd.DataFrame(rows, columns=A.COLS)


def _goals_history(db_path, since, until, goals_df) -> pd.DataFrame | None:
    from nba_edge.leagues import LEAGUES
    from nba_edge.leagues.goals import EXTRA, MARKETS
    if goals_df is None:
        from nba_edge.leagues.goals import screen
        goals_df = screen(db_path=db_path)
    if goals_df is None or goals_df.empty:
        return None
    s = goals_df[goals_df["status"].isin(["final", "final_et"]) & (goals_df["t"] >= since) & (goals_df["t"] < until)]
    rows = []
    for r in s.to_dict(orient="records"):
        for m, label in {**MARKETS, **EXTRA}.items():
            p = r.get(f"p_{m}")
            if p is None or pd.isna(p) or m.startswith("dc"):
                continue
            price = np.nan
            if m == "o25" and r.get("total_line") == 2.5:
                price = r.get("total_over")
            elif m == "u35" and r.get("total_line") == 3.5:
                price = r.get("total_under")
            rows.append({"key": f"{r['league']}:{r['game_id']}:{m}", "match_key": f"{r['league']}:{r['game_id']}",
                         "sport": "Soccer", "competition": LEAGUES[r["league"]]["label"],
                         "match": f"{r['home_name']} vs {r['away_name']}", "t": r["t"], "market": label, "side": m,
                         "prob": float(p), "price": price, "source": "goals screener"})
    return pd.DataFrame(rows, columns=A.COLS)


def build_day(day_legs: pd.DataFrame, n_legs: int, min_prob: float, mixed: bool = False,
              priced_only: bool = False) -> pd.DataFrame | None:
    """The accumulator of the most likely legs for one day: legs at or above ``min_prob``, one leg per
    match (the most likely), the ``n_legs`` most likely. ``mixed``: at least one NBA and one football leg (the
    strongest of each first). ``priced_only``: only legs with a recorded price, so a return can be worked out.
    None when the day has too few legs."""
    v = day_legs[day_legs["prob"] >= min_prob]
    if priced_only:
        v = v[v["price"].notna()]
    if v.empty:
        return None
    v = v.sort_values(["prob", "t", "key"], ascending=[False, True, True]).drop_duplicates("match_key")
    if mixed:
        nba, fb = v[v["sport"] == "NBA"], v[v["sport"] == "Soccer"]
        if nba.empty or fb.empty or n_legs < 2:
            return None
        first = pd.concat([nba.head(1), fb.head(1)])
        rest = v[~v["key"].isin(first["key"])]
        v = pd.concat([first, rest]).head(n_legs)
    else:
        v = v.head(n_legs)
    return v if len(v) == n_legs else None


def replay(legs: pd.DataFrame, n_legs: int, min_prob: float, mixed: bool = False, stake: float = 1.0,
           priced_only: bool = False, cal_rows: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per day: the day's accumulator as the builder would offer it, its result and hypothetical profit.
    With ``cal_rows`` (``acc_quality.calibration_rows``) each slip also gets ``record_prob``: the combined chance
    with every leg adjusted to how often legs like it had won before that day."""
    from nba_edge import acc_quality as Q
    rows = []
    for day, g in legs.groupby("day", sort=True):
        acc = build_day(g, n_legs, min_prob, mixed, priced_only)
        if acc is None:
            continue
        st = acc["status"].tolist()
        status = "lost" if "lost" in st else "void" if all(x == "void" for x in st) else "won"
        prob = float(np.prod(acc["prob"]))
        priced = acc["price"].notna().all()
        price = float(np.prod(acc["price"])) if priced else None
        won, lost = st.count("won"), st.count("lost")
        rows.append({"id": str(day), "name": f"{n_legs}-leg {day}", "created_at": str(day), "legs": n_legs,
                     "legs_settled": won + lost, "legs_won": won,
                     "leg_accuracy": won / (won + lost) if won + lost else None,
                     "avg_leg_prob": float(acc["prob"].mean()), "prob": prob, "independent_prob": prob,
                     "correlation_adjustment": 1.0, "price": price, "ev": prob * price - 1 if price else None,
                     "status": status,
                     "profit": slip_profit(status, price, [{"status": x} for x in st], stake),
                     "sports": ",".join(sorted(acc["sport"].unique())),
                     "record_prob": _record_prob(acc, cal_rows, str(day), Q) if cal_rows is not None else None})
    return pd.DataFrame(rows, columns=[*SLIP_COLS, "sports", "record_prob"])


_TABLES: dict = {}


def _record_prob(acc: pd.DataFrame, cal_rows: pd.DataFrame, day: str, Q) -> float:
    """Combined chance with each leg record-adjusted, using only results settled before ``day``."""
    k = (id(cal_rows), day)
    if k not in _TABLES:
        _TABLES.clear() if len(_TABLES) > 400 else None
        _TABLES[k] = Q.calibration_table(cal_rows[cal_rows["game_date"].astype(str) < day])
    t = _TABLES[k]
    out = 1.0
    for r in acc.to_dict("records"):
        p, _ = Q.record_adjusted(r, t)
        out *= p if p is not None else float(r["prob"])
    return out


def replay_table(legs: pd.DataFrame, n_list=(2, 3, 4, 5), thresholds=(0.70, 0.80), mixed_options=(False, True),
                 priced_only: bool = False, cal_rows: pd.DataFrame | None = None) -> pd.DataFrame:
    """Summaries of ``replay`` over leg counts, minimum leg probabilities and the mixed rule. With ``cal_rows`` it
    also scores the stated and the record-adjusted combined chance (Brier score over settled slips)."""
    out = []
    for mixed in mixed_options:
        for thr in thresholds:
            for n in n_list:
                df = replay(legs, n, thr, mixed, priced_only=priced_only, cal_rows=cal_rows)
                s = summarize(df)
                leg_p = float(df["avg_leg_prob"].mean()) if len(df) else None
                row = {"rule": ("NBA + football (one of each first)" if mixed else "strongest legs")
                       + (", priced legs only" if priced_only else ""),
                       "min_leg_prob": thr, **s, "legs_per_slip": n, "avg_leg_prob": leg_p}
                st = df[df["status"].isin(["won", "lost"])] if len(df) else df
                if cal_rows is not None and len(st):
                    y = (st["status"] == "won").astype(float)
                    row["brier_stated"] = float(((st["prob"] - y) ** 2).mean())
                    row["avg_record_prob"] = float(st["record_prob"].mean())
                    row["brier_record"] = float(((st["record_prob"] - y) ** 2).mean())
                out.append(row)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- does the same-match adjustment help?
def same_match_pairs(legs: pd.DataFrame, min_prob: float = 0.70, grid_fn=None, db_path: Path | None = None) -> pd.DataFrame:
    """Every pair of linkable full-time football legs from one settled match, both at or above ``min_prob``: the
    plain product of their chances, the score-model-linked chance (``linked_legs.linked_prob``, as the builder
    combines them) and whether both won. Void legs are left out."""
    from nba_edge import linked_legs as L
    grid_fn = grid_fn or L.GridSource(db_path)
    s = legs[(legs["sport"] == "Soccer") & (legs["prob"] >= min_prob) & legs["status"].isin(["won", "lost"])
             & legs["side"].isin(L.LINKABLE)]
    rows = []
    for mk, g in s.groupby("match_key"):
        if len(g) < 2:
            continue
        try:
            grid = grid_fn(mk)
        except Exception:  # noqa: BLE001
            grid = None
        if grid is None:
            continue
        recs = g.to_dict(orient="records")
        for i in range(len(recs)):
            for j in range(i + 1, len(recs)):
                a, b = recs[i], recs[j]
                if a["side"] == b["side"]:
                    continue
                indep = a["prob"] * b["prob"]
                linked = L.linked_prob([a["prob"], b["prob"]], [a["side"], b["side"]], grid)
                rows.append({"match_key": mk, "day": a["day"], "a": a["side"], "b": b["side"], "independent": indep,
                             "linked": linked, "y": float(a["status"] == "won" and b["status"] == "won")})
    return pd.DataFrame(rows, columns=["match_key", "day", "a", "b", "independent", "linked", "y"])


def pair_scores(pairs: pd.DataFrame) -> dict:
    """Brier score and log loss of the plain product and of the linked chance on the same pairs (lower is better),
    with a 95% bootstrap range of the Brier difference resampled by match (pairs from one match move together)."""
    if pairs.empty:
        return {"pairs": 0, "matches": 0}
    y = pairs["y"].to_numpy(float)

    def ll(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
    pi, pl = pairs["independent"].to_numpy(float), pairs["linked"].to_numpy(float)
    out = {"pairs": len(pairs), "matches": int(pairs["match_key"].nunique()), "both_won": float(y.mean()),
           "avg_independent": float(pi.mean()), "avg_linked": float(pl.mean()),
           "brier_independent": float(np.mean((pi - y) ** 2)), "brier_linked": float(np.mean((pl - y) ** 2)),
           "logloss_independent": ll(pi), "logloss_linked": ll(pl)}
    rng = np.random.default_rng(5)
    groups = [g.index.to_numpy() for _, g in pairs.groupby("match_key")]
    diffs = []
    for _ in range(1000):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        yy, a, b = y[idx], pi[idx], pl[idx]
        diffs.append(np.mean((b - yy) ** 2) - np.mean((a - yy) ** 2))
    out["brier_diff_range"] = (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)))
    return out
