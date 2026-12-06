"""Performance intelligence: one read-only analytics service for the Personal and Pro experiences.

Sources (never written here):
  market_settlements  immutable outcomes per prediction x market (Phase 2), via ``live_performance.records``:
                      one row per game, market and model version (that model's earliest prediction).
  predictions         pre-game context stored with each prediction: the Elo win probability and the projected
                      total (both known before tip-off).
  fixtures/team_games the schedule (rest days, back-to-backs): a schedule is public before the game.

Rules
  * One market and one model version at a time: markets are never pooled into an overall accuracy.
  * Every statistic carries its sample size; a statistic without data is None (shown as "-"), never 0.
  * Splits use only information available at prediction time, except where a split is explicitly labelled
    "final total" (a description of where errors happened, not a pre-game signal).
  * Descriptive only: a difference between groups is not evidence of a cause.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge import live_performance as LP
from nba_edge.db import read_sql

MARKETS = LP.MARKETS
MARKET_LABELS = LP.MARKET_LABELS
MIN_TEAM_SAMPLE = 20          # below this a team is listed but never ranked
STRENGTH_BANDS = [(0.0, 0.40, "Underdog (Elo < 40%)"), (0.40, 0.60, "Even (Elo 40–60%)"),
                  (0.60, 1.01, "Favourite (Elo > 60%)")]
TOTAL_BANDS = [(-np.inf, 220.0, "Low (< 220)"), (220.0, 235.0, "Medium (220–235)"), (235.0, np.inf, "High (> 235)")]


# ------------------------------------------------------------------ loading and filters

@dataclass(frozen=True)
class Filters:
    start: date | None = None
    end: date | None = None
    markets: tuple[str, ...] = ()
    models: tuple[str, ...] = ()


def records(db_path: Path | None = None) -> pd.DataFrame:
    """Settled records (one per game, market, model version)."""
    return LP.records(db_path)


def apply_filters(rec: pd.DataFrame, f: Filters) -> pd.DataFrame:
    if rec.empty:
        return rec
    d = rec
    if f.start is not None:
        d = d[d["game_date"].dt.date >= f.start]
    if f.end is not None:
        d = d[d["game_date"].dt.date <= f.end]
    if f.markets:
        d = d[d["market"].isin(f.markets)]
    if f.models:
        d = d[d["model_version"].isin(f.models)]
    return d.reset_index(drop=True)


def model_versions(rec: pd.DataFrame, market: str | None = None) -> list[str]:
    if rec.empty:
        return []
    d = rec if market is None else rec[rec["market"] == market]
    return sorted(d["model_version"].unique())


# ------------------------------------------------------------------ formatting

def with_n(value, n, kind: str = "pct") -> str:
    """'61.2% (n=152)'; '-' when there is no value (missing data is never shown as zero)."""
    if value is None or (isinstance(value, float) and np.isnan(value)) or not n:
        return f"– (n={int(n or 0)})"
    txt = {"pct": f"{value:.1%}", "signed_pct": f"{value:+.1%}", "pts": f"{value:.1f}", "signed_pts": f"{value:+.1f}",
           "units": f"{value:+.2f}u", "num": f"{value:.3f}"}[kind]
    return f"{txt} (n={int(n)})"


# ------------------------------------------------------------------ overview and model intelligence

def overview(rec: pd.DataFrame) -> pd.DataFrame:
    """One row per (market, model version) with every statistic next to its own sample size."""
    cols = ["market", "model_version", "settled", "wins", "losses", "pushes", "accuracy", "accuracy_n", "brier",
            "log_loss", "ece", "prob_n", "mae", "rmse", "bias", "error_n", "bets", "units", "roi", "clv_mean",
            "clv_n", "max_drawdown"]
    if rec.empty:
        return pd.DataFrame(columns=cols)
    out = []
    for (market, mv), _ in rec.groupby(["market", "model_version"], sort=True):
        r = LP.market_report(rec, market, mv)
        b = r["betting"]
        out.append({**{k: r.get(k) for k in cols if k in r}, "accuracy_n": r["wins"] + r["losses"],
                    "error_n": r.get("error_n", 0), "bets": b["bets"], "units": b["units"], "roi": b["roi"],
                    "clv_mean": b["clv_mean"], "clv_n": b["clv_n"], "max_drawdown": b["max_drawdown"]})
    t = pd.DataFrame(out).reindex(columns=cols)
    order = {m: i for i, m in enumerate(MARKETS)}
    return t.sort_values(["market", "model_version"], key=lambda s: s.map(order) if s.name == "market" else s) \
        .reset_index(drop=True)


def market_detail(rec: pd.DataFrame, market: str, model_version: str) -> dict:
    """Everything for one market and one model version (``live_performance.market_report`` plus calibration
    and forecast-error analysis)."""
    r = LP.market_report(rec, market, model_version)
    r["calibration"] = LP.calibration(rec, market, model_version)
    r["errors"] = LP.error_analysis(rec, market, model_version)
    return r


def compare_versions(rec: pd.DataFrame, market: str) -> pd.DataFrame:
    """Every model version that has settled records in ``market``, side by side (history only: the active
    champion is not changed by anything here)."""
    o = overview(rec[rec["market"] == market]) if len(rec) else overview(rec)
    if len(o):
        first = rec[rec["market"] == market].groupby("model_version")["game_date"].agg(["min", "max"])
        o["first_game"] = o["model_version"].map(first["min"]).dt.date
        o["last_game"] = o["model_version"].map(first["max"]).dt.date
    return o


def coverage(db_path: Path | None = None, now=None) -> dict:
    """Settlement coverage by game: predicted, settled, void, pending (with reasons)."""
    from nba_edge.market_settlement import load_settlements
    c = LP.coverage(db_path, now)
    s = load_settlements(db_path)
    preds = read_sql("""SELECT game_id FROM predictions WHERE game_id IS NOT NULL
                        UNION SELECT game_id FROM market_predictions""", path=db_path)["game_id"]
    settled = set(s.loc[s["status"] == "settled", "game_id"]) if len(s) else set()
    void = set(s.loc[s["status"] == "void", "game_id"]) - settled if len(s) else set()
    pending = int(sum(c["pending_games_by_reason"].values()))
    n = int(preds.nunique())
    return {"predicted_games": n, "settled_games": len(settled), "void_games": len(void),
            "pending_games": pending, "awaiting_settlement": c["final_games_not_yet_settled"],
            "pending_by_reason": c["pending_games_by_reason"],
            "coverage": (len(settled) / (n - len(void) - pending)) if n - len(void) - pending > 0 else None}


# ------------------------------------------------------------------ game context (pre-game information only)

def game_context(db_path: Path | None = None, game_ids=None) -> pd.DataFrame:
    """Per game: teams, rest days / back-to-back per side (from the schedule), the pre-game Elo home win
    probability and projected total stored with the game's earliest prediction."""
    fx = read_sql("""SELECT game_id, game_date, home_team_id, away_team_id, home_team, away_team FROM fixtures""",
                  path=db_path)
    pr = read_sql("""SELECT game_id, game_date, home_team_id, away_team_id, home_team, away_team, elo_home_prob,
                            pred_total, prediction_id FROM predictions WHERE game_id IS NOT NULL
                     ORDER BY prediction_id""", path=db_path).drop_duplicates("game_id")
    base = pd.concat([fx, pr[fx.columns]]).drop_duplicates("game_id")       # fixtures first (official schedule)
    if game_ids is not None:
        base = base[base["game_id"].isin(set(game_ids))]
    ctx = base.merge(pr[["game_id", "elo_home_prob", "pred_total"]], on="game_id", how="left")
    ctx = ctx.rename(columns={"pred_total": "projected_total"})
    ctx["game_date"] = pd.to_datetime(ctx["game_date"])
    # schedule: every known game date per team (fixtures + imported results), previous game strictly before
    tg = read_sql("SELECT team_id, game_date FROM team_games", path=db_path)
    sched = pd.concat([fx[["home_team_id", "game_date"]].rename(columns={"home_team_id": "team_id"}),
                       fx[["away_team_id", "game_date"]].rename(columns={"away_team_id": "team_id"}), tg])
    sched["game_date"] = pd.to_datetime(sched["game_date"]).dt.normalize()
    by_team = {t: np.sort(g["game_date"].unique()) for t, g in sched.dropna().groupby("team_id")}
    for side in ("home", "away"):
        rest = []
        for tid, d in zip(ctx[f"{side}_team_id"], ctx["game_date"].dt.normalize()):
            dates = by_team.get(tid)
            prev = dates[dates < np.datetime64(d)] if dates is not None and pd.notna(d) else []
            gap = (d - pd.Timestamp(prev[-1])).days if len(prev) else None
            rest.append(gap if gap is not None and gap <= 30 else None)        # off-season gaps: unknown
        ctx[f"{side}_rest"] = rest
        ctx[f"{side}_b2b"] = [None if r is None else r == 1 for r in rest]
    return ctx.reset_index(drop=True)


def _band(v, bands) -> str | None:
    if v is None or pd.isna(v):
        return None
    for lo, hi, label in bands:
        if lo <= v < hi:
            return label
    return None


def _won(result: pd.Series) -> pd.Series:
    return result.map({"win": 1.0, "loss": 0.0})          # push / no line -> NaN (not graded)


def _stats(d: pd.DataFrame, market: str) -> dict:
    """n, graded, accuracy and (spread/total) MAE and bias of one group. None when there is no data."""
    won = _won(d["result"]).dropna()
    out = {"n": int(len(d)), "graded": int(len(won)), "accuracy": float(won.mean()) if len(won) else None}
    if market in ("spread", "total"):
        e = d["team_error"].dropna() if "team_error" in d else (d["predicted_value"] - d["actual_value"]).dropna()
        out.update(error_n=int(len(e)), mae=float(e.abs().mean()) if len(e) else None,
                   bias=float(e.mean()) if len(e) else None)
    return out


def _one(rec: pd.DataFrame, market: str, model_version: str) -> pd.DataFrame:
    return rec[(rec["market"] == market) & (rec["model_version"] == model_version)]


def situations(rec: pd.DataFrame, ctx: pd.DataFrame, market: str, model_version: str, by: str) -> pd.DataFrame:
    """Game-level splits for one market and model version (each game counted once).

    by: 'pick'      side the model picked (home/away, over/under)
        'rest'      back-to-back situation from the schedule
        'strength'  pre-game Elo home win probability band
        'projected' projected total band (known before tip-off)
        'final'     final total band (known only after the game: descriptive)"""
    d = _one(rec, market, model_version).merge(ctx, on="game_id", how="left", suffixes=("", "_ctx"))
    if d.empty:
        return pd.DataFrame(columns=["group", "n", "graded", "accuracy", "error_n", "mae", "bias"])
    if by == "pick":
        g = d["selection"].fillna("no line")
    elif by == "rest":
        def rest(h, a):
            if h is None or a is None or pd.isna(h) or pd.isna(a):
                return "Unknown schedule"
            return {(True, True): "Both on back-to-back", (True, False): "Home on back-to-back",
                    (False, True): "Away on back-to-back", (False, False): "Neither on back-to-back"}[(bool(h), bool(a))]
        g = pd.Series([rest(h, a) for h, a in zip(d["home_b2b"], d["away_b2b"])], index=d.index)
    elif by == "strength":
        g = d["elo_home_prob"].map(lambda p: _band(p, STRENGTH_BANDS)).map(
            lambda s: f"Home: {s}" if s else "No Elo recorded")
    elif by == "projected":
        g = d["projected_total"].map(lambda v: _band(v, TOTAL_BANDS)).fillna("No projection")
    elif by == "final":
        g = (d["home_pts"] + d["away_pts"]).map(lambda v: _band(v, TOTAL_BANDS)).fillna("No result")
    else:
        raise ValueError(by)
    rows = [{"group": k, **_stats(x, market)} for k, x in d.groupby(g, sort=True)]
    return pd.DataFrame(rows).reindex(columns=["group", "n", "graded", "accuracy", "error_n", "mae", "bias"])


def team_rows(rec: pd.DataFrame, ctx: pd.DataFrame, market: str, model_version: str) -> pd.DataFrame:
    """Each settled game twice, once from each team's side. ``team_error`` is signed from that team's view for
    spreads (positive = the model rated the team too high) and the plain total error for totals."""
    d = _one(rec, market, model_version).merge(ctx, on="game_id", how="left", suffixes=("", "_ctx"))
    if d.empty:
        return pd.DataFrame()
    err = d["predicted_value"] - d["actual_value"]
    parts = []
    for side, other in (("home", "away"), ("away", "home")):
        sign = 1 if side == "home" else -1
        elo = d["elo_home_prob"] if side == "home" else 1 - d["elo_home_prob"]
        parts.append(pd.DataFrame({
            "game_id": d["game_id"], "game_date": d["game_date"], "team": d[f"{side}_team"],
            "opponent": d[f"{other}_team"], "venue": "Home" if side == "home" else "Away",
            "b2b": d[f"{side}_b2b"], "team_elo_prob": elo,
            "result": d["result"], "selection": d["selection"],
            "predicted_value": d["predicted_value"], "actual_value": d["actual_value"],
            "team_error": err * sign if market == "spread" else (err if market == "total" else np.nan)}))
    return pd.concat(parts, ignore_index=True)


def team_table(trows: pd.DataFrame, market: str, min_n: int = MIN_TEAM_SAMPLE) -> pd.DataFrame:
    """Per team: games, accuracy and error with sample sizes. Only teams with at least ``min_n`` games are
    ranked (by MAE for spread/total, by accuracy for moneyline); smaller samples are listed unranked."""
    cols = ["team", "n", "graded", "accuracy", "error_n", "mae", "bias", "sample_ok", "rank"]
    if trows.empty:
        return pd.DataFrame(columns=cols)
    t = pd.DataFrame([{"team": k, **_stats(g, market)} for k, g in trows.groupby("team")])
    t["sample_ok"] = t["n"] >= min_n
    key = "mae" if market in ("spread", "total") else "accuracy"
    ok = t[t["sample_ok"] & t[key].notna()]
    ranks = ok[key].rank(ascending=(key == "mae"), method="min")
    t["rank"] = ranks.reindex(t.index)
    return t.sort_values(["rank", "team"], na_position="last").reindex(columns=cols).reset_index(drop=True)


def team_splits(trows: pd.DataFrame, team: str, market: str) -> pd.DataFrame:
    """One team: home vs away, back-to-back vs rested, by opponent strength (pre-game Elo)."""
    d = trows[trows["team"] == team]
    out = []
    if d.empty:
        return pd.DataFrame(columns=["split", "group", "n", "graded", "accuracy", "error_n", "mae", "bias"])
    for split, g in (("Venue", d["venue"]),
                     ("Schedule", d["b2b"].map(lambda b: "Unknown" if b is None or pd.isna(b) else
                                               ("Back-to-back" if b else "Rested"))),
                     ("Pre-game Elo", d["team_elo_prob"].map(lambda p: _band(p, STRENGTH_BANDS) or "No Elo"))):
        for k, x in d.groupby(g, sort=True):
            out.append({"split": split, "group": k, **_stats(x, market)})
    return pd.DataFrame(out).reindex(columns=["split", "group", "n", "graded", "accuracy", "error_n", "mae", "bias"])


def matchups(trows: pd.DataFrame, market: str, min_n: int = 1) -> pd.DataFrame:
    """Per pairing of teams (each game once): games, accuracy, error."""
    if trows.empty:
        return pd.DataFrame(columns=["matchup", "n", "graded", "accuracy", "error_n", "mae", "bias"])
    d = trows[trows["venue"] == "Home"].copy()
    d["matchup"] = [" vs ".join(sorted((a, b))) for a, b in zip(d["team"], d["opponent"])]
    if market == "spread":                      # undirected pairing: absolute error only, no team-signed bias
        d["team_error"] = d["predicted_value"] - d["actual_value"]
    t = pd.DataFrame([{"matchup": k, **_stats(g, market)} for k, g in d.groupby("matchup")])
    if "bias" in t and market == "spread":
        t["bias"] = None
    return t[t["n"] >= min_n].sort_values(["n", "matchup"], ascending=[False, True]).reset_index(drop=True)


# ------------------------------------------------------------------ public record (Pro)

def public_record(rec: pd.DataFrame, champions: dict) -> pd.DataFrame:
    """The active model per market only: what a customer sees as the track record."""
    rows = []
    for market in MARKETS:
        mv = champions.get(market, {}).get("version")
        d = _one(rec, market, mv) if len(rec) and mv else rec.iloc[0:0]
        r = LP.market_report(d, market, mv) if len(d) else None
        b = r["betting"] if r else {}
        rows.append({"market": market, "model_version": mv, "settled": r["settled"] if r else 0,
                     "record": f"{r['wins']}-{r['losses']}-{r['pushes']}" if r else "–",
                     "accuracy": r["accuracy"] if r else None, "accuracy_n": (r["wins"] + r["losses"]) if r else 0,
                     "brier": r["brier"] if r else None, "prob_n": r["prob_n"] if r else 0,
                     "mae": r.get("mae") if r else None, "error_n": r.get("error_n", 0) if r else 0,
                     "roi": b.get("roi"), "bets": b.get("bets", 0),
                     "first_game": d["game_date"].min().date() if len(d) else None,
                     "last_game": d["game_date"].max().date() if len(d) else None})
    return pd.DataFrame(rows)
