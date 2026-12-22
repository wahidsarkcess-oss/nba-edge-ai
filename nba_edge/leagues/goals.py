"""Soccer goals-market screener (pre-match): Over 1.5, Over 2.5, Under 3.5, BTTS and first-half Over 0.5.

Every fixture is screened the same way, from data that existed before kick-off:

* six indicators over each team's last 10 finished matches in the competition (at least 6 needed):
  home team scoring rate >= 1.3, away team scoring rate >= 1.0, combined average goals >= 2.5,
  Over 1.5 frequency >= 75%, Over 2.5 frequency >= 55%, BTTS frequency >= 55% (frequencies pooled over both
  teams' matches);
* estimated probability = the competition's rate over the previous 365 days + a small adjustment for the number
  of indicators passed (``LIFTS``).

Why this estimate (validation on 33,000 matches in 28 competitions, 2026-12-03): out of sample, the league's
recent rate was more accurate (Brier score) than the team-rating model's per-match probabilities, than the teams'
raw last-10 frequencies and than any blend of them. Matches passing all six indicators still went over 2-3
points more often than their league rate in the 2025-27 test seasons (3,042 matches); lower scores showed no
consistent effect. ``LIFTS`` are those adjustments, learned on seasons up to 2024-25. The first-half rate comes
from stored half-time scores, shrunk toward a goals-based Poisson approximation, and gets no adjustment.

Screening thresholds are filters, not guarantees; nothing here is betting advice.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge import sportybet_names as N
from nba_edge.db import read_sql
from nba_edge.leagues import LEAGUES

MARKETS = {"o15": "Over 1.5", "o25": "Over 2.5", "u35": "Under 3.5", "btts": "Both Teams to Score",
           "h1o05": "First-half Over 0.5"}
INDICATORS = [  # (column, label, threshold, kind)
    ("home_rate", "Home team scoring rate", 1.3, "goals"),
    ("away_rate", "Away team scoring rate", 1.0, "goals"),
    ("combined", "Combined average goals", 2.5, "goals"),
    ("o15_freq", "Over 1.5 frequency", 0.75, "pct"),
    ("o25_freq", "Over 2.5 frequency", 0.55, "pct"),
    ("btts_freq", "BTTS frequency", 0.55, "pct"),
]
FORM_N, MIN_FORM = 10, 6
TOP_N, TOP_MIN_PASSES = 10, 5   # Top 10: ten fixtures passing at least 5 of 6 screens
# probability adjustment by indicators passed (0-6), learned on seasons <= 2024-25 (see module docstring)
LIFTS = {
    "o15": {0: -0.021, 1: -0.006, 2: -0.011, 3: -0.004, 4: 0.007, 5: 0.006, 6: 0.035},
    "o25": {0: -0.017, 1: -0.021, 2: -0.015, 3: -0.015, 4: 0.021, 5: 0.010, 6: 0.053},
    "u35": {0: 0.024, 1: 0.027, 2: 0.017, 3: 0.007, 4: -0.016, 5: -0.002, 6: -0.058},
    "btts": {0: -0.006, 1: -0.001, 2: 0.002, 3: -0.006, 4: 0.007, 5: 0.006, 6: 0.040},
}
# fallback when a competition has too little history (averages of the 28 competitions, 2023-26)
POOLED = {"o15": 0.745, "o25": 0.509, "u35": 0.735, "btts": 0.526, "goals": 2.62}

# Other markets (shown on every report, tracked, but not used for the best selection or the Top 10: their very high
# probabilities - Under 5.5 wins ~94% - would top almost every match while paying very little).
#   goals markets: the competition's 365-day rate (no screen adjustment);
#   double chance: the soccer model's home / draw / away probabilities (validated better than league rates),
#   the competition's rate when a match has no prediction yet.
EXTRA = {"o05": "Over 0.5", "u45": "Under 4.5", "u55": "Under 5.5", "dc1x": "Double chance 1X (home or draw)",
         "dc12": "Double chance 12 (no draw)", "dcx2": "Double chance X2 (away or draw)"}
# plain-language picks for the phone message
PLAIN = {"o15": "2 or more goals", "o25": "3 or more goals", "u35": "3 goals or fewer",
         "btts": "Both teams score", "h1o05": "A goal before half-time"}
RISK_ICON = {"Low": "🟢", "Moderate": "🟡", "High": "🔴"}


def _whole(x: float) -> int:
    """Expected goals as a whole-number score (half rounds up)."""
    return int(x + 0.5)


POOLED_EXTRA = {"o05": 0.925, "u45": 0.860, "u55": 0.941, "dc1x": 0.705, "dc12": 0.744, "dcx2": 0.551}
FIRST_HALF_SHARE = 0.41   # share of goals scored before half-time (1,117 stored half-time scores, 28 competitions)
H1_PRIOR_GAMES = 100      # weight of the goals-based first-half estimate against observed half-time scores


def _extra_hits(hs, as_) -> dict:
    tot = hs + as_
    return {"o05": tot >= 1, "u45": tot <= 4, "u55": tot <= 5, "dc1x": hs >= as_, "dc12": hs != as_, "dcx2": as_ >= hs}


def _hits(hs, as_, h1=None) -> dict:
    tot = hs + as_
    out = {"o15": tot >= 2, "o25": tot >= 3, "u35": tot <= 3, "btts": (hs > 0) & (as_ > 0)}
    if h1 is not None:
        out["h1o05"] = h1 >= 1
    return out


def screen_league(league: str, db_path: Path | None = None) -> pd.DataFrame:
    """Every game of a soccer competition with indicators, estimates, best selection and (if final) results."""
    g = read_sql("""SELECT g.*, h.home_ht, h.away_ht FROM league_games g LEFT JOIN league_halftime h
                    ON h.league = g.league AND h.game_id = g.game_id WHERE g.league = ?""", (league,), path=db_path)
    if g.empty:
        return pd.DataFrame()
    g["t"] = pd.to_datetime(g["tipoff_utc"], utc=True, errors="coerce")
    g = g.dropna(subset=["t"]).sort_values("t").reset_index(drop=True)
    fin = g[g["status"] == "final"].dropna(subset=["home_score", "away_score"]).copy()
    g = g[g["status"].isin(["scheduled", "final", "final_et"])].copy()
    if fin.empty:
        return pd.DataFrame()
    fin["tot"] = fin["home_score"] + fin["away_score"]
    for k, v in (_hits(fin["home_score"], fin["away_score"]) | _extra_hits(fin["home_score"], fin["away_score"])).items():
        fin[k] = v.astype(float)
    fin["h1"] = fin["home_ht"] + fin["away_ht"]

    # league rates over the previous 365 days (strictly before each kick-off)
    lr = fin.set_index("t")[["o15", "o25", "u35", "btts", "tot"]].rolling("365D").agg(["mean", "count"])
    lr.columns = [f"{a}_{b}" for a, b in lr.columns]
    lr = lr.reset_index()[["t", "o15_mean", "o25_mean", "u35_mean", "btts_mean", "tot_mean", "tot_count"]]
    ht = fin.dropna(subset=["h1"]).set_index("t")["h1"].ge(1).astype(float).rolling("730D").agg(["mean", "count"])
    ht = ht.reset_index().rename(columns={"mean": "h1_mean", "count": "h1_count"})
    out = pd.merge_asof(g, lr.sort_values("t"), on="t", allow_exact_matches=False)
    out = pd.merge_asof(out, ht.sort_values("t"), on="t", allow_exact_matches=False)

    # team form: last 10 finished matches before kick-off (either venue)
    long = pd.concat([fin.assign(team=fin["home_id"], gf=fin["home_score"]),
                      fin.assign(team=fin["away_id"], gf=fin["away_score"])]).sort_values("t").reset_index(drop=True)
    roll = long.groupby("team")[["gf", "tot", "o15", "o25", "btts"]].rolling(FORM_N, min_periods=1).mean()
    roll["n"] = long.groupby("team")["gf"].rolling(FORM_N, min_periods=1).count()
    roll = roll.reset_index(level=0).join(long[["t"]]).sort_values("t")
    for side in ("home", "away"):
        f = roll.rename(columns={c: f"{side}_{c}" for c in ("gf", "tot", "o15", "o25", "btts", "n")})
        out = pd.merge_asof(out.sort_values("t"), f.rename(columns={"team": f"{side}_id"}), on="t",
                            by=f"{side}_id", allow_exact_matches=False)
    out["home_rate"], out["away_rate"] = out["home_gf"], out["away_gf"]
    for col, src in (("combined", "tot"), ("o15_freq", "o15"), ("o25_freq", "o25"), ("btts_freq", "btts")):
        out[col] = (out[f"home_{src}"] + out[f"away_{src}"]) / 2
    enough = (out["home_n"] >= MIN_FORM) & (out["away_n"] >= MIN_FORM)
    passes = sum((out[c] >= thr).astype(int) for c, _, thr, _ in INDICATORS)
    out["passes"] = passes.where(enough)
    out["form_games"] = out[["home_n", "away_n"]].min(axis=1)

    # estimates
    few = out["tot_count"].fillna(0) < 60
    for m in ("o15", "o25", "u35", "btts"):
        base = out[f"{m}_mean"].where(~few, POOLED[m])
        adj = out["passes"].map(LIFTS[m]).fillna(0.0)
        out[f"p_{m}"] = (base + adj).clip(0.02, 0.98)
    goals = out["tot_mean"].where(~few, POOLED["goals"])
    approx = 1 - np.exp(-FIRST_HALF_SHARE * goals)
    # observed first-half rate, shrunk toward the goals-based approximation (worth H1_PRIOR_GAMES matches):
    # 40-game samples swing by +-6 points, so the observed rate only dominates once hundreds are stored
    n_h1 = out["h1_count"].fillna(0)
    out["p_h1o05"] = ((n_h1 * out["h1_mean"].fillna(0) + H1_PRIOR_GAMES * approx) / (n_h1 + H1_PRIOR_GAMES)).clip(0.02, 0.98)
    out["league_goals"] = goals

    pcols = [f"p_{m}" for m in MARKETS]
    best = out[pcols].idxmax(axis=1).str[2:]
    out["best"] = best
    out["best_prob"] = out[pcols].max(axis=1)
    level = np.select([out["best_prob"] >= 0.80, out["best_prob"] >= 0.70], [0, 1], 2)
    weak = out["passes"].isna() | (out["passes"] < 4) | (out["form_games"] < FORM_N)
    out["risk"] = pd.Series(np.minimum(level + weak.astype(int), 2)).map({0: "Low", 1: "Moderate", 2: "High"}).values

    _add_value(out)

    # other markets
    xr = fin.set_index("t")[list(EXTRA)].rolling("365D").mean().add_suffix("_lr").reset_index()
    out = pd.merge_asof(out.sort_values("t"), xr.sort_values("t"), on="t", allow_exact_matches=False)
    few = out["tot_count"].fillna(0) < 60
    for m in EXTRA:
        out[f"p_{m}"] = out[f"{m}_lr"].where(~few, POOLED_EXTRA[m])
    pr = read_sql("SELECT game_id, home_win_prob, draw_prob FROM league_predictions WHERE league = ? AND draw_prob "
                  "IS NOT NULL ORDER BY prediction_id", (league,), path=db_path).drop_duplicates("game_id", keep="last")
    out = out.merge(pr.rename(columns={"home_win_prob": "m_home", "draw_prob": "m_draw"}), on="game_id", how="left")
    m_away = 1 - out["m_home"] - out["m_draw"]
    out["dc_source"] = np.where(out["m_home"].notna(), "model", "league rate")
    out["p_dc1x"] = (out["m_home"] + out["m_draw"]).fillna(out["p_dc1x"])
    out["p_dc12"] = (out["m_home"] + m_away).fillna(out["p_dc12"])
    out["p_dcx2"] = (out["m_draw"] + m_away).fillna(out["p_dcx2"])

    # results
    final = out["status"] == "final"
    res = (_hits(out["home_score"], out["away_score"], out["home_ht"] + out["away_ht"])
           | _extra_hits(out["home_score"], out["away_score"]))
    for m in [*MARKETS, *EXTRA]:
        hit = res.get(m)
        out[f"hit_{m}"] = hit.astype(float).where(final) if hit is not None else np.nan
    out.loc[out["home_ht"].isna(), "hit_h1o05"] = np.nan
    out["best_hit"] = [r[f"hit_{b}"] if isinstance(b, str) else np.nan for b, r in zip(out["best"], out.to_dict("records"))]
    out["league"] = league
    out["kind"] = LEAGUES[league].get("kind", "league")
    return out


# Market check. First comparison (2026-12-03, 55 priced fixtures): the estimate differed from the no-vig price by
# 5+ points on 31 of them, up to 26 points - far more often than a real edge could explain. The estimate is mostly
# the competition's average and ignores team strength, which the market prices (e.g. a strong attack away at a weak
# side). So where a price exists the market is the better estimate; disagreements are only *tracked* (goals_flags)
# to measure whether they ever pay. Nothing here is labelled value.
VALUE_MIN_EDGE_PP = 5.0
# Second check (2026-12-16, 352 priced finished fixtures, Dec 3-16): blending est = no-vig + w * (estimate - no-vig),
# log loss was 0.679 at w=0 (market only), 0.680 at w=0.2, 0.683 at w=0.5 and 0.693 at w=1 (estimate only); the
# 195 settled flags won 50.3% against an average stated 59.4%. So where a price exists the estimate is pulled most
# of the way to the market: only a large disagreement still leaves a 5-point gap, and the stated chance is honest.
MODEL_WEIGHT_DEFAULT = 0.2


def model_weight() -> float:
    """Share of the screener's disagreement with the no-vig price that is kept (0 = market only, 1 = unchanged)."""
    import os
    try:
        return min(max(float(os.environ.get("NBA_EDGE_GOALS_MODEL_WEIGHT", MODEL_WEIGHT_DEFAULT)), 0.0), 1.0)
    except ValueError:
        return MODEL_WEIGHT_DEFAULT


def _add_value(out: pd.DataFrame) -> None:
    """Compare the estimate with the bookmaker's over/under price at the posted line (2.5 or 3.5 goals).

    Adds mkt_over / mkt_under (no-vig), est_over / est_under (the screener's estimate pulled toward the no-vig
    price, see ``model_weight``; est_over_raw is the unshrunk one), value_side, value_edge_pp, value_price, value_ev
    and value (disagreement >= VALUE_MIN_EDGE_PP and EV > 0). Other lines and markets have no price."""
    num = lambda c: pd.to_numeric(out[c], errors="coerce").to_numpy(float) if c in out else np.full(len(out), np.nan)  # noqa: E731
    o, u, line = num("total_over"), num("total_under"), num("total_line")
    ok = ~np.isnan(o) & ~np.isnan(u) & np.isin(line, [2.5, 3.5]) & (o > 1) & (u > 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        io, iu = 1 / o, 1 / u
        mo = np.where(ok, io / (io + iu), np.nan)
    raw = np.where(ok, np.where(line == 2.5, out["p_o25"].to_numpy(float), 1 - out["p_u35"].to_numpy(float)), np.nan)
    eo = mo + model_weight() * (raw - mo)   # shrunk toward the market (see MODEL_WEIGHT_DEFAULT)
    mu, eu = 1 - mo, 1 - eo
    over = (eo - mo) >= (eu - mu)
    edge = np.where(over, eo - mo, eu - mu) * 100
    price = np.where(over, o, u)
    est = np.where(over, eo, eu)
    out["mkt_over"], out["mkt_under"], out["est_over"], out["est_under"] = mo, mu, eo, eu
    out["est_over_raw"] = raw
    out["value_side"] = np.where(ok, np.where(over, "over", "under"), None)
    out["value_edge_pp"] = np.where(ok, edge, np.nan)
    out["value_price"] = np.where(ok, price, np.nan)
    out["value_ev"] = np.where(ok, est * price - 1, np.nan)
    out["value"] = (ok & (np.nan_to_num(out["value_edge_pp"].to_numpy(float), nan=-1) >= VALUE_MIN_EDGE_PP)
                    & (np.nan_to_num(out["value_ev"].to_numpy(float), nan=-1) > 0))


def value_label(r: dict) -> str | None:
    if pd.isna(r.get("value_side")):
        return None
    return f"{str(r['value_side']).title()} {r['total_line']:g}"


def record_flags(league: str, db_path: Path | None = None, now=None, hours: float = 36,
                 df: pd.DataFrame | None = None) -> int:
    """Store the first value flag of each fixture tipping off within ``hours`` (price at that moment). ``df`` may be
    a ``screen_league`` result already computed in this cycle."""
    from datetime import UTC, datetime, timedelta

    from nba_edge.db import get_connection
    now = now or datetime.now(UTC)
    df = screen_league(league, db_path) if df is None else df
    if df.empty:
        return 0
    v = df[df["value"] & (df["status"] == "scheduled") & (df["t"] > now) & (df["t"] <= now + timedelta(hours=hours))]
    if v.empty:
        return 0
    est = np.where(v["value_side"] == "over", v["est_over"], v["est_under"])
    nv = np.where(v["value_side"] == "over", v["mkt_over"], v["mkt_under"])
    rows = [(league, g, now.isoformat(timespec="seconds"), float(ln), s, float(e), float(m), float(pr))
            for g, ln, s, e, m, pr in zip(v["game_id"], v["total_line"], v["value_side"], est, nv, v["value_price"])]
    with get_connection(db_path) as conn:
        cur = conn.executemany("INSERT OR IGNORE INTO goals_flags VALUES (?,?,?,?,?,?,?,?)", rows)
        return cur.rowcount


# Saved goals predictions (table goals_predictions): the estimate of every goals market, frozen once per fixture,
# market and method version shortly before kick-off, so that a goals leg can be traced to a stored record and graded
# afterwards. Double chance is not saved here: it comes from the soccer model's own saved prediction.
GOALS_VERSION = "goals-screener-v1"
SAVED_MARKETS = tuple(m for m in [*MARKETS, *EXTRA] if not m.startswith("dc"))
_PRED_COLS = ("league", "game_id", "market", "created_at", "model_version", "game_date", "tipoff_utc", "home_id",
              "home_name", "away_id", "away_name", "prob", "passes", "form_games", "league_goals", "total_line",
              "price", "odds_provider")


def leg_price(market: str, r: dict):
    """The bookmaker price of a goals market, where one exists: Over 2.5 / Under 3.5 at the posted total line."""
    if market == "o25" and r.get("total_line") == 2.5:
        return r.get("total_over")
    if market == "u35" and r.get("total_line") == 3.5:
        return r.get("total_under")
    return np.nan


def _plain(v):
    if v is None:
        return None
    if hasattr(v, "item"):
        v = v.item()
    return None if isinstance(v, float) and np.isnan(v) else v


def record_predictions(league: str, db_path: Path | None = None, now=None, hours: float = 36,
                       df: pd.DataFrame | None = None) -> int:
    """Save the estimate of every goals market for fixtures kicking off within ``hours`` that have no saved goals
    prediction from this method version yet. Existing records are never changed. Returns the number saved."""
    from datetime import UTC, datetime, timedelta

    from nba_edge.db import get_connection
    now = now or datetime.now(UTC)
    df = screen_league(league, db_path) if df is None else df
    if df.empty:
        return 0
    up = df[(df["status"] == "scheduled") & (df["t"] > now) & (df["t"] <= now + timedelta(hours=hours))]
    stamp = now.isoformat(timespec="seconds")
    rows = []
    for r in up.to_dict(orient="records"):
        for m in SAVED_MARKETS:
            p = _plain(r.get(f"p_{m}"))
            if p is None:
                continue
            price = _plain(leg_price(m, r))
            rec = {"league": league, "game_id": str(r["game_id"]), "market": m, "created_at": stamp,
                   "model_version": GOALS_VERSION, "game_date": _plain(r.get("game_date")),
                   "tipoff_utc": _plain(r.get("tipoff_utc")), "home_id": _plain(r.get("home_id")),
                   "home_name": _plain(r.get("home_name")), "away_id": _plain(r.get("away_id")),
                   "away_name": _plain(r.get("away_name")), "prob": float(p), "passes": _plain(r.get("passes")),
                   "form_games": _plain(r.get("form_games")), "league_goals": _plain(r.get("league_goals")),
                   "total_line": _plain(r.get("total_line")) if price is not None else None, "price": price,
                   "odds_provider": _plain(r.get("odds_provider")) if price is not None else None}
            rows.append(tuple(rec[c] for c in _PRED_COLS))
    if not rows:
        return 0
    with get_connection(db_path) as conn:
        cur = conn.executemany(f"INSERT OR IGNORE INTO goals_predictions({','.join(_PRED_COLS)}) "
                               f"VALUES ({','.join('?' * len(_PRED_COLS))})", rows)
        return cur.rowcount


def settle_predictions(league: str, db_path: Path | None = None, now=None) -> int:
    """Settle saved goals predictions whose match is final (90 minutes: games decided after extra time are stored as
    'final_et' and never settled, as for the result predictions). First-half markets wait for the half-time score.
    Each record is settled once. Returns the number settled."""
    from datetime import UTC, datetime

    from nba_edge.db import get_connection
    stamp = (now or datetime.now(UTC)).isoformat(timespec="seconds")
    p = read_sql("""SELECT p.goals_prediction_id, p.market, g.home_score, g.away_score, h.home_ht, h.away_ht
                    FROM goals_predictions p
                    JOIN league_games g ON g.league = p.league AND g.game_id = p.game_id
                    LEFT JOIN league_halftime h ON h.league = p.league AND h.game_id = p.game_id
                    WHERE p.league = ? AND p.settled_at IS NULL AND g.status = 'final'
                      AND g.home_score IS NOT NULL AND g.away_score IS NOT NULL""", (league,), path=db_path)
    rows = []
    for r in p.to_dict(orient="records"):
        hs, as_, hh, ah = r["home_score"], r["away_score"], _plain(r["home_ht"]), _plain(r["away_ht"])
        h1 = hh + ah if hh is not None and ah is not None else None
        if r["market"] == "h1o05" and h1 is None:
            continue
        hit = (_hits(hs, as_, h1) | _extra_hits(hs, as_)).get(r["market"])
        if hit is None:
            continue
        rows.append((hs, as_, hh, ah, int(bool(hit)), stamp, int(r["goals_prediction_id"])))
    if not rows:
        return 0
    with get_connection(db_path) as conn:
        cur = conn.executemany("UPDATE goals_predictions SET home_score=?, away_score=?, home_ht=?, away_ht=?, hit=?, "
                               "settled_at=? WHERE goals_prediction_id=? AND settled_at IS NULL", rows)
        return cur.rowcount


def saved_predictions(db_path: Path | None = None) -> pd.DataFrame:
    """The latest saved goals prediction per league, fixture and market (the record a goals leg is traced to)."""
    p = read_sql("SELECT * FROM goals_predictions ORDER BY goals_prediction_id", path=db_path)
    return p.drop_duplicates(["league", "game_id", "market"], keep="last") if not p.empty else p


def value_record(db_path: Path | None = None) -> pd.DataFrame:
    """Every value flag with its closing price, closing-line value and (when final) result and flat-stake profit."""
    f = read_sql("""SELECT f.*, g.home_abbr, g.away_abbr, g.home_name, g.away_name, g.tipoff_utc, g.status,
                           g.home_score, g.away_score, g.total_over AS close_over, g.total_under AS close_under,
                           g.total_line AS close_line
                    FROM goals_flags f JOIN league_games g ON g.league = f.league AND g.game_id = f.game_id
                    ORDER BY g.tipoff_utc""", path=db_path)
    if f.empty:
        return f
    close = np.where(f["side"] == "over", f["close_over"], f["close_under"])
    same_line = f["close_line"] == f["line"]
    f["close_price"] = pd.Series(close, index=f.index).where(same_line)
    f["clv_pct"] = (f["price"] / f["close_price"] - 1) * 100
    final = (f["status"] == "final") & f["home_score"].notna()
    tot = f["home_score"] + f["away_score"]
    won = np.where(f["side"] == "over", tot > f["line"], tot < f["line"])
    f["won"] = pd.Series(won, index=f.index).astype(float).where(final)
    f["profit"] = np.where(f["won"] == 1, f["price"] - 1, -1.0)
    f.loc[~final, "profit"] = np.nan
    return f


def reason(r: dict) -> str:
    """One-line explanation from the indicators (no claims beyond the data)."""
    if pd.isna(r.get("passes")):
        return (f"Too few recent matches for both teams (need {MIN_FORM}); estimate is the competition's rate "
                f"({r['league_goals']:.2f} goals per game over the last year).")
    bits = [f"passes {int(r['passes'])}/6 screens",
            f"combined average {r['combined']:.1f} goals",
            f"Over 1.5 in {r['o15_freq']:.0%} and both teams scoring in {r['btts_freq']:.0%} of the teams' last "
            f"{int(r['form_games'])} matches",
            f"scoring rates {r['home_rate']:.1f} (home) and {r['away_rate']:.1f} (away)",
            f"competition average {r['league_goals']:.2f} goals per game"]
    return bits[0].capitalize() + ": " + "; ".join(bits[1:]) + "."


def screen(leagues: list[str] | None = None, db_path: Path | None = None) -> pd.DataFrame:
    """All soccer competitions (or ``leagues``) stacked."""
    from nba_edge.leagues import SOCCER
    parts = [screen_league(lg, db_path) for lg in (leagues or SOCCER)]
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def market_calibration(df: pd.DataFrame, since=None) -> pd.DataFrame:
    """Every settled fixture, every market: average estimate vs how often it happened."""
    s = df[df["status"] == "final"]
    if since is not None:
        s = s[s["t"] >= pd.Timestamp(since, tz="UTC")]
    rows = []
    for m, label in {**MARKETS, **EXTRA}.items():
        x = s.dropna(subset=[f"hit_{m}", f"p_{m}"])
        if len(x):
            rows.append({"market": label, "fixtures": len(x), "happened": x[f"hit_{m}"].mean(),
                         "avg_estimate": x[f"p_{m}"].mean()})
    return pd.DataFrame(rows, columns=["market", "fixtures", "happened", "avg_estimate"])


def track_record(df: pd.DataFrame, since=None) -> pd.DataFrame:
    """Settled fixtures: per market, how often the best selection hit vs the estimated probability."""
    s = df[df["best_hit"].notna()]
    if since is not None:
        s = s[s["t"] >= pd.Timestamp(since, tz="UTC")]
    if s.empty:
        return pd.DataFrame(columns=["market", "selections", "hit_rate", "avg_estimate"])
    out = s.groupby("best").agg(selections=("best_hit", "size"), hit_rate=("best_hit", "mean"),
                                avg_estimate=("best_prob", "mean")).reset_index()
    out["market"] = out["best"].map(MARKETS)
    return out[["market", "selections", "hit_rate", "avg_estimate"]]


def predicted_goals(fixtures: pd.DataFrame, db_path: Path | None = None) -> dict:
    """{(league, game_id): (home goals, away goals)} from the soccer model's latest saved prediction."""
    if fixtures.empty:
        return {}
    p = read_sql("SELECT league, game_id, pred_home_pts, pred_away_pts FROM league_predictions "
                 "WHERE draw_prob IS NOT NULL ORDER BY prediction_id", path=db_path)
    if p.empty:
        return {}
    p = p.drop_duplicates(["league", "game_id"], keep="last").dropna(subset=["pred_home_pts", "pred_away_pts"])
    keys = set(zip(fixtures["league"], fixtures["game_id"]))
    return {(lg, g): (max(h, 0.0), max(a, 0.0)) for lg, g, h, a in
            zip(p["league"], p["game_id"], p["pred_home_pts"], p["pred_away_pts"]) if (lg, g) in keys}


def goals_message(df: pd.DataFrame | None = None, now=None, top: int = TOP_N, db_path: Path | None = None):
    """Daily phone message: exactly the Goals Screener's Top 10 for today (a US Eastern day), with that list's record.
    Kick-offs are Ghana time with their weekday, because that day runs into the small hours in Ghana."""
    from datetime import UTC, datetime, timedelta
    from zoneinfo import ZoneInfo
    et, gh = ZoneInfo("America/New_York"), ZoneInfo("Africa/Accra")
    now = now or datetime.now(UTC)
    df = screen(db_path=db_path) if df is None else df
    if df.empty:
        return None
    today = now.astimezone(et).date()
    picks = top_picks(df, [today], n=top, now=now)
    upcoming = df[(df["status"] == "scheduled") & (df["t"] > now) & (df["t"].dt.tz_convert(et).dt.date == today)]
    if upcoming.empty:
        return None
    xg = predicted_goals(picks, db_path)
    blocks = []
    for i, r in enumerate(picks.to_dict(orient="records"), 1):
        tip = f"{r['t'].tz_convert(gh):%a %H:%M}"
        g = xg.get((r["league"], r["game_id"]))
        score = f" · expected score {_whole(g[0])}–{_whole(g[1])}" if g else ""
        # ntfy Markdown joins single newlines: two trailing spaces force a line break inside each block
        s = N.row(r)                                    # team and league names as on SportyBet
        blocks.append(f"**{i}. {s['home_name']} v {s['away_name']}**  \n"
                      f"{tip} · {N.competition(r['league'])}  \n"
                      f"👉 **{PLAIN[r['best']]}** · {r['best_prob']:.0%} likely  \n"
                      f"{RISK_ICON.get(r['risk'], '')} {r['risk']} risk ({int(r['passes'])}/6 checks passed){score}")
    n_pick = "The match most likely to hit its" if len(picks) == 1 else \
        f"The {len(picks)} matches most likely to hit their"
    head = (f"{n_pick} goals pick today, out of {len(upcoming)} checked. "
            "Times are Ghana time." if blocks else f"No match passes {TOP_MIN_PASSES} of the 6 checks today.")
    body = "\n\n".join([head, *blocks])
    rec = top_record(df, since=(now - timedelta(days=90)).date())
    if len(rec):
        k, h = int(rec["selections"].sum()), int(rec["hits"].sum())
        est = float((rec["avg_estimate"] * rec["selections"]).sum() / k)
        body += f"\n\n📈 Last 90 days: **{h} of {k}** top picks came in ({h / k:.0%}); we expected {est:.0%}."
    body += "\n\n_Likelihoods are estimates, not guarantees. Informational only - not betting advice._"
    top = "today's top pick" if len(picks) == 1 else f"today's top {len(picks)} picks"
    return f"Goals: {top} · {today:%a %b} {today.day}", body


def results_line(df: pd.DataFrame | None = None, day=None, db_path: Path | None = None) -> str | None:
    """'Goals screener yesterday: best selection 31/40 (78%, est. 76%) · 6/6 fixtures 9/11' for the results message."""
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo
    et = ZoneInfo("America/New_York")
    day = day or (datetime.now(et).date() - timedelta(days=1))
    df = screen(db_path=db_path) if df is None else df
    if df.empty:
        return None
    s = df[df["best_hit"].notna() & (df["t"].dt.tz_convert(et).dt.date == day)]
    if s.empty:
        return None
    six = s[s["passes"] == 6]
    line = (f"_Goals screener {day:%b %d}: best selection {int(s['best_hit'].sum())}/{len(s)} "
            f"({s['best_hit'].mean():.0%}, est. {s['best_prob'].mean():.0%})")
    if len(six):
        line += f" · 6/6 fixtures {int(six['best_hit'].sum())}/{len(six)}"
    return line + "._"



def top_picks(df: pd.DataFrame, days, n: int = TOP_N, min_passes: int = TOP_MIN_PASSES, now=None) -> pd.DataFrame:
    """The ``n`` strongest fixtures across every competition for the given US-Eastern dates: at least
    ``min_passes`` of 6 screens, ranked by the estimated probability of their best market (then screens passed,
    then the competition's scoring level). Upcoming fixtures only when ``now`` is given."""
    from zoneinfo import ZoneInfo
    if df.empty:
        return df
    et = ZoneInfo("America/New_York")
    v = df[df["passes"].fillna(-1) >= min_passes].copy()
    v["day"] = v["t"].dt.tz_convert(et).dt.date
    v = v[v["day"].isin(set(days))]
    if now is not None:
        v = v[(v["status"] == "scheduled") & (v["t"] > now)]
    return v.sort_values(["best_prob", "passes", "league_goals"], ascending=False).head(n)


def top_record(df: pd.DataFrame, since=None, n: int = TOP_N, min_passes: int = TOP_MIN_PASSES) -> pd.DataFrame:
    """Each past day's top ``n`` (as the list would have looked before kick-off), graded: per day selections,
    hits and average estimate."""
    from zoneinfo import ZoneInfo
    et = ZoneInfo("America/New_York")
    s = df[(df["status"] == "final") & (df["passes"].fillna(-1) >= min_passes)].copy()
    if since is not None:
        s = s[s["t"] >= pd.Timestamp(since, tz="UTC")]
    if s.empty:
        return pd.DataFrame(columns=["day", "selections", "hits", "hit_rate", "avg_estimate"])
    s["day"] = s["t"].dt.tz_convert(et).dt.date
    s = s.sort_values(["best_prob", "passes", "league_goals"], ascending=False).groupby("day").head(n)
    s = s[s["best_hit"].notna()]
    out = s.groupby("day").agg(selections=("best_hit", "size"), hits=("best_hit", "sum"),
                               avg_estimate=("best_prob", "mean")).reset_index()
    out["hit_rate"] = out["hits"] / out["selections"]
    return out.sort_values("day", ascending=False)[["day", "selections", "hits", "hit_rate", "avg_estimate"]]
