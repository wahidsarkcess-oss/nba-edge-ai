"""Accumulator quality control (upgrade part 5): eight checks on every leg, and which legs are linked.

Read-only and advisory. Nothing here changes the pool, the combined figures (``accumulator.combine``), saved
accumulators or saved mixed slips, and nothing here talks to a bookmaker or places a bet. The checks tell the user
what to look at before they decide; the user still adds, removes and saves every leg themselves.

The eight checks, each ``pass``, ``warn``, ``fail`` or ``unknown`` (not enough data to judge):

  fixture               the match exists in the app's fixture list, is still scheduled (not postponed, cancelled,
                        live or finished) and has the teams the leg names
  start_time            the kick-off time is readable, still ahead, and matches the fixture list (a move of more than
                        ``kickoff_moved_minutes`` is a warning)
  settlement            neither the prediction nor the match is settled yet
  prediction_freshness  the prediction (or, for goals markets, the match data the estimate is computed from) is no
                        older than ``prediction_max_age_hours``
  odds_freshness        the leg has a price and the price is no older than ``odds_max_age_hours``
  market_availability   a free feed prices this market, and the mixed SportyBet slip knows where to find it
  calibration           the probability source for this market is calibrated: judged ONLY on that sport's own
                        settled results for the same kind of market (an NBA leg by NBA results, a football goals leg by
                        the goals screener's football results). Never borrowed across sports or models.
  correlation           whether the leg moves together with another leg (same match, or the same team in another
                        match, where one piece of team news affects both)

Legs are never assumed independent without saying so: ``links`` lists every pair the app can see is related.
Football legs from the same match are combined through the score model (``nba_edge.linked_legs``), as before; other
same-match pairs cannot be combined; legs that share a team in different matches are flagged, with no adjustment,
because the data does not show how much team news moves both (see docs/audit/09_ACCUMULATOR_QUALITY.md).
"""

from __future__ import annotations

import math
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge import more_football as F
from nba_edge import sportybet_names as N
from nba_edge.accumulator import points_line
from nba_edge.db import read_sql

_edge_source_mtime = os.path.getmtime(__file__)   # for ui.fresh: loaded again only when an update changed this file
PASS, WARN, FAIL, UNKNOWN = "pass", "warn", "fail", "unknown"
CHECKS = ("fixture", "start_time", "settlement", "prediction_freshness", "odds_freshness", "market_availability",
          "calibration", "correlation")
CHECK_LABELS = {"fixture": "Fixture", "start_time": "Start time", "settlement": "Not settled",
                "prediction_freshness": "Prediction fresh", "odds_freshness": "Odds fresh",
                "market_availability": "Market available", "calibration": "Calibration",
                "correlation": "Correlation"}
_RANK = {PASS: 0, UNKNOWN: 1, WARN: 2, FAIL: 3}
TWO_WAY_SPORTS = ("NCAAB", "NFL", "NHL", "Tennis")


# ---------------------------------------------------------------- settings (fixed before any evaluation)
def _f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


def prediction_max_age_hours() -> float:
    """A prediction older than this is flagged (NBA_EDGE_ACC_PREDICTION_MAX_AGE_HOURS, 48). Match-winner predictions
    are made 24-36 hours before kick-off, so 48 hours means at least one refresh was missed."""
    return _f("NBA_EDGE_ACC_PREDICTION_MAX_AGE_HOURS", 48.0)


def odds_max_age_hours() -> float:
    """A price older than this is flagged (NBA_EDGE_ACC_ODDS_MAX_AGE_HOURS, 6: football data refreshes every 6
    hours). Accumulators are built days ahead, so prices are references to check, never live quotes."""
    return _f("NBA_EDGE_ACC_ODDS_MAX_AGE_HOURS", 6.0)


def kickoff_moved_minutes() -> float:
    """A leg whose kick-off differs from the fixture list by more than this is flagged (15 minutes)."""
    return _f("NBA_EDGE_ACC_KICKOFF_MOVED_MINUTES", 15.0)


def band_width() -> float:
    """Calibration band around a leg's probability (+/- 5 points)."""
    return 0.05


def min_band_rows() -> int:
    return 30


# ---------------------------------------------------------------- helpers
def _ts(x) -> pd.Timestamp | None:
    if x is None:
        return None
    try:
        t = pd.Timestamp(x)
    except (TypeError, ValueError, OverflowError):
        return None
    if pd.isna(t):
        return None
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _num(x) -> float | None:
    if x is None or isinstance(x, bool):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _present(row: dict | None, col: str) -> bool:
    """True when the row has a real value in ``col`` (None, NaN and blank text are missing)."""
    if not row:
        return False
    v = row.get(col)
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return False
    return not (isinstance(v, str) and not v.strip())


def _hours(a: pd.Timestamp, b: pd.Timestamp) -> float:
    return (a - b).total_seconds() / 3600


def _split_key(key) -> tuple[str, str, str]:
    parts = str(key or "").split(":", 2)
    return (parts + ["", "", ""])[:3]   # type: ignore[return-value]


def _source(leg: dict) -> str:
    """'model' (match-winner models), 'score model' (the markets of ``football_markets``), 'goals record' (soccer goals markets with a saved goals prediction) or
    'goals screener' (soccer goals markets estimated live)."""
    src = leg.get("source")
    if isinstance(src, str) and src:
        return src
    if F.known(_split_key(leg.get("key"))[2]):
        return F.source(_split_key(leg.get("key"))[2])
    return "model" if _split_key(leg.get("key"))[2] in ("pick", "points", "home", "draw", "away", "dc1x", "dc12",
                                                        "dcx2") else "goals screener"


def teams(sport, match) -> tuple[str, str] | None:
    """(home, away) from a pool match label: soccer 'Home vs Away', other sports 'Away @ Home'."""
    if not isinstance(match, str):
        return None
    if " vs " in match:
        h, a = match.split(" vs ", 1)
        return h.strip(), a.strip()
    if " @ " in match:
        a, h = match.split(" @ ", 1)
        return h.strip(), a.strip()
    return None


def _norm(name: str) -> str:
    return " ".join(str(name).lower().split())


# ---------------------------------------------------------------- calibration source per leg
def calibration_group(sport, side, source) -> tuple[str, str] | None:
    """Which settled record judges a leg's probability. Each sport and model has its own record; nothing is
    shared between sports (an NBA leg is never judged by football results, or the other way round)."""
    if sport == "NBA":
        return ("NBA", "winner")
    if sport in TWO_WAY_SPORTS:
        return (sport, "over/under" if points_line(side) else "winner")
    if sport == "Soccer":
        if F.known(side):                                  # tested on past matches, but the app keeps no record of them yet
            return None
        if source in ("goals screener", "goals record"):   # the same estimator, saved or not
            return ("Soccer goals", str(side))
        if side in ("home", "draw", "away"):
            return ("Soccer model", "1X2")
        if side in ("dc1x", "dc12", "dcx2"):
            return ("Soccer model", "double chance")
    return None


def calibration_rows(db_path: Path | None = None, before=None, goals_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Settled rows (group, kind, date, p, y) for every calibration group, using only results settled before
    ``before`` (default: now). NBA chances are the live-adjusted ones the pool shows, re-fitted walk-forward."""
    before = _ts(before or datetime.now(UTC))
    day = before.strftime("%Y-%m-%d")
    parts = [_nba_rows(db_path, day), _league_rows(db_path, day), _goals_rows(db_path, before, goals_df)]
    parts = [p for p in parts if p is not None and not p.empty]
    cols = ["sport", "kind", "game_date", "p", "y"]
    return pd.concat(parts, ignore_index=True)[cols] if parts else pd.DataFrame(columns=cols)


def _nba_rows(db_path, day) -> pd.DataFrame | None:
    try:
        from nba_edge.market_intel.engine import first_per_game, load_nba_predictions, nba_adjusted_probs
        p = load_nba_predictions(db_path)
    except Exception:  # noqa: BLE001 - no NBA data
        return None
    if p.empty:
        return None
    p = first_per_game(p)
    p = p[p["settled_at"].notna() & p["actual_home_pts"].notna() & (p["game_date"].astype(str).str[:10] < day)]
    if p.empty:
        return None
    adj = nba_adjusted_probs(p, db_path)
    ph = np.array([adj.get(int(i), np.nan) for i in p["prediction_id"]], float)
    home_won = (p["actual_home_pts"] > p["actual_away_pts"]).to_numpy(float)
    pick_home = ph >= 0.5
    return pd.DataFrame({"sport": "NBA", "kind": "winner", "game_date": p["game_date"].astype(str).str[:10],
                         "p": np.where(pick_home, ph, 1 - ph),
                         "y": np.where(pick_home, home_won, 1 - home_won)}).dropna()


def _league_rows(db_path, day) -> pd.DataFrame | None:
    from nba_edge.leagues import LEAGUES, playable
    try:
        p = read_sql("SELECT * FROM league_predictions WHERE settled_at IS NOT NULL ORDER BY prediction_id",
                     path=db_path)
    except Exception:  # noqa: BLE001
        return None
    if p.empty:
        return None
    p = p.drop_duplicates(["league", "game_id"], keep="last")
    p = p[p["home_score"].notna() & p["away_score"].notna() & (p["game_date"].astype(str).str[:10] < day)]
    rows = []
    for r in p.to_dict(orient="records"):
        ph, d = _num(r.get("home_win_prob")), _num(r.get("draw_prob"))
        if ph is None:
            continue
        hs, as_ = float(r["home_score"]), float(r["away_score"])
        date = str(r["game_date"])[:10]
        if d is not None:   # soccer model
            pa = max(0.0, 1 - ph - d)
            out = {"home": hs > as_, "draw": hs == as_, "away": as_ > hs}
            for side, pr in (("home", ph), ("draw", d), ("away", pa)):
                rows.append(("Soccer model", "1X2", date, pr, float(out[side])))
            for pr, y in ((ph + d, out["home"] or out["draw"]), (ph + pa, not out["draw"]),
                          (d + pa, out["draw"] or out["away"])):
                rows.append(("Soccer model", "double chance", date, pr, float(y)))
        else:
            league = LEAGUES.get(r["league"], {})
            sport = league.get("sport") or league.get("short", r["league"])          # tennis: men and women together
            if hs == as_:
                continue
            home = ph >= 0.5
            rows.append((sport, "winner", date, ph if home else 1 - ph, float((hs > as_) == home)))
    for league in playable.LEAGUES:                         # the Over/Under picks beside the winner
        q = playable.add(p[p["league"] == league], db_path).dropna(subset=["play_won"])
        rows += [(LEAGUES[league]["short"], "over/under", str(d)[:10], float(pr), float(y))
                 for d, pr, y in zip(q["game_date"], q["play_prob"], q["play_won"])]
    return pd.DataFrame(rows, columns=["sport", "kind", "game_date", "p", "y"])


def _goals_rows(db_path, before, goals_df) -> pd.DataFrame | None:
    from nba_edge.leagues.goals import EXTRA, MARKETS
    if goals_df is None:
        try:
            from nba_edge.leagues.goals import screen
            goals_df = screen(db_path=db_path)
        except Exception:  # noqa: BLE001
            return None
    if goals_df is None or goals_df.empty:
        return None
    s = goals_df[(goals_df["status"] == "final") & (goals_df["t"] < before)
                 & (goals_df["t"] >= before - pd.Timedelta(days=365))]
    parts = []
    for m in {**MARKETS, **EXTRA}:
        if m.startswith("dc") or f"p_{m}" not in s or f"hit_{m}" not in s:
            continue
        x = s.dropna(subset=[f"p_{m}", f"hit_{m}"])
        if len(x):
            parts.append(pd.DataFrame({"sport": "Soccer goals", "kind": m, "game_date": x["t"].dt.strftime("%Y-%m-%d"),
                                       "p": x[f"p_{m}"].astype(float), "y": x[f"hit_{m}"].astype(float)}))
    return pd.concat(parts, ignore_index=True) if parts else None


def calibration_table(rows: pd.DataFrame) -> dict:
    """{(sport, kind): {"n", "ece", "bias_pp", "status", "p", "y"}} using the market layer's thresholds."""
    from nba_edge.market_intel import config
    from nba_edge.ml.reliability import ece
    out = {}
    if rows is None or rows.empty:
        return out
    for key, g in rows.groupby(["sport", "kind"]):
        p, y = g["p"].to_numpy(float), g["y"].to_numpy(float)
        n = len(p)
        e = float(ece(y, p, bins=10)) if n else None
        status = UNKNOWN if n < config.min_calibration_rows() else (PASS if e <= config.max_ece() else WARN)
        out[key] = {"n": n, "ece": e, "bias_pp": float((p.mean() - y.mean()) * 100) if n else None,
                    "status": status, "p": p, "y": y}
    return out


def calibration_check(leg: dict, table: dict) -> tuple[str, str]:
    group = calibration_group(leg.get("sport"), leg.get("side"), _source(leg))
    if leg.get("sport") == "Soccer" and F.known(leg.get("side")):
        return UNKNOWN, "This market passed a test on past matches. The app has no record of its own picks in it yet."
    if group is None:
        return UNKNOWN, "No settled record for this kind of leg."
    c = table.get(group)
    if not c or c["n"] == 0:
        return UNKNOWN, f"No settled {group[0]} results for this market yet."
    from nba_edge.market_intel import config
    prob = _num(leg.get("prob"))
    band = ""
    band_bad = False
    if prob is not None:
        m = np.abs(c["p"] - prob) <= band_width()
        nb = int(m.sum())
        if nb:
            avg, hit = float(c["p"][m].mean()), float(c["y"][m].mean())
            band = f" Legs near {prob:.0%}: {nb} settled, won {hit:.0%} against {avg:.0%} stated."
            band_bad = nb >= min_band_rows() and avg - hit > band_width()
    base = (f"{group[0]} {group[1]}: {c['n']} settled, calibration error {c['ece'] * 100:.1f} points "
            f"(limit {config.max_ece() * 100:.0f}).")
    if c["status"] == UNKNOWN:
        return UNKNOWN, f"Only {c['n']} settled results, too few to judge (needs {config.min_calibration_rows()})." + band
    if band_bad:
        return WARN, base + band + " Legs like this won less often than stated."
    if c["status"] == WARN:
        return WARN, base + band + " Treat the chance as rough."
    return PASS, base + band


CAL_PRIOR = 20   # pseudo-results at the stated chance: a band with few settled legs stays close to the stated chance


def calibrated_estimate_on() -> bool:
    """Show the record-adjusted combined chance beside the stated one (NBA_EDGE_ACC_CALIBRATED_ESTIMATE). It never
    replaces the stated chance, the pool or anything saved."""
    v = os.environ.get("NBA_EDGE_ACC_CALIBRATED_ESTIMATE", "").strip().lower()
    if v in ("0", "false", "no", "off"):
        return False
    if v in ("1", "true", "yes", "on"):
        return True
    return CALIBRATED_ESTIMATE_DEFAULT


CALIBRATED_ESTIMATE_DEFAULT = False   # mixed replay evidence (docs/audit/09_ACCUMULATOR_QUALITY.md): off until it proves itself


def record_adjusted(leg: dict, table: dict) -> tuple[float | None, int]:
    """(the leg's chance adjusted to how often legs like it won, settled legs used). Legs like it: the same sport and
    kind of market (``calibration_group``), stated within +/- 5 points. The adjusted chance is
    (wins + 20 x stated) / (settled + 20), so a thin record barely moves it. None when there is no record."""
    prob = _num(leg.get("prob"))
    group = calibration_group(leg.get("sport"), leg.get("side"), _source(leg))
    c = table.get(group) if group else None
    if prob is None or not c or not c.get("n"):
        return None, 0
    m = np.abs(c["p"] - prob) <= band_width()
    n = int(m.sum())
    return float((c["y"][m].sum() + CAL_PRIOR * prob) / (n + CAL_PRIOR)), n


# ---------------------------------------------------------------- links between legs
def _phi(grid: np.ndarray, a: str, b: str) -> float | None:
    from nba_edge.linked_legs import joint, masks
    m = masks(grid.shape[0])
    if a not in m or b not in m:
        return None
    g = grid / grid.sum()
    pa, pb = float(g[m[a]].sum()), float(g[m[b]].sum())
    pab = joint(grid, [a, b])[0]
    den = math.sqrt(pa * (1 - pa) * pb * (1 - pb))
    return None if den <= 0 else (pab - pa * pb) / den


def links(legs: pd.DataFrame, grid_fn=None) -> list[dict]:
    """Every related pair of legs: {"a", "b" (leg keys), "kind", "message", "corr"}.

    kinds:
      same_match_linked    football full-time legs from one match: combined through the score model (corr is the
                           score model's correlation between the two outcomes, -1..1, when it has a rating)
      same_match_unlinked  any other pair from one match (e.g. NBA moneyline and spread, a first-half and a full-time
                           leg): the app has no joint model, so the pair cannot be combined
      same_team            the same team plays in both legs' matches: one piece of team news (injury, rest, lineup)
                           moves both; flagged, not adjusted
    """
    from nba_edge.linked_legs import can_link
    if legs is None or legs.empty:
        return []
    rows = legs.to_dict(orient="records")
    out = []
    grids: dict = {}
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            a, b = rows[i], rows[j]
            if a.get("match_key") == b.get("match_key"):
                if can_link(a.get("sport"), a.get("side")) and can_link(b.get("sport"), b.get("side")):
                    corr = None
                    if grid_fn is not None:
                        mk = a["match_key"]
                        if mk not in grids:
                            try:
                                grids[mk] = grid_fn(mk)
                            except Exception:  # noqa: BLE001 - no rating
                                grids[mk] = None
                        if grids[mk] is not None:
                            corr = _phi(np.asarray(grids[mk], float), a["side"], b["side"])
                    how = "" if corr is None else (" They tend to win together." if corr > 0.05 else
                                                   " One winning makes the other less likely." if corr < -0.05 else
                                                   " The score model sees little link.")
                    out.append({"a": a["key"], "b": b["key"], "kind": "same_match_linked", "corr": corr,
                                "message": f"Same match ({N.row(a).get('match')}): combined through the score model, "
                                           f"not multiplied.{how}"})
                else:
                    out.append({"a": a["key"], "b": b["key"], "kind": "same_match_unlinked", "corr": None,
                                "message": f"Same match ({N.row(a).get('match')}): these legs depend on each other and "
                                           "the app has no joint model for them, so they cannot be combined."})
                continue
            if a.get("sport") != b.get("sport"):
                continue
            ta, tb = teams(a.get("sport"), a.get("match")), teams(b.get("sport"), b.get("match"))
            if not ta or not tb:
                continue
            shared = {_norm(x) for x in ta} & {_norm(x) for x in tb}
            if shared:
                name = N.team(str(a["key"]).partition(":")[0], next(x for x in (*ta, *tb) if _norm(x) in shared))
                out.append({"a": a["key"], "b": b["key"], "kind": "same_team", "corr": None,
                            "message": f"{name} plays in both matches: one piece of team news (injury, rest, lineup) "
                                       "can move both legs. Not adjusted."})
    return out


def correlation_check(key, pairs: list[dict]) -> tuple[str, str]:
    mine = [p for p in pairs if key in (p["a"], p["b"])]
    if not mine:
        return PASS, "No link to another leg found."
    if any(p["kind"] == "same_match_unlinked" for p in mine):
        return FAIL, next(p["message"] for p in mine if p["kind"] == "same_match_unlinked")
    return WARN, " ".join(dict.fromkeys(p["message"] for p in mine))


# ---------------------------------------------------------------- facts from the database
def load_facts(legs: pd.DataFrame, db_path: Path | None = None) -> dict:
    """{leg key: facts} read from the fixture lists, saved predictions and stored prices. Missing tables or rows
    leave the facts empty (the checks then say what is missing)."""
    if legs is None or legs.empty:
        return {}
    keys = [_split_key(k) for k in legs["key"]]
    nba_ids = sorted({g for lg, g, _ in keys if lg == "nba"})
    league_ids = sorted({(lg, g) for lg, g, _ in keys if lg and lg != "nba"})
    fx, preds, lg_games, lg_preds, nba_odds = {}, {}, {}, {}, {}
    if nba_ids:
        q = ",".join("?" * len(nba_ids))
        try:
            f = read_sql(f"SELECT game_id, tipoff_utc, home_team, away_team, status FROM fixtures WHERE game_id IN ({q})",
                         tuple(nba_ids), path=db_path)
            fx = {r["game_id"]: r for r in f.to_dict(orient="records")}
        except Exception:  # noqa: BLE001
            fx = {}
        try:
            p = read_sql(f"SELECT game_id, created_at, settled_at FROM predictions WHERE game_id IN ({q}) "
                         "ORDER BY prediction_id", tuple(nba_ids), path=db_path)
            preds = {r["game_id"]: r for r in p.drop_duplicates("game_id", keep="last").to_dict(orient="records")}
        except Exception:  # noqa: BLE001
            preds = {}
        nba_odds = _nba_odds_times(nba_ids, db_path)
    if league_ids:
        try:
            g = read_sql("SELECT league, game_id, tipoff_utc, home_name, away_name, status, updated_at, "
                         "total_line FROM league_games", path=db_path)
            lg_games = _rows_of(g, league_ids)
        except Exception:  # noqa: BLE001
            lg_games = {}
        try:
            p = read_sql("SELECT league, game_id, created_at, settled_at FROM league_predictions ORDER BY prediction_id",
                         path=db_path)
            lg_preds = _rows_of(p.drop_duplicates(["league", "game_id"], keep="last"), league_ids)
        except Exception:  # noqa: BLE001
            lg_preds = {}
    goal_recs = {}
    if any(_source(leg) == "goals record" for leg in legs.to_dict(orient="records")):
        try:
            from nba_edge.leagues.goals import saved_predictions
            goal_recs = {(r["league"], str(r["game_id"]), r["market"]): r
                         for r in saved_predictions(db_path).to_dict(orient="records")}
        except Exception:  # noqa: BLE001
            goal_recs = {}
    out = {}
    for leg in legs.to_dict(orient="records"):
        lg, gid, _code = _split_key(leg.get("key"))
        if lg == "nba":
            f, p = fx.get(gid), preds.get(gid)
            out[leg["key"]] = {
                "fixture_found": f is not None, "fixture_status": f and f.get("status"),
                "fixture_tipoff": f and f.get("tipoff_utc"),
                "fixture_teams": (f.get("home_team"), f.get("away_team")) if f else None,
                "prediction_found": p is not None, "prediction_at": p and p.get("created_at"),
                "prediction_settled": _present(p, "settled_at"),
                "odds_at": nba_odds.get((gid, leg.get("side")))}
        else:
            g, p = lg_games.get((lg, gid)), lg_preds.get((lg, gid))
            src = _source(leg)
            if src == "goals screener":
                pred_found, pred_at, settled = g is not None, g and g.get("updated_at"), False
            elif src == "goals record":
                p = goal_recs.get((lg, gid, _code))
                pred_found, pred_at, settled = p is not None, p and p.get("created_at"), _present(p, "settled_at")
            else:
                pred_found, pred_at, settled = p is not None, p and p.get("created_at"), _present(p, "settled_at")
            has_price = _num(leg.get("price")) is not None
            odds_at = None
            if has_price:
                odds_at = (g and g.get("updated_at")) if src == "goals screener" else (p and p.get("created_at"))
            out[leg["key"]] = {
                "fixture_found": g is not None, "fixture_status": g and g.get("status"),
                "fixture_tipoff": g and g.get("tipoff_utc"),
                "fixture_teams": (g.get("home_name"), g.get("away_name")) if g else None,
                "prediction_found": pred_found, "prediction_at": pred_at, "prediction_settled": settled,
                "odds_at": odds_at}
    return out


def _rows_of(table: pd.DataFrame, games: list[tuple]) -> dict:
    """{(league, game id): row} for ``games``. The other rows, tens of thousands of them, are left out before the table is
    taken apart, which is the slow part."""
    want = set(games)
    keep = np.fromiter((x in want for x in zip(table["league"], table["game_id"].astype(str), strict=True)), bool, len(table))
    return {(r["league"], str(r["game_id"])): r for r in table[keep].to_dict(orient="records")}


def _nba_odds_times(game_ids: list[str], db_path) -> dict:
    """{(game_id, side): when the best stored pre-tipoff moneyline on that side was captured} (the price the pool
    shows is the best current price across bookmakers)."""
    try:
        from nba_edge.markets.ingest import load_quotes
        q = load_quotes(db_path)
    except Exception:  # noqa: BLE001
        return {}
    if q.empty:
        return {}
    q = q[(q["market_key"] == "moneyline") & (q["pre_tipoff"] == 1) & q["effective_game_id"].isin(game_ids)]
    if q.empty:
        return {}
    q = q.sort_values("captured_at_utc").drop_duplicates(["effective_game_id", "bookmaker", "selection"], keep="last")
    best = q.sort_values("decimal_odds").groupby(["effective_game_id", "selection"]).tail(1)
    return {(r.effective_game_id, r.selection): r.captured_at_utc for r in best.itertuples()}


# ---------------------------------------------------------------- the checks
_DONE = {"final", "final_et", "live", "retired", "defaulted", "walkover"}
_OFF = {"postponed", "cancelled", "canceled"}


def fixture_check(leg: dict, f: dict) -> tuple[str, str]:
    if not f.get("fixture_found"):
        return FAIL, "The match is not in the app's fixture list."
    st = str(f.get("fixture_status") or "").lower()
    if st in _OFF:
        return FAIL, f"The match is {st}."
    if st in _DONE:
        return FAIL, "The match has started or finished." if st == "live" else "The match is finished."
    t = teams(leg.get("sport"), leg.get("match"))
    ft = f.get("fixture_teams")
    if t and ft and all(ft):
        from nba_edge.teams import full_name
        names = {_norm(x) for x in t}
        fixture_names = {_norm(full_name(x)) if leg.get("sport") == "NBA" else _norm(x) for x in ft}
        if names != fixture_names:
            return FAIL, "The fixture list shows different teams for this match."
    return PASS, "Scheduled."


def start_time_check(leg: dict, f: dict, now: pd.Timestamp) -> tuple[str, str]:
    t = _ts(leg.get("t"))
    if t is None:
        return FAIL, "Kick-off time is missing or unreadable."
    if t <= now:
        return FAIL, "Kick-off has passed."
    ft = _ts(f.get("fixture_tipoff"))
    if ft is not None and abs((ft - t).total_seconds()) / 60 > kickoff_moved_minutes():
        return WARN, (f"The fixture list now has kick-off at {ft:%b %d %H:%M} UTC, not {t:%b %d %H:%M} UTC. "
                      "Check the time before you rely on this leg.")
    hours = _hours(t, now)
    return PASS, f"Kicks off in {hours:.0f} hours." if hours < 72 else f"Kicks off in {hours / 24:.0f} days."


def settlement_check(leg: dict, f: dict) -> tuple[str, str]:
    if f.get("prediction_settled"):
        return FAIL, "The prediction is already settled."
    if str(f.get("fixture_status") or "").lower() in {"final", "final_et"}:
        return FAIL, "The match already has a result."
    return PASS, "Not settled."


def prediction_freshness_check(leg: dict, f: dict, now: pd.Timestamp) -> tuple[str, str]:
    what = "match data behind this estimate" if _source(leg) == "goals screener" else "prediction"
    if not f.get("prediction_found"):
        return FAIL, f"The {what} was not found."
    at = _ts(f.get("prediction_at"))
    if at is None:
        return UNKNOWN, f"The {what} has no readable time."
    age = _hours(now, at)
    if age > prediction_max_age_hours():
        return WARN, (f"The {what} is {age:.0f} hours old (limit {prediction_max_age_hours():.0f}). A refresh may "
                      "have been missed.")
    return PASS, f"The {what} is {max(age, 0):.0f} hours old."


def odds_freshness_check(leg: dict, f: dict, now: pd.Timestamp) -> tuple[str, str]:
    if _num(leg.get("price")) is None:
        return WARN, "No price stored for this leg. Check the bookmaker's price before you add it."
    at = _ts(f.get("odds_at"))
    if at is None:
        return UNKNOWN, "The price has no readable time."
    age = _hours(now, at)
    if age > odds_max_age_hours():
        return WARN, (f"The price is {age:.0f} hours old (limit {odds_max_age_hours():.0f}). It is a reference; "
                      "the bookmaker's price may have moved.")
    return PASS, f"The price is {max(age, 0) * 60:.0f} minutes old."


def market_availability_check(leg: dict) -> tuple[str, str]:
    from nba_edge.mixed_slip import SPORTS, describe
    sport = leg.get("sport")
    notes = []
    if _num(leg.get("price")) is None:
        notes.append("No free feed in the app prices this leg.")
    if sport not in SPORTS:
        notes.append("Not supported on the mixed SportyBet slip (NBA, college basketball and football only).")
    elif describe(sport, leg.get("side"), "")[2]:
        notes.append("The mixed SportyBet slip has no description for this market.")
    if notes:
        return WARN, " ".join(notes)
    return PASS, "Priced by a free feed; the mixed SportyBet slip knows where to find it."


def check_legs(legs: pd.DataFrame, now=None, db_path: Path | None = None, calibration: dict | None = None,
               grid_fn=None, facts: dict | None = None) -> tuple[pd.DataFrame, list[dict]]:
    """Every check for every leg. Returns (one row per leg with ``<check>`` status and ``<check>_note`` columns plus
    ``overall``, the related pairs from ``links``). ``calibration`` is ``calibration_table(...)``; when None the
    calibration check reports unknown. Nothing is changed."""
    now = _ts(now or datetime.now(UTC))
    cols = ["key", *[c for k in CHECKS for c in (k, f"{k}_note")], "overall"]
    if legs is None or legs.empty:
        return pd.DataFrame(columns=cols), []
    facts = load_facts(legs, db_path) if facts is None else facts
    pairs = links(legs, grid_fn)
    rows = []
    for leg in legs.to_dict(orient="records"):
        f = facts.get(leg["key"], {})
        res = {"fixture": fixture_check(leg, f), "start_time": start_time_check(leg, f, now),
               "settlement": settlement_check(leg, f),
               "prediction_freshness": prediction_freshness_check(leg, f, now),
               "odds_freshness": odds_freshness_check(leg, f, now),
               "market_availability": market_availability_check(leg),
               "calibration": calibration_check(leg, calibration or {}),
               "correlation": correlation_check(leg["key"], pairs)}
        row = {"key": leg["key"]}
        for k in CHECKS:
            row[k], row[f"{k}_note"] = res[k]
        row["overall"] = max((res[k][0] for k in CHECKS), key=_RANK.get)
        rows.append(row)
    return pd.DataFrame(rows, columns=cols), pairs


def summary(checked: pd.DataFrame, legs: pd.DataFrame, combined: dict | None = None) -> dict:
    """Counts by verdict and the correlation adjustment: the combined probability as shown (``accumulator.combine``,
    same-match football legs linked) against simply multiplying every leg."""
    out = {"legs": len(checked), "fail": int((checked["overall"] == FAIL).sum()) if len(checked) else 0,
           "warn": int((checked["overall"] == WARN).sum()) if len(checked) else 0,
           "unknown": int((checked["overall"] == UNKNOWN).sum()) if len(checked) else 0,
           "pass": int((checked["overall"] == PASS).sum()) if len(checked) else 0,
           "independent_prob": None, "combined_prob": None, "correlation_adjustment": None}
    if legs is not None and len(legs):
        indep = float(np.prod(legs["prob"].astype(float)))
        out["independent_prob"] = indep
        if combined and combined.get("prob") is not None:
            out["combined_prob"] = float(combined["prob"])
            out["correlation_adjustment"] = float(combined["prob"]) / indep if indep > 0 else None
    return out


def combined_record_prob(legs: pd.DataFrame, table: dict) -> tuple[float | None, int]:
    """(product of the legs' record-adjusted chances, how many legs had a record). A leg with no record keeps its
    stated chance. Shown only when ``calibrated_estimate_on()``; legs are multiplied as if unrelated."""
    if legs is None or legs.empty:
        return None, 0
    out, used = 1.0, 0
    for leg in legs.to_dict(orient="records"):
        p, n = record_adjusted(leg, table)
        if p is None:
            p = float(leg["prob"])
        else:
            used += 1
        out *= p
    return out, used


ICONS = {PASS: "✅", WARN: "⚠️", FAIL: "⛔", UNKNOWN: "❔"}


def table_for_display(checked: pd.DataFrame, legs: pd.DataFrame) -> pd.DataFrame:
    """One row per leg: the match, the selection, the overall verdict and each check as icon + short note."""
    if checked is None or checked.empty:
        return pd.DataFrame()
    info = legs.set_index("key")
    rows = []
    for r in checked.to_dict(orient="records"):
        leg = N.row({**info.loc[r["key"]], "key": r["key"]}) if r["key"] in info.index else {}
        row = {"Match": leg.get("match", ""), "Selection": leg.get("market", ""),
               "Overall": f"{ICONS[r['overall']]} {r['overall']}"}
        for k in CHECKS:
            row[CHECK_LABELS[k]] = f"{ICONS[r[k]]} {r[f'{k}_note']}"
        rows.append(row)
    return pd.DataFrame(rows)
