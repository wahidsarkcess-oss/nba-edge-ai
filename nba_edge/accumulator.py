"""Accumulator (combined selection) builder: legs from every sport over the next days, combined probability and price.

Pool of legs (upcoming only):
* soccer goals markets - every Goals Screener market for fixtures in the window. A market whose estimate was saved
  (``goals_predictions``, ~36 h ahead) shows the saved estimate and price; later fixtures, up to a month ahead, show the
  screener's current estimate. Over 2.5 / Under 3.5 carry the bookmaker price when that is the posted total line;
* soccer match result - home / draw / away and double chance from the soccer model (predicted ~36 h ahead), with
  DraftKings prices for home / draw / away;
* NBA, NFL, NHL and college basketball - the model's pick with the price saved at prediction (~24-36 h ahead).
  NBA chances are adjusted for the model's live record (``ml.live_calibration``), and each NBA leg says whether
  its price beats the market's fair price under the moneyline rule (``markets.moneyline_rule``); without that the
  NBA pick is a lean, not a value bet;
* college basketball Over/Under - the pick of ``leagues.playable``, which SportyBet keeps open when it locks the winner.
  No price is stored for these lines;
* tennis - the likelier player of every match whose start time is known (``leagues.tennis``). There are no tennis odds.

Legs from different matches are treated as independent: combined probability = product of the legs' probabilities;
combined price = product of the legs' prices when every leg has one. Full-time football legs from the same match are
linked through the score model (``nba_edge.linked_legs``); a slip with linked legs has no combined price, because
bookmakers price same-match combinations themselves. Real accumulators also carry the bookmaker's margin on every
leg, so a long one is rarely good value even when each leg is likely.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from nba_edge import more_football as F
from nba_edge import sportybet_names as N
from nba_edge.db import read_sql
from nba_edge.leagues import LEAGUES, TENNIS

_edge_source_mtime = os.path.getmtime(__file__)   # for ui.fresh: loaded again only when an update changed this file
ET = ZoneInfo("America/New_York")   # the day of the track record
GH = ZoneInfo("Africa/Accra")       # the times shown: SportyBet Ghana's clock
COLS = ["key", "match_key", "sport", "competition", "match", "t", "market", "side", "prob", "price", "source"]
# NBA legs also carry these (other legs get NaN / False): the price check of the moneyline rule
NBA_EXTRA = ["value", "beats_market"]
# whether a college game is on a neutral court (False for other legs): SportyBet can list its teams the other way round
COLLEGE_EXTRA = ["neutral"]
# the smallest odds at which a football result is worth taking, by another bookmaker's prices (``lowest_odds``). The pool has this
# column whenever it has football, and it is empty (NaN) where the number is not known
LOWEST = "lowest_odds"
# statuses that make a leg void: 90-minute markets can't be graded after extra time, and in tennis most bookmakers void a match
# that a player gives up
NO_RESULT = ("postponed", "cancelled", "final_et", "retired", "defaulted", "walkover")
# the side of an Over/Under on points holds its line, "over141.5": a saved leg is graded at the line it was saved with
_POINTS = re.compile(r"(over|under)(\d+(?:\.\d+)?)")


def points_line(side) -> tuple[str, float] | None:
    """("over", 141.5) for the side of an Over/Under on points; None for any other side."""
    m = _POINTS.fullmatch(side) if isinstance(side, str) else None
    return (m[1], float(m[2])) if m else None


# what a leg is about, in the order of the Builder's quick filter (other sports follow under their own name)
COLLEGE_POINTS = "College Over/Under"
KINDS = (COLLEGE_POINTS, "Football goals", "Football results", "NBA", "Tennis", "College winners", "NFL", "NHL")


def kind(sport, side) -> str:
    """The quick filter's group of a leg, from its sport and its ``side`` code."""
    if sport == "Soccer":
        return "Football results" if side in ("home", "draw", "away", "dc1x", "dc12", "dcx2") else "Football goals"
    if sport == LEAGUES["ncaab"]["short"]:
        return COLLEGE_POINTS if points_line(side) else "College winners"
    return str(sport)


# the parts of the day by the hour of the start in Ghana, in the order they are shown; NBA and college games start at night
DAY_PARTS = {"Morning": (6, 12), "Afternoon": (12, 18), "Evening": (18, 24), "Night": (0, 6)}


def day_part(times: pd.Series) -> pd.Series:
    """The part of the day (``DAY_PARTS``) in which each start falls."""
    names = {hour: name for name, (a, b) in DAY_PARTS.items() for hour in range(a, b)}
    return pd.to_datetime(times, utc=True).dt.tz_convert(GH).dt.hour.map(names)


def _saved_goals(db_path) -> dict:
    """{(league, game_id, market): the latest saved, unsettled goals prediction} (``goals_predictions``)."""
    from nba_edge.leagues.goals import saved_predictions
    try:
        p = saved_predictions(db_path)
    except Exception:  # noqa: BLE001 - a database without the table (or unreadable) has no saved goals predictions
        return {}
    if p.empty:
        return {}
    p = p[p["settled_at"].isna()]
    return {(r["league"], str(r["game_id"]), r["market"]): r for r in p.to_dict(orient="records")}


def _soccer_goals(now, end, db_path, goals=None) -> pd.DataFrame:
    """Goals legs. A market with a saved goals prediction (made ~36 h before kick-off) shows that record's
    probability, price and kick-off (source "goals record", traceable like the model's result legs); every other
    market shows the screener's current estimate (source "goals screener", not traceable)."""
    from nba_edge.leagues.goals import EXTRA, MARKETS, leg_price, screen
    df = goals() if goals else screen(db_path=db_path)
    if df.empty:
        return pd.DataFrame(columns=COLS)
    up = df[(df["status"] == "scheduled") & (df["t"] > now) & (df["t"] <= end)]
    saved = _saved_goals(db_path) if len(up) else {}
    rows = []
    for r in up.to_dict(orient="records"):
        for m, label in {**MARKETS, **EXTRA}.items():
            p = r.get(f"p_{m}")
            if p is None or pd.isna(p) or m.startswith("dc"):   # double chance comes from the model pool below
                continue
            base = {"key": f"{r['league']}:{r['game_id']}:{m}", "match_key": f"{r['league']}:{r['game_id']}",
                    "sport": "Soccer", "competition": LEAGUES[r["league"]]["label"],
                    "match": f"{r['home_name']} vs {r['away_name']}", "market": label, "side": m}
            rec = saved.get((r["league"], str(r["game_id"]), m))
            t_rec = pd.to_datetime(rec.get("tipoff_utc"), utc=True, errors="coerce") if rec else None
            if rec is not None and pd.notna(t_rec):
                rows.append({**base, "t": t_rec, "prob": float(rec["prob"]), "price": rec.get("price"),
                             "source": "goals record"})
            else:
                rows.append({**base, "t": r["t"], "prob": float(p), "price": leg_price(m, r),
                             "source": "goals screener"})
    return pd.DataFrame(rows, columns=COLS)


def _league_picks(now, end, db_path) -> pd.DataFrame:
    from nba_edge.leagues import playable
    p = read_sql("SELECT * FROM league_predictions ORDER BY prediction_id", path=db_path)
    if p.empty:
        return pd.DataFrame(columns=COLS)
    p = p[~p["league"].isin(TENNIS)].drop_duplicates(["league", "game_id"], keep="last")
    p["t"] = pd.to_datetime(p["tipoff_utc"], utc=True, errors="coerce")
    p = p[(p["t"] > now) & (p["t"] <= end) & p["settled_at"].isna()]
    points = {}
    for league in playable.LEAGUES:
        q = playable.add(p[p["league"] == league], db_path)
        points |= {(league, g): (play, prob) for g, play, prob in zip(q["game_id"], q["play"], q["play_prob"])
                   if isinstance(play, str)}
    rows = []
    for r in p.to_dict(orient="records"):
        cfg = LEAGUES.get(r["league"], {})
        base = {"match_key": f"{r['league']}:{r['game_id']}", "competition": cfg.get("label", r["league"]), "t": r["t"],
                "source": "model"}
        h, a = r.get("home_name") or r["home_abbr"], r.get("away_name") or r["away_abbr"]
        ph = float(r["home_win_prob"])
        d = r.get("draw_prob")
        if d is not None and not pd.isna(d):   # soccer: result and double chance
            d = float(d)
            pa = 1 - ph - d
            legs = [("home", f"{h} to win", ph, r.get("ml_home")), ("draw", "Draw", d, r.get("ml_draw")),
                    ("away", f"{a} to win", pa, r.get("ml_away")),
                    ("dc1x", f"{h} or draw (1X)", ph + d, np.nan), ("dc12", "No draw (12)", ph + pa, np.nan),
                    ("dcx2", f"{a} or draw (X2)", d + pa, np.nan)]
            for k, label, prob, price in legs:
                rows.append({**base, "key": f"{base['match_key']}:{k}", "sport": "Soccer", "match": f"{h} vs {a}",
                             "market": label, "side": k, "prob": prob, "price": price})
        else:   # two-way leagues: the model's pick
            home = ph >= 0.5
            base |= {"sport": cfg.get("short", r["league"]), "match": f"{a} @ {h}",
                     "neutral": r["league"] in playable.LEAGUES and r.get("neutral") == 1}
            rows.append({**base, "key": f"{base['match_key']}:pick", "market": f"{h if home else a} to win",
                         "side": "home" if home else "away", "prob": ph if home else 1 - ph,
                         "price": r.get("ml_home") if home else r.get("ml_away")})
            if (r["league"], r["game_id"]) in points:
                play, prob = points[r["league"], r["game_id"]]             # "Over 141.5"
                rows.append({**base, "key": f"{base['match_key']}:points", "market": f"{play} points",
                             "side": play.lower().replace(" ", ""), "prob": prob, "price": np.nan})
    return pd.DataFrame(rows, columns=COLS + COLLEGE_EXTRA)


def _tennis_picks(now, end, db_path) -> pd.DataFrame:
    """Tennis legs with the match's start as it stands now. A match without a start time yet is left out: nothing would
    tell when it has begun."""
    from nba_edge.leagues import tennis
    p = tennis.picks(db_path)
    p = p[(p["t"] > now) & (p["t"] <= end) & (p["status"] == "scheduled") & (p["time_known"] == 1)]
    rows = [{"key": f"{r['league']}:{r['game_id']}:pick", "match_key": f"{r['league']}:{r['game_id']}", "sport": "Tennis",
             "competition": f"Tennis - {tennis.tournament(r['league'], r['event'])}",
             "match": f"{r['home_name']} vs {r['away_name']}", "t": r["t"], "market": f"{r['pick']} to win",
             "side": r["side"], "prob": float(r["prob"]), "price": np.nan, "source": "model"} for r in p.to_dict("records")]
    return pd.DataFrame(rows, columns=COLS)


def _nba_picks(now, end, db_path) -> pd.DataFrame:
    from nba_edge.teams import full_name
    p = read_sql("SELECT * FROM predictions WHERE game_id IS NOT NULL ORDER BY prediction_id", path=db_path)
    if p.empty:
        return pd.DataFrame(columns=COLS)
    p = p.drop_duplicates("game_id", keep="last")
    p["t"] = pd.to_datetime(p["tipoff_utc"], utc=True, errors="coerce")
    p = p[(p["t"] > now) & (p["t"] <= end) & p["settled_at"].isna()]
    prices = _nba_prices(p, db_path)
    fair = _nba_fair(p, db_path)
    rows = []
    for r in p.to_dict(orient="records"):
        ph = _nba_shown_prob(r, db_path)
        home = ph >= 0.5
        side = "home" if home else "away"
        team = r["home_team"] if home else r["away_team"]
        price = prices.get((r["game_id"], side), np.nan)
        f_home = fair.get(r["game_id"])
        value = (price * (f_home if home else 1 - f_home) - 1) if f_home is not None and pd.notna(price) else np.nan
        rows.append({"key": f"nba:{r['game_id']}:pick", "match_key": f"nba:{r['game_id']}", "sport": "NBA",
                     "competition": "NBA", "match": f"{full_name(r['away_team'])} @ {full_name(r['home_team'])}",
                     "t": r["t"], "market": f"{full_name(team)} to win", "side": side,
                     "prob": float(ph if home else 1 - ph), "price": price, "source": "model",
                     "value": value, "beats_market": _passes_price_rule(value)})
    return pd.DataFrame(rows, columns=COLS + NBA_EXTRA)


def _nba_shown_prob(r: dict, db_path) -> float:
    """The NBA home-win chance adjusted for the model's live record (``ml.live_calibration``).

    Predictions saved since that change already hold the adjusted chance (the raw one is in details_json); older
    ones are adjusted here with the calibration fitted on games before the leg's date. The picked side never
    changes."""
    import json

    from nba_edge.ml import live_calibration as LC
    p = float(r["home_win_prob"])
    try:
        if json.loads(r.get("details_json") or "{}").get("raw_home_win_prob") is not None:
            return p
    except (TypeError, ValueError):
        pass
    try:
        cal = _cal_cache(r["model_version"], str(r["game_date"])[:10], db_path)
    except Exception:  # noqa: BLE001 - fall back to the stored chance
        return p
    return LC.adjust(p, cal)


_CAL: dict = {}


def _cal_cache(version: str, before: str, db_path) -> dict:
    from nba_edge.ml import live_calibration as LC
    k = (version, before, str(db_path))
    if k not in _CAL:
        _CAL[k] = LC.live_calibration(version, before=before, db_path=db_path)
    return _CAL[k]


def _nba_fair(p: pd.DataFrame, db_path) -> dict:
    """{game_id: the market's fair home-win chance} (Pinnacle's no-vig chance, else the median of 3+ bookmakers),
    as used by the moneyline price rule."""
    if p.empty:
        return {}
    try:
        from nba_edge.cloud.notify import moneyline_edges
        edges = moneyline_edges(p, db_path)
    except Exception:  # noqa: BLE001 - prices are optional
        return {}
    out = {}
    for r in p.itertuples():
        e = edges.get(r.prediction_id)
        if e and e.get("fair") is not None and e.get("value_side"):
            out[r.game_id] = float(e["fair"]) if e["value_side"] == "home" else 1 - float(e["fair"])
    return out


def _passes_price_rule(value) -> bool:
    """True when the leg's price beats the market's fair price by the moneyline rule's margin (2-10 % by default)."""
    from nba_edge.markets import moneyline_rule as ML
    if value is None or pd.isna(value):
        return False
    hi = ML.max_value()
    return bool(value >= ML.min_value() and (hi <= 0 or value <= hi))


def _nba_prices(p: pd.DataFrame, db_path) -> dict:
    """Best current pre-tipoff moneyline per side from the stored NBA odds."""
    if p.empty:
        return {}
    try:
        from nba_edge.markets.ingest import load_quotes
        q = load_quotes(db_path)
    except Exception:  # noqa: BLE001 - prices are optional
        return {}
    if q.empty:
        return {}
    q = q[(q["market_key"] == "moneyline") & (q["pre_tipoff"] == 1) & q["effective_game_id"].isin(p["game_id"])]
    q = q.sort_values("captured_at_utc").drop_duplicates(["effective_game_id", "bookmaker", "selection"], keep="last")
    best = q.groupby(["effective_game_id", "selection"])["decimal_odds"].max()
    return {k: float(v) for k, v in best.items()}


def pool(days: int = 5, now: datetime | None = None, db_path: Path | None = None,
         goals: Callable[[], pd.DataFrame] | None = None) -> pd.DataFrame:
    """Every selectable leg tipping off in the next ``days`` days, most likely first. ``goals`` can give a stored
    ``leagues.goals.screen()`` table, so that the pages of the app do not each work it out again."""
    now = now or datetime.now(UTC)
    end = now + timedelta(days=days)
    parts = [_nba_picks(now, end, db_path), _league_picks(now, end, db_path), _tennis_picks(now, end, db_path),
             _soccer_goals(now, end, db_path, goals)]
    parts = [x for x in parts if not x.empty]
    if not parts:
        return pd.DataFrame(columns=COLS)
    out = pd.concat(parts, ignore_index=True).reindex(columns=COLS + NBA_EXTRA + COLLEGE_EXTRA)
    for c in ("price", "value"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    for c in ("beats_market", "neutral"):
        out[c] = out[c].eq(True)
    if out["sport"].eq("Soccer").any():
        out[LOWEST] = lowest_odds(out, db_path)
    return out.sort_values(["prob", "t"], ascending=[False, True]).reset_index(drop=True)


MIN_ODDS = 1.25      # what the pages offer first: a pick that pays less, such as Under 5.5 goals at 1.03, adds little


def worth(p: pd.DataFrame) -> pd.Series:
    """The decimal odds each selection counts with: the stored bookmaker price, or 1 / its chance where there is none. For
    football goals the lower of the two: their chance is mostly the league's average, and a bookmaker that pays much more
    than it is worth is usually right (``leagues.goals.MODEL_WEIGHT_DEFAULT``)."""
    fair, price = 1 / p["prob"].astype(float), pd.to_numeric(p["price"], errors="coerce")
    sides = p["side"] if "side" in p else [None] * len(p)
    goals = np.array([kind(*x) == "Football goals" for x in zip(p["sport"], sides)], dtype=bool)
    return price.where(price.notna() & ~(goals & (price > fair)), fair).round(2)


def lowest_odds(p: pd.DataFrame, db_path: Path | None = None) -> pd.Series:
    """The lowest odds to take for each selection (``price_check.least_odds``), from the newest stored prices of its match in
    ``league_games``, read once for all matches. NaN for other sports and markets, which were not tested, and where a price is missing."""
    from nba_edge.price_check import RESULT_PARTS, least_odds
    out = pd.Series(np.nan, index=p.index, dtype=float)
    rows = p[p["sport"].eq("Soccer") & p["side"].isin(list(RESULT_PARTS))]
    if rows.empty:
        return out
    ids = sorted({k.partition(":")[2] for k in rows["match_key"]})
    try:
        g = read_sql("SELECT league, game_id, ml_home, ml_draw, ml_away FROM league_games WHERE game_id IN "
                     f"({','.join('?' * len(ids))})", tuple(ids), path=db_path)
    except Exception:  # noqa: BLE001 - prices are optional
        return out
    least = {f"{r.league}:{r.game_id}": least_odds(r.ml_home, r.ml_draw, r.ml_away) for r in g.itertuples(index=False)}
    out.loc[rows.index] = [least.get(m, {}).get(side, np.nan) for m, side in zip(rows["match_key"], rows["side"])]
    return out


STRONG = (1.10, 1.49)     # the stored odds of a strong football favourite to win


def strong(p: pd.DataFrame) -> pd.Series:
    """Which selections are a strong favourite: a football team to win whose stored bookmaker price is in ``STRONG``. Without a
    stored price it is none: 1 / the chance never stands in for it. On past matches such picks lost about 1 per 100 staked, double
    chance about 6."""
    if p.empty or "side" not in p:
        return pd.Series(False, index=p.index, dtype=bool)
    price = pd.to_numeric(p["price"], errors="coerce").astype(float).round(2)
    return p["sport"].eq("Soccer") & p["side"].isin(["home", "away"]) & price.between(*STRONG)


def favourites_first(p: pd.DataFrame) -> pd.DataFrame:
    """The same selections in another order: the strong favourites (``strong``), the most likely first, and then all others in the
    order they had. No row is added, dropped or changed. ``pool`` itself keeps its order, because other pages use it."""
    first = strong(p).to_numpy()
    if not first.any():
        return p
    likely = np.argsort(-p["prob"].to_numpy(dtype=float)[first], kind="stable")
    return p.iloc[np.concatenate([np.flatnonzero(first)[likely], np.flatnonzero(~first)])]


def spread(p: pd.DataFrame, picked: pd.DataFrame | None = None) -> pd.DataFrame:
    """The same selections in another order: the first one of every league, then every league's second, and so on, so
    that the legs of a slip do not all hang on one league. ``picked``: legs that are taken already count for theirs. In
    tennis the men and the women are a league each, however many tournaments they play."""
    def leagues(x: pd.DataFrame) -> pd.Series:
        return x["competition"].str.replace(r"^Tennis - .* \(", "Tennis (", regex=True)
    league, taken = leagues(p), {} if picked is None else leagues(picked).value_counts().to_dict()
    turn = league.groupby(league).cumcount() + [taken.get(c, 0) for c in league]
    return p.loc[turn.sort_values(kind="stable").index]


def beats(x) -> bool:
    """True only for a real True flag (NaN, None and missing are False)."""
    return isinstance(x, (bool, np.bool_)) and bool(x)


def label(r: dict) -> str:
    """'Wed Dec 23 17:30 · match · selection (72%) @ 1.50', the kick-off in Ghana time."""
    when = pd.Timestamp(r["t"]).tz_convert(GH).strftime("%a %b %d %H:%M").replace(" 0", " ")
    price = f" @ {r['price']:.2f}" if pd.notna(r.get("price")) else ""
    tag = " · beats market price" if beats(r.get("beats_market")) else ""
    return f"{when} · {r['match']} · {r['market']} ({r['prob']:.0%}){price}{tag}"


def combine(legs: pd.DataFrame, grid_fn=None, db_path: Path | None = None) -> dict:
    """Combined probability, fair price, combined bookmaker price (if every leg is priced and no two legs share a
    match) and EV. Same-match legs are linked through the score model; ``grid_fn(match_key)`` gives the score grid
    (default: fitted from the database)."""
    if legs.empty:
        return {"legs": 0}
    linked = []
    probs = []
    for mk, grp in legs.groupby("match_key", sort=False):
        if len(grp) == 1:
            probs.append(float(grp["prob"].iloc[0]))
            continue
        probs.append(_linked_group(mk, grp, grid_fn, db_path, linked))
    prob = float(np.prod(probs))
    priced = legs["price"].notna().all() and not linked
    price = float(np.prod(legs["price"])) if priced else None
    return {"legs": len(legs), "prob": prob, "fair_price": 1 / prob if prob > 0 else None, "price": price,
            "ev": prob * price - 1 if price else None, "priced_legs": int(legs["price"].notna().sum()),
            "linked": linked}


def _linked_group(mk, grp: pd.DataFrame, grid_fn, db_path, linked: list) -> float:
    from nba_edge import linked_legs as L
    sports = grp["sport"] if "sport" in grp else pd.Series([None] * len(grp))
    sides = grp["side"] if "side" in grp else pd.Series([None] * len(grp))
    if not all(L.can_link(a, b) for a, b in zip(sports, sides)):
        raise ValueError("only one leg per match, except full-time football markets, which are linked through "
                         "the score model")
    if sides.duplicated().any():
        raise ValueError("the same selection is in the slip twice")
    grid = (grid_fn or L.GridSource(db_path))(mk)
    if grid is None:
        match = N.row({"match_key": mk, "match": grp["match"].iloc[0]})["match"] if "match" in grp else mk
        raise ValueError(f"the score model has no rating for this match yet, so its legs cannot be linked: {match}")
    p = L.linked_prob(grp["prob"], list(sides), grid)
    apart = float(np.prod(grp["prob"]))
    linked.append({"match_key": mk, "match": grp["match"].iloc[0] if "match" in grp else mk, "legs": len(grp),
                   "independent": apart, "linked": p})
    return p


def chance(p: float | None, digits: int = 0) -> str:
    """How the app says the chance of a whole slip: "11%", and under 1% as "1 in 808", because a long slip would be "0%" otherwise, which
    it isn't. Three figures are enough for it: the chance is an estimate, and a small error of every leg goes into it."""
    if p is None or pd.isna(p):
        return "-"
    if p >= .01:
        return f"{p:.{digits}%}"
    if p < 1e-6:
        return "under 1 in a million"
    n = 1 / p
    return f"1 in {round(n) if n < 1000 else int(float(f'{n:.3g}')):,}"


def total(odds: float) -> str:
    """The odds of a whole slip: "4.07", "70,064.92", and from a million on without decimals, so that they stay on one line on a phone."""
    return f"{odds:,.{0 if odds >= 1_000_000 else 2}f}"


def history_check(goals_df: pd.DataFrame, legs: int, since=None) -> dict | None:
    """How often a ``legs``-leg soccer goals accumulator would have won: each past day, the ``legs`` strongest
    best selections (Top 10 rules) as they looked before kick-off. Returns days, wins, win rate and the average
    combined estimate."""
    from nba_edge.leagues.goals import TOP_MIN_PASSES
    if goals_df.empty or legs < 1:
        return None
    s = goals_df[(goals_df["status"] == "final") & (goals_df["passes"].fillna(-1) >= TOP_MIN_PASSES)
                 & goals_df["best_hit"].notna()].copy()
    if since is not None:
        s = s[s["t"] >= pd.Timestamp(since, tz="UTC")]
    if s.empty:
        return None
    s["day"] = s["t"].dt.tz_convert(ET).dt.date
    s = s.sort_values(["best_prob", "passes", "league_goals"], ascending=False).groupby("day").head(legs)
    g = s.groupby("day").agg(n=("best_hit", "size"), won=("best_hit", "min"), est=("best_prob", "prod"))
    g = g[g["n"] == legs]
    if g.empty:
        return None
    return {"days": len(g), "wins": int(g["won"].sum()), "win_rate": float(g["won"].mean()),
            "avg_estimate": float(g["est"].mean())}


# ---------------------------------------------------------------- saved accumulators (tracking)
SLIPS_ASSET = "accumulators.json"   # kept on the data-store release; written by the app, read by the pipeline


def _write_token() -> str | None:
    import os
    return os.environ.get("NBA_EDGE_STORAGE_WRITE_TOKEN")


def can_save() -> bool:
    return bool(_write_token())


def load_slips(include_deleted: bool = False, token: str | None = None) -> list[dict]:
    """Saved accumulators. Showing them uses the app's read token; a save or a removal passes the write token, so it
    keeps working when only the read token is wrong or expired (the saved mixed slips work the same way)."""
    from nba_edge.cloud import storage
    slips = storage.read_json(SLIPS_ASSET, token=token) or []
    return slips if include_deleted else [s for s in slips if not s.get("deleted")]


def _write(slips: list[dict]) -> None:
    from nba_edge.cloud import storage
    storage.write_json(SLIPS_ASSET, slips, token=_write_token())


def save_slip(name: str, legs: pd.DataFrame, now: datetime | None = None, grid_fn=None) -> dict:
    """Store an accumulator (legs as they were when saved: probability and price)."""
    import uuid
    c = combine(legs, grid_fn)
    now = now or datetime.now(UTC)
    slip = {"id": uuid.uuid4().hex[:12], "name": (name or "").strip() or f"{c['legs']}-leg accumulator",
            "created_at": now.isoformat(timespec="seconds"), "prob": c["prob"], "price": c["price"],
            "linked_matches": len(c["linked"]),
            "legs": [{"key": r["key"], "match_key": r["match_key"], "sport": r["sport"], "competition": r["competition"],
                      "match": r["match"], "t": pd.Timestamp(r["t"]).isoformat(), "market": r["market"],
                      "side": r["side"], "prob": float(r["prob"]),
                      "price": None if pd.isna(r["price"]) else float(r["price"])} for r in legs.to_dict("records")]}
    slips = load_slips(include_deleted=True, token=_write_token())
    slips.append(slip)
    _write(slips)
    return slip


def delete_slip(slip_id: str) -> None:
    slips = load_slips(include_deleted=True, token=_write_token())
    for s in slips:
        if s["id"] == slip_id:
            s["deleted"] = True
    _write(slips)


def _leg_status(leg: dict, games: dict, ht: dict, nba: dict) -> str:
    """won / lost / void / pending for one leg, from stored final scores. ``ht``: the goals of the first half, both teams together. The
    markets of ``football_markets`` need them by team, as ``home_ht`` and ``away_ht`` of the game, and those of ``stats_markets`` its
    ``facts`` (``match_facts``)."""
    from nba_edge.leagues.goals import _extra_hits, _hits
    league, game_id, code = leg["key"].split(":", 2)
    if league == "nba":
        g = nba.get(game_id)
        if not g:
            return "pending"
        if g["status"] in ("postponed", "cancelled"):
            return "void"
        if g["status"] != "final" or g["home_score"] is None:
            return "pending"
        home_won = g["home_score"] > g["away_score"]
        return "won" if home_won == (leg["side"] == "home") else "lost"
    g = games.get((league, game_id))
    if not g:
        return "pending"
    if g["status"] in NO_RESULT:
        return "void"
    if g["status"] != "final" or g["home_score"] is None or pd.isna(g["home_score"]):
        return "pending"
    hs, as_ = float(g["home_score"]), float(g["away_score"])
    side = leg["side"]
    if side in ("home", "away") and not LEAGUES.get(league, {}).get("three_way"):
        return "won" if (hs > as_) == (side == "home") else "lost"
    if points := points_line(side):                 # every point counts, overtime included, as on SportyBet
        direction, line = points
        return "void" if hs + as_ == line else "won" if (hs + as_ > line) == (direction == "over") else "lost"
    results = {"home": hs > as_, "draw": hs == as_, "away": as_ > hs}
    if side == "h1o05":
        h = ht.get((league, game_id))
        if h is None:
            return "pending"   # half-time score not collected yet
        return "won" if h >= 1 else "lost"
    results |= {k: bool(v) for k, v in (_hits(hs, as_) | _extra_hits(hs, as_)).items()}
    if F.known(side):
        return F.result(side, hs, as_, (g.get("home_ht"), g.get("away_ht")), g.get("facts"))
    if side not in results:
        return "void"
    return "won" if results[side] else "lost"


def grade(slips: list[dict], db_path: Path | None = None) -> list[dict]:
    """Each slip with per-leg status and overall status (lost if any leg lost; won when every leg is won or void
    and at least one won; void if every leg is void; otherwise pending)."""
    if not slips:
        return []
    g = read_sql("SELECT league, game_id, status, home_score, away_score FROM league_games", path=db_path)
    games = {(r.league, r.game_id): r._asdict() for r in g.itertuples(index=False)}
    h = read_sql("SELECT league, game_id, home_ht + away_ht AS h1, home_ht, away_ht FROM league_halftime", path=db_path)
    ht = {(r.league, r.game_id): r.h1 for r in h.itertuples(index=False)}
    for r in h.itertuples(index=False):
        if (r.league, r.game_id) in games:
            games[r.league, r.game_id] |= {"home_ht": r.home_ht, "away_ht": r.away_ht}
    asked = {(league, game_id) for s in slips for x in s["legs"] if F.STATS == F.source(x["side"]) for league, game_id, _ in [x["key"].split(":", 2)]}
    if asked:                                       # only these need the match's own numbers: corners, cards, players and so on
        from nba_edge.leagues import match_stats
        for k, facts in match_stats.facts_of(asked, db_path).items():
            if k in games:
                games[k]["facts"] = facts
    f = read_sql("SELECT game_id, status, home_score, away_score FROM fixtures", path=db_path)
    nba = {r.game_id: r._asdict() for r in f.itertuples(index=False)}
    out = []
    for s in slips:
        legs = [{**leg, "status": _leg_status(leg, games, ht, nba)} for leg in s["legs"]]
        st = [x["status"] for x in legs]
        if "lost" in st:
            status = "lost"
        elif "pending" in st:
            status = "pending"
        elif all(x == "void" for x in st):
            status = "void"
        else:
            status = "won"
        out.append({**s, "legs": legs, "status": status, "legs_won": st.count("won")})
    return out


def settled_messages(db_path: Path | None = None) -> list[tuple[str, str, str]]:
    """(title, body, notification key) for saved accumulators that have settled and were not reported yet."""
    slips = grade(load_slips(), db_path)
    done = [s for s in slips if s["status"] != "pending"]
    if not done:
        return []
    keys = [f"accumulator:{s['id']}" for s in done]
    sent = set(read_sql(f"SELECT key FROM notification_log WHERE key IN ({','.join('?' * len(keys))})",
                        tuple(keys), path=db_path)["key"])
    out = []
    icon = {"won": "✅", "lost": "❌", "void": "↩️"}
    for s, k in zip(done, keys):
        if k in sent:
            continue
        price = f" @ {s['price']:,.2f}" if s.get("price") else ""
        lines = [f"{icon.get(x['status'], '·')} {x['match']} - {x['market']}" for x in map(N.row, s["legs"])]
        out.append((f"🧾 Accumulator '{s['name']}' {s['status'].upper()} ({s['legs_won']}/{len(s['legs'])} legs){price}",
                    "\n".join(lines) + "\n\n_Informational only._", k))
    return out
