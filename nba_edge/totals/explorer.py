"""Read-only data layer for the NBA Totals Explorer page (Over/Under markets).

Reads only what ingestion already stored (``odds_snapshots`` / ``market_quotes`` / ``odds_observations`` /
``fixtures`` and confirmed ``market_event_mappings``) over a READ-ONLY SQLite connection. Nothing is written,
imported or fetched, and no odds are invented.

Rules
    * Over and Under are paired only within one stored snapshot (one bookmaker payload) AND the exact same line:
      OVER 220.5 is never paired with UNDER 221.0.
    * A missing side, a duplicate outcome for the same line, or an invalid decimal price is flagged; the affected
      price stays empty (None) - nothing is repaired.
    * Periods are kept apart: full-game totals (``total``) and first-half totals (``h1_total``). Quarter totals are
      not a stored market and are reported as unsupported.
    * Bookmakers are identified as provider + region + brand (``market_config.bookmaker_identity``), so the same brand
      from another source or region is never merged. Bookmakers not on the allowlist are shown as unverified and
      excluded from best-price calculations.
    * Timestamps are the stored capture/observation times, never the time the page is opened. Freshness compares the
      latest observation with ``NBA_EDGE_ODDS_STALE_MINUTES`` (default 60); a game that has started is never "Fresh".
    * The best price for a line is a comparison of quoted prices only - not a prediction or a recommendation.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from nba_edge.markets import config as mcfg
from nba_edge.markets.ingest import QUOTES_SQL
from nba_edge.markets.odds_math import InvalidOdds, parse_decimal_odds
from nba_edge.totals import market_config as mc
from nba_edge.totals.data import read_sql_ro

PERIODS = {"total": "Full game", "h1_total": "1st half"}
UNSUPPORTED_PERIODS = ("Quarter totals",)
COMPLETE = "complete"
FRESH, STALE, UNAVAILABLE = "Fresh", "Stale", "Unavailable"

ROW_COLUMNS = ["game_id", "game_date", "matchup", "home_team", "away_team", "tipoff_utc", "fixture_status",
               "market_key", "period", "provider", "bookmaker", "bookmaker_name", "region", "verified", "line",
               "over_odds", "under_odds", "captured_at_utc", "observed_at_utc", "snapshot_id", "pre_tipoff",
               "status", "freshness"]


def _ts(value) -> pd.Timestamp | None:
    t = pd.to_datetime(value, utc=True, errors="coerce")
    return None if pd.isna(t) else t


def _now(now=None) -> pd.Timestamp:
    t = pd.Timestamp(now or datetime.now(UTC))
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _price(value) -> float | None:
    """Valid decimal odds (> 1 and within the totals plausibility bound) or None."""
    try:
        x = parse_decimal_odds(value)
    except InvalidOdds:
        return None
    return x if x <= mc.MAX_DECIMAL_ODDS else None


# ---------------------------------------------------------------- loading (read-only)

def load_quotes(db_path: Path | None = None) -> pd.DataFrame:
    """Stored totals quotes (full game and first half) with fixture context and the latest observation time."""
    q = read_sql_ro(QUOTES_SQL + " WHERE q.market_key IN ('total', 'h1_total') AND COALESCE(s.game_id, mm.game_id) "
                    "IS NOT NULL ORDER BY q.captured_at_utc, q.quote_id", db_path=db_path)
    if q.empty:
        return q
    fx = read_sql_ro("SELECT game_id, game_date, home_team, away_team, tipoff_utc, status AS fixture_status "
                     "FROM fixtures", db_path=db_path)
    obs = read_sql_ro("SELECT snapshot_id, MAX(observed_at_utc) AS observed_at_utc FROM odds_observations "
                      "GROUP BY snapshot_id", db_path=db_path)
    q = q.merge(fx, left_on="effective_game_id", right_on="game_id", how="left", suffixes=("_quote", ""))
    q["game_id"] = q["effective_game_id"]
    q = q.merge(obs, left_on="sid", right_on="snapshot_id", how="left", suffixes=("", "_obs"))
    q["snapshot_id"] = q["sid"]
    q["observed_at_utc"] = q["observed_at_utc"].fillna(q["captured_at_utc"])
    return q


# ---------------------------------------------------------------- pairing

def pair_quotes(q: pd.DataFrame, now=None) -> pd.DataFrame:
    """One row per (snapshot, period, line) with OVER and UNDER side by side. Never pairs different lines."""
    if q is None or q.empty:
        return pd.DataFrame(columns=ROW_COLUMNS)
    now_ts = _now(now)
    stale = pd.Timedelta(minutes=mcfg.stale_minutes())
    rows = []
    for (sid, mkey, line), d in q.groupby(["snapshot_id", "market_key", "line"], dropna=False, sort=True):
        first = d.iloc[0]
        ident = mc.bookmaker_identity(first["provider"], first["bookmaker"])
        sels = d["selection"].tolist()
        problems = []
        if pd.isna(line):
            problems.append("line missing")
        for side in ("over", "under"):
            if sels.count(side) > 1:
                problems.append(f"duplicate {side.upper()} outcome")
        odds = {}
        for side in ("over", "under"):
            vals = d.loc[d["selection"] == side, "decimal_odds"].tolist()
            if len(vals) == 1:
                odds[side] = _price(vals[0])
                if odds[side] is None:
                    problems.append(f"invalid {side.upper()} price")
            else:
                odds[side] = None
                if not vals:
                    problems.append(f"missing {side.upper()}")
        if any(p.startswith("duplicate") for p in problems):
            odds = {"over": None, "under": None}            # ambiguous: no price is shown as if it were genuine
        status = COMPLETE if not problems else "; ".join(problems)
        tip, obs = _ts(first.get("tipoff_utc")), _ts(first.get("observed_at_utc"))
        if odds["over"] is None and odds["under"] is None:
            fresh = UNAVAILABLE
        elif obs is None or (tip is not None and now_ts >= tip) or now_ts - obs > stale:
            fresh = STALE
        else:
            fresh = FRESH
        rows.append({
            "game_id": first["game_id"], "game_date": first.get("game_date"),
            "matchup": f"{first.get('away_team')} @ {first.get('home_team')}",
            "home_team": first.get("home_team"), "away_team": first.get("away_team"),
            "tipoff_utc": first.get("tipoff_utc"), "fixture_status": first.get("fixture_status"),
            "market_key": mkey, "period": PERIODS.get(mkey, mkey), "provider": first["provider"],
            "bookmaker": ident["key"] if ident else f"{first['provider']}:?:{first['bookmaker']}",
            "bookmaker_name": ident["bookmaker_name"] if ident else str(first["bookmaker"]),
            "region": ident["region"] if ident else None, "verified": ident is not None,
            "line": None if pd.isna(line) else float(line), "over_odds": odds["over"], "under_odds": odds["under"],
            "captured_at_utc": first["captured_at_utc"], "observed_at_utc": first.get("observed_at_utc"),
            "snapshot_id": int(sid), "pre_tipoff": first.get("pre_tipoff"), "status": status, "freshness": fresh})
    return pd.DataFrame(rows, columns=ROW_COLUMNS)


def latest_rows(pairs: pd.DataFrame) -> pd.DataFrame:
    """Latest observed pre-tipoff row per (game, period, bookmaker identity, line); post-tipoff rows only if a game
    has nothing captured before tipoff for that bookmaker and line."""
    if pairs.empty:
        return pairs
    p = pairs.assign(_pre=(pairs["pre_tipoff"] == 1).astype(int), _obs=pd.to_datetime(pairs["observed_at_utc"],
                                                                                         utc=True, errors="coerce"))
    p = p.sort_values(["_pre", "_obs", "snapshot_id"])
    keys = ["game_id", "market_key", "bookmaker", "line"]
    return p.groupby(keys, dropna=False, sort=False).tail(1).drop(columns=["_pre", "_obs"]) \
        .sort_values(["tipoff_utc", "matchup", "market_key", "line", "bookmaker"]).reset_index(drop=True)


# ---------------------------------------------------------------- comparisons

def best_prices(latest: pd.DataFrame) -> pd.DataFrame:
    """Highest OVER and UNDER decimal odds per (game, period, exact line), from complete, valid, verified markets."""
    cols = ["game_id", "matchup", "tipoff_utc", "market_key", "period", "line", "best_over", "best_over_by",
            "best_under", "best_under_by", "complete_bookmakers"]
    if latest.empty:
        return pd.DataFrame(columns=cols)
    ok = latest[(latest["status"] == COMPLETE) & latest["verified"]]
    out = []
    for (gid, mkey, line), d in ok.groupby(["game_id", "market_key", "line"], sort=True):
        bo, bu = d["over_odds"].max(), d["under_odds"].max()
        out.append({"game_id": gid, "matchup": d["matchup"].iloc[0], "tipoff_utc": d["tipoff_utc"].iloc[0],
                    "market_key": mkey, "period": PERIODS.get(mkey, mkey), "line": line,
                    "best_over": bo, "best_over_by": ", ".join(sorted(d.loc[d["over_odds"] == bo, "bookmaker"])),
                    "best_under": bu, "best_under_by": ", ".join(sorted(d.loc[d["under_odds"] == bu, "bookmaker"])),
                    "complete_bookmakers": int(d["bookmaker"].nunique())})
    return pd.DataFrame(out, columns=cols)


def movement(pairs: pd.DataFrame) -> pd.DataFrame:
    """Opening vs latest complete pre-tipoff market per (game, period, bookmaker identity). With fewer than two
    distinct observations the row says 'Insufficient history' and no movement is computed."""
    cols = ["game_id", "matchup", "market_key", "period", "bookmaker", "observations", "opening_observed_at_utc",
            "opening_line", "opening_over", "opening_under", "latest_observed_at_utc", "latest_line", "latest_over",
            "latest_under", "line_move", "over_move", "under_move", "history"]
    if pairs.empty:
        return pd.DataFrame(columns=cols)
    ok = pairs[(pairs["status"] == COMPLETE) & (pairs["pre_tipoff"] == 1)].copy()
    ok["_obs"] = pd.to_datetime(ok["observed_at_utc"], utc=True, errors="coerce")
    out = []
    for (gid, mkey, book), d in ok.sort_values(["_obs", "snapshot_id"]).groupby(
            ["game_id", "market_key", "bookmaker"], sort=True):
        o, last = d.iloc[0], d.iloc[-1]
        n = int(d["snapshot_id"].nunique())
        enough = n >= 2
        same_line = enough and o["line"] == last["line"]
        out.append({"game_id": gid, "matchup": o["matchup"], "market_key": mkey, "period": PERIODS.get(mkey, mkey),
                    "bookmaker": book, "observations": n, "opening_observed_at_utc": o["observed_at_utc"],
                    "opening_line": o["line"], "opening_over": o["over_odds"], "opening_under": o["under_odds"],
                    "latest_observed_at_utc": last["observed_at_utc"] if enough else None,
                    "latest_line": last["line"] if enough else None,
                    "latest_over": last["over_odds"] if enough else None,
                    "latest_under": last["under_odds"] if enough else None,
                    "line_move": (last["line"] - o["line"]) if enough else None,
                    "over_move": (last["over_odds"] - o["over_odds"]) if same_line else None,
                    "under_move": (last["under_odds"] - o["under_odds"]) if same_line else None,
                    "history": ("ok" if same_line else "line changed - prices not comparable") if enough
                    else "Insufficient history"})
    return pd.DataFrame(out, columns=cols)


def overview(db_path: Path | None = None, now=None) -> dict:
    """Everything the page needs, from one read-only pass."""
    pairs = pair_quotes(load_quotes(db_path), now)
    latest = latest_rows(pairs)
    last_obs = None if pairs.empty else pd.to_datetime(pairs["observed_at_utc"], utc=True, errors="coerce").max()
    return {"pairs": pairs, "latest": latest, "best": best_prices(latest), "movement": movement(pairs),
            "last_observed_utc": None if last_obs is None or pd.isna(last_obs) else
            last_obs.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "stale_minutes": mcfg.stale_minutes()}
