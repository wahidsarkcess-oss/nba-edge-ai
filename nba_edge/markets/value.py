"""Value against Pinnacle: bets your bookmaker prices above Pinnacle's fair odds, and the model blended with Pinnacle.

Pinnacle is the sharpest bookmaker, so its no-vig price is the best free estimate of a game's true chances. A price
at another bookmaker that is higher than Pinnacle's fair odds is value in itself, whatever the model says.

The model's own chance is blended with Pinnacle's (on the log-odds scale). The weight on the model is fitted on
settled games: how much the model adds once Pinnacle is known. Until there are enough settled games it stays low
(``DEFAULT_WEIGHT``), because the live record so far says the model loses to the closing line.

Settings (environment):
  NBA_EDGE_VALUE_MIN_EDGE   smallest edge over Pinnacle's fair odds to flag (default 0.02 = 2%)
  NBA_EDGE_BLEND_WEIGHT     fix the model's weight in the blend (0-1) instead of fitting it
  NBA_EDGE_VALUE_ALERTS     off = no phone alerts for value bets
"""

from __future__ import annotations

import math
import os
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge import sportybet_names as N
from nba_edge.db import get_connection, read_sql
from nba_edge.markets.sharp import no_vig

DEFAULT_WEIGHT = 0.25          # model weight before there is evidence
MIN_FIT_ROWS = 150             # settled selections with a Pinnacle close needed to fit the weight
SIDES = {"moneyline": ("home", "away"), "spread": ("home", "away"), "total": ("over", "under")}


def min_edge() -> float:
    try:
        return max(0.0, float(os.environ.get("NBA_EDGE_VALUE_MIN_EDGE", "0.02")))
    except ValueError:
        return 0.02


# ---------------------------------------------------------------- blending

def _logit(p: float) -> float:
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def blend(p_model, p_sharp, w: float):
    """Model and Pinnacle chances blended on the log-odds scale; ``w`` is the model's weight."""
    if p_sharp is None or (isinstance(p_sharp, float) and math.isnan(p_sharp)):
        return p_model
    if p_model is None or (isinstance(p_model, float) and math.isnan(p_model)):
        return p_sharp
    z = w * _logit(p_model) + (1 - w) * _logit(p_sharp)
    return 1 / (1 + math.exp(-z))


def fit_weight(rows: pd.DataFrame, grid=None) -> dict:
    """Model weight that gave the lowest log loss on settled selections with a Pinnacle close.

    ``rows`` needs model_prob, sharp_fair_prob and result (win/loss)."""
    if rows is None or rows.empty or not {"model_prob", "sharp_fair_prob", "result"} <= set(rows.columns):
        return {"weight": DEFAULT_WEIGHT, "rows": 0, "fitted": False}
    r = rows[rows["result"].isin(["win", "loss"])].dropna(subset=["model_prob", "sharp_fair_prob"])
    n = len(r)
    if n < MIN_FIT_ROWS:
        return {"weight": DEFAULT_WEIGHT, "rows": n, "fitted": False}
    y = (r["result"] == "win").to_numpy(float)
    lm = np.array([_logit(p) for p in r["model_prob"]])
    ls = np.array([_logit(p) for p in r["sharp_fair_prob"]])
    best = None
    for w in (grid if grid is not None else np.round(np.arange(0, 1.0001, 0.05), 2)):
        p = 1 / (1 + np.exp(-(w * lm + (1 - w) * ls)))
        p = np.clip(p, 1e-6, 1 - 1e-6)
        ll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
        if best is None or ll < best[1] - 1e-12:
            best = (float(w), ll)
    p0 = np.clip(1 / (1 + np.exp(-ls)), 1e-6, 1 - 1e-6)
    ll_sharp = float(-np.mean(y * np.log(p0) + (1 - y) * np.log(1 - p0)))
    return {"weight": best[0], "rows": n, "fitted": True, "logloss": best[1], "logloss_pinnacle": ll_sharp}


def blend_weight(db_path: Path | None = None, ledger: pd.DataFrame | None = None) -> dict:
    """The model's weight: NBA_EDGE_BLEND_WEIGHT if set, else fitted on the settled ledger."""
    raw = os.environ.get("NBA_EDGE_BLEND_WEIGHT", "").strip()
    if raw:
        try:
            return {"weight": min(max(float(raw), 0.0), 1.0), "rows": 0, "fitted": False, "fixed": True}
        except ValueError:
            pass
    if ledger is None:
        try:
            from nba_edge.markets import sharp
            from nba_edge.performance import build_ledger
            ledger = sharp.attach(build_ledger(db_path, sources=("legacy", "v2")), sharp.load_closes(db_path),
                                   db_path)
        except Exception:  # noqa: BLE001 - no ledger yet: keep the cautious default
            ledger = None
    return fit_weight(ledger)


# ---------------------------------------------------------------- today's prices

def load_quotes(db_path: Path | None = None, game_ids=None) -> pd.DataFrame:
    q = read_sql("SELECT * FROM sharp_quotes", path=db_path)
    if game_ids is not None and not q.empty:
        q = q[q["game_id"].isin(list(game_ids))]
    return q


def find_value(quotes: pd.DataFrame, edge_min: float | None = None) -> pd.DataFrame:
    """Every price at a non-Pinnacle book compared with Pinnacle's fair odds at the same line.

    Columns: game_id, market, line, selection, bookmaker, price, sharp_prob, sharp_fair_odds, edge, is_value."""
    cols = ["game_id", "market", "line", "selection", "bookmaker", "price", "sharp_prob", "sharp_fair_odds", "edge",
            "is_value"]
    if quotes is None or quotes.empty:
        return pd.DataFrame(columns=cols)
    edge_min = min_edge() if edge_min is None else edge_min
    out = []
    for (gid, market, key), g in quotes.groupby(["game_id", "market", "line_key"], dropna=False):
        pin = g[g["bookmaker"] == "pinnacle"]
        if pin.empty:
            continue
        p1, p2 = no_vig(float(pin["first_odds"].iloc[0]), float(pin["second_odds"].iloc[0]))
        if p1 is None:
            continue
        s1, s2 = SIDES[market]
        line = pin["line"].iloc[0]
        for b in g[g["bookmaker"] != "pinnacle"].itertuples():
            for sel, price, p in ((s1, b.first_odds, p1), (s2, b.second_odds, p2)):
                edge = float(price) * p - 1
                out.append({"game_id": gid, "market": market, "line": None if pd.isna(line) else float(line),
                            "selection": sel, "bookmaker": b.bookmaker, "price": float(price), "sharp_prob": p,
                            "sharp_fair_odds": round(1 / p, 2), "edge": edge, "is_value": edge >= edge_min})
    return pd.DataFrame(out, columns=cols)


def model_view(day: date, db_path: Path | None = None) -> pd.DataFrame:
    """The model's chance per game, market, selection and line for ``day``: legacy winner chances and the latest
    market-model selection (and its other side) for spreads and totals."""
    rows = []
    p = read_sql("""SELECT game_id, home_win_prob FROM predictions WHERE game_date = ? AND game_id IS NOT NULL
                    ORDER BY prediction_id""", (day.isoformat(),), path=db_path)
    for r in p.drop_duplicates("game_id", keep="last").itertuples():
        rows += [{"game_id": r.game_id, "market": "moneyline", "line_key": "", "selection": "home",
                  "model_prob": float(r.home_win_prob)},
                 {"game_id": r.game_id, "market": "moneyline", "line_key": "", "selection": "away",
                  "model_prob": 1 - float(r.home_win_prob)}]
    mp = read_sql("""SELECT game_id, market, selection, line, model_prob, push_prob FROM market_predictions
                     WHERE game_date = ? AND market IN ('spread','total') AND selection IS NOT NULL
                       AND model_prob IS NOT NULL ORDER BY created_at""", (day.isoformat(),), path=db_path)
    for r in mp.drop_duplicates(["game_id", "market"], keep="last").itertuples():
        if r.line is None or pd.isna(r.line):
            continue
        a, b = SIDES[r.market]
        other = b if r.selection == a else a
        push = 0.0 if r.push_prob is None or pd.isna(r.push_prob) else float(r.push_prob)
        key = f"{float(r.line):g}"
        rows += [{"game_id": r.game_id, "market": r.market, "line_key": key, "selection": r.selection,
                  "model_prob": float(r.model_prob)},
                 {"game_id": r.game_id, "market": r.market, "line_key": key, "selection": other,
                  "model_prob": max(0.0, 1 - float(r.model_prob) - push)}]
    return pd.DataFrame(rows, columns=["game_id", "market", "line_key", "selection", "model_prob"])


def _games(day: date, db_path) -> pd.DataFrame:
    return read_sql("""SELECT game_id, home_team, away_team, tipoff_utc FROM fixtures WHERE game_date = ?
                       ORDER BY tipoff_utc""", (day.isoformat(),), path=db_path)


def todays_value(day: date, db_path: Path | None = None, weight: float | None = None,
                 edge_min: float | None = None) -> pd.DataFrame:
    """Value prices for ``day``'s games, best first, with the model's and the blended chance."""
    games = _games(day, db_path)
    v = find_value(load_quotes(db_path, games["game_id"] if not games.empty else []), edge_min)
    if v.empty:
        return v
    v["line_key"] = v["line"].map(lambda x: "" if x is None or pd.isna(x) else f"{x:g}")
    v = v.merge(model_view(day, db_path), on=["game_id", "market", "line_key", "selection"], how="left")
    w = blend_weight(db_path)["weight"] if weight is None else weight
    v["blended_prob"] = [blend(m if pd.notna(m) else None, s, w) for m, s in zip(v["model_prob"], v["sharp_prob"])]
    v["blended_edge"] = v["price"] * v["blended_prob"] - 1
    v["model_agrees"] = v["model_prob"] > v["sharp_prob"]
    v = v.merge(games, on="game_id", how="left")
    v["pick"] = [pick_text(r) for r in v.to_dict("records")]
    return v.sort_values(["is_value", "blended_edge"], ascending=[False, False]).reset_index(drop=True)


def pick_text(r: dict) -> str:
    from nba_edge.edge_today import pick_label
    return pick_label(r)


def pinnacle_for(rows: pd.DataFrame, db_path: Path | None = None, weight: float | None = None) -> pd.DataFrame:
    """Adds Pinnacle's fair chance (sharp_prob) and the blended chance to rows with game_id, market, selection,
    line and model_prob (today's bets). Rows Pinnacle has not priced at that line keep the model's chance."""
    out = rows.copy()
    out["sharp_prob"] = None
    out["blended_prob"] = out["model_prob"] if "model_prob" in out.columns else None
    if out.empty:
        return out
    q = load_quotes(db_path, out["game_id"].unique())
    q = q[q["bookmaker"] == "pinnacle"] if not q.empty else q
    if q.empty:
        return out
    w = blend_weight(db_path)["weight"] if weight is None else weight
    fair = {}
    for r in q.itertuples():
        p1, p2 = no_vig(float(r.first_odds), float(r.second_odds))
        a, b = SIDES[r.market]
        fair[(r.game_id, r.market, r.line_key, a)] = p1
        fair[(r.game_id, r.market, r.line_key, b)] = p2
    sp, bp = [], []
    for r in out.to_dict("records"):
        line = r.get("line")
        key = "" if r.get("market") == "moneyline" or line is None or pd.isna(line) else f"{float(line):g}"
        p = fair.get((r.get("game_id"), r.get("market"), key, r.get("selection")))
        sp.append(p)
        m = r.get("model_prob")
        bp.append(blend(None if m is None or pd.isna(m) else float(m), p, w) if p is not None else m)
    out["sharp_prob"], out["blended_prob"] = sp, bp
    return out


# ---------------------------------------------------------------- phone alerts

def alert_key(r: dict) -> str:
    return f"value:{r['game_id']}:{r['market']}:{r['selection']}:{r.get('line_key') or ''}:{r['bookmaker']}"


def alert_message(rows: list[dict]) -> str:
    from nba_edge.cloud.notify import game_name, starts
    lines = []
    for r in rows:
        agree = "model agrees" if r.get("model_agrees") is True else (
            "model disagrees" if r.get("model_agrees") is False else "no model view")
        lines.append(f"**{N.nba(r['pick'])}** at {r['bookmaker'].title()} {r['price']:.2f}  \n"
                     f"{game_name(r['away_team'], r['home_team'])} · {starts(r['tipoff_utc'])}  \n"
                     f"Pinnacle fair {r['sharp_fair_odds']:.2f}, edge {r['edge']:+.1%}, {agree}")
    return "\n\n".join(lines)


def send_alerts(day: date, db_path: Path | None = None, send=None, now: datetime | None = None,
                limit: int = 6) -> dict:
    """One phone message with value bets not alerted before (the blended edge must agree too)."""
    if os.environ.get("NBA_EDGE_VALUE_ALERTS", "").strip().lower() in ("off", "0", "false", "no"):
        return {"skipped": "NBA_EDGE_VALUE_ALERTS=off"}
    v = todays_value(day, db_path)
    if v.empty:
        return {"value": 0, "sent": 0}
    v = v[v["is_value"] & (v["blended_edge"] >= 0)]
    sent_keys = set(read_sql("SELECT key FROM notification_log WHERE key LIKE 'value:%'", path=db_path)["key"])
    new = [r for r in v.to_dict("records") if alert_key(r) not in sent_keys][:limit]
    if not new:
        return {"value": len(v), "sent": 0}
    if send is None:
        from nba_edge.cloud import notify
        send = notify.send
    ok = send(f"{len(new)} NBA value bet{'s' if len(new) > 1 else ''} vs Pinnacle", alert_message(new),
              priority="high", tags="moneybag", page="edge_today")
    if ok:
        stamp = (now or datetime.now(UTC)).isoformat(timespec="seconds")
        with get_connection(db_path) as conn:
            conn.executemany("INSERT OR REPLACE INTO notification_log(key, sent_at_utc) VALUES (?, ?)",
                             [(alert_key(r), stamp) for r in new])
    return {"value": len(v), "sent": len(new) if ok else 0}
