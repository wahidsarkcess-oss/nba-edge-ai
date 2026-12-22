"""Pre-tipoff line-move alerts for saved predictions (sent after the regular cycle job).

For each upcoming game (tipoff within ``NBA_EDGE_LINE_ALERT_HOURS``, default 12) the earliest saved prediction
is compared with the moneyline market:

    reference   per bookmaker, the latest complete pre-tipoff moneyline captured at or before the prediction
                (or the earliest one captured, when the first odds arrived after the prediction)
    current     per bookmaker, the latest complete pre-tipoff moneyline
    move        median current no-vig P(model pick) - median reference no-vig P(model pick), in percentage
                points, over bookmakers that have both (like for like)

A move of at least ``NBA_EDGE_NTFY_LINE_MOVE_PP`` (default 4; 0 disables) raises one alert per prediction and
direction ("toward" the model's pick or "against" it). Sent alerts are recorded in ``notification_log`` so a
later cycle does not repeat them; a move that reverses direction alerts again once.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from statistics import median

import pandas as pd

from nba_edge import sportybet_names as N
from nba_edge.db import get_connection, init_db, read_sql


def threshold_pp() -> float:
    raw = os.environ.get("NBA_EDGE_NTFY_LINE_MOVE_PP", "").strip()  # the workflow passes "" when unset
    try:
        return max(0.0, float(raw)) if raw else 4.0
    except ValueError:
        return 4.0


def window_hours() -> float:
    try:
        return float(os.environ.get("NBA_EDGE_LINE_ALERT_HOURS", "12") or 12)
    except ValueError:
        return 12.0


def _complete_snapshots(book_quotes: pd.DataFrame) -> list[dict]:
    """Complete two-sided moneyline snapshots of one bookmaker, oldest first."""
    snaps = []
    for sid, s in book_quotes.groupby("sid"):
        odds = s.drop_duplicates("selection", keep="last").set_index("selection")["decimal_odds"]
        if {"home", "away"} <= set(odds.index) and (odds > 1).all():
            h, a = 1 / float(odds["home"]), 1 / float(odds["away"])
            snaps.append({"captured": pd.Timestamp(s["captured_at_utc"].iloc[0]), "sid": int(sid),
                          "nv": {"home": h / (h + a), "away": a / (h + a)},
                          "odds": {"home": float(odds["home"]), "away": float(odds["away"])}})
    return sorted(snaps, key=lambda x: (x["captured"], x["sid"]))


def _ts(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def find_moves(db_path=None, now=None) -> list[dict]:
    """Every upcoming prediction whose market moved at least the threshold (already-sent ones included)."""
    from nba_edge.markets.ingest import load_quotes
    limit = threshold_pp()
    if limit <= 0:
        return []
    now = _ts(now or datetime.now(UTC))
    horizon = now + timedelta(hours=window_hours())
    p = read_sql("SELECT prediction_id, game_id, created_at, tipoff_utc, home_team, away_team, home_win_prob "
                 "FROM predictions WHERE game_id IS NOT NULL AND tipoff_utc IS NOT NULL", path=db_path)
    if p.empty:
        return []
    p["tip"] = p["tipoff_utc"].map(_ts)
    p = p[(p["tip"] > now) & (p["tip"] <= horizon)]
    p = p.sort_values(["created_at", "prediction_id"]).drop_duplicates("game_id")
    if p.empty:
        return []
    q = load_quotes(db_path)
    if q.empty:
        return []
    q = q[(q["market_key"] == "moneyline") & (q["pre_tipoff"] == 1) & q["selection"].isin(["home", "away"])
          & q["effective_game_id"].isin(p["game_id"])]
    out = []
    for r in p.itertuples():
        pick = "home" if r.home_win_prob >= 0.5 else "away"
        prob = float(r.home_win_prob) if pick == "home" else 1 - float(r.home_win_prob)
        created = _ts(r.created_at)
        ref_nv, cur_nv, ref_odds, cur_odds = [], [], [], []
        for _, b in q[q["effective_game_id"] == r.game_id].groupby("bookmaker"):
            snaps = [s for s in _complete_snapshots(b) if s["captured"] <= now]
            if len(snaps) < 2:
                continue
            before = [s for s in snaps if s["captured"] <= created]
            ref, cur = (before[-1] if before else snaps[0]), snaps[-1]
            if ref["sid"] == cur["sid"]:
                continue
            ref_nv.append(ref["nv"][pick])
            cur_nv.append(cur["nv"][pick])
            ref_odds.append(ref["odds"][pick])
            cur_odds.append(cur["odds"][pick])
        if not ref_nv:
            continue
        move = (median(cur_nv) - median(ref_nv)) * 100
        if abs(move) < limit:
            continue
        out.append({"prediction_id": int(r.prediction_id), "game": f"{r.away_team} @ {r.home_team}",
                    "tipoff_utc": r.tipoff_utc, "pick": r.home_team if pick == "home" else r.away_team,
                    "model_prob": prob, "market_before": median(ref_nv), "market_now": median(cur_nv),
                    "move_pp": move, "direction": "toward" if move > 0 else "against",
                    "best_odds_before": max(ref_odds), "best_odds_now": max(cur_odds), "books": len(ref_nv),
                    "key": f"line_move:{int(r.prediction_id)}:{'toward' if move > 0 else 'against'}"})
    return out


def _sent(keys: list[str], db_path=None) -> set[str]:
    if not keys:
        return set()
    r = read_sql(f"SELECT key FROM notification_log WHERE key IN ({','.join('?' * len(keys))})", tuple(keys),
                 path=db_path)
    return set(r["key"])


def mark_sent(keys: list[str], db_path=None) -> None:
    init_db(db_path)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    with get_connection(db_path) as conn:
        conn.executemany("INSERT OR IGNORE INTO notification_log(key, sent_at_utc) VALUES (?, ?)",
                         [(k, now) for k in keys])


def line_move_message(db_path=None, now=None) -> tuple[str, str, list[str]] | None:
    """(title, body, keys) for moves not alerted yet, or None. Call ``mark_sent(keys)`` after sending."""
    from nba_edge.cloud.notify import starts
    init_db(db_path)
    moves = find_moves(db_path, now)
    done = _sent([m["key"] for m in moves], db_path)
    moves = [m for m in moves if m["key"] not in done]
    if not moves:
        return None
    lines = []
    for m in sorted(moves, key=lambda x: x["tipoff_utc"]):
        icon = "📈" if m["direction"] == "toward" else "📉"
        edge = (m["model_prob"] - m["market_now"]) * 100
        lines.append(f"{icon} **{N.home_first(m['game'])}** {starts(m['tipoff_utc'])} - pick {N.nba(m['pick'])} "
                     f"{m['model_prob']:.0%}\n"
                     f"  market {m['market_before']:.0%} → {m['market_now']:.0%} ({m['move_pp']:+.1f} pp, "
                     f"{m['direction']} the pick); best price {m['best_odds_before']:.2f} → "
                     f"{m['best_odds_now']:.2f}; edge now {edge:+.1f} pp")
    title = f"NBA EDGE: line move on {len(moves)} game(s)"
    foot = "\n\n_Moves toward the pick are the market agreeing with the model. Informational only._"
    return title, "\n".join(lines) + foot, [m["key"] for m in moves]
