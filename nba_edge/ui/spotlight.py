"""'Tonight' spotlight for the Home page: record and recent form, the strongest upcoming pick with a probability
ring and its edge over the market, and a swipeable row of the other picks of that game day.

Read-only. Uses the earliest saved prediction of each game (the scored record), the latest complete pre-tipoff
moneyline per bookmaker for the edge (same rule as the phone notification), and US Eastern game dates. Shown with
full team names, the home team first and Ghana time, as on SportyBet.
"""

from __future__ import annotations

import html
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from nba_edge import sportybet_names as N
from nba_edge.db import read_sql
from nba_edge.mixed_slip import kickoff_gh

ET = ZoneInfo("America/New_York")
CONF_COLOR = {"strong": "green", "moderate": "blue", "lean": "gray", "toss-up": "orange"}


def _ts(x):
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def build(db_path=None, now=None) -> dict:
    """Everything the spotlight shows, as plain data (tested without Streamlit)."""
    now = _ts(now or datetime.now(UTC))
    p = read_sql("""SELECT p.prediction_id, p.game_id, p.created_at, p.game_date, p.home_team, p.away_team,
                           p.home_win_prob, p.pred_total, p.total_lo, p.total_hi, p.model_version, p.pred_margin, p.uncertainty, p.lineup_complete,
                           p.correct, p.settled_at, COALESCE(f.tipoff_utc, p.tipoff_utc) AS tip, f.status
                    FROM predictions p LEFT JOIN fixtures f ON f.game_id = p.game_id
                    WHERE p.game_id IS NOT NULL ORDER BY p.created_at, p.prediction_id""", path=db_path)
    out = {"record": None, "form": [], "day": None, "picks": []}
    if p.empty:
        return out
    p = p.drop_duplicates("game_id")  # earliest prediction per game = the scored record
    p["tip_ts"] = p["tip"].map(lambda x: _ts(x) if x else pd.NaT)

    settled = p[p["settled_at"].notna() & p["correct"].notna()].sort_values("tip_ts")
    if len(settled):
        wins = int(settled["correct"].sum())
        out["record"] = {"wins": wins, "losses": int(len(settled) - wins), "rate": wins / len(settled)}
        out["form"] = [int(c) for c in settled["correct"].tail(10)]

    up = p[(p["tip_ts"] > now) & (p["status"].fillna("scheduled") == "scheduled")].copy()
    if up.empty:
        return out
    up["et_date"] = up["tip_ts"].map(lambda t: t.tz_convert(ET).date())
    day = up["et_date"].min()
    up = up[up["et_date"] == day]
    out["day"] = day
    try:
        from nba_edge.cloud.notify import moneyline_edges
        edges = moneyline_edges(up, db_path)
    except Exception:  # noqa: BLE001 - odds are optional context
        edges = {}
    try:  # the active TOTALS model's number (market champion if it has a row, else this record), labelled
        from nba_edge.active_models import active_totals
        at = active_totals(up, db_path)
        up["act_total"], up["act_total_model"] = at["active_total"], at["active_total_model"]
    except Exception:  # noqa: BLE001 - fall back to the record's own total, still labelled
        up["act_total"], up["act_total_model"] = up["pred_total"], up["model_version"]
    picks = []
    for r in up.itertuples():
        home = r.home_win_prob >= 0.5
        e = edges.get(r.prediction_id)
        picks.append({
            "prediction_id": int(r.prediction_id), "game_id": r.game_id, "away": r.away_team, "home": r.home_team,
            "pick": r.home_team if home else r.away_team, "opp": r.away_team if home else r.home_team,
            "pick_home": bool(home), "prob": float(r.home_win_prob if home else 1 - r.home_win_prob),
            "tip": kickoff_gh(r.tip_ts),
            "total": None if pd.isna(r.act_total) else float(r.act_total),
            "total_model": r.act_total_model,
            "margin": None if pd.isna(r.pred_margin) else float(r.pred_margin),
            "confidence": r.uncertainty or "", "lineup_complete": bool(r.lineup_complete),
            # model edge on its own pick (information only: the model alone is never a moneyline bet)
            "edge_pp": e["edge_pp"] if e and e["team"] == (r.home_team if home else r.away_team) else None,
            "odds": e["odds"] if e and e["team"] == (r.home_team if home else r.away_team) else None,
            # a price that beats the market's fair odds (markets.moneyline_rule), on either team
            "value": e["value"] if e and e.get("is_value") else None,
            "value_team": e["value_team"] if e and e.get("is_value") else None,
            "value_odds": e["value_odds"] if e and e.get("is_value") else None,
            "tip_ts": r.tip_ts,
        })
    # spotlight: the largest value price (moneyline rule), else the most confident pick. The model's own edge is not
    # used: its biggest disagreements with the bookmakers lost most often (Dec 2026 review, 3-14 at 10+ points).
    with_value = [x for x in picks if x.get("value") is not None]
    top = max(with_value, key=lambda x: x["value"]) if with_value else max(picks, key=lambda x: x["prob"])
    top["spotlight"] = "Value price" if with_value else "Most confident"
    rest = sorted((x for x in picks if x is not top), key=lambda x: (x["tip_ts"], -x["prob"]))
    out["picks"] = [top, *rest]
    return out


@st.cache_data(ttl=300, show_spinner=False)
def _tonight(db: str, minute: str) -> dict:
    from nba_edge.ui.data import _p
    return build(_p(db))


def _ring(prob: float, size: int = 112) -> str:
    return (f'<div class="edge-ring" style="--p:{prob * 100:.1f};--s:{size}px">'
            f'<div class="edge-ring-in"><b>{prob:.0%}</b><span>win prob.</span></div></div>')


def _names(x: dict) -> tuple[str, str]:
    """The picked team and the game, both in full."""
    team, other = N.nba(x["pick"]), N.nba(x["opp"])
    return team, " vs ".join((team, other) if x["pick_home"] else (other, team))


def html_for(d: dict) -> str:
    e = html.escape
    parts = ['<div class="edge-hero">']
    when = d["day"] or datetime.now(ET)
    day = f"{when:%a %b} {when.day}"   # portable (Windows has no %-d)
    rec = d["record"]
    head = f'<div class="edge-hero-top"><div><div class="edge-kicker">Tonight · {e(day)}</div>'
    head += '<div class="edge-hero-title">NBA Edge</div></div>'
    if rec:
        head += (f'<div class="edge-rec"><div class="edge-rec-v">{rec["wins"]}-{rec["losses"]}</div>'
                 f'<div class="edge-rec-k">{rec["rate"]:.0%} record</div></div>')
    head += "</div>"
    parts.append(head)
    if d["form"]:
        dots = "".join(f'<i class="{"w" if c else "l"}"></i>' for c in d["form"])
        parts.append(f'<div class="edge-form"><span>Last {len(d["form"])}</span>{dots}</div>')
    picks = d["picks"]
    if not picks:
        parts.append('<div class="edge-empty">No upcoming games with a saved prediction yet. The daily run '
                     'predicts the next slate each afternoon.</div></div>')
        return "".join(parts)
    t = picks[0]
    chips = []
    if t.get("value") is not None:
        chips.append(f'<span class="edge-chip green">Value: {e(N.nick(str(t["value_team"])))} @ {t["value_odds"]:.2f} '
                     f'(+{t["value"]:.1%})</span>')
    if t["confidence"]:
        chips.append(f'<span class="edge-chip {CONF_COLOR.get(t["confidence"], "gray")}">{e(t["confidence"])}</span>')
    if not t["lineup_complete"]:
        chips.append('<span class="edge-chip orange">Lineup incomplete</span>')
    meta = [f'{t["tip"]} (Ghana time)']
    if t["margin"] is not None:
        meta.append(f'margin {abs(t["margin"]):.1f}')
    if t["total"] is not None:
        from nba_edge.active_models import short_version
        meta.append(f'total {t["total"]:.0f} ({e(short_version(t.get("total_model")))})')
    team, game = _names(t)
    parts.append(
        f'<div class="edge-spot"><div class="edge-spot-tag">{e(t["spotlight"])}</div><div class="edge-spot-body">'
        f'{_ring(t["prob"])}<div class="edge-spot-text"><div class="edge-spot-pick">{e(team)}</div>'
        f'<div class="edge-spot-vs">{e(game)}</div>'
        f'<div class="edge-meta">{" · ".join(meta)}</div><div class="edge-foot">{"".join(chips)}</div>'
        '</div></div></div>')
    if len(picks) > 1:
        cards = []
        for x in picks[1:]:
            edge = (f'<span class="edge-chip green">Value {e(N.nick(str(x["value_team"])))} @ {x["value_odds"]:.2f}</span>'
                    if x.get("value") is not None else "")
            team, game = _names(x)
            cards.append(
                f'<div class="edge-mini">{_ring(x["prob"], 58)}<div><div class="edge-mini-pick">{e(team)}</div>'
                f'<div class="edge-meta">{e(game)}</div><div class="edge-meta">{x["tip"]}</div>'
                f'{edge}</div></div>')
        parts.append(f'<div class="edge-rail-k">More picks · swipe</div><div class="edge-rail">{"".join(cards)}</div>')
    parts.append("</div>")
    return "".join(parts)


def render() -> list:
    """Draw it, and leave room for the Add button of the pick at its top: the page passes the result to ``slip.add_buttons``."""
    from nba_edge.ui import slip
    from nba_edge.ui.data import db_key
    d = _tonight(db_key(), datetime.now(UTC).strftime("%Y-%m-%dT%H:%M")[:15])  # refresh at least every 10 min
    st.markdown(html_for(d), unsafe_allow_html=True)
    top = d["picks"][0] if d["picks"] else {}
    if not top.get("game_id"):                    # nothing to come, or kept from before an update of the app
        return []
    room = [slip.spot([(f"nba:{top['game_id']}:pick", "home" if top["pick_home"] else "away")], "spot_add")]
    slip.link("app_pages/terminal_predictions.py", "All picks, with Add buttons", ":material/online_prediction:")
    return room
