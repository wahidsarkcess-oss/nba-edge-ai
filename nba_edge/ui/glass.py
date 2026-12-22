"""Reusable glass UI pieces for the black-and-gold look: stat-card rows, panels and prediction cards.

Presentation only. Every number shown comes from the rows passed in; a missing value is shown as "Not available"
(or "not stored"), never estimated. Styles live in nba_edge/ui/assets/edge.css (.glass-* and .edge-pc-* classes).
"""

from __future__ import annotations

import html
import math
import re
from collections.abc import Iterable

import pandas as pd
import streamlit as st

from nba_edge import sportybet_names as N
from nba_edge.mixed_slip import kickoff_gh

NA = "Not available"
STRONG = "strong"      # the confidence label that gets the gold highlight


def _missing(v) -> bool:
    if v is None or v == "":
        return True
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def pct(v, digits: int = 0) -> str | None:
    return None if _missing(v) else f"{float(v):.{digits}%}"


def num(v, fmt: str = "{:.0f}") -> str | None:
    return None if _missing(v) else fmt.format(float(v))


def esc(v) -> str:
    return html.escape(str(v))


# ---------------------------------------------------------------- stat cards and panels
def stat_cards_html(items: Iterable[tuple]) -> str:
    """A responsive row of .glass-stat-card tiles. Each item is (label, value[, note[, tone]]), tone being
    "up", "down" or None. A missing value shows as "Not available"."""
    cells = []
    for item in items:
        label, value, note, tone = (*item, None, None)[:4]
        if _missing(value):
            v, cls = NA, "v na"
        else:
            v, cls = str(value), "v" + (f" {tone}" if tone in ("up", "down") else "")
        r = f'<div class="r">{esc(note)}</div>' if note else ""
        cells.append(f'<div class="glass-stat-card"><div class="k">{esc(label)}</div>'
                     f'<div class="{cls}">{esc(v)}</div>{r}</div>')
    return f'<div class="glass-stats">{"".join(cells)}</div>'


def stat_cards(items: Iterable[tuple]) -> None:
    st.html(stat_cards_html(items))


def panel(key: str, **kw):
    """A bordered container that the theme draws as a glass card (use it as a ``with`` block)."""
    return st.container(border=True, key=f"glass_{key}", **kw)


# ---------------------------------------------------------------- prediction cards
def monogram(name) -> str:
    """Up to three letters for a team badge: an abbreviation stays as it is ("POR"), a name gives its initials.
    The app stores no team logos, so badges never fetch images."""
    s = str(name or "").strip()
    if not s:
        return "?"
    if re.fullmatch(r"[A-Z0-9]{2,4}", s):
        return s[:3]
    words = [w for w in re.split(r"[\s_\-.]+", s) if w]
    letters = "".join(w[0] for w in words[:3]).upper()
    return letters or s[:2].upper()


def status_of(r) -> tuple[str, str]:
    """(label, chip colour) from the stored status and result."""
    if r.get("status") == "settled":
        c = r.get("correct")
        if c is True or c == 1:
            return "Won", "green"
        if c is False or c == 0:
            return "Lost", "red"
        return "Settled", "gray"
    return "Upcoming", "blue"


def explanation(r) -> str:
    """Why the card says what it says, in words, from the stored fields only."""
    pick, p = r.get("pick"), pct(r.get("pick_prob"))
    parts = []
    if not _missing(r.get("combined_p_home")) and r.get("status") != "settled":
        from nba_edge.combined_chance import model_weight
        w = model_weight()
        parts.append(f"The chance above is {1 - w:.0%} bookmaker odds and {w:.0%} model.")
    if not _missing(pick) and p:
        parts.append(f"The model gives <b>{esc(pick)}</b> a <b>{p}</b> chance.")
    else:
        parts.append("No pick is stored for this game.")
    if r.get("sport") == "Football":
        trio = [pct(r.get(k)) for k in ("p_home", "p_draw", "p_away")]
        if all(trio):
            parts.append(f"Home {trio[0]} · draw {trio[1]} · away {trio[2]}.")
    else:
        ch = pct(r.get("challenger_p_home"))
        if ch:
            parts.append(f"Challenger model: {esc(r.get('home'))} {ch}.")
    mk = pct(r.get("market_p_home"))
    parts.append(f"Bookmakers (margin removed): {esc(r.get('home'))} {mk}." if mk
                 else "No bookmaker price is stored.")
    note = r.get("agreement_note")
    if not _missing(note) and note != "not stored":
        parts.append(f"{esc(str(note)[:1].upper() + str(note)[1:])}.")
    return " ".join(parts)


def _stat(k: str, v: str | None, sub: str | None = None) -> str:
    val = f'<div class="v">{esc(v)}</div>' if v else f'<div class="v na">{NA}</div>'
    r = f'<div class="r">{esc(sub)}</div>' if sub else ""
    return f'<div class="edge-stat"><div class="k">{esc(k)}</div>{val}{r}</div>'


def _time(ts) -> str:
    return "Start time not stored" if _missing(ts) else f"{kickoff_gh(ts)} (Ghana time)"


def _directions(r: dict, pick) -> str:
    """What to search and tap on SportyBet for the pick the card shows, while the game has not started."""
    home, away, start = r.get("home"), r.get("away"), r.get("start_utc")
    if r.get("status") == "settled" or any(_missing(v) for v in (home, away, pick, start)):
        return ""
    if pd.Timestamp(start) <= pd.Timestamp.now(tz="UTC"):
        return ""
    side = {home: "home", away: "away", "Draw": "draw"}.get(pick, "")
    way = N.directions(r.get("league"), home, away, side)
    return f'<div class="edge-meta">{esc(way)}</div>' if way else ""


def prediction_card_html(r) -> str:
    """One glass prediction card from a row of ``nba_edge.terminal.predictions`` as ``sportybet_names.row`` shows it:
    home team first, football and NBA alike."""
    r = dict(r)
    home, away, pick = r.get("home"), r.get("away"), r.get("pick")
    football = r.get("sport") == "Football"
    label, colour = status_of(r)
    conf, prob = r.get("confidence"), pct(r.get("pick_prob"))
    why = explanation(r)   # names the model's own pick and chance, before the headline is switched below
    combined = r.get("combined_p_home")
    if not _missing(combined) and r.get("status") != "settled":   # upcoming NBA game with stored odds
        from nba_edge.combined_chance import label as combined_label
        pick = home if combined >= 0.5 else away
        prob, conf = pct(max(combined, 1 - combined)), combined_label(combined, conf, r["p_home"])
    strong = conf == STRONG

    def team(name, side):   # side: "left" (home) or "right" (away)
        cls = "edge-pc-team " + side + (" pick" if not _missing(pick) and name == pick else "")
        mono = monogram(name)
        mono = mono[:1] if mono == str(name) else mono   # a short code is already the label: badge its initial
        return (f'<div class="{cls}"><span class="edge-badge">{esc(mono)}</span>'
                f'<b title="{esc(name)}">{esc(name) if not _missing(name) else NA}</b></div>')

    chips = [f'<span class="edge-chip gray">{esc(r.get("competition") or r.get("sport") or "")}</span>']
    if not _missing(conf):
        chips.append(f'<span class="edge-chip {"gold" if strong else "gray"}">{esc(conf)}</span>')
    chips.append(f'<span class="edge-chip {colour}">{label}</span>')

    points = [num(r.get(k), "{:.1f}" if football else "{:.0f}") for k in ("pred_home", "pred_away")]   # home first
    score, score_k = "-".join(points) if all(points) else None, "Expected goals" if football else "Predicted score"
    total = num(r.get("pred_total"), "{:.2f}" if football else "{:.1f}")
    lo, hi = num(r.get("total_lo")), num(r.get("total_hi"))
    lineup = r.get("lineup")
    stats = "".join([
        _stat(score_k, score),
        _stat("Total", total, f"range {lo}-{hi}" if lo and hi else None),
        _stat("Market", pct(r.get("market_p_home")), f"{home} win" if pct(r.get("market_p_home")) else None),
        _stat("Lineups", None if _missing(lineup) or lineup == "unknown" else str(lineup),
              (str(r.get("lineup_note"))[:40] or None) if not _missing(r.get("lineup_note")) else None),
    ])

    warn = r.get("warnings")
    warn_html = f'<div class="edge-pc-warn">⚠ {esc(warn)}</div>' if not _missing(warn) else ""
    result = r.get("result")
    if r.get("status") == "settled" and not _missing(result):
        rcls = "won" if label == "Won" else "lost" if label == "Lost" else ""
        foot_l = f'<span class="edge-pc-result {rcls}">Final {esc(result)} · {label.lower()}</span>'
    else:
        foot_l = "<span>Not started or no result yet</span>"
    version = r.get("model_version")
    foot_r = f"<span>Model {esc(version)}</span>" if not _missing(version) else ""

    return (
        f'<div class="edge-card edge-pcard{" gold-glow" if strong else ""}">'
        f'<div class="edge-pc-top"><span class="edge-meta">{esc(_time(r.get("start_utc")))}</span>'
        f'<span class="edge-foot">{"".join(chips)}</span></div>'
        f'<div class="edge-pc-teams">{team(home, "left")}<span class="edge-pc-vs">V</span>{team(away, "right")}</div>'
        f'<div class="edge-pc-call"><div><div class="k">Predicted winner</div>'
        f'<div class="pick">{esc(pick) if not _missing(pick) else NA}</div></div>'
        f'<div class="edge-pc-prob"><div class="k">Win probability</div>'
        f'<div class="prob">{prob or "–"}</div></div></div>{_directions(r, pick)}'
        f'<div class="edge-stats edge-stats-4">{stats}</div>'
        f'<div class="edge-pc-why">{why}</div>{warn_html}'
        f'<div class="edge-card-foot edge-foot">{foot_l}{foot_r}</div>'
        "</div>")


def prediction_cards_html(rows: pd.DataFrame) -> str:
    return '<div class="edge-cards">' + "".join(prediction_card_html(r) for _, r in rows.iterrows()) + "</div>"


def prediction_cards(rows: pd.DataFrame, per_page: int = 24, key: str = "pc") -> None:
    """Cards for the given prediction rows, in their given order, a page at a time. Strong-confidence picks get
    the gold highlight."""
    if rows.empty:
        return
    pages = max(1, math.ceil(len(rows) / per_page))
    page = 1
    if pages > 1:
        page = st.number_input(f"Page (of {pages})", 1, pages, 1, key=f"{key}_page", width=160)
    start = (page - 1) * per_page
    st.html(prediction_cards_html(rows.iloc[start:start + per_page]))
    if pages > 1:
        st.caption(f"Cards {start + 1}-{min(start + per_page, len(rows))} of {len(rows)}. "
                   "The Table view lists every prediction at once.")


# ---------------------------------------------------------------- record summary (Performance Centre)
def _record(df: pd.DataFrame) -> tuple[int, int, float | None]:
    won = pd.to_numeric(df["pick_won"], errors="coerce").dropna() if len(df) and "pick_won" in df else pd.Series([])
    return int((won == 1).sum()), int((won == 0).sum()), (float(won.mean()) if len(won) else None)


def record_items(nba: pd.DataFrame, fb: pd.DataFrame, today) -> list[tuple]:
    """Stat-card items for the settled record: counts and how often the pick won, overall, in the last 7 days
    and by sport. Straight counts of the stored settled predictions."""
    both = pd.concat([x for x in (nba, fb) if len(x)], ignore_index=True) if len(nba) or len(fb) else pd.DataFrame()
    w, lost, acc = _record(both)
    if len(both):
        since = pd.Timestamp(today) - pd.Timedelta(days=7)
        recent = both[pd.to_datetime(both["game_date"]) > since]
    else:
        recent = both
    rw, rl, racc = _record(recent)
    nw, nl, nacc = _record(nba)
    fw, fl, facc = _record(fb)
    return [
        ("Settled picks", f"{w + lost:,}" if w + lost else None, "graded against final results"),
        ("Won - lost", f"{w:,} - {lost:,}" if w + lost else None, None),
        ("Pick accuracy", pct(acc, 1), f"{w + lost:,} games" if w + lost else None),
        ("Last 7 days", pct(racc, 1), f"{rw} - {rl}" if rw + rl else "no settled games"),
        ("NBA", pct(nacc, 1), f"{nw:,} - {nl:,}" if nw + nl else None),
        ("Football", pct(facc, 1), f"{fw:,} - {fl:,}" if fw + fl else None),
    ]


def form_html(nba: pd.DataFrame, fb: pd.DataFrame, n: int = 20) -> str:
    """The latest n settled picks as green (won) and red (lost) dots, oldest first."""
    both = pd.concat([x for x in (nba, fb) if len(x)], ignore_index=True) if len(nba) or len(fb) else pd.DataFrame()
    if both.empty or "pick_won" not in both:
        return ""
    last = both.assign(_d=pd.to_datetime(both["game_date"])).sort_values("_d", kind="stable").tail(n)
    dots = "".join('<i class="w"></i>' if v == 1 else '<i class="l"></i>'
                   for v in pd.to_numeric(last["pick_won"], errors="coerce") if not pd.isna(v))
    return (f'<div class="edge-form glass-form"><span>Last {len(last)} settled picks</span>{dots}'
            f'<span class="edge-form-key">green won · red lost</span></div>')
