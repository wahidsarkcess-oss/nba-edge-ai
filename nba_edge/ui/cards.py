"""HTML card builders for list pages (Tracker, ROI & CLV) and the Market Evidence hero. Pure functions: rows in,
escaped HTML out. Styles live in ``nba_edge/ui/theme.py`` (.edge-card, .edge-chip, .edge-bar, .edge-ring)."""

from __future__ import annotations

import html
import math

import pandas as pd

from nba_edge.teams import full_name, matchup

CONF_COLOR = {"strong": "green", "moderate": "blue", "lean": "gray", "toss-up": "orange"}


def _e(x) -> str:
    return html.escape("" if x is None or (isinstance(x, float) and math.isnan(x)) else str(x))


def _num(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def ring(prob: float, size: int = 58, label: str = "") -> str:
    inner = f"<b>{prob:.0%}</b>" + (f"<span>{_e(label)}</span>" if label else "")
    return (f'<div class="edge-ring" style="--p:{prob * 100:.1f};--s:{size}px">'
            f'<div class="edge-ring-in">{inner}</div></div>')


def _bar(away: str, home: str, p_home: float) -> str:
    home_fav = p_home >= 0.5
    return ('<div><div class="edge-bar-labels">'
            f'<span class="{"" if home_fav else "fav"}">{_e(away)} {1 - p_home:.0%}</span>'
            f'<span class="{"fav" if home_fav else ""}">{_e(home)} {p_home:.0%}</span></div>'
            f'<div class="edge-bar"><span class="a {"" if home_fav else "fav"}" style="width:{(1 - p_home) * 100:.1f}%">'
            f'</span><span class="h {"fav" if home_fav else ""}" style="width:{p_home * 100:.1f}%"></span></div></div>')


def prediction_card(r: dict) -> str:
    """One saved prediction (a row of the predictions table)."""
    p_home = float(r["home_win_prob"])
    pick = r["home_team"] if p_home >= 0.5 else r["away_team"]
    settled = _num(r.get("actual_home_pts")) is not None and r.get("settled_at") not in (None, "")
    if settled and _num(r.get("correct")) is not None:
        res = ('<span class="edge-chip green">Won</span>' if int(r["correct"]) else
               '<span class="edge-chip red">Lost</span>')
    else:
        res = '<span class="edge-chip blue">Pending</span>'
    score = ""
    pa, ph = _num(r.get("pred_away_pts")), _num(r.get("pred_home_pts"))
    if pa is not None and ph is not None:
        score = f'Pred {pa:.0f}–{ph:.0f}'
        if settled:
            score += f' · Final <b>{float(r["actual_away_pts"]):.0f}–{float(r["actual_home_pts"]):.0f}</b>'
    conf = str(r.get("uncertainty") or "")
    conf_txt = str(r.get("conf_text") or conf)   # 'lean · 60% live (48)' when the page adds the live record
    conf_chip = f'<span class="edge-chip {CONF_COLOR.get(conf, "gray")}">{_e(conf_txt)}</span>' if conf else ""
    return (f'<div class="edge-card"><div class="edge-card-head"><div>'
            f'<div class="edge-teams">{_e(r["away_team"])}<span class="at">@</span>{_e(r["home_team"])}</div>'
            f'<div class="edge-meta">{_e(matchup(r["away_team"], r["home_team"], " at "))}</div>'
            f'<div class="edge-meta">{_e(r.get("game_date"))} · pick <b>{_e(full_name(pick))}</b></div></div>{res}</div>'
            f'{_bar(r["away_team"], r["home_team"], p_home)}'
            f'<div class="edge-card-foot"><span>{score}</span><span class="edge-foot">{conf_chip}</span>'
            f'</div><div class="edge-meta">#{_e(r.get("prediction_id"))} · {_e(r.get("model_version"))}</div></div>')


def bet_card(r: dict) -> str:
    """One simulated bet from ``bankroll.select_bets`` merged with the simulation (stake / profit)."""
    won = _num(r.get("won"))
    if won is None:
        res = '<span class="edge-chip blue">Pending</span>'
    else:
        profit = _num(r.get("profit"))
        txt = ("Won" if won else "Lost") + (f" {profit:+.2f}u" if profit is not None else "")
        res = f'<span class="edge-chip {"green" if won else "red"}">{txt}</span>'
    clv = _num(r.get("clv_price_pct"))
    clv_chip = ("" if clv is None else
                f'<span class="edge-chip {"green" if clv > 0 else "red" if clv < 0 else "gray"}">'
                f'CLV {clv:+.1f}%</span>')
    mp, nv = float(r["model_prob"]), float(r["decision_no_vig"])
    ev = _num(r.get("ev"))
    return (f'<div class="edge-card"><div class="edge-card-head"><div>'
            f'<div class="edge-teams">{_e(r["team"])} <span class="edge-odds">@ {float(r["decision_odds"]):.2f}</span></div>'
            f'<div class="edge-meta">{_e(r.get("game_date"))} · {_e(r.get("matchup"))} · {_e(r.get("bookmaker"))}</div>'
            f'</div>{res}</div>'
            f'<div class="edge-stats">'
            f'<div class="edge-stat"><div class="k">Model</div><div class="v">{mp:.0%}</div></div>'
            f'<div class="edge-stat"><div class="k">Market</div><div class="v">{nv:.0%}</div></div>'
            f'<div class="edge-stat"><div class="k">EV</div><div class="v">{"" if ev is None else f"{ev:+.1%}"}</div></div>'
            f'</div><div class="edge-foot">{clv_chip}'
            + (f'<span>closing {float(r["closing_odds"]):.2f}</span>' if _num(r.get("closing_odds")) else
               '<span>closing price after tipoff</span>')
            + '</div></div>')


def cards_html(rows, builder) -> str:
    """Join cards for a DataFrame or list of dicts into one block."""
    items = rows.to_dict(orient="records") if isinstance(rows, pd.DataFrame) else list(rows)
    return '<div class="edge-cards">' + "".join(builder(r) for r in items) + "</div>"


def evidence_hero(s: dict, perf: dict | None = None) -> str:
    """Market Evidence headline: progress ring to the target and, once there is a sample, model vs bookmaker."""
    target = s.get("target") or 0
    have = int(s.get("eligible_comparisons") or 0)
    frac = min(have, target) / target if target else 0.0
    side = ""
    if perf and perf.get("n"):
        m, b = perf.get("model") or {}, perf.get("bookmaker") or {}
        rows = []
        for k, label, fmt, better_low in (("log_loss", "Log loss", "{:.3f}", True), ("brier", "Brier", "{:.3f}", True),
                                          ("accuracy", "Accuracy", "{:.0%}", False)):
            if k in m and k in b:
                mv, bv = fmt.format(m[k]), fmt.format(b[k])
                tie = mv == bv  # equal as displayed: no winner
                model_wins = not tie and ((m[k] < b[k]) if better_low else (m[k] > b[k]))
                rows.append(f'<div class="edge-vs"><span class="k">{label}</span>'
                            f'<span class="{"win" if model_wins else ""}">{mv}</span>'
                            f'<span class="{"win" if not tie and not model_wins else ""}">{bv}</span></div>')
        if rows:
            side = ('<div class="edge-vs-wrap"><div class="edge-vs edge-vs-h"><span class="k"></span><span>Model</span>'
                    f'<span>Books</span></div>{"".join(rows)}<div class="edge-meta">Same {perf["n"]} games · '
                    f'{"anecdotal until " + str(target) if not perf.get("sufficient") else "full sample"}</div></div>')
    return (f'<div class="edge-hero edge-hero-compact"><div class="edge-spot-body">{ring(frac, 104, "of target")}'
            f'<div class="edge-spot-text"><div class="edge-kicker">Evidence progress</div>'
            f'<div class="edge-spot-pick">{have}<span class="edge-of"> / {target}</span></div>'
            f'<div class="edge-meta">eligible model-vs-market comparisons · {int(s.get("remaining") or 0)} to go</div>'
            f'</div></div>{side}</div>')


def league_card(r: dict) -> str:
    """One prediction of another league (``league_predictions`` row)."""
    from nba_edge.leagues.picks import pick_of
    p_home = float(r["home_win_prob"])
    _, _, pick, price = pick_of(r)   # home / away, or home / draw / away for soccer
    p_draw = _num(r.get("draw_prob"))
    hs, as_ = _num(r.get("home_score")), _num(r.get("away_score"))
    if hs is not None and as_ is not None and _num(r.get("correct")) is not None:
        res = ('<span class="edge-chip green">Won</span>' if int(r["correct"]) else
               '<span class="edge-chip red">Lost</span>')
        final = f' · Final <b>{as_:.0f}–{hs:.0f}</b>'
    else:
        res, final = '<span class="edge-chip blue">Pending</span>', ""
    tip = pd.Timestamp(r["tipoff_utc"]).tz_convert("America/New_York").strftime("%I:%M %p").lstrip("0") \
        if r.get("tipoff_utc") else ""
    line = []
    if _num(r.get("spread_home")) is not None:
        line.append(f'{_e(r["home_abbr"])} {float(r["spread_home"]):+g}')
    if _num(r.get("total_line")) is not None:
        line.append(f'O/U {float(r["total_line"]):g}')
    if p_draw is not None and _num(r.get("ml_home")) is not None:
        line.insert(0, f'1X2 {float(r["ml_home"]):.2f} / {_num(r.get("ml_draw")) or 0:.2f} / {float(r["ml_away"]):.2f}')
    market = " · ".join(line) or "no odds yet"
    if p_draw is None:
        probs = _bar(r["away_abbr"], r["home_abbr"], p_home)
    else:   # three-way: away / draw / home
        p_away = 1 - p_home - p_draw
        probs = (f'<div class="edge-bar-labels"><span>{_e(r["away_abbr"])} {p_away:.0%}</span>'
                 f'<span>Draw {p_draw:.0%}</span><span>{_e(r["home_abbr"])} {p_home:.0%}</span></div>'
                 f'<div class="edge-bar"><span class="a" style="width:{p_away * 100:.1f}%"></span>'
                 f'<span class="a" style="width:{p_draw * 100:.1f}%;opacity:.45"></span>'
                 f'<span class="h" style="width:{p_home * 100:.1f}%"></span></div>')
    neutral = " · neutral" if int(r.get("neutral") or 0) else ""
    from nba_edge.leagues import LEAGUES
    dec = LEAGUES.get(r.get("league"), {}).get("decimals", 0)
    return (f'<div class="edge-card"><div class="edge-card-head"><div>'
            f'<div class="edge-teams">{_e(r["away_abbr"])}<span class="at">@</span>{_e(r["home_abbr"])}</div>'
            f'<div class="edge-meta">{_e(r.get("away_name"))} at {_e(r.get("home_name"))} · {tip} ET{neutral}</div>'
            f'</div>{res}</div>'
            f'{probs}'
            f'<div class="edge-card-foot"><span>Pick <b>{_e(pick)}</b>'
            + (f' @ {price:.2f}' if price else "")
            + f' · Pred {float(r["pred_away_pts"]):.{dec}f}–{float(r["pred_home_pts"]):.{dec}f}{final}</span>'
            f'<span class="edge-chip gray">tracking</span></div>'
            f'<div class="edge-meta">Market {market}</div></div>')
