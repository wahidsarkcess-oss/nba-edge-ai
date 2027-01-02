"""HTML card builders for list pages (Tracker, ROI & CLV) and the Market Evidence hero. Pure functions: rows in,
escaped HTML out. Styles live in ``nba_edge/ui/theme.py`` (.edge-card, .edge-chip, .edge-bar, .edge-ring)."""

from __future__ import annotations

import html
import math

import pandas as pd

from nba_edge import sportybet_names as N
from nba_edge.mixed_slip import kickoff_gh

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


def _bar(home: str, away: str, p_home: float) -> str:
    home_fav = p_home >= 0.5
    return ('<div><div class="edge-bar-labels">'
            f'<span class="{"fav" if home_fav else ""}">{_e(home)} {p_home:.0%}</span>'
            f'<span class="{"" if home_fav else "fav"}">{_e(away)} {1 - p_home:.0%}</span></div>'
            f'<div class="edge-bar"><span class="h {"fav" if home_fav else ""}" style="width:{p_home * 100:.1f}%">'
            f'</span><span class="a {"" if home_fav else "fav"}" style="width:{(1 - p_home) * 100:.1f}%"></span></div>'
            '</div>')


def _start(r: dict):
    return pd.to_datetime(r.get("tipoff_utc"), utc=True, errors="coerce")


def _when(r: dict) -> str:
    """The start in Ghana time, or the stored date when no time is known."""
    t = _start(r)
    return _e(f"{kickoff_gh(t)} (Ghana time)" if pd.notna(t) else r.get("game_date") or "Start time not stored")


def _directions(r: dict, league, home: str, away: str, side: str) -> str:
    """What to search and tap on SportyBet for the pick, while the game has not started; else nothing."""
    t = _start(r)
    way = N.directions(league, home, away, side) if pd.notna(t) and t > pd.Timestamp.now("UTC") else ""
    return f'<div class="edge-meta">{_e(way)}</div>' if way else ""


def prediction_card(r: dict) -> str:
    """One saved NBA prediction (a row of the predictions table), the home team first as on SportyBet."""
    p_home = float(r["home_win_prob"])
    home, away, side = N.nba(r["home_team"]), N.nba(r["away_team"]), "home" if p_home >= 0.5 else "away"
    settled = _num(r.get("actual_home_pts")) is not None and r.get("settled_at") not in (None, "")
    if settled and _num(r.get("correct")) is not None:
        res = ('<span class="edge-chip green">Won</span>' if int(r["correct"]) else
               '<span class="edge-chip red">Lost</span>')
    else:
        res = '<span class="edge-chip blue">Pending</span>'
    score = ""
    pa, ph = _num(r.get("pred_away_pts")), _num(r.get("pred_home_pts"))
    if pa is not None and ph is not None:
        score = f'Pred {ph:.0f}–{pa:.0f}'
        if settled:
            score += f' · Final <b>{float(r["actual_home_pts"]):.0f}–{float(r["actual_away_pts"]):.0f}</b>'
    conf = str(r.get("uncertainty") or "")
    conf_txt = str(r.get("conf_text") or conf)   # 'lean · 60% live (48)' when the page adds the live record
    conf_chip = f'<span class="edge-chip {CONF_COLOR.get(conf, "gray")}">{_e(conf_txt)}</span>' if conf else ""
    return (f'<div class="edge-card"><div class="edge-card-head"><div>'
            f'<div class="edge-teams">{_e(home)}<span class="at">vs</span>{_e(away)}</div>'
            f'<div class="edge-meta">{_when(r)} · pick <b>{_e(home if side == "home" else away)}</b></div>'
            f'</div>{res}</div>{_bar(home, away, p_home)}'
            f'<div class="edge-card-foot"><span>{score}</span><span class="edge-foot">{conf_chip}</span>'
            f'</div>{"" if settled else _directions(r, "nba", home, away, side)}'
            f'<div class="edge-meta">#{_e(r.get("prediction_id"))} · {_e(r.get("model_version"))}</div></div>')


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
            f'<div class="edge-teams">{_e(N.nba(r["team"]))} '
            f'<span class="edge-odds">@ {float(r["decision_odds"]):.2f}</span></div>'
            f'<div class="edge-meta">{_e(r.get("game_date"))} · {_e(N.home_first(r.get("matchup")))} · '
            f'{_e(r.get("bookmaker"))}</div>'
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
    """One prediction of another league (``league_predictions`` row), the home team first as on SportyBet."""
    from nba_edge.leagues.picks import pick_of
    p_home = float(r["home_win_prob"])
    side, _, pick, price = pick_of(r)   # home / away, or home / draw / away for soccer
    home, away = (r.get(f"{s}_name") or r[f"{s}_abbr"] for s in ("home", "away"))      # a code when no name is stored
    pick = {"home": home, "away": away}.get(side, pick)
    p_draw = _num(r.get("draw_prob"))
    hs, as_ = _num(r.get("home_score")), _num(r.get("away_score"))
    if hs is not None and as_ is not None and _num(r.get("correct")) is not None:
        res = ('<span class="edge-chip green">Won</span>' if int(r["correct"]) else
               '<span class="edge-chip red">Lost</span>')
        final = f' · Final <b>{hs:.0f}–{as_:.0f}</b>'
    else:
        res, final = '<span class="edge-chip blue">Pending</span>', ""
    line = []
    if _num(r.get("spread_home")) is not None:
        line.append(f'{_e(home)} {float(r["spread_home"]):+g}')
    if _num(r.get("total_line")) is not None:
        line.append(f'O/U {float(r["total_line"]):g}')
    if p_draw is not None and _num(r.get("ml_home")) is not None:
        line.insert(0, f'1X2 {float(r["ml_home"]):.2f} / {_num(r.get("ml_draw")) or 0:.2f} / {float(r["ml_away"]):.2f}')
    market = " · ".join(line) or "no odds yet"
    if p_draw is None:
        probs = _bar(home, away, p_home)
    else:   # three-way: home / draw / away
        p_away = 1 - p_home - p_draw
        probs = (f'<div class="edge-bar-labels"><span>{_e(home)} {p_home:.0%}</span>'
                 f'<span>Draw {p_draw:.0%}</span><span>{_e(away)} {p_away:.0%}</span></div>'
                 f'<div class="edge-bar"><span class="h" style="width:{p_home * 100:.1f}%"></span>'
                 f'<span class="a" style="width:{p_draw * 100:.1f}%;opacity:.45"></span>'
                 f'<span class="a" style="width:{p_away * 100:.1f}%"></span></div>')
    neutral = " · neutral" if int(r.get("neutral") or 0) else ""
    from nba_edge.leagues import LEAGUES
    dec = LEAGUES.get(r.get("league"), {}).get("decimals", 0)
    return (f'<div class="edge-card"><div class="edge-card-head"><div>'
            f'<div class="edge-teams">{_e(home)}<span class="at">vs</span>{_e(away)}</div>'
            f'<div class="edge-meta">{_when(r)}{neutral}</div></div>{res}</div>'
            f'{probs}'
            f'<div class="edge-card-foot"><span>Pick <b>{_e(pick)}</b>'
            + (f' @ {price:.2f}' if price else "")
            + f' · Pred {float(r["pred_home_pts"]):.{dec}f}–{float(r["pred_away_pts"]):.{dec}f}{final}</span>'
            f'<span class="edge-chip gray">tracking</span></div>'
            f'<div class="edge-meta">Market {market}</div>'
            f'{"" if final else _directions(r, r.get("league"), home, away, side)}</div>')


def playable_card(r: dict) -> str:
    """A college game with the picks of ``leagues.playable.add``: the Over/Under, which SportyBet leaves open, beside
    the winner, which it often locks. A game without a bookmaker's line gets the ``league_card``."""
    if not isinstance(r.get("play"), str):
        return league_card(r)
    from nba_edge.leagues import playable
    from nba_edge.leagues.picks import pick_of
    home, away = (r.get(f"{s}_name") or r[f"{s}_abbr"] for s in ("home", "away"))
    side, prob, _, _ = pick_of(r)
    price, over, t = _num(r.get("win_price")), _num(r.get("correct")) is not None, _start(r)
    if over:
        note = ""
    elif r["win_open"]:
        note = f" · price {price:.2f} at {_e(r['book'])}"
    else:
        note = " · SportyBet probably locks it"

    def box(head: str, pick: str, text: str, won) -> str:
        res = "" if won is None else (' <span class="edge-chip green">Won</span>' if won else
                                      ' <span class="edge-chip red">Lost</span>')
        return (f'<div class="edge-stat"><div class="k">{head}</div><div class="v">{_e(pick)}</div>'
                f'<div class="edge-meta">{text}{res}</div></div>')

    line = [f"Pred {float(r['pred_home_pts']):.0f}–{float(r['pred_away_pts']):.0f}"]
    if over:
        hs, as_ = float(r["home_score"]), float(r["away_score"])
        line.append(f"Final <b>{hs:.0f}–{as_:.0f}</b> ({hs + as_:.0f} points)")
    spread = "" if _num(r.get("spread_home")) is None else f'{_e(home)} {float(r["spread_home"]):+g}, '
    line.append(f"At {_e(r['book'])}: {spread}O/U {float(r['main_line']):g}")
    find = "" if over or pd.isna(t) or t <= pd.Timestamp.now("UTC") else playable.directions(r)
    neutral = " · neutral" if int(r.get("neutral") or 0) else ""
    return (f'<div class="edge-card"><div class="edge-card-head"><div>'
            f'<div class="edge-teams">{_e(home)}<span class="at">vs</span>{_e(away)}</div>'
            f'<div class="edge-meta">{_when(r)}{neutral}</div></div><span class="edge-chip gray">tracking</span></div>'
            f'<div class="edge-stats edge-stats-2">'
            + box("Over / Under", r["play"], f'{float(r["play_prob"]):.0%} likely', _num(r.get("play_won")))
            + box("Winner", home if side == "home" else away, f"{prob:.0%} likely{note}", _num(r.get("correct")))
            + f'</div><div class="edge-meta">{" · ".join(line)}</div>'
            + (f'<div class="edge-meta">{_e(find)}</div>' if find else "") + "</div>")


TENNIS_CHIP = {"won": ("Won", "green"), "lost": ("Lost", "red"), "started": ("Started", "blue")}


def tennis_card(r: dict) -> str:
    """One tennis match (a row of ``leagues.tennis.picks``): the likelier player and the odds that would be fair, then the
    match, and what to search on SportyBet while it has not started."""
    from nba_edge.leagues import tennis
    state, prob = tennis.state(r), float(r["prob"])
    text, color = TENNIS_CHIP.get(state, (f"Void: {tennis.OFF[state]}" if state in tennis.OFF else "", "gray"))
    chip = f'<span class="edge-chip {color}">{_e(f"{text} {tennis.sets(r)}".strip())}</span>' if text else ""
    start = f"{_when(r) if r['time_known'] else 'Start time not out yet'} · best of {int(r['best_of'])} sets"
    about = " · ".join(x for x in (tennis.tournament(r["league"], r["event"]), r["round"], r["place"]) if x)
    stats = "".join(f'<div class="edge-stat"><div class="k">{k}</div><div class="v">{v}</div></div>' for k, v in (
        ("Chance", f"{prob:.0%}"), ("Fair odds", f"{1 / prob:.2f}"),
        ("Court", _e(str(r["surface"]).capitalize()))))
    find = f'<div class="edge-meta">{_e(tennis.directions(r))}</div>' if state == "upcoming" else ""
    return (f'<div class="edge-card"><div class="edge-card-head"><div>'
            f'<div class="edge-teams">{_e(r["pick"])} to win</div>'
            f'<div class="edge-meta">{_e(r["home_name"])} vs {_e(r["away_name"])}</div>'
            f'<div class="edge-meta">{_e(about)}</div><div class="edge-meta">{start}</div></div>{chip}</div>'
            f'<div class="edge-stats">{stats}</div>{find}</div>')


def lowest(r: dict | None) -> str:
    """"lowest odds to take 1.39" for a row of the pool that has them (``accumulator.lowest_odds``), else nothing."""
    odds = _num((r or {}).get("lowest_odds"))
    return f"lowest odds to take {odds:.2f}" if odds else ""


def leg_row(r: dict, note: str = "", unpriced: str = "", chip: str = "") -> str:
    """One leg in the Accumulator Builder's lists: the pick and its chance first, with the stored price (or the words
    ``unpriced``) and the lowest odds to take. A leg without a stored price and those shows the odds that would be fair for it.
    Then perhaps a ``chip``, the match, its start and league."""
    price, prob, least = _num(r.get("price")), float(r["prob"]), lowest(r)
    other = "" if price else unpriced or ("" if least or not prob else f"fair {1 / prob:.2f}")
    small = ("· " if price and least else "") + " · ".join(filter(None, (other, least)))
    return (f'<div class="edge-leg"><div class="edge-leg-pick">{_e(r.get("market"))} <b>{prob:.0%}</b>'
            + (f" @ {price:.2f}" if price else "") + (f' <span class="edge-leg-fair">{_e(small)}</span>' if small else "")
            + (f' <span class="edge-chip green">{_e(chip)}</span>' if chip else "")
            + f'</div><div class="edge-leg-game">{_e(r.get("match"))}</div>'
            f'<div class="edge-meta">{_e(kickoff_gh(r.get("t")))} · {_e(r.get("competition"))}{_e(note)}</div></div>')


def market_row(r: dict, note: str = "") -> str:
    """One market of a match that is chosen already: the pick, its chance and the fair odds. Nothing else, because the match, its
    start and its league are above the list."""
    prob = float(r["prob"])
    said = f"{prob:.0%}" if prob >= .01 else "under 1%"
    return (f'<div class="edge-leg"><div class="edge-leg-pick">{_e(r.get("market"))} <b>{said}</b> '
            f'<span class="edge-leg-fair">fair {1 / prob:.2f}</span></div>' + (f'<div class="edge-meta">{_e(note.strip(" ·"))}</div>' if note else "")
            + "</div>")


def match_row(picks: list[dict], chosen: list[dict], note: str = "") -> str:
    """One match in the list of the Booking Codes page: the teams, the start and the league, and then the pick chosen from it, its only
    pick, or how many the app has for it and how likely they are."""
    r, chances = picks[0], [float(x["prob"]) for x in picks]
    line = " · ".join(f'{_e(x.get("market"))} <b>{float(x["prob"]):.0%}</b>' for x in chosen or picks)
    if len(picks) > 1 and not chosen:
        line = f"{len(picks)} picks, {min(chances):.0%} to {max(chances):.0%}"
    return (f'<div class="edge-leg"><div class="edge-leg-pick">{_e(r.get("match"))}</div>'
            f'<div class="edge-meta">{_e(kickoff_gh(r.get("t")))} · {_e(r.get("competition"))}{_e(note)}</div>'
            f'<div class="edge-leg-{"pick" if chosen else "game"}">{line}</div></div>')


def operator_picks(rows: list[dict], new=()) -> str:
    """The AI System Operator's picks as the same rows, in the order given; the style sheet numbers them. The operator gives no odds
    of its own, so a pick without a stored price says that. ``new`` holds the keys of the picks that the last change brought."""
    return '<div class="edge-legs">' + "".join(leg_row(r, unpriced="no stored price", chip="New" if r.get("key") in new else "")
                                               for r in rows) + "</div>"


LIVE_COLOR = {"won": "green", "winning": "green", "behind": "orange", "lost": "red"}      # every other state is gray


def live_slip(s: dict) -> str:
    """One saved slip followed live (an item of ``slip_live.follow``): how it stands, then a row per leg with the pick, the
    match, what it still needs, and beside them the score, the clock and the state in words."""
    from nba_edge import slip_live as L

    def leg(x: dict) -> str:
        start = kickoff_gh(x["start"])
        about = x["note"] or (f"{start} · {x.get('competition') or ''}".rstrip(" ·") if x["state"] == L.WAITING else "")
        now = (f'<div class="edge-live-score">{_e(x["score"])}</div>' if x["score"] else "") + \
              (f'<div class="edge-meta">{_e(x["clock"])}</div>' if x["clock"] and x["score"] else "")
        return (f'<div class="edge-live-leg"><div class="edge-live-pick"><div class="edge-leg-pick">{_e(x.get("market"))}</div>'
                f'<div class="edge-leg-game">{_e(x.get("match"))}</div>'
                + (f'<div class="edge-meta">{_e(about)}</div>' if about else "")
                + f'</div><div class="edge-live-now">{now}<span class="edge-chip {LIVE_COLOR.get(x["state"], "gray")}">'
                f'{L.LABEL[x["state"]]}</span></div></div>')

    whole, odds = s["state"], _num(s.get("odds"))
    head = (L.LABEL[whole] if whole != "open" else "In play" if s["playing"] else "Open" if s["next"] else "Waiting")
    color = LIVE_COLOR.get(whole, "blue" if whole == "open" and s["playing"] else "gray")
    n = len(s["legs"])
    said = f"{n} leg{'s' if n > 1 else ''}" + (f" @ {odds:,.2f}" if odds else "") + f" · {L.in_words(s['counts'])}"
    return (f'<div class="edge-card"><div class="edge-card-head"><div><div class="edge-teams">{_e(s["title"])}</div>'
            f'<div class="edge-meta">{_e(said)}</div></div><span class="edge-chip {color}">{head}</span></div>'
            f'<div class="edge-live">{"".join(leg(x) for x in s["legs"])}</div></div>')


def share(p: float) -> str:
    """A chance in words that never say more than is known: "under 1%", "4.6%", "75%", "over 99%"."""
    return "0%" if p <= 0 else "under 1%" if p < .01 else f"{p:.1%}" if p < .0995 else "over 99%" if .995 <= p < 1 else f"{p:.0%}"


LEVEL = {"good": ("Good", "green"), "doubtful": ("Risky", "orange"), "weak": ("Weak", "red")}
STATE = {"won": ("Won", "green"), "lost": ("Lost", "red"), "void": ("Off", "gray"), "ended": ("Over", "gray"),
         "started": ("Started", "blue"), "unknown": ("Not in the app", "gray"), "which": ("Which match?", "orange"),
         "day": ("Another day", "orange"), "unread": ("No number", "gray"), "open": ("No number", "gray")}


def checked_leg(n: int, x) -> str:
    """One pick of a checked slip (``slip_check.Checked``): what it was read as, the match in the app, what the slip says, and beside
    them the chance and how good it is, or why there is none."""
    from nba_edge import slip_check as K
    leg, game = x.leg, x.game
    names = f"{leg.home} vs {leg.away}" if leg.away else leg.home
    word, color = LEVEL.get(x.level) or STATE[x.state]
    where = ""
    if game:
        start = kickoff_gh(game.t) if game.timed else kickoff_gh(game.t).rpartition(" ")[0]
        where = (f'<div class="edge-leg-game">{_e(game.match)}</div><div class="edge-meta">{_e(game.competition)} · '
                 f'<span class="edge-when">{_e(start)}</span></div>')
    lines = [f"On your slip: {', '.join(filter(None, [names if leg.away or not leg.said else '', leg.said]))}"]
    pays = f"Pays {leg.odds:.2f}" + (f", fair odds {1 / x.prob:.2f}" if x.prob else "") if leg.odds else ""
    if pays or lowest(x.row):
        said = ", ".join(filter(None, (pays, lowest(x.row))))
        lines.append(said[0].upper() + said[1:])
    notes = [t for t in (x.why, *x.notes) if t]
    if x.market is not None:
        notes.append(f"Bookmakers' odds say {x.market:.0%}. They are often right when the two are far apart.")
    if x.better:
        notes.append(f"Stronger in this match: {N.row(x.better)['market']}, {float(x.better['prob']):.0%}")
    now = "" if x.prob is None else (f'<div class="edge-live-score">{share(x.prob)}</div><div class="edge-meta">'
                                     f'{"App" if x.source == K.APP else "Bookmakers"}</div>')
    return (f'<div class="edge-live-leg"><div class="edge-live-pick"><div class="edge-leg-pick">{n}. '
            f'{_e(K.words(x.side, game) or leg.said or names)}</div>{where}'
            + "".join(f'<div class="edge-meta">{_e(t)}</div>' for t in lines)
            + "".join(f'<div class="edge-check-note">{_e(t)}</div>' for t in notes)
            + f'</div><div class="edge-live-now">{now}<span class="edge-chip {color}">{word}</span></div></div>')


def slip_way(w, real: bool) -> str:
    """One way to split the picks (``slip_split.Way``): how often something wins, how often more comes back than was staked, and what it
    pays. ``real``: the odds are given, not worked out from the chances."""
    n = len(w.slips)
    stats = [("It wins", share(w.something)), ("It pays", f"{w.most:,.2f}")] if n == 1 else [
        ("At least one wins", share(w.something)), ("You make a profit", share(w.ahead)),
        ("If only one wins", f"from {w.least:,.2f}"), ("If all win", f"{w.most:,.2f}")]
    back = f'<div class="edge-meta">On average {w.back * 100:.0f} of every 100 staked come back.</div>' if real and w.back <= 1 else ""
    return (f'<div class="edge-card"><div class="edge-card-head"><div><div class="edge-teams">{_e(w.name)}</div>'
            f'<div class="edge-meta">GHS {w.stake:,.2f}{"" if n == 1 else " on each"}</div></div></div>'
            '<div class="edge-stats edge-stats-2">'
            + "".join(f'<div class="edge-stat"><div class="k">{k}</div><div class="v">{v}</div></div>' for k, v in stats)
            + f"</div>{back}</div>")


VERDICT = {"worse": ("More than expected", "red"), "better": ("Fewer than expected", "green")}


def about(count: float) -> str:
    """An expected number of lost picks: "8", "under 1"."""
    return "under 1" if count < .95 else f"{count:.0f}"


def loss_rows(groups) -> str:
    """The kinds of pick (``slip_losses.Group``) and how many of each were lost: a bar for the share, and a mark for the share that the
    app's chances expected. A chip only where the two are clearly apart."""
    def one(g) -> str:
        chip, line = "", f"broke {g.broke} slip{'s' if g.broke != 1 else ''}" + (f" ({g.alone} alone)" if g.alone else "")
        if g.expected is not None:
            line = f"{about(g.expected)} expected · {line}"
        if g.verdict in VERDICT:
            chip = f'<span class="edge-chip {VERDICT[g.verdict][1]}">{VERDICT[g.verdict][0]}</span>'
        bar = f'<span style="width:{g.share * 100:.0f}%"></span>' if g.lost else ""
        mark = "" if g.expected is None else f'<i style="left:{g.expected / g.picks * 100:.0f}%"></i>'
        return (f'<div class="edge-loss"><div class="edge-loss-head"><span>{_e(g.name)}</span><b>{g.lost} of {g.picks} lost</b></div>'
                f'<div class="edge-loss-bar">{bar}{mark}</div><div class="edge-loss-head edge-meta"><span>{line}</span>{chip}</div></div>')
    return '<div class="edge-losses">' + "".join(map(one, groups)) + "</div>"


LIMIT = {"over": ("Over your limit", "red"), "reached": ("Limit reached", "red"), "near": ("Almost there", "orange")}


def week_limit(w) -> str:
    """The stakes of this week beside the user's own limit (``betting_limit.Week``)."""
    chip = f'<span class="edge-chip {LIMIT[w.level][1]}">{LIMIT[w.level][0]}</span>' if w.level else ""
    lines = [f"You are GHS {w.staked - w.limit:,.2f} over. It is best to stop here until Monday." if w.level == "over" else
             "That was the last of this week's amount. A new week starts on Monday." if w.level == "reached" else
             f"GHS {w.left:,.2f} left until Sunday night."]
    if w.without:
        lines.append(f"{w.without} slip{'s' if w.without > 1 else ''} of this week {'have' if w.without > 1 else 'has'} no stake yet, so "
                     f"{'they are' if w.without > 1 else 'it is'} not counted.")
    if w.before:
        lines.append(f"You raised the limit this week, from GHS {w.before:,.2f}.")
    return (f'<div class="edge-card edge-limit"><div class="edge-loss-head"><span>Staked this week</span>'
            f'<b>GHS {w.staked:,.2f} of {w.limit:,.2f}</b></div>'
            f'<div class="edge-loss-bar {LIMIT[w.level][1] if w.level else ""}">'
            + (f'<span style="width:{min(1.0, w.staked / w.limit) * 100:.0f}%"></span>' if w.staked else "")
            + f'</div><div class="edge-loss-head"><div class="edge-meta">{"<br>".join(map(_e, lines))}</div>{chip}</div></div>')


def length_rows(lengths) -> str:
    """How many slips of each length won, from ``slip_losses.Losses.lengths``."""
    return '<div class="edge-losses">' + "".join(
        f'<div class="edge-loss"><div class="edge-loss-head"><span>{_e(name)}</span><b>{won} of {n} won</b></div></div>'
        for name, n, won in lengths) + "</div>"


def goal_card(r: dict) -> str:
    """One match of the goals Top 10 (a row of ``goals.top_picks`` with its ``rank``): the pick and its chance first,
    then the match and what to search and tap on SportyBet while it has not started."""
    from nba_edge.leagues.goals import MARKETS
    from nba_edge.mixed_slip import sportybet_wording
    league, hit, status = r["league"], _num(r.get("best_hit")), str(r.get("status") or "")
    match = " vs ".join(N.team(league, r[f"{s}_name"]) for s in ("home", "away"))
    started, find = r["t"] <= pd.Timestamp.now("UTC"), ""
    if status in ("postponed", "cancelled"):
        chip = f'<span class="edge-chip gray">{status}</span>'
    elif hit is not None:
        chip = '<span class="edge-chip green">Won</span>' if hit else '<span class="edge-chip red">Lost</span>'
    elif started:
        chip = '<span class="edge-chip blue">Started</span>'
    else:
        _, market, button = sportybet_wording("Soccer", r["best"], match)
        chip, find = "", f'<div class="edge-meta">{_e(N.find(league, match, market, button))}</div>'
    stats = "".join(f'<div class="edge-stat"><div class="k">{k}</div><div class="v">{_e(v)}</div></div>' for k, v in (
        ("Chance", f'{float(r["best_prob"]):.0%}'), ("Screens passed", f'{int(r["passes"])} of 6'), ("Risk", r["risk"])))
    return (f'<div class="edge-card"><div class="edge-card-head"><div>'
            f'<div class="edge-teams">{int(r["rank"])}. {_e(MARKETS[r["best"]])}</div>'
            f'<div class="edge-meta">{_e(match)}</div>'
            f'<div class="edge-meta">{_e(N.competition(league))} · {_when({"tipoff_utc": r["t"]})}</div></div>{chip}</div>'
            f'<div class="edge-stats">{stats}</div>{find}</div>')
