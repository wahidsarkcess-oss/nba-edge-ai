"""Phone messages for other leagues (sent through nba_edge.cloud.notify.send).

Picks are in tracking mode: listed with model probability and the bookmaker price at prediction time, never
flagged as value, until a live record against the market exists. College games lead with an Over/Under and list only
winners that SportyBet probably has open (``playable``).
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from nba_edge.leagues import LEAGUES, playable
from nba_edge.leagues.daily import load_predictions

ET = ZoneInfo("America/New_York")   # the day of the message
GH = ZoneInfo("Africa/Accra")       # the times in it


def _pick(r) -> tuple[str, float, float | None]:
    from nba_edge.leagues.picks import pick_of
    side, prob, label, price = pick_of(r)   # home / away, or home / draw / away for soccer
    full = {"home": r.get("home_name"), "away": r.get("away_name")}.get(side) or label
    return full, prob, price


def _game(r) -> str:
    """'Kansas City Chiefs vs Buffalo Bills': the home team first (full names; codes when a name is missing)."""
    return f"{r.get('home_name') or r['home_abbr']} vs {r.get('away_name') or r['away_abbr']}"


def _when(r) -> str:
    return f"{pd.Timestamp(r['tipoff_utc']).tz_convert(GH):%a %H:%M}"


def _score(r, league: str) -> str:
    """', pred 27-24' - predicted score, home first like the game (soccer and hockey to one decimal)."""
    a, h = r.get("pred_away_pts"), r.get("pred_home_pts")
    if a is None or h is None or pd.isna(a) or pd.isna(h):
        return ""
    dec = 1 if LEAGUES[league].get("three_way") else LEAGUES[league].get("decimals", 0)
    return f", pred {h:.{dec}f}-{a:.{dec}f}"


def picks_message(league: str, db_path=None, now: datetime | None = None, top: int = 12) -> tuple[str, str] | None:
    """Today's (US Eastern) upcoming predictions: count, then the most confident ``top`` with prices."""
    now = now or datetime.now(UTC)
    day = now.astimezone(ET).date()
    p = load_predictions(league, db_path)
    if p.empty:
        return None
    tip = pd.to_datetime(p["tipoff_utc"], utc=True, errors="coerce")
    p = p[(tip > now) & (tip.dt.tz_convert(ET).dt.date == day)].copy()
    if p.empty:
        return None
    from nba_edge.leagues.picks import add_pick
    p["conf"] = add_pick(p)["pick_prob"]
    if league in playable.LEAGUES:
        p = playable.add(p, db_path)
        if p["play"].notna().any():
            return _playable_message(league, p, top)
    with_odds = int(p["ml_home"].notna().sum())
    lines = []
    for r in p.sort_values("conf", ascending=False).head(top).to_dict(orient="records"):
        team, prob, price = _pick(r)
        lines.append(f"**{_game(r)}** {_when(r)} - {team} {prob:.0%}"
                     + (f" @ {price:.2f}" if price else "")
                     + _score(r, league))
    more = len(p) - min(top, len(p))
    body = "\n".join(lines) + (f"\n…and {more} more in the app." if more else "")
    from nba_edge.leagues.totals import add_over_under
    ou = add_over_under(p)
    ou = ou[ou["ou_side"].notna()].sort_values("ou_prob", ascending=False)
    if len(ou):
        dec = LEAGUES[league].get("decimals", 0)
        rows = [f"**{_game(r)}** {r['ou_side'].title()} {r['total_line']:g} "
                f"({r['ou_prob']:.0%}) · model {r['pred_total']:.{dec}f}" for r in ou.head(top).to_dict(orient="records")]
        body += "\n\n**🎯 Over / Under**\n" + "\n".join(rows) + (
            f"\n…and {len(ou) - top} more in the app." if len(ou) > top else "")
    body += ("\n\n_Times are Ghana time. Tracking mode: the model's picks are recorded with the price at prediction "
             "time; no edge is claimed until the live record shows one. Informational only._")
    short = LEAGUES[league]["short"]
    return f"{short}: {len(p)} game(s) today, {with_odds} with odds (tracking)", body


def _playable_message(league: str, p: pd.DataFrame, top: int) -> tuple[str, str]:
    """The clearest ``top`` Over/Under picks by start time, then up to 8 winners that are probably open on SportyBet."""
    ou = p[p["play"].notna()].sort_values("play_lean", ascending=False, kind="stable")
    rows = [f"**{_game(r)}** {_when(r)} - {r['play']}"
            for r in ou.head(top).sort_values("tipoff_utc", kind="stable").to_dict(orient="records")]
    chance = f"Each has about a {ou['play_prob'].mean():.0%} chance. On SportyBet: {playable.MARKET}."
    body = "\n".join(["**🎯 Over / Under**", chance, *rows])
    if len(ou) > top:
        body += f"\n…and {len(ou) - top} more in the app."
    winners = p[p["win_open"]].sort_values("conf", ascending=False, kind="stable").head(8).to_dict(orient="records")
    if winners:
        body += "\n\n**🏆 Winners SportyBet should have open**\n" + "\n".join(
            f"**{_game(r)}** {_when(r)} - {_pick(r)[0]} {r['conf']:.0%} @ {r['win_price']:.2f}{_score(r, league)}"
            for r in winners)
    body += (f"\n\n_Lines and prices come from {ou['book'].mode()[0]}, not SportyBet. Each line is {playable.STEP} points "
             "safer than the bookmaker's main line; if SportyBet does not list it, take the nearest. Winners without a "
             f"price of at least {playable.SHORTEST:.2f} are left out: SportyBet probably locks them. Times are Ghana "
             "time. Tracking only, no edge is claimed. Informational only._")
    return f"{LEAGUES[league]['short']}: {len(p)} game(s) today, {len(ou)} Over/Under picks", body


def results_line(league: str, db_path=None, day: date | None = None) -> str | None:
    """'NCAAB yesterday: 41-22 (65%) · season 410-190 (68%)' from settled predictions. College games: every Over/Under
    pick (``playable``, at the last line before the game) first, then the winners."""
    day = day or (datetime.now(ET).date() - timedelta(days=1))
    p = load_predictions(league, db_path)
    p = p[p["settled_at"].notna() & p["correct"].notna()]
    if p.empty:
        return None
    y = p[p["game_date"] == day.isoformat()]
    short = LEAGUES[league]["short"]
    parts, ou_first = [], []
    if league in playable.LEAGUES:
        q = playable.add(p, db_path)
        for name, rows in (("yesterday", q[q["game_date"] == day.isoformat()]), ("to date", q)):
            t = playable.tally(rows)
            if t["graded"]:
                ou_first.append(f"{name} {t['wins']}-{t['losses']} ({t['hit_rate']:.0%})")
    if len(y):
        w = int(y["correct"].sum())
        parts.append(f"yesterday {w}-{len(y) - w} ({w / len(y):.0%})")
    w = int(p["correct"].sum())
    parts.append(f"to date {w}-{len(p) - w} ({w / len(p):.0%})")
    from nba_edge.leagues.performance import summary
    perf = summary(league, db_path)
    if perf["bets"]:
        parts.append(f"flat {perf['profit']:+.1f}u (ROI {perf['roi_pct']:+.1f}%)")
    if perf["clv_bets"]:
        parts.append(f"beat close {round(perf['beat_close_rate'] * perf['clv_bets'])}/{perf['clv_bets']}")
    from nba_edge.leagues.totals import summary as ou_summary
    ou = ou_summary(league, db_path)
    if ou["graded"] and not ou_first:
        parts.append(f"O/U {ou['wins']}-{ou['losses']}")
    text = f"picks {' · '.join(parts)}"
    if ou_first:
        text = f"Over/Under {' · '.join(ou_first)} · winners {' · '.join(parts)}"
    return f"_{short} {text} (tracking)._"
