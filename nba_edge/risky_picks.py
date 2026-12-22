"""Risky Picks: up to ten football results a day at longer odds, one per match. Read-only.

Nothing is predicted here. Every pick is a stored football prediction (``league_predictions``: made about 36 hours
before kick-off, never changed afterwards) with the bookmaker prices saved beside it. How risky is the reader's
choice: the lowest odds they want (``LEVELS``). Each match offers its best result (home win, draw or away win) at
those odds or higher, and the day's ten best are the list. A day with fewer matches has fewer picks: nothing else is
ever added to reach ten.

Two chances are known for each result: the app's stored one, and the one in the odds once the bookmaker's margin is
removed. Results are ranked by the LOWER of the two, so both have to rate a result before it ranks high; the app's
chance alone would put the results it overrates most at the top. What to expect is worked out from the odds' chance,
which has been the more accurate of the two on settled matches (see ``price_check``).

A day is a Ghana calendar day. The rule reads only what was stored before kick-off, so ``record`` can apply it to
past days and a finished day still shows the list it had before its matches started.

``phone_message`` is the same list as text; the pipeline sends it to the phone once a day (``nba_edge.cloud.job``).
"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge import sportybet_names as N
from nba_edge.db import read_sql
from nba_edge.mixed_slip import GH, sportybet_wording
from nba_edge.terminal import soccer_leagues

TOP = 10
LEVELS = {"Risky": 2.5, "Riskier": 4.0, "Long shots": 6.0}   # the lowest odds each level accepts
SIDES = ("home", "draw", "away")
OFF = ("postponed", "cancelled")       # not played: marked, and the next pick in line takes its place
MAX_AGE = pd.Timedelta(days=3)         # an older prediction was made for an earlier date (the match was moved since)
PHONE_FROM = 6                         # Ghana hour from which the day's list is sent to the phone
PHONE_NONE_FROM = 12                   # Ghana hour from which a day without picks is reported to the phone

_PROBS, _SCORES = ["home_win_prob", "draw_prob"], ["home_score", "away_score"]
_ODDS = ["ml_home", "ml_draw", "ml_away"]                   # saved with the prediction
_LATEST = ["latest_home", "latest_draw", "latest_away"]     # the newest stored, shown beside them only


def load(today: date, db_path: Path | None = None) -> pd.DataFrame:
    """One row per football match: every match with a stored prediction, and all matches from yesterday on (so a
    short list can be explained). ``predicted`` = a prediction made before kick-off with possible chances;
    ``priced`` = and all three prices were saved with it."""
    lg = soccer_leagues()
    df = read_sql(
        "SELECT g.league, g.game_id, g.tipoff_utc, g.status, g.home_name, g.away_name, g.home_score, g.away_score, "
        "g.ml_home AS latest_home, g.ml_draw AS latest_draw, g.ml_away AS latest_away, p.prediction_id, "
        "p.created_at, p.home_win_prob, p.draw_prob, p.ml_home, p.ml_draw, p.ml_away "
        "FROM league_games g LEFT JOIN league_predictions p ON p.league = g.league AND p.game_id = g.game_id "
        f"WHERE g.league IN ({','.join('?' * len(lg))}) AND (p.prediction_id IS NOT NULL OR g.game_date >= ?) "
        "ORDER BY p.prediction_id", (*lg, (today - timedelta(days=2)).isoformat()), path=db_path)
    num = [*_PROBS, *_ODDS, *_LATEST, *_SCORES]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    df["t"] = pd.to_datetime(df["tipoff_utc"], utc=True, errors="coerce", format="mixed")
    made = pd.to_datetime(df["created_at"], utc=True, errors="coerce", format="mixed")
    df["in_time"] = (made < df["t"]) & (df["t"] - made <= MAX_AGE)
    # the latest prediction made in time; a match without one stays, as a match with no prediction
    df = (df.dropna(subset=["t"]).sort_values("in_time", kind="stable")
            .drop_duplicates(["league", "game_id"], keep="last").reset_index(drop=True))
    df["day"] = df["t"].dt.tz_convert(GH).dt.date
    df["predicted"] = df["in_time"] & (_app(df) > 0).all(axis=1)
    odds = df[_ODDS].to_numpy(float)
    df["priced"] = df["predicted"] & (np.isfinite(odds) & (odds > 1)).all(axis=1)
    return df


def _app(df: pd.DataFrame) -> np.ndarray:
    """The app's stored chances of home win, draw and away win (what is left of 100 %)."""
    home, draw = df["home_win_prob"].to_numpy(float), df["draw_prob"].to_numpy(float)
    return np.column_stack([home, draw, 1 - home - draw])


def picks(df: pd.DataFrame, min_odds: float, top: int = TOP) -> pd.DataFrame:
    """The ranked list of every day in ``load``'s frame: at most ``top`` results a day at ``min_odds`` or higher, one
    per match, best first. A postponed or cancelled match that would have made the list comes last, with ``rank`` 0.
    Finished matches also get ``won`` and ``profit`` (one unit staked at the stored odds)."""
    d = df[df["priced"]].reset_index(drop=True)
    odds, app, row = d[_ODDS].to_numpy(float), _app(d), np.arange(len(d))
    book = 1 / odds
    book = book / book.sum(axis=1, keepdims=True)
    rating = np.where(odds >= min_odds, np.minimum(app, book), 0.0)   # the lower of the two chances
    best = rating.argmax(axis=1)
    side = np.array(SIDES)[best]
    hs, as_ = d["home_score"], d["away_score"]
    done = (d["status"] == "final") & hs.notna() & as_.notna()
    won = pd.Series(side == np.select([hs > as_, hs < as_], ["home", "away"], "draw"), dtype=float).where(done)
    out = pd.DataFrame({
        "day": d["day"], "key": d["league"] + ":" + d["game_id"].astype(str) + ":" + side,
        "prediction_id": d["prediction_id"].astype(int), "league": d["league"], "game_id": d["game_id"], "t": d["t"],
        "match": d["home_name"].astype(str) + " vs " + d["away_name"].astype(str), "side": side,
        "pick": np.select([side == "home", side == "away"], [d["home_name"].astype(str) + " to win",
                                                             d["away_name"].astype(str) + " to win"], "Draw"),
        "odds": odds[row, best], "latest": d[_LATEST].to_numpy(float)[row, best], "chance": book[row, best],
        "app": app[row, best], "rating": rating[row, best], "status": d["status"], "home_score": hs, "away_score": as_,
        "won": won, "profit": won * odds[row, best] - 1})
    out = out[out["rating"] > 0].sort_values(["day", "rating", "t", "key"], ascending=[True, False, True, True])
    playable = (~out["status"].isin(OFF)).astype(int)
    place = playable.groupby(out["day"]).cumsum()                     # 1, 2, 3 ... over the matches that are played
    out = out.assign(rank=place * playable, off=1 - playable)[place - playable < top]
    return out.sort_values(["day", "off"], kind="stable").drop(columns="off").reset_index(drop=True)


def counts(df: pd.DataFrame, day: date) -> dict[str, int]:
    """How many matches the day has, how many have a usable prediction, and how many of those have prices."""
    d = df[(df["day"] == day) & ~df["status"].isin(OFF)]
    return {"matches": len(d), "predicted": int(d["predicted"].sum()), "priced": int(d["priced"].sum())}


def why_fewer(n: int, c: dict[str, int], day: date, today: date, lowest: float) -> str:
    """Why a day has ``n`` picks and not ten, from its own ``counts``."""
    name, few = f"{day:%A %d %B}", f"Only {n} of {TOP} picks" if n else "No pick"
    if not c["matches"]:
        return f"No football match is stored for {name} in the competitions the app follows."
    if not c["predicted"]:
        return (f"Matches stored for {name}: {c['matches']}, but none has a usable prediction"
                + (" yet." if day > today else "."))
    text = (f"{few} for {name}. Matches that day: {c['matches']}; with a stored prediction and bookmaker prices: "
            f"{c['priced']}; with a result at {lowest:.2f} or higher: {n}.")
    return text + (" Nothing else is added to fill the list." if n else
                   " Try lower odds." if lowest > min(LEVELS.values()) else "")


def state(r: dict, now) -> str:
    """won, lost, postponed, cancelled, extra time (its 90-minute score is not stored), started or upcoming."""
    if pd.notna(r["won"]):
        return "won" if r["won"] else "lost"
    if r["status"] in OFF:
        return r["status"]
    if r["status"] == "final_et":
        return "extra time"
    return "upcoming" if r["t"] > pd.Timestamp(now) and r["status"] == "scheduled" else "started"


def outlook(p: pd.DataFrame) -> dict | None:
    """What one day's list should do if the odds are right: picks expected to land, the chance that all of them do,
    and what comes back per unit staked."""
    d = p[~p["status"].isin(OFF)]
    if d.empty:
        return None
    return {"picks": len(d), "expected": float(d["chance"].sum()), "all": float(d["chance"].prod()),
            "back": float((d["chance"] * d["odds"]).mean())}


def one_in(chance: float) -> int:
    """'1 in N' for a small chance, rounded to two figures (0.0000081 -> 120000)."""
    n = 1 / chance
    step = 10 ** max(0, math.floor(math.log10(n)) - 1)
    return round(n / step) * step


def record(p: pd.DataFrame, before: date) -> tuple[dict, pd.DataFrame]:
    """(totals, one row per day, latest first) of the finished picks on days before ``before``. ``luck`` is how far
    chance alone can easily move the profit either way (two standard deviations)."""
    d = p[p["won"].notna() & (p["day"] < before)]
    by = (d.groupby("day").agg(picks=("won", "size"), landed=("won", "sum"), expected=("chance", "sum"),
                               profit=("profit", "sum")).sort_index(ascending=False).reset_index())
    spread = (d["chance"] * (1 - d["chance"]) * d["odds"] ** 2).sum()
    return {"days": len(by), "picks": len(d), "landed": int(d["won"].sum()), "expected": float(d["chance"].sum()),
            "profit": float(d["profit"].sum()), "luck": 2 * math.sqrt(spread)}, by


def phone_message(now=None, db_path: Path | None = None) -> tuple[str, str, str] | None:
    """(title, body, notification key) with today's list for the phone; None when it was sent or there is no news.

    One message per Ghana day, from the first pipeline run at ``PHONE_FROM`` or later; the external clock starts one
    then (docs/EXTERNAL_SCHEDULER.md). It has the picks that have not started, under the numbers they have on the
    page. A day without picks is explained only from ``PHONE_NONE_FROM`` on, because a later run may still bring them.
    Plain text: the phone may not show Markdown, and two spaces at the end of a line keep it a line of its own where
    it does."""
    now = pd.Timestamp(now or datetime.now(UTC)).tz_convert(GH)
    if now.hour < PHONE_FROM:
        return None
    today, key, lowest = now.date(), f"risky:{now:%Y-%m-%d}", LEVELS["Risky"]
    if len(read_sql("SELECT 1 FROM notification_log WHERE key = ?", (key,), path=db_path)):
        return None
    df = load(today, db_path)
    p = picks(df, lowest)
    p = p[p["rank"] > 0]
    chosen, before = p[p["day"] == today], p[(p["day"] == today - timedelta(days=1)) & p["won"].notna()]
    left = [r for r in chosen.to_dict(orient="records") if state(r, now) == "upcoming"]
    count, when = counts(df, today), f"{today:%a} {today.day} {today:%b}"
    if not left:
        if df.empty or len(chosen) or now.hour < PHONE_NONE_FROM:
            return None
        return f"No risky football picks today · {when}", why_fewer(0, count, today, today, lowest), key
    one_in_n = len(left) / sum(r["chance"] for r in left)
    parts = [f"Most of these lose: about 1 in {one_in_n:.0f} should land. Stake only what you can afford to lose."]
    if len(chosen) < TOP:
        parts.append(why_fewer(len(chosen), count, today, today, lowest))
    if len(chosen) > len(left):
        parts.append(f"Already started and left out: {len(chosen) - len(left)}.")
    for r in left:
        shown = N.row(r)                       # team names as on SportyBet, the same words as on the page's cards
        _, market, button = sportybet_wording("Soccer", r["side"], shown["match"])
        parts.append(f"#{r['rank']} {shown['match']}  \n"
                     f"👉 {shown['pick']} @ {r['odds']:.2f} ({r['chance']:.0%} chance)  \n"
                     f"{r['t'].tz_convert(GH):%H:%M} · {N.competition(r['league'])}  \n"
                     f"{N.find(r['league'], r['match'], market, button)}")
    if len(before):
        parts.append(f"Yesterday: {before['won'].sum():.0f} of the {len(before)} finished picks landed. One unit on "
                     f"each: {before['profit'].sum():+.2f} units.")
    parts.append("Times are Ghana time. The odds are the stored ones, not SportyBet's: check the price there before "
                 "you bet. Informational only - not betting advice.")
    return f"{len(left)} risky football pick{'s' if len(left) != 1 else ''} · {when}", "\n\n".join(parts), key
