"""Phone notifications through ntfy (https://ntfy.sh - free, no account; install the ntfy app and subscribe).

Configured by ``NBA_EDGE_NTFY_TOPIC`` (a long random topic name - anyone who knows it can read the messages)
and optionally ``NBA_EDGE_NTFY_SERVER`` (default https://ntfy.sh). Without a topic nothing is sent.
Notification failures never fail a pipeline job. A long text is sent as several numbered messages (``parts``).

Messages: new predictions after the daily run, yesterday's settled record after the daily report (plus a
weekly summary of the previous Monday-Sunday with Monday's report), and an urgent alert when a job fails.

Each prediction line shows the model's moneyline edge over the market when odds exist (model probability minus
the median no-vig probability across bookmakers, latest complete pre-tipoff moneyline per bookmaker), labelled a
lean: since Dec 2026 the model's edge alone never makes a moneyline value bet, because those picks lost money.
A moneyline 🔥 value price is a bookmaker price that beats the market's fair odds (``markets.moneyline_rule``).
``NBA_EDGE_NTFY_MIN_EDGE_PP`` (e.g. ``3``) limits the message to games with a value price (moneyline rule, or a
spread/total edge of that many points in ``value`` mode); unset or 0 sends every prediction.
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timedelta
from statistics import median
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from nba_edge import sportybet_names as N
from nba_edge.db import read_sql

ET = ZoneInfo("America/New_York")   # a day of games
GH = ZoneInfo("Africa/Accra")       # the times in the messages: SportyBet Ghana's clock
PART = 2500      # bytes of text in one message: an iPhone notification has room for 4 KB in all, title and links
                 # included, and an ntfy server turns a text of more than 4 KB into an attached file
MOST_PARTS = 6   # a text that needs more (a very long error) stays one message


def configured() -> bool:
    return bool(os.environ.get("NBA_EDGE_NTFY_TOPIC", "").strip())


def app_link(page: str | None) -> str | None:
    """The app page a notification opens when tapped: NBA_EDGE_APP_URL (the Streamlit app's address) + the
    page's path ('match_centre'). None when the address is not configured or there is no page."""
    base = os.environ.get("NBA_EDGE_APP_URL", "").strip().rstrip("/")
    if not base or not page or not base.startswith(("https://", "http://")):
        return None
    return f"{base}/{page.strip('/')}"


def _size(text: str) -> int:
    return len(text.encode("utf-8"))


def _cut(block: str) -> list[str]:
    """A block in pieces of at most ``PART`` bytes, cut between two lines, else between two words."""
    pieces = []
    while _size(block) > PART:
        head = block.encode("utf-8")[:PART].decode("utf-8", "ignore")
        at = max(head.rfind("\n"), 0) or max(head.rfind(" "), 0) or len(head)
        pieces.append(head[:at].rstrip())
        block = block[at:].lstrip()
    return [*pieces, block]


def parts(message: str) -> list[str]:
    """The message as it is, or a long one as texts of at most ``PART`` bytes and about the same length. They are cut at
    blank lines, so a game stays in one piece, and a heading stays with the lines below it."""
    if _size(message) <= PART:
        return [message]
    blocks, heading = [], False
    for block in message.split("\n\n"):
        if heading:
            blocks[-1] += f"\n\n{block}"
        else:
            blocks.append(block)
        heading = block.startswith("**") and "\n" not in block   # one line in bold
    blocks = [piece for block in blocks for piece in _cut(block) if piece]

    def fill(size: int) -> list[str]:
        texts = blocks[:1]
        for block in blocks[1:]:
            if _size(texts[-1]) + 2 + _size(block) <= size:
                texts[-1] += f"\n\n{block}"
            else:
                texts.append(block)
        return texts

    fewest = len(fill(PART))
    if fewest > MOST_PARTS:
        return [message]
    # the smallest size that needs no extra message: parts of similar length, not a full one and a tiny rest
    return next(texts for size in range(max(map(_size, blocks)), PART + 1) if len(texts := fill(size)) == fewest)


def send(title: str, message: str, priority: str = "default", tags: str = "basketball",
         page: str | None = None) -> bool:
    """Send a message, a long one as numbered parts. True when the server took all of it."""
    topic = os.environ.get("NBA_EDGE_NTFY_TOPIC", "").strip()
    if not topic:
        return False
    server = os.environ.get("NBA_EDGE_NTFY_SERVER", "https://ntfy.sh").rstrip("/")
    headers = {"Priority": priority, "Tags": f"agent,{tags}", "Markdown": "yes"}
    link = app_link(page)
    if link:   # tap the notification (or its button) to open that page of the app
        headers["Click"] = link
        headers["Actions"] = f"view, Open in app, {link}"
    # A phone lists the newest message on top, by the second. So part 1 goes last, and with two seconds before and after
    # each part every other message comes above or below them, never between.
    texts, taken = parts(message), []
    pause = 2 if len(texts) > 1 else 0
    for n in range(len(texts), 0, -1):
        time.sleep(pause)
        name = title if len(texts) == 1 else f"({n}/{len(texts)}) {title}"
        try:
            r = requests.post(f"{server}/{topic}", data=texts[n - 1].encode("utf-8"), timeout=15,
                              headers={"Title": name.encode("utf-8"), **headers})
            taken.append(r.status_code < 300)
        except requests.RequestException:
            taken.append(False)
    time.sleep(pause)
    return all(taken)


def min_edge_pp() -> float:
    try:
        return max(0.0, float(os.environ.get("NBA_EDGE_NTFY_MIN_EDGE_PP", "0") or 0))
    except ValueError:
        return 0.0


def max_edge_pp() -> float:
    """NBA_EDGE_NTFY_MAX_EDGE_PP (default 10, 0 = no cap): an edge above this is shown as a big disagreement
    (⚠️), never as value (🔥). In the 2026-27 review, edges of 10+ points went 4-10: when the model and the
    bookmakers differ that much, the model has mostly been the one that is wrong."""
    try:
        return max(0.0, float(os.environ.get("NBA_EDGE_NTFY_MAX_EDGE_PP", "") or 10))
    except ValueError:
        return 10.0


def is_big_disagreement(edge_pp: float) -> bool:
    cap = max_edge_pp()
    return cap > 0 and edge_pp > cap


def _pinnacle_moneylines(game_ids, db_path=None) -> dict:
    """{game_id: (home_odds, away_odds)} from the latest stored Pinnacle moneyline (free OddsPapi feed), if any."""
    try:
        from nba_edge.markets.value import load_quotes as sharp_quotes
        q = sharp_quotes(db_path, game_ids)
    except Exception:  # noqa: BLE001 - Pinnacle prices are optional
        return {}
    if q is None or q.empty:
        return {}
    q = q[(q["market"] == "moneyline") & (q["bookmaker"] == "pinnacle")]
    if q.empty:
        return {}
    q = q.sort_values("quoted_at_utc").drop_duplicates("game_id", keep="last")
    return {r.game_id: (float(r.first_odds), float(r.second_odds)) for r in q.itertuples()}


def moneyline_edges(p, db_path=None) -> dict:
    """{prediction_id: {...}} from the latest complete pre-tipoff moneyline of each bookmaker.

    Model fields (for information only): "team", "side", "edge_pp", "odds", "ev", "books" for the side with the
    larger model edge. Rule fields (``markets.moneyline_rule``, the only thing that makes a moneyline bet):
    "is_value", "value_side", "value_team", "value_odds", "value_book", "value", "fair", "fair_source" - the best
    price compared with the market's fair price (Pinnacle's no-vig chance, else the median of 3+ bookmakers).
    Predictions without odds are absent."""
    from nba_edge.markets import moneyline_rule as ML
    from nba_edge.markets.ingest import load_quotes
    q = load_quotes(db_path)
    if q.empty:
        return {}
    q = q[(q["market_key"] == "moneyline") & (q["pre_tipoff"] == 1) & q["effective_game_id"].isin(p["game_id"])
          & q["selection"].isin(["home", "away"])]
    pin = _pinnacle_moneylines(list(p["game_id"]), db_path)
    out = {}
    for r in p.itertuples():
        g = q[q["effective_game_id"] == r.game_id]
        nv, price, books = {"home": [], "away": []}, {"home": [], "away": []}, {}
        for book, b in g.groupby("bookmaker"):
            for _, snap in b.sort_values("captured_at_utc", ascending=False).groupby("sid", sort=False):
                odds = snap.drop_duplicates("selection", keep="last").set_index("selection")["decimal_odds"]
                if {"home", "away"} <= set(odds.index) and (odds > 1).all():
                    h, a = 1 / float(odds["home"]), 1 / float(odds["away"])
                    for side, imp in (("home", h), ("away", a)):
                        nv[side].append(imp / (h + a))
                        price[side].append(float(odds[side]))
                    books[str(book)] = (float(odds["home"]), float(odds["away"]))
                    break
        if not nv["home"]:
            continue
        best = None
        for side in ("home", "away"):
            prob = float(r.home_win_prob) if side == "home" else 1 - float(r.home_win_prob)
            mid = median(nv[side])
            odds = max(price[side])
            cand = {"side": side, "team": r.home_team if side == "home" else r.away_team,
                    "edge_pp": (prob - mid) * 100, "odds": odds, "ev": prob * odds - 1, "books": len(nv[side])}
            if best is None or cand["edge_pp"] > best["edge_pp"]:
                best = cand
        rule = ML.assess(books, pin.get(r.game_id))
        best.update({"is_value": bool(rule and rule["is_value"]),
                     "value_side": rule["side"] if rule else None,
                     "value_team": (r.home_team if rule["side"] == "home" else r.away_team) if rule else None,
                     "value_odds": rule["odds"] if rule else None, "value_book": rule["bookmaker"] if rule else None,
                     "value": rule["value"] if rule else None, "fair": rule["fair"] if rule else None,
                     "fair_source": rule["fair_source"] if rule else None})
        out[r.prediction_id] = best
    return out


def spread_total_mode() -> str:
    """NBA_EDGE_NTFY_SPREAD_TOTAL: 'track' (default: shown, never flagged or counted as value), 'value' (flagged
    and counted like moneyline picks) or 'off'. Spread/total probabilities come from a normal approximation of the
    score interval and were overconfident in the first live weeks, hence the default."""
    raw = os.environ.get("NBA_EDGE_NTFY_SPREAD_TOTAL", "").strip().lower()
    return raw if raw in ("track", "value", "off") else "track"


def predictions_message(since_iso: str, db_path=None, game_date: str | None = None) -> tuple[str, str] | None:
    sql = ("SELECT prediction_id, game_id, game_date, tipoff_utc, home_team, away_team, home_win_prob, "
           "pred_total, total_lo, total_hi, model_version, pred_margin, pred_home_pts, pred_away_pts, confidence "
           "FROM predictions WHERE created_at >= ?")
    params: tuple = (since_iso,)
    if game_date:
        sql, params = sql + " AND game_date = ?", params + (game_date,)
    p = read_sql(sql + " ORDER BY tipoff_utc", params, path=db_path)
    if p.empty:
        return None
    picks: dict = {}
    try:
        from nba_edge.markets.lines import lines_vs_model, market_picks
        lv = lines_vs_model(db_path)
        if not lv.empty:
            picks = market_picks(lv[lv["prediction_id"].isin(p["prediction_id"])])
    except Exception:  # noqa: BLE001 - lines are optional context
        picks = {}
    try:
        edges = moneyline_edges(p, db_path)
    except Exception:  # noqa: BLE001 - odds are optional context
        edges = {}
    threshold = min_edge_pp()
    total, day = len(p), p["game_date"].iloc[0]
    from nba_edge.active_models import short_version
    try:  # the active TOTALS model's number per game, labelled with its version
        from nba_edge.active_models import active_totals
        at = active_totals(p, db_path)
        act = dict(zip(p["prediction_id"], zip(at["active_total"], at["active_total_model"], strict=True), strict=True))
    except Exception:  # noqa: BLE001 - fall back to the record's own total, still labelled
        act = dict(zip(p["prediction_id"], zip(p["pred_total"], p["model_version"], strict=True), strict=True))

    mode = spread_total_mode()

    def game_has_value(pid) -> bool:
        """Moneyline: only a price that passes the price rule. Spread/total (value mode): model edge as before."""
        if (edges.get(pid) or {}).get("is_value"):
            return True
        return mode == "value" and any(x["edge_pp"] >= threshold and not is_big_disagreement(x["edge_pp"])
                                       for x in (picks.get(pid) or {}).values())

    if threshold > 0:
        p = p[[game_has_value(pid) for pid in p["prediction_id"]]]
        if p.empty:
            what = "moneyline, spread or total" if mode == "value" else "moneyline"
            return (f"NBA picks · {_nice_day(day)}: no value bets",
                    f"{_n(total, 'game')} predicted, but no {what} price beats the bookmakers' fair odds "
                    "today.\n\n_Informational only - not betting advice._")
    hot = 3.0 if threshold <= 0 else threshold
    nice = _nice_day(day)
    blocks, ou_lines, n_value, n_big = [], [], 0, 0
    for r in p.itertuples():
        pick, prob = (r.home_team, r.home_win_prob) if r.home_win_prob >= 0.5 else (r.away_team, 1 - r.home_win_prob)
        rows = [f"**{game_name(r.away_team, r.home_team)}**"]
        if r.tipoff_utc:
            rows.append(starts(r.tipoff_utc))
        rows.append(f"👉 **{N.nba(pick)} to win** · {prob:.0%} likely")
        if pd.notna(r.pred_away_pts) and pd.notna(r.pred_home_pts):   # predicted score, home first like the game
            rows.append(f"Predicted score: {N.nick(r.home_team)} {r.pred_home_pts:.0f} – {r.pred_away_pts:.0f} "
                        f"{N.nick(r.away_team)}")
        a_total, a_model = act.get(r.prediction_id, (None, None))
        if a_total is not None and a_total == a_total:
            rows.append(f"Total points: about {a_total:.0f} (model {short_version(a_model)})")
        e = edges.get(r.prediction_id)
        if e is not None:
            big = is_big_disagreement(e["edge_pp"])
            n_big += big
            label = "⚠️ Big disagreement: " if big else "Model vs market: "
            rows.append(f"{label}{N.nick(e['team'])} to win at {e['odds']:.2f} · "
                        f"edge {e['edge_pp']:+.1f}% (EV {e['ev']:+.0%}) _(lean, not a bet)_")
            if e.get("is_value"):
                n_value += 1
                rows.append(f"🔥 Value price: {N.nba(e['value_team'])} to win at {e['value_odds']:.2f} "
                            f"({e['value_book']}) · fair odds {1 / e['fair']:.2f}, {e['value']:+.1%} above")
        for market in ("spread", "total") if mode != "off" else ():
            m = (picks.get(r.prediction_id) or {}).get(market)
            if m is None:
                continue
            if mode == "value":
                big = is_big_disagreement(m["edge_pp"])
                fire = m["edge_pp"] >= hot and not big
                n_value += fire
                n_big += big
                text = (f"**{N.nick(m['label'])}** at {m['odds']:.2f} · {m['prob']:.0%} likely, "
                        f"edge {m['edge_pp']:+.1f}%")
                prefix = "⚠️ " if big else ("🔥 " if fire else "")
            else:
                text, prefix = f"**{N.nick(m['label'])}** at {m['odds']:.2f} _(tracking only)_", ""
            if market == "spread":
                rows.append(f"{prefix}Spread: {text}")
            else:  # over/under picks get their own section below the games
                # the pick's own model and projection (the active TOTALS model, like the total above)
                mv = short_version(m.get("model_version") or r.model_version)
                proj = m.get("projection")
                model = (f" · model {mv} projects {proj:.0f}" if proj is not None and proj == proj
                         else f" (model {mv})")
                ou_lines.append(f"{prefix}{N.nick(r.home_team)} vs {N.nick(r.away_team)}: {text}{model}")
        blocks.append("  \n".join(rows))   # ntfy Markdown: two trailing spaces = line break inside a block
    if threshold > 0:
        title = f"NBA picks · {nice}: {_n(n_value, 'value bet')} in {len(p)} of {_n(total, 'game')}"
    else:
        title = f"NBA picks · {nice}: {_n(len(p), 'game')}"
    from nba_edge.markets.moneyline_rule import min_value
    foot = ("\n\n_🔥 Value price = a bookmaker's moneyline price beats the market's fair odds (Pinnacle, or the "
            f"middle of 3+ bookmakers, margin removed) by {min_value():.0%} or more; the model's chance alone is never a moneyline bet "
            "because those picks lost money. Edge = our chance minus the bookmakers'; EV = expected return per unit "
            "staked.")
    if mode == "value":
        foot += (f" Spread/total 🔥 = our chance beats the bookmakers' by at least {hot:g} percentage points.")
    body = "\n\n".join(blocks)
    tracked = mode == "track" and (ou_lines or "_(tracking only)_" in body)
    foot += (" Tracking only = shown to build a record, not rated yet." if tracked else "")
    if n_big:
        foot += (f" ⚠️ Big disagreement = our chance and the bookmakers' differ by more than {max_edge_pp():g} "
                 "points; so far the model has mostly been wrong in these games, so they are not marked as value.")
    foot += " Informational only - not betting advice._"
    if ou_lines:
        body += ("\n\n**🎯 Over / Under**" + (" _(tracking only)_" if mode == "track" else "") + "\n\n"
                 + "  \n".join(ou_lines))
    return title, body + foot


def game_name(away, home) -> str:
    """'Boston Celtics vs Miami Heat': full names, the home team first, as SportyBet lists it."""
    return N.home_first(f"{away} @ {home}")


def starts(tipoff) -> str:
    """'Wed 00:30 Ghana time'."""
    return f"{_ts_utc(tipoff).tz_convert(GH):%a %H:%M} Ghana time"


_FINAL = ("away_team", "home_team", "actual_away_pts", "actual_home_pts", "home_win_prob", "correct")


def _final_line(away, home, away_pts, home_pts, home_win_prob, correct) -> str:
    """'✅ Boston Celtics 104-98 Miami Heat · picked Celtics'."""
    return (f"{'✅' if correct else '❌'} {N.nba(home)} {home_pts:.0f}-{away_pts:.0f} {N.nba(away)} · "
            f"picked {N.nick(home if home_win_prob >= 0.5 else away)}")


def _n(k: int, word: str) -> str:
    """'1 game', '3 games'."""
    return f"{k} {word}" if k == 1 else f"{k} {word}s"


def _nice_day(day) -> str:
    """'2026-01-09' -> 'Fri Jan 9'."""
    d = pd.Timestamp(day)
    return f"{d:%a %b} {d.day}"


def results_message(db_path=None, today=None) -> tuple[str, str] | None:
    day = (today or datetime.now(ET).date()) - timedelta(days=1)
    p = read_sql("SELECT home_team, away_team, home_win_prob, actual_home_pts, actual_away_pts, correct "
                 "FROM predictions WHERE game_date = ? AND settled_at IS NOT NULL", (f"{day:%Y-%m-%d}",),
                 path=db_path)
    p = p.dropna(subset=["correct"])
    if p.empty:   # no NBA games that day: still report other leagues
        leagues = _league_result_lines(db_path, day)
        return (f"Results · {day:%a %b} {day.day}", leagues.replace("\n", "  \n")) if leagues else None
    hits = int(p["correct"].sum())
    body = "  \n".join(map(_final_line, *(p[c] for c in _FINAL)))
    ats = spread_total_record_line(db_path, f"{day:%Y-%m-%d}")
    if ats:
        body += "\n\n" + ats
    record = running_record_line(db_path)
    if record:
        body += "\n\n" + record
    leagues = _league_result_lines(db_path, day)
    if leagues:
        body += "\n\n" + leagues.replace("\n", "  \n")
    return f"NBA results · {day:%a %b} {day.day}: {hits} of {len(p)} picks right", body


def briefing_enabled() -> bool:
    """NBA_EDGE_NTFY_BRIEFING: the daily report is one morning briefing (default) or, with 'off', the
    NBA results message as before."""
    return os.environ.get("NBA_EDGE_NTFY_BRIEFING", "").strip().lower() not in ("off", "0", "false", "no")


def quiet_hours() -> tuple[int, int] | None:
    """NBA_EDGE_QUIET_HOURS: 'START-END' in whole US Eastern hours (default '23-8' = 11 PM to 8 AM). 'off' or '0'
    turns quiet hours off; anything unreadable falls back to the default."""
    raw = os.environ.get("NBA_EDGE_QUIET_HOURS", "").strip().lower()
    if raw in ("off", "0", "false", "no", "none"):
        return None
    try:
        start, end = (int(x) for x in raw.split("-"))
        if 0 <= start <= 23 and 0 <= end <= 23 and start != end:
            return start, end
    except ValueError:
        pass
    return 23, 8


def quiet_now(now=None) -> bool:
    """True inside quiet hours (start inclusive, end exclusive; the window may wrap past midnight). During quiet
    hours the pipeline skips alerts that would be stale by morning and holds the ones that stay useful."""
    window = quiet_hours()
    if window is None:
        return False
    hour = (_ts_utc(now) if now is not None else pd.Timestamp.now(tz="UTC")).tz_convert(ET).hour
    start, end = window
    return start <= hour < end if start < end else (hour >= start or hour < end)


def _ts_utc(x):
    t = pd.Timestamp(str(x).replace("Z", "+00:00"))
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _nba_today(db_path, now, today) -> list[dict]:
    """Today's upcoming NBA picks (US Eastern date): the earliest prediction per game - the scored record, the
    same rule as the app's spotlight - with the moneyline edge when it is on the pick."""
    p = read_sql("SELECT p.prediction_id, p.game_id, p.created_at, p.home_team, p.away_team, p.home_win_prob, "
                 "COALESCE(f.tipoff_utc, p.tipoff_utc) AS tip, f.status FROM predictions p "
                 "LEFT JOIN fixtures f ON f.game_id = p.game_id WHERE p.game_id IS NOT NULL "
                 "ORDER BY p.created_at, p.prediction_id", path=db_path)
    if p.empty:
        return []
    p = p.drop_duplicates("game_id").dropna(subset=["tip", "home_win_prob"])
    p["t"] = p["tip"].map(_ts_utc)
    p = p[(p["t"] > pd.Timestamp(now)) & (p["status"].fillna("scheduled") == "scheduled")
          & (p["t"].map(lambda t: t.tz_convert(ET).date()) == today)]
    if p.empty:
        return []
    try:
        edges = moneyline_edges(p, db_path)
    except Exception:  # noqa: BLE001 - odds are optional context
        edges = {}
    out = []
    for r in p.itertuples():
        home = r.home_win_prob >= 0.5
        pick = r.home_team if home else r.away_team
        e = edges.get(r.prediction_id)
        out.append({"sport": "🏀", "pick": f"{N.nba(pick)} to win",
                    "prob": float(r.home_win_prob if home else 1 - r.home_win_prob),
                    "game": game_name(r.away_team, r.home_team), "tip": starts(r.t),
                    "edge": e["edge_pp"] if e and e["team"] == pick else None})
    return out


def morning_message(db_path=None, now=None, best: int = 3) -> tuple[str, str] | None:
    """One morning message: how yesterday's picks did (NBA, the Goals top 10, other leagues), the running
    record, and today's most likely picks across NBA and soccer. None when there is nothing to say."""
    from datetime import UTC
    now = now or datetime.now(UTC)
    today = now.astimezone(ET).date()
    yday = today - timedelta(days=1)
    soccer = pd.DataFrame()
    try:
        from nba_edge.leagues import LEAGUES, daily, goals
        enabled = daily.enabled_leagues()
        if any(LEAGUES[lg].get("three_way") for lg in enabled):
            soccer = goals.screen(db_path=db_path)
    except Exception:  # noqa: BLE001 - soccer is optional context
        enabled = []

    # ---- yesterday
    past, nba_head = [], None
    p = read_sql("SELECT home_team, away_team, home_win_prob, actual_home_pts, actual_away_pts, correct "
                 "FROM predictions WHERE game_date = ? AND settled_at IS NOT NULL", (f"{yday:%Y-%m-%d}",),
                 path=db_path).dropna(subset=["correct"])
    if len(p):
        hits = int(p["correct"].sum())
        nba_head = f"{hits} of {len(p)}"
        past.append(f"🏀 **NBA: {hits} of {len(p)} picks right**  \n"
                    + "  \n".join(map(_final_line, *(p[c] for c in _FINAL))))
    if not soccer.empty:
        try:
            rec = goals.top_record(soccer, since=yday)
            rec = rec[rec["day"] == yday]
            if len(rec):
                k, h = int(rec["selections"].iloc[0]), int(rec["hits"].iloc[0])
                past.append(f"⚽ **Goals top picks: {h} of {k} came in** (we expected "
                            f"{float(rec['avg_estimate'].iloc[0]):.0%})")
        except Exception:  # noqa: BLE001
            pass
    try:
        from nba_edge.leagues import messages
        past += [x for lg in enabled if not LEAGUES[lg].get("three_way")
                 and (x := messages.results_line(lg, db_path, yday))]
    except Exception:  # noqa: BLE001
        pass

    # ---- today: the most likely picks across NBA and soccer
    cands = _nba_today(db_path, now, today)
    if not soccer.empty:
        try:
            for r in N.rows(goals.top_picks(soccer, [today], now=now)).to_dict(orient="records"):
                cands.append({"sport": "⚽", "pick": goals.PLAIN[r["best"]], "prob": float(r["best_prob"]),
                              "game": f"{r['home_name']} v {r['away_name']}",
                              "tip": starts(r["t"]), "edge": None})
        except Exception:  # noqa: BLE001
            pass
    top = sorted(cands, key=lambda c: -c["prob"])[:best]

    if not past and not top:
        return None
    blocks = []
    if past:
        blocks.append(f"**Yesterday ({yday:%a %b} {yday.day})**")
        blocks += past
        blocks += [x for x in (spread_total_record_line(db_path, f"{yday:%Y-%m-%d}") if len(p) else None,
                               running_record_line(db_path)) if x]
    if top:
        blocks.append("**Today's most likely pick**" if len(top) == 1 else f"**Today's {len(top)} most likely picks**")
        lines = []
        for i, c in enumerate(top, 1):
            fire = (f" · 🔥 edge {c['edge']:+.1f}%" if c["edge"] is not None and c["edge"] >= 3
                    and not is_big_disagreement(c["edge"]) else "")
            lines.append(f"{i}. {c['sport']} **{c['pick']}** · {c['prob']:.0%} likely{fire}  \n"
                         f"{c['game']} · {c['tip']}")
        blocks.append("\n\n".join(lines))
        blocks.append("_Full lists: the NBA picks and Goals messages, or the app._")
    blocks.append("_Likelihoods are estimates, not guarantees. Informational only - not betting advice._")
    title = f"Morning briefing · {today:%a %b} {today.day}"
    if nba_head:
        title += f": NBA {nba_head} right yesterday"
    return title, "\n\n".join(blocks)


def _league_result_lines(db_path=None, day=None) -> str:
    try:
        from nba_edge.leagues import LEAGUES, daily, goals, messages
        enabled = daily.enabled_leagues()
        lines = [x for lg in enabled if not LEAGUES[lg].get("three_way")
                 and (x := messages.results_line(lg, db_path, day))]
        if any(LEAGUES[lg].get("three_way") for lg in enabled):   # soccer: one goals-screener line, not 28
            soccer = goals.results_line(db_path=db_path, day=day)
            if soccer:
                lines.append(soccer)
        return "\n".join(lines)
    except Exception:  # noqa: BLE001 - context only
        return ""


def spread_total_record_line(db_path=None, game_date: str | None = None) -> str | None:
    """Record of the spread and total picks (the side the model favours vs the market, at the line it was
    priced at) for one game date; pushes are not counted."""
    try:
        from nba_edge.markets.lines import lines_vs_model, market_picks
        lv = lines_vs_model(db_path)
        if lv.empty:
            return None
        lv = lv[lv["game_date"] == game_date] if game_date else lv
        picks = market_picks(lv)
    except Exception:  # noqa: BLE001 - context only
        return None
    parts = []
    for market, label in (("spread", "Spread picks"), ("total", "Over/under picks")):
        graded = [m for g in picks.values() if (m := g.get(market)) and m["result"] not in (None, "push")]
        if graded:
            w = sum(m["result"] == m["side"] for m in graded)
            parts.append(f"{label} {w}-{len(graded) - w}")
    return ("_Tracking: " + " · ".join(parts) + "._") if parts else None


def running_record_line(db_path=None) -> str | None:
    """All-time simulated moneyline record of the model's picks (flat 1 unit at the best decision-time price)
    and closing-line value. None when there is nothing to report or the computation fails."""
    try:
        from nba_edge.markets.bankroll import run
        s = run(db_path)["summary"]
    except Exception:  # noqa: BLE001 - context only; never block the results message
        return None
    parts = []
    if s["placed"]:
        parts.append(f"{s['wins']} won, {s['losses']} lost · {s['profit']:+.2f} units (ROI {s['roi_pct']:+.1f}%)")
    if s["clv_bets"]:
        beat = round(s["beat_close_rate"] * s["clv_bets"])
        parts.append(f"beat the closing price {beat} of {s['clv_bets']} times (avg {s['avg_clv_price_pct']:+.2f}%)")
    return ("📈 **Moneyline so far** (1 unit per pick): " + " · ".join(parts)) if parts else None


def failure_message(job: str, codes: dict, error: str | None = None) -> tuple[str, str]:
    detail = error or ", ".join(f"{k}: exit {v}" for k, v in codes.items())
    run = os.environ.get("GITHUB_SERVER_URL", "") + "/" + os.environ.get("GITHUB_REPOSITORY", "") + \
        "/actions/runs/" + os.environ.get("GITHUB_RUN_ID", "") if os.environ.get("GITHUB_RUN_ID") else ""
    return f"NBA EDGE: {job} job failed", detail + (f"\n\n{run}" if run else "")


def weekly_message(db_path=None, today=None) -> tuple[str, str] | None:
    """Summary of the previous Monday-Sunday (US Eastern game dates): straight-up record, simulated moneyline
    record with closing-line value (flat stakes, model picks, best decision-time price), totals lean record,
    the most confident hit and miss, and the all-time moneyline line. None when nothing settled that week."""
    today = today or datetime.now(ET).date()
    start = today - timedelta(days=today.weekday() + 7)
    end = start + timedelta(days=6)
    lo, hi = f"{start:%Y-%m-%d}", f"{end:%Y-%m-%d}"
    p = read_sql("SELECT prediction_id, game_id, created_at, home_team, away_team, home_win_prob, actual_home_pts, "
                 "actual_away_pts, correct FROM predictions WHERE game_date BETWEEN ? AND ? AND settled_at IS NOT NULL",
                 (lo, hi), path=db_path).dropna(subset=["correct"])
    if p.empty:
        return None
    # one pick per game: the earliest prediction
    key = p["game_id"].fillna("manual-" + p["prediction_id"].astype(str))
    p = p.assign(_k=key).sort_values(["created_at", "prediction_id"]).drop_duplicates("_k")
    hits = int(p["correct"].sum())
    out = [f"✅ **Winners picked:** {hits} of {len(p)} ({hits / len(p):.0%})"]
    try:
        from nba_edge.markets.bankroll import run, summarize
        r = run(db_path)
        b, sim = r["bets"], r["simulation"]
        b = b[(b["game_date"] >= lo) & (b["game_date"] <= hi)]
        sim = sim[(sim["game_date"] >= lo) & (sim["game_date"] <= hi)] if len(sim) else sim
        s = summarize(b, sim)
        if s["placed"]:
            out.append(f"💰 **Moneyline, 1 unit per pick:** {s['wins']} won, {s['losses']} lost · "
                       f"{s['profit']:+.2f} units (ROI {s['roi_pct']:+.1f}%)")
        if s["clv_bets"]:
            beat = round(s["beat_close_rate"] * s["clv_bets"])
            out.append(f"📉 **Beat the closing price:** {beat} of {s['clv_bets']} picks "
                       f"(avg {s['avg_clv_price_pct']:+.2f}%)")
    except Exception:  # noqa: BLE001, S110 - market context is optional
        pass
    try:
        from nba_edge.markets.lines import lines_vs_model
        lv = lines_vs_model(db_path)
        if not lv.empty:
            t = lv[(lv["market"] == "total") & (lv["game_date"] >= lo) & (lv["game_date"] <= hi)]
            t = t.dropna(subset=["lean_correct"]).drop_duplicates("prediction_id")
            if len(t):
                th = int(t["lean_correct"].sum())
                out.append(f"🎯 **Over/under leans:** {th} right, {len(t) - th} wrong")
    except Exception:  # noqa: BLE001, S110 - totals are optional
        pass
    conf = p.assign(conf=(p["home_win_prob"] - 0.5).abs() + 0.5,
                    pick=lambda d: d["home_team"].where(d["home_win_prob"] >= 0.5, d["away_team"]).map(N.nba),
                    game=lambda d: d["home_team"].map(N.nba) + d["actual_home_pts"].map(" {:.0f}-".format)
                    + d["actual_away_pts"].map("{:.0f} ".format) + d["away_team"].map(N.nba))
    best = conf[conf["correct"] == 1].sort_values("conf").tail(1)
    worst = conf[conf["correct"] == 0].sort_values("conf").tail(1)
    for label, d in (("⭐ Best call", best), ("💥 Worst miss", worst)):
        if len(d):
            x = d.iloc[0]
            out.append(f"**{label}:** {x['pick']} at {x['conf']:.0%} · {x['game']}")
    body = "  \n".join(out)
    record = running_record_line(db_path)
    if record:
        body += "\n\n" + record
    return f"NBA week {start:%b} {start.day} – {end:%b} {end.day}: {hits} of {len(p)} picks right", body


def pregame_threshold_pp() -> float:
    raw = os.environ.get("NBA_EDGE_NTFY_PREGAME_PP", "").strip()  # the workflow passes "" when unset
    try:
        return max(0.0, float(raw)) if raw else 3.0
    except ValueError:
        return 3.0


def pregame_message(since_iso: str, db_path=None) -> tuple[str, str] | None:
    """Pregame re-checks made since ``since_iso`` whose win probability for the original pick moved at least
    NBA_EDGE_NTFY_PREGAME_PP (default 3) points, or whose pick flipped. 0 turns the message off."""
    from nba_edge.pregame import lineup_changes, load_updates
    limit = pregame_threshold_pp()
    if limit <= 0:
        return None
    u = load_updates(db_path, since_iso)
    lines = []
    for _, r in u.iterrows():
        home_pick = r["orig_home_win_prob"] >= 0.5
        home, away = N.nba(r["home_team"]), N.nba(r["away_team"])
        team, other = (home, away) if home_pick else (away, home)
        before = r["orig_home_win_prob"] if home_pick else 1 - r["orig_home_win_prob"]
        after = r["home_win_prob"] if home_pick else 1 - r["home_win_prob"]
        flipped = after < 0.5
        move = (after - before) * 100
        if abs(move) < limit and not flipped:
            continue
        rows = [f"{'🔄' if flipped else '⚠️'} **{home} vs {away}**"]
        if r["tipoff_utc"]:
            rows.append(starts(r["tipoff_utc"]))
        change = f"{team} to win: {before:.0%} → {after:.0%} ({move:+.0f} points)"
        rows.append(f"Pick changes to **{other}**. {change}" if flipped else f"{change}, still the pick")
        ch = lineup_changes(r)
        for key, label in (("out", "Now out"), ("back", "Back")):
            named = [f"{n} ({N.nick(r[f'{s}_team'])})" for s in ("home", "away")
                     for n in ch[key][s]]
            if named:
                rows.append(f"{label}: " + ", ".join(named))
        from nba_edge.active_models import short_version
        mv = short_version(r.get("model_version"))
        rows.append(f"Home margin {r['orig_margin']:+.1f} → {r['pred_margin']:+.1f} · total points (model {mv}) "
                    f"{r['orig_total']:.0f} → {r['pred_total']:.0f}")
        lines.append("  \n".join(rows))
    if not lines:
        return None
    return (f"NBA pre-game update: {_n(len(lines), 'game')} changed",
            "\n\n".join(lines) + "\n\n_Re-checked with the latest injury report. The original pick stays the "
            "scored record. Informational only - not betting advice._")
