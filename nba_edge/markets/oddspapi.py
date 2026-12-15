"""Pinnacle closing lines from OddsPapi's FREE plan (api.oddspapi.io, v4) - the benchmark for closing-line value.

Why: every bookmaker in the database is a "soft" book, so CLV measured against them mostly measures their margin.
Pinnacle's closing price is the standard estimate of the fair price. OddsPapi's free plan includes Pinnacle and
its historical endpoint for finished games does not use the monthly request quota.

Facts from OddsPapi's own documentation (read 15 Dec 2026); ``python -m nba_edge.markets.oddspapi check`` prints a
sample so they can be confirmed against the first real response:

* key: ``apiKey`` query parameter. Set ``NBA_EDGE_ODDSPAPI_KEY`` (a GitHub secret). No key -> nothing runs.
* ``/v4/fixtures?tournamentId=132`` (NBA; basketball is sportId 11): one request of the quota (free: 250 a month).
* ``/v4/markets``: market and outcome ids with names and the line (``handicap``); one market id per line.
* ``/v4/historical-odds?fixtureId=..&bookmakers=..``: finished fixtures, no quota, at least 5 s between calls,
  at most 3 bookmakers. Nesting: bookmakers[slug].markets[marketId].outcomes[outcomeId].players["0"] = [entries],
  each entry {createdAt, price, active, limit, ...}.
* Pinnacle's slug on self-serve plans is ``pinnacle+30`` (30 s delay; irrelevant for closing prices).

Closing price = the last ACTIVE price before the game started (the earlier of the scheduled and recorded start,
so in-play prices never count). Home/away come from matching team names to our own fixture, never from the
order OddsPapi lists the teams in. The spread line is assumed to belong to the first-listed team (OddsPapi's
"participant1"); ``check`` compares it with the soft books' line so a flipped sign shows up at once.

A daily refresh costs about one request (the fixtures list), so the free quota is never at risk.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from nba_edge.db import get_connection, init_db, read_sql
from nba_edge.teams import tricode_for

BASE_URL = "https://api.oddspapi.io/v4"
SPORT_ID = 11
ET = ZoneInfo("America/New_York")
MARKETS_CACHE_KEY = "oddspapi_markets_v1"
MARKETS_CACHE_DAYS = 30
MATCH_TOLERANCE = timedelta(hours=6)
MIN_GAP_SECONDS = {"historical-odds": 5.5}
DEFAULT_GAP_SECONDS = 0.6


class OddsPapiError(RuntimeError):
    """OddsPapi could not be reached or answered with an error."""


def api_key() -> str | None:
    k = os.environ.get("NBA_EDGE_ODDSPAPI_KEY", "").strip()
    return k or None


def tournament_id() -> int:
    return int(os.environ.get("NBA_EDGE_ODDSPAPI_TOURNAMENT", "132"))


def bookmakers() -> list[str]:
    """Pinnacle slugs to ask for, best first (NBA_EDGE_ODDSPAPI_BOOKMAKERS, comma list; at most 3)."""
    raw = os.environ.get("NBA_EDGE_ODDSPAPI_BOOKMAKERS", "pinnacle,pinnacle+30")
    return [b.strip() for b in raw.split(",") if b.strip()][:3]


def book_family(slug: str) -> str:
    """'pinnacle+30' -> 'pinnacle': several slugs of one bookmaker count as one."""
    return str(slug).split("+")[0]


def value_books() -> list[str]:
    """Bookmakers for today's prices (NBA_EDGE_VALUE_BOOKS): Pinnacle first, then the books you bet with."""
    raw = os.environ.get("NBA_EDGE_VALUE_BOOKS", "pinnacle,sportybet,betway")
    books = [b.strip() for b in raw.split(",") if b.strip()]
    return books if any(book_family(b) == "pinnacle" for b in books) else ["pinnacle"] + books


def monthly_budget() -> int:
    """Quota requests the app may spend a month (NBA_EDGE_ODDSPAPI_MONTHLY_BUDGET; the free plan has 250)."""
    try:
        return max(0, int(os.environ.get("NBA_EDGE_ODDSPAPI_MONTHLY_BUDGET", "235")))
    except ValueError:
        return 235


def _quota_key(now: datetime) -> str:
    return f"oddspapi_quota_{now.astimezone(UTC):%Y-%m}"


def quota_used(db_path: Path | None, now: datetime) -> int:
    df = read_sql("SELECT value FROM schema_meta WHERE key = ?", (_quota_key(now),), path=db_path)
    try:
        return int(df["value"].iloc[0]) if not df.empty else 0
    except (TypeError, ValueError):
        return 0


def _add_quota(db_path: Path | None, now: datetime, n: int) -> None:
    if n <= 0:
        return
    total = quota_used(db_path, now) + n
    with get_connection(db_path) as conn:
        conn.execute("INSERT OR REPLACE INTO schema_meta(key, value) VALUES (?, ?)", (_quota_key(now), str(total)))


def _now() -> datetime:
    return datetime.now(UTC)


def _iso(t: datetime) -> str:
    return t.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ts(x) -> datetime | None:
    if x in (None, ""):
        return None
    try:
        t = datetime.fromisoformat(str(x).replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=UTC)


# ---------------------------------------------------------------- HTTP client

class OddsPapiClient:
    """Thin v4 client. ``session`` and ``sleep`` are injectable (tests); errors never contain the key."""

    def __init__(self, key: str | None = None, session=None, sleep=time.sleep, timeout: int = 30):
        self.key = key or api_key()
        if not self.key:
            raise OddsPapiError("no OddsPapi key: set NBA_EDGE_ODDSPAPI_KEY")
        self.session = session or requests.Session()
        self.sleep = sleep
        self.timeout = timeout
        self._last: dict[str, float] = {}
        self.quota_requests = 0            # calls that count toward the monthly quota

    def _redact(self, text: str) -> str:
        return str(text).replace(self.key, "***")

    def get(self, endpoint: str, **params):
        gap = MIN_GAP_SECONDS.get(endpoint, DEFAULT_GAP_SECONDS)
        last = self._last.get(endpoint)
        if last is not None:
            wait = gap - (time.monotonic() - last)
            if wait > 0:
                self.sleep(wait)
        params = {k: v for k, v in params.items() if v is not None}
        for attempt in range(4):
            self._last[endpoint] = time.monotonic()
            try:
                r = self.session.get(f"{BASE_URL}/{endpoint}", params={**params, "apiKey": self.key},
                                     timeout=self.timeout, headers={"User-Agent": "nba-edge-ai/0.3"})
            except Exception as exc:  # noqa: BLE001 - network errors carry the URL (and key): report the type only
                raise OddsPapiError(f"{endpoint}: request failed ({type(exc).__name__})") from None
            if endpoint != "historical-odds":
                self.quota_requests += 1
            if r.status_code == 429 and attempt < 3:
                try:
                    retry_ms = float((r.json().get("error") or {}).get("retryMs", 2000))
                except Exception:  # noqa: BLE001
                    retry_ms = 2000.0
                self.sleep(min(retry_ms, 60000) / 1000 + 0.5)
                continue
            if r.status_code == 404:
                return None
            if r.status_code >= 400:
                body = self._redact((r.text or "")[:200])
                raise OddsPapiError(f"{endpoint}: HTTP {r.status_code} {body}")
            try:
                return r.json()
            except ValueError:
                raise OddsPapiError(f"{endpoint}: response was not JSON") from None
        raise OddsPapiError(f"{endpoint}: still rate-limited after retries")

    def fixtures(self, start: datetime, end: datetime, status: int | None = 2) -> list[dict]:
        data = self.get("fixtures", tournamentId=tournament_id(), statusId=status,
                        **{"from": _iso(start), "to": _iso(end)})
        return data if isinstance(data, list) else []

    def markets(self) -> list[dict]:
        data = self.get("markets")
        return [m for m in (data or []) if isinstance(m, dict) and m.get("sportId") in (SPORT_ID, None)]

    def odds(self, fixture_id: str, books: list[str]) -> dict | None:
        """Current pre-game prices of one fixture (one quota request)."""
        return self.get("odds", fixtureId=fixture_id, bookmakers=",".join(books))

    def historical(self, fixture_id: str, books: list[str] | None = None) -> dict | None:
        books = books or bookmakers()
        try:
            return self.get("historical-odds", fixtureId=fixture_id, bookmakers=",".join(books))
        except OddsPapiError as exc:
            if " HTTP 400" not in str(exc) or len(books) == 1:
                raise
        for b in books:              # one slug was not accepted: ask for each on its own
            try:
                data = self.get("historical-odds", fixtureId=fixture_id, bookmakers=b)
            except OddsPapiError:
                continue
            if data:
                return data
        return None


# ---------------------------------------------------------------- markets: which ids are full-game ML / spread / total

_SKIP_WORDS = ("quarter", "half", "1st", "2nd", "3rd", "4th", "period", "team total", "home total", "away total",
               "odd", "even", "race", "margin", "excl", "regular time", "regulation", "3-way", "3 way", "double chance",
               "draw no bet", "player", "point by point")


def _market_kind(m: dict) -> str | None:
    name = str(m.get("marketName") or "").lower()
    mtype = str(m.get("marketType") or "").lower().replace("_", " ")
    period = str(m.get("period") or "").lower()
    if m.get("playerProp"):
        return None
    if period not in ("", "fulltime", "full time", "ft", "match", "result", "fulltime incl ot", "game"):
        return None
    if any(w in name for w in _SKIP_WORDS) or "1x2" in mtype:
        return None
    if "handicap" in name or "spread" in name or mtype in ("handicap", "asian handicap", "spread", "ah"):
        return "spread"
    if ("over under" in name or "over/under" in name or "total" in name
            or mtype in ("overunder", "over under", "totals", "total", "ou")):
        return "total"
    if "winner" in name or "moneyline" in name or "money line" in name or mtype in ("12", "moneyline", "winner"):
        return "moneyline"
    return None


def _outcome_label(kind: str, outcome_name) -> str | None:
    n = str(outcome_name or "").strip().lower()
    if kind == "total":
        return {"over": "over", "o": "over", "under": "under", "u": "under"}.get(n)
    return {"1": "p1", "home": "p1", "2": "p2", "away": "p2"}.get(n)


def classify_markets(markets: list[dict]) -> dict[int, dict]:
    """marketId -> {"market", "line", "outcomes": {outcomeId: label}} for full-game markets incl. overtime.
    Labels: p1 / p2 (first / second listed team) or over / under. Markets that do not fit are left out."""
    out: dict[int, dict] = {}
    for m in markets:
        if m.get("sportId") not in (SPORT_ID, None):
            continue
        kind = _market_kind(m)
        outcomes = m.get("outcomes") or []
        if kind is None or len(outcomes) != 2:
            continue
        labels = {}
        for o in outcomes:
            lab = _outcome_label(kind, o.get("outcomeName"))
            if lab is None or "outcomeId" not in o:
                break
            labels[int(o["outcomeId"])] = lab
        if len(set(labels.values())) != 2:
            continue
        line = m.get("handicap")
        try:
            line = None if kind == "moneyline" else float(line)
        except (TypeError, ValueError):
            continue
        out[int(m["marketId"])] = {"market": kind, "line": line, "outcomes": labels}
    return out


def load_markets(client: OddsPapiClient | None, db_path: Path | None = None, now: datetime | None = None) -> dict:
    """Classified markets, cached in schema_meta for 30 days (the markets list costs one quota request)."""
    now = now or _now()
    row = read_sql("SELECT value FROM schema_meta WHERE key = ?", (MARKETS_CACHE_KEY,), path=db_path)
    if not row.empty:
        cached = json.loads(row.iloc[0]["value"])
        fetched = _ts(cached.get("fetched_at"))
        if fetched and now - fetched < timedelta(days=MARKETS_CACHE_DAYS) and cached.get("markets"):
            return {int(k): {**v, "outcomes": {int(a): b for a, b in v["outcomes"].items()}}
                    for k, v in cached["markets"].items()}
    if client is None:
        raise OddsPapiError("no cached OddsPapi markets and no client to fetch them")
    classified = classify_markets(client.markets())
    if not classified:
        raise OddsPapiError("OddsPapi's markets list had no full-game basketball moneyline/spread/total market")
    with get_connection(db_path) as conn:
        conn.execute("INSERT OR REPLACE INTO schema_meta(key, value) VALUES (?, ?)",
                     (MARKETS_CACHE_KEY, json.dumps({"fetched_at": _iso(now), "markets": classified})))
    return classified


# ---------------------------------------------------------------- closing prices

def _entries(outcome: dict) -> list[dict]:
    players = outcome.get("players") or {}
    rows = players.get("0") if isinstance(players, dict) else None
    if rows is None and isinstance(players, dict) and len(players) == 1:
        rows = next(iter(players.values()))
    if isinstance(rows, dict):
        rows = [rows]
    return [r for r in (rows or []) if isinstance(r, dict)]


def closing_prices(hist: dict, cutoff: datetime, classified: dict[int, dict]) -> list[dict]:
    """Last active pre-game price of every classified outcome, per bookmaker slug."""
    rows = []
    books = (hist or {}).get("bookmakers") or (hist or {}).get("bookmakerOdds") or {}
    for slug, book in books.items():
        for mid, market in ((book or {}).get("markets") or {}).items():
            try:
                info = classified.get(int(mid))
            except (TypeError, ValueError):
                info = None
            if not info:
                continue
            for oid, outcome in ((market or {}).get("outcomes") or {}).items():
                try:
                    label = info["outcomes"].get(int(oid))
                except (TypeError, ValueError):
                    label = None
                if label is None:
                    continue
                best = None
                for e in _entries(outcome or {}):
                    t, price = _ts(e.get("createdAt")), e.get("price")
                    if t is None or t >= cutoff or e.get("active") is False:
                        continue
                    try:
                        price = float(price)
                    except (TypeError, ValueError):
                        continue
                    if price <= 1.0:
                        continue
                    if best is None or t > best[0]:
                        best = (t, price)
                if best:
                    rows.append({"bookmaker": slug, "market_id": int(mid), "market": info["market"],
                                 "line": info["line"], "label": label, "price": best[1], "at": best[0]})
    return rows


def pair_sides(rows: list[dict], p1_is_home: bool) -> list[dict]:
    """Two-sided closing prices in the ledger's order (home/away, over/under). Spread lines become HOME lines."""
    by: dict[tuple, dict] = {}
    for r in rows:
        by.setdefault((r["bookmaker"], r["market_id"]), {"r": r})[r["label"]] = r
    out = []
    for (book, _), d in by.items():
        r = d["r"]
        if r["market"] == "total":
            if "over" not in d or "under" not in d:
                continue
            first, second, line = d["over"], d["under"], r["line"]
        else:
            if "p1" not in d or "p2" not in d:
                continue
            home, away = (d["p1"], d["p2"]) if p1_is_home else (d["p2"], d["p1"])
            first, second = home, away
            line = None if r["market"] == "moneyline" else (r["line"] if p1_is_home else -r["line"])
        out.append({"bookmaker": book, "market": r["market"], "line": line,
                    "first_odds": first["price"], "second_odds": second["price"],
                    "closing_at": max(first["at"], second["at"])})
    # several slugs for one book (pinnacle and pinnacle+30): keep the first configured that has the price
    pref = {b: i for i, b in enumerate(bookmakers())}
    best: dict[tuple, dict] = {}
    for o in sorted(out, key=lambda o: pref.get(o["bookmaker"], 99)):
        best.setdefault((book_family(o["bookmaker"]), o["market"], o["line"]), o)
    return list(best.values())


# ---------------------------------------------------------------- our games and matching

def our_games(db_path: Path | None, start: date, end: date) -> pd.DataFrame:
    """game_id, game_date, tipoff_utc (may be empty), home, away: fixtures first, then imported game logs."""
    fx = read_sql("""SELECT game_id, game_date, tipoff_utc, home_team home, away_team away FROM fixtures
                     WHERE game_date BETWEEN ? AND ? AND status != 'cancelled'""",
                  (start.isoformat(), end.isoformat()), path=db_path)
    tg = read_sql("""SELECT h.game_id, h.game_date, NULL tipoff_utc, h.team_abbreviation home,
                            a.team_abbreviation away
                     FROM team_games h JOIN team_games a ON a.game_id = h.game_id AND a.team_id != h.team_id
                     WHERE h.is_home = 1 AND h.game_date BETWEEN ? AND ?""",
                  (start.isoformat(), end.isoformat()), path=db_path)
    tg = tg[~tg["game_id"].isin(set(fx["game_id"]))]
    return pd.concat([fx, tg], ignore_index=True)


def match_fixture(f: dict, games: pd.DataFrame) -> tuple[str, bool] | None:
    """(game_id, participant1_is_home) for an OddsPapi fixture, or None when no single game fits."""
    t1 = tricode_for(f.get("participant1Name"), f.get("participant1Abbr"))
    t2 = tricode_for(f.get("participant2Name"), f.get("participant2Abbr"))
    start = _ts(f.get("startTime"))
    if not t1 or not t2 or start is None or games.empty:
        return None
    cand = games[((games["home"] == t1) & (games["away"] == t2)) | ((games["home"] == t2) & (games["away"] == t1))]
    hits = []
    for g in cand.itertuples():
        tip = _ts(g.tipoff_utc)
        if tip is not None:
            ok = abs(tip - start) <= MATCH_TOLERANCE
        else:                                           # game logs carry only the US Eastern date
            ok = abs((date.fromisoformat(str(g.game_date)[:10]) - start.astimezone(ET).date()).days) <= 1
        if ok:
            hits.append(g)
    if len(hits) != 1:
        return None
    return hits[0].game_id, hits[0].home == t1


def _cutoff(f: dict) -> datetime | None:
    times = [t for t in (_ts(f.get("startTime")), _ts(f.get("trueStartTime"))) if t is not None]
    return min(times) if times else None


# ---------------------------------------------------------------- refresh / backfill

def _logged(db_path) -> set[str]:
    return set(read_sql("SELECT external_fixture_id FROM sharp_fetch_log WHERE status IN ('ok','no_prices','unmatched')",
                        path=db_path)["external_fixture_id"])


def _log(conn, fixture_id, game_id, status, detail, now):
    conn.execute("INSERT OR REPLACE INTO sharp_fetch_log VALUES (?,?,?,?,?)",
                 (fixture_id, game_id, status, (detail or "")[:300], _iso(now)))


def store_fixture(client: OddsPapiClient, f: dict, games: pd.DataFrame, classified: dict, db_path=None,
                  now: datetime | None = None) -> str:
    """Fetch one finished fixture's Pinnacle history and store its closing prices. Returns the log status."""
    now = now or _now()
    fid = str(f.get("fixtureId"))
    m = match_fixture(f, games)
    with get_connection(db_path) as conn:
        if m is None:
            _log(conn, fid, None, "unmatched", f"{f.get('participant1Name')} v {f.get('participant2Name')} "
                                                f"{f.get('startTime')}", now)
            return "unmatched"
    game_id, p1_home = m
    cutoff = _cutoff(f)
    try:
        hist = client.historical(fid)
    except OddsPapiError as exc:
        with get_connection(db_path) as conn:
            _log(conn, fid, game_id, "error", str(exc), now)
        return "error"
    sides = pair_sides(closing_prices(hist or {}, cutoff, classified), p1_home) if cutoff else []
    with get_connection(db_path) as conn:
        for s in sides:
            conn.execute("""INSERT OR REPLACE INTO sharp_closes(game_id, source, bookmaker, market, line, line_key,
                                first_odds, second_odds, closing_at_utc, cutoff_utc, external_fixture_id,
                                fetched_at_utc) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                         (game_id, "oddspapi", s["bookmaker"], s["market"], s["line"],
                          "" if s["line"] is None else f"{s['line']:g}", s["first_odds"], s["second_odds"],
                          _iso(s["closing_at"]), _iso(cutoff), fid, _iso(now)))
        _log(conn, fid, game_id, "ok" if sides else "no_prices",
             f"{len(sides)} two-sided closing prices", now)
    return "ok" if sides else "no_prices"


def refresh(db_path: Path | None = None, days: int = 3, client: OddsPapiClient | None = None,
            now: datetime | None = None, start: datetime | None = None, chunk_days: int = 30) -> dict:
    """Closing lines for NBA games finished in the last ``days`` days (or since ``start``). Without a key
    (and no injected client) it does nothing. Fixtures already stored are skipped."""
    if client is None and not api_key():
        return {"skipped": "no NBA_EDGE_ODDSPAPI_KEY"}
    init_db(db_path)
    now = now or _now()
    client = client or OddsPapiClient()
    start = start or now - timedelta(days=days)
    classified = load_markets(client, db_path, now)
    done = _logged(db_path)
    counts = {"fixtures": 0, "ok": 0, "no_prices": 0, "unmatched": 0, "error": 0, "already": 0}
    t = start
    while t < now:
        t_end = min(t + timedelta(days=chunk_days), now)
        fixtures = client.fixtures(t, t_end, status=2)
        games = our_games(db_path, (t - timedelta(days=2)).astimezone(ET).date(),
                          (t_end + timedelta(days=2)).astimezone(ET).date())
        for f in fixtures:
            if f.get("tournamentId") not in (None, tournament_id()):
                continue
            counts["fixtures"] += 1
            if str(f.get("fixtureId")) in done:
                counts["already"] += 1
                continue
            counts[store_fixture(client, f, games, classified, db_path, now)] += 1
        t = t_end
    counts["quota_requests"] = client.quota_requests
    _add_quota(db_path, now, client.quota_requests)
    return counts


# ---------------------------------------------------------------- today's prices (value finder)

def _as_history(odds: dict) -> dict:
    """/odds answers carry one current price per outcome; shape it like /historical-odds for closing_prices."""
    books = {}
    for slug, book in ((odds or {}).get("bookmakerOdds") or {}).items():
        if not isinstance(book, dict) or book.get("suspended") or book.get("bookmakerIsActive") is False:
            continue
        markets = {}
        for mid, market in (book.get("markets") or {}).items():
            if not isinstance(market, dict) or market.get("marketActive") is False:
                continue
            outcomes = {}
            for oid, outcome in (market.get("outcomes") or {}).items():
                entries = []
                for e in _entries(outcome or {}):
                    at = (e.get("changedAt") or e.get("bookmakerChangedAt") or (odds or {}).get("updatedAt")
                          or _iso(_now()))
                    entries.append({"createdAt": at, "price": e.get("price"), "active": e.get("active")})
                outcomes[oid] = {"players": {"0": entries}}
            markets[mid] = {"outcomes": outcomes}
        books[slug] = {"markets": markets}
    return {"bookmakers": books}


def pregame(db_path: Path | None = None, hours: int = 30, client: OddsPapiClient | None = None,
            now: datetime | None = None, refresh_hours: float = 20.0) -> dict:
    """Today's prices from Pinnacle and your bookmakers for NBA games starting in the next ``hours`` hours.

    One quota request for the fixtures list and one per game, at most once per game every ``refresh_hours``,
    and never past the monthly budget (a request a day is kept back for the closing-line refresh)."""
    if client is None and not api_key():
        return {"skipped": "no NBA_EDGE_ODDSPAPI_KEY"}
    init_db(db_path)
    now = now or _now()
    client = client or OddsPapiClient()
    counts = {"fixtures": 0, "stored": 0, "no_prices": 0, "unmatched": 0, "error": 0, "fresh": 0, "budget": 0}
    used = quota_used(db_path, now)
    nxt = (now.astimezone(UTC).replace(day=1) + timedelta(days=32)).replace(day=1)
    reserve = (nxt.date() - now.astimezone(UTC).date()).days        # one a day for the closing-line refresh
    allowed = monthly_budget() - used - reserve
    if allowed < 2:
        return {**counts, "budget": 1, "quota_used": used}
    classified = load_markets(client, db_path, now)
    fixtures = client.fixtures(now - timedelta(hours=1), now + timedelta(hours=hours), status=None)
    games = our_games(db_path, (now - timedelta(days=1)).astimezone(ET).date(),
                      (now + timedelta(hours=hours) + timedelta(days=1)).astimezone(ET).date())
    fresh_since = _iso(now - timedelta(hours=refresh_hours))
    recent = set(read_sql("SELECT DISTINCT game_id FROM sharp_quotes WHERE fetched_at_utc >= ?", (fresh_since,),
                          path=db_path)["game_id"])
    books = value_books()
    for f in sorted(fixtures, key=lambda f: str(f.get("startTime"))):
        start = _ts(f.get("startTime"))
        if f.get("tournamentId") not in (None, tournament_id()) or start is None or start <= now:
            continue
        counts["fixtures"] += 1
        m = match_fixture(f, games)
        if m is None:
            counts["unmatched"] += 1
            continue
        game_id, p1_home = m
        if game_id in recent:
            counts["fresh"] += 1
            continue
        if client.quota_requests >= allowed:
            counts["budget"] += 1
            continue
        try:
            odds = client.odds(str(f.get("fixtureId")), books)
        except OddsPapiError:
            counts["error"] += 1
            continue
        rows = closing_prices(_as_history(odds or {}), now + timedelta(days=2), classified)
        sides = pair_sides_all(rows, p1_home)
        with get_connection(db_path) as conn:
            conn.execute("DELETE FROM sharp_quotes WHERE game_id = ?", (game_id,))
            for x in sides:
                conn.execute("""INSERT OR REPLACE INTO sharp_quotes(game_id, bookmaker, market, line, line_key,
                                    first_odds, second_odds, quoted_at_utc, tipoff_utc, external_fixture_id,
                                    fetched_at_utc) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                             (game_id, book_family(x["bookmaker"]), x["market"], x["line"],
                              "" if x["line"] is None else f"{x['line']:g}", x["first_odds"], x["second_odds"],
                              _iso(x["closing_at"]), _iso(start), str(f.get("fixtureId")), _iso(now)))
        counts["stored" if sides else "no_prices"] += 1
    counts["quota_requests"] = client.quota_requests
    _add_quota(db_path, now, client.quota_requests)
    counts["quota_used"] = quota_used(db_path, now)
    return counts


def pair_sides_all(rows: list[dict], p1_is_home: bool) -> list[dict]:
    """pair_sides for every bookmaker asked for, not only the Pinnacle slugs."""
    fams = sorted({r["bookmaker"] for r in rows})
    out = []
    for slug in fams:
        out += pair_sides([r for r in rows if r["bookmaker"] == slug], p1_is_home)
    best: dict[tuple, dict] = {}
    for o in out:                        # pinnacle and pinnacle+30: keep the first slug that priced the line
        best.setdefault((book_family(o["bookmaker"]), o["market"], o["line"]), o)
    return list(best.values())


def load_closes(db_path: Path | None = None) -> pd.DataFrame:
    return read_sql("SELECT * FROM sharp_closes WHERE source = 'oddspapi'", path=db_path)


# ---------------------------------------------------------------- check (first run with a new key)

def check(db_path: Path | None = None, client: OddsPapiClient | None = None, now: datetime | None = None) -> dict:
    """Uses about 3 quota requests: markets, last week's fixtures and one fixture from early January 2026 (how far
    back NBA history goes). Reports what was found; stores nothing except the markets cache."""
    now = now or _now()
    client = client or OddsPapiClient()
    init_db(db_path)
    out: dict = {}
    classified = load_markets(client, db_path, now)
    out["markets"] = {k: sum(1 for v in classified.values() if v["market"] == k)
                      for k in ("moneyline", "spread", "total")}
    recent = client.fixtures(now - timedelta(days=7), now, status=2)
    out["recent_finished_fixtures"] = len(recent)
    games = our_games(db_path, (now - timedelta(days=9)).date(), now.date())
    sample = None
    for f in recent[:20]:
        m = match_fixture(f, games)
        if m is None or not _cutoff(f):
            continue
        sides = pair_sides(closing_prices(client.historical(str(f["fixtureId"])) or {}, _cutoff(f), classified), m[1])
        if sides:
            sample = (f, m, sides)
            break
    if sample:
        f, (game_id, p1_home), sides = sample
        out["sample"] = {"game_id": game_id, "fixture": f"{f.get('participant1Name')} v {f.get('participant2Name')}",
                         "p1_is_home": p1_home, "closes": [{k: (str(v) if k == "closing_at" else v)
                                                            for k, v in s.items()} for s in sides[:12]]}
        sp = [s for s in sides if s["market"] == "spread"]
        if sp:
            main = min(sp, key=lambda s: abs(1 / s["first_odds"] - 1 / s["second_odds"]))
            soft = read_sql("""SELECT line FROM market_quotes
                               WHERE game_id = ? AND market_key = 'spread' AND selection = 'home'""",
                            (game_id,), path=db_path)
            out["spread_sign_check"] = {"pinnacle_home_line": main["line"],
                                        "soft_home_line_median": (None if soft.empty else
                                                                  float(pd.to_numeric(soft["line"]).median()))}
    else:
        out["sample"] = None
    old = client.fixtures(datetime(2026, 1, 5, tzinfo=UTC), datetime(2026, 1, 12, tzinfo=UTC), status=2)
    depth = None
    for f in old[:3]:
        hist = client.historical(str(f["fixtureId"]))
        if hist and closing_prices(hist, _cutoff(f) or now, classified):
            depth = f.get("startTime")
            break
    out["history_reaches_jan_2026"] = depth is not None
    out["quota_requests_used"] = client.quota_requests
    return out


# ---------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nba_edge.markets.oddspapi",
                                 description="Pinnacle closing lines from OddsPapi (needs NBA_EDGE_ODDSPAPI_KEY)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="test the key: markets, a sample closing line, how far back NBA history goes")
    r = sub.add_parser("refresh", help="closing lines for games finished in the last few days")
    r.add_argument("--days", type=int, default=3)
    b = sub.add_parser("backfill", help="closing lines since a date (historical calls are free; ~6 s per game)")
    b.add_argument("--since", required=True, help="YYYY-MM-DD")
    args = ap.parse_args(argv)
    if not api_key():
        print("Set NBA_EDGE_ODDSPAPI_KEY first (free key from oddspapi.io).", file=sys.stderr)
        return 2
    try:
        if args.cmd == "check":
            res = check()
        elif args.cmd == "refresh":
            res = refresh(days=args.days)
        else:
            res = refresh(start=datetime.fromisoformat(args.since).replace(tzinfo=UTC))
    except OddsPapiError as exc:
        print(f"OddsPapi: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
