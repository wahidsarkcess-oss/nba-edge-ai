"""Questions about the app, answered from its own stored records and page descriptions (rules-based, free).

The operator's other paths retrieve predictions and saved slips. This module answers questions *about* the app:

  help        what the operator can answer, with examples
  briefing    one summary of the day: today's strongest existing selections, yesterday's results, pending slips
              and stale data
  pages       every page of the personal workspace, by section
  page        what one page shows, or which pages cover a topic ("which page shows closing-line value?")
  freshness   when each data source was last updated, and which are stale (``terminal.freshness``)
  models      the active NBA model versions and the football / goals versions behind recent predictions
  accuracy    how often settled predictions won against their stated chance (NBA, football result, goals markets,
              tennis), over a period ("this month", "last 30 days", ...)
  slips       how the user's saved accumulators and mixed slips did (the existing graders, unchanged)
  slip_loss   which legs lost the latest lost slip, with the final scores

Everything is read-only: SELECT statements, the existing readers and graders, and a parse of ``streamlit_app.py``'s
navigation (its source text, never executed). Nothing is predicted, saved or sent anywhere. A question the module
does not recognise returns None, so the operator's existing paths handle it exactly as before.
"""

from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from nba_edge import sportybet_names as N
from nba_edge.db import read_sql
from nba_edge.system_operator import names as NM

SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()   # this file as imported (freshness.py)

ROOT = Path(__file__).resolve().parents[2]
NAV_FILE = ROOT / "streamlit_app.py"

EXAMPLES = ("What's today looking like?", "How accurate are NBA picks this month?", "How did my accumulators do?",
            "Why did my last accumulator lose?", "When was the data last updated?",
            "What does the Market Evidence page show?", "Which models are active?")


@dataclass
class Answer:
    topic: str
    title: str
    lines: list[str] = field(default_factory=list)
    table: pd.DataFrame | None = None
    source: str = ""
    keys: list[str] = field(default_factory=list)     # the shared pool's keys of the selections listed, if any


# ---------------------------------------------------------------- recognising a question
def _norm(text: str) -> str:
    return " " + re.sub(r"\s+", " ", re.sub(r"[?!.,;:]", " ", str(text).lower().replace("’", "'"))).strip() + " "


_SLIP = r"(?:accas?|accumulators?|slips?|mixed slips?|bets?|multiples?|parlays?)"
_FOLLOW = (rf"\b(?:follow|watch|track) my (?:\w+ ){{0,3}}{_SLIP}\b|"           # a saved slip while its games are played
           rf"\b(?:is|are) my (?:\w+ ){{0,3}}{_SLIP} (?:still )?(?:winning|losing|on track|in play|live)\b")
TOPICS = (
    ("help", (r"^ (?:help|what can you do|what can i ask(?: you)?|what do you know|how do i use (?:this|you|the "
              r"operator)|what questions can i ask)(?: here| me)? $|^ help (?:me )?(?:please )?$")),
    ("briefing", (r"\b(?:daily|morning|today's|todays|day's) (?:briefing|brief|summary|overview|rundown|report)\b|"
                  r"\bbrief me\b|\bcatch me up\b|\bwhat(?:'s| is| does) today look(?:s|ing)? like\b|\bhow (?:is|does) "
                  r"today look(?:ing)?\b|\bwhat(?:'s| is) (?:on|happening|going on) today $|"
                  r"\bsummary (?:of|for) today\b|\btoday at a glance\b|"
                  r"^ (?:give me )?(?:a |the |my )?(?:briefing|rundown|run down)(?: for today)? $")),
    ("slip_loss", (rf"\bwhy did (?:my|the) (?:\w+ ){{0,3}}{_SLIP} (?:lose|fail|go wrong)\b|\bwhich legs? "
                   rf"(?:lost|failed|let me down|cost me)\b|\bwhat went wrong with (?:my|the) "
                   rf"(?:\w+ ){{0,3}}{_SLIP}\b")),
    ("slips", (rf"\bhow (?:did|have|are|were) (?:all )?my (?:\w+ ){{0,3}}{_SLIP} (?:been )?(?:do|done|doing|"
               rf"perform|performed|performing|go|gone|going|turn(?:ed)? out)\b|"
               rf"\bmy (?:\w+ ){{0,3}}{_SLIP}(?:'s)? (?:record|results?|win rate|"
               rf"hit rate|strike rate|performance|stats|statistics|success rate)\b|\bhow many (?:of my )?(?:\w+ )?"
               rf"{_SLIP} (?:have |did |were )?(?:won|lost|win|lose|landed)\b")),
    ("freshness", (r"\bwhen (?:was|were|did) (?:the )?(?:\w+ ){0,2}(?:data|predictions?|odds|results|fixtures|"
                   r"pipeline|database)(?: last)? (?:updated?|refreshed|run|collected|saved)\b|\blast (?:data )?"
                   r"(?:update|refresh)\b|\b(?:is|are) (?:the )?(?:data|odds|predictions) (?:up to date|up-to-date|"
                   r"fresh|current|stale|old)\b|\bdata freshness\b|\bhow (?:old|fresh|recent) is the data\b|\bstale "
                   r"data\b")),
    ("models", (r"\b(?:which|what) (?:prediction )?models? (?:versions? )?(?:is |are )?(?:active|used|running|live|"
                r"in use|deployed)\b|\bactive models?\b|\bmodel versions?\b|\bchampion models?\b")),
    ("pages", (r"\b(?:list|show|what are|which are) (?:me )?(?:all )?(?:the )?(?:pages|sections)\b|\bwhat pages\b|"
               r"\ball (?:the )?pages\b")),
    ("page", (r"\bwhat (?:does|do|is|can i see on) (?:the )?.{2,60}? (?:page|section|tab)\b|\bwhich pages? "
              r"(?:shows?|has|have|lists?|tracks?|covers?|is for|are for|explains?)\b|\bwhere (?:can|do) i (?:see|find|"
              r"check|look at|view)\b|\bexplain (?:the )?.{2,60}? page\b|\bwhat is the .{2,60}? page\b|"
              + _FOLLOW)),
    ("accuracy", (r"\bhow accurate\b|\baccuracy\b|\bhit rate\b|\bwin rate\b|\bstrike rate\b|\bsuccess rate\b|"
                  r"\btrack record\b|\bhow (?:good|reliable|well) (?:are|is|have|do) (?:the )?(?:\w+ ){0,2}"
                  r"(?:predictions?|picks?|tips?|models?|selections?)\b|\bhow often (?:do|does|are|is|did) (?:the )?"
                  r"(?:\w+ ){0,3}(?:predictions?|picks?|tips?|selections?) (?:win|right|correct|hit|come in)\b")),
)


def detect(text: str) -> str | None:
    """The topic a question is about, or None when it is not a question this module answers."""
    t = _norm(text)
    for topic, pattern in TOPICS:
        if re.search(pattern, t):
            return topic
    return None


# ---------------------------------------------------------------- periods
_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
           "november", "december")


def period(text: str, now=None) -> tuple[date | None, date | None, str]:
    """(first day, last day, label) named in the question (UTC dates, the same as Ghana time); all time when none."""
    now = _now(now)
    today = now.date()
    t = _norm(text)
    if re.search(r"\btoday\b", t):
        return today, today, "today"
    if re.search(r"\byesterday\b", t):
        d = today - timedelta(days=1)
        return d, d, "yesterday"
    if re.search(r"\bthis week\b", t):
        start = today - timedelta(days=today.weekday())
        return start, today, "this week (from Monday)"
    if re.search(r"\blast week\b", t):
        end = today - timedelta(days=today.weekday() + 1)
        return end - timedelta(days=6), end, "last week (Monday to Sunday)"
    m = re.search(r"\b(?:last|past|previous) (\d{1,3}) days?\b", t)
    if m:
        n = max(1, int(m.group(1)))
        return today - timedelta(days=n - 1), today, f"the last {n} days"
    if re.search(r"\bthis month\b", t):
        return today.replace(day=1), today, f"this month ({today:%B %Y})"
    if re.search(r"\blast month\b", t):
        end = today.replace(day=1) - timedelta(days=1)
        return end.replace(day=1), end, f"last month ({end:%B %Y})"
    for i, name in enumerate(_MONTHS, 1):
        if re.search(rf"\b(?:in|for|during) {name}\b", t):
            year = today.year if i <= today.month else today.year - 1
            start = date(year, i, 1)
            end = (date(year + (i == 12), i % 12 + 1, 1) - timedelta(days=1))
            return start, min(end, today), f"{name.capitalize()} {year}"
    return None, None, "all time"


def _now(now=None) -> datetime:
    now = now or datetime.now(UTC)
    return now.replace(tzinfo=UTC) if now.tzinfo is None else now.astimezone(UTC)


def _in_period(dates: pd.Series, start, end) -> pd.Series:
    d = pd.to_datetime(dates, utc=True, errors="coerce").dt.date
    keep = d.notna()
    if start is not None:
        keep &= d >= start
    if end is not None:
        keep &= d <= end
    return keep


def _pct(x) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:.1%}"


# ---------------------------------------------------------------- pages
def nav(nav_file: Path | None = None) -> list[dict]:
    """[{section, title, path, icon, help}] for every page of the personal workspace, read from the navigation in
    ``streamlit_app.py`` (its source is parsed, never run)."""
    tree = ast.parse(Path(nav_file or NAV_FILE).read_text(encoding="utf-8"))
    out = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "PERSONAL_NAV" for t in node.targets)
                and isinstance(node.value, ast.Dict)):
            continue
        for key, value in zip(node.value.keys, node.value.values, strict=True):
            section = key.value if isinstance(key, ast.Constant) else ""
            for call in getattr(value, "elts", []):
                if not (isinstance(call, ast.Call) and len(call.args) >= 4):
                    continue
                vals = [a.value if isinstance(a, ast.Constant) else None for a in call.args[:4]]
                if all(isinstance(v, str) for v in vals):
                    out.append({"section": section, "path": vals[0], "title": vals[1], "icon": vals[2], "help": vals[3]})
    return out


_STOP_WORDS = ("the a an of to and or for on in is are what which where does do can i see find check show shows page "
               "pages section tab me my it this that with about how look at view explain lists list has have tracks "
               "covers cover")
_STOP = set(_STOP_WORDS.split())


def _words(s: str) -> set[str]:
    return {w.rstrip("s") for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in _STOP and len(w) > 1}


def _page_answer(text: str, nav_file=None) -> Answer:
    pages = nav(nav_file)
    t = _norm(text)
    follow = re.search(_FOLLOW, t) is not None
    named = [p for p in pages if (p["title"] == "Live Slips" if follow else f" {_norm(p['title']).strip()} " in t)]
    named.sort(key=lambda p: -len(p["title"]))
    asks_which = not follow and re.search(r"\bwhich pages?\b|\bwhere (?:can|do) i\b", t)
    if named and not asks_which:
        same = [p for p in named if p["title"] == named[0]["title"]]
        if len(same) > 1:      # two sections hold a page of this name: describe both
            return Answer("page", f"{len(same)} pages are called {same[0]['title']}",
                          [f"**{p['title']}** ({p['section']}): {p['help']}" for p in same],
                          source="Each page's own description in the app's navigation.")
        p = named[0]
        return Answer("page", f"{p['title']} ({p['section']})", [p["help"]],
                      source="The page's own description in the app's navigation.")
    q = _words(text)
    scored = []
    for p in pages:
        w = _words(p["title"]) | _words(p["help"])
        score = len(q & w) + 2 * len(q & _words(p["title"]))
        if score:
            scored.append((score, p))
    scored.sort(key=lambda x: -x[0])
    if not scored:
        return Answer("page", "I couldn't match that to a page.",
                      [("Ask 'list all pages' to see every page with what it shows, or name the page, for example "
                        "'What does the Market Evidence page show?'.")], source="The app's navigation.")
    best = [p for s, p in scored[:3] if s >= max(1, scored[0][0] // 2)]
    return Answer("page", "Pages that cover this" if len(best) > 1 else f"{best[0]['title']} ({best[0]['section']})",
                  [f"**{p['title']}** ({p['section']}): {p['help']}" for p in best],
                  source="Matched against each page's own description in the app's navigation.")


def _pages_answer(nav_file=None) -> Answer:
    pages = nav(nav_file)
    table = pd.DataFrame([{"Section": p["section"], "Page": p["title"], "What it shows": p["help"]} for p in pages])
    sections = list(dict.fromkeys(p["section"] for p in pages))
    return Answer("pages", f"{len(pages)} pages in {len(sections)} sections",
                  [f"**{s}**: {', '.join(p['title'] for p in pages if p['section'] == s)}" for s in sections],
                  table, "The app's navigation (personal workspace).")


# ---------------------------------------------------------------- freshness and models
def _freshness_answer(db_path=None, now=None) -> Answer:
    from nba_edge.terminal import freshness
    f = freshness(db_path, now=_now(now))
    if f.empty:
        return Answer("freshness", "No data sources have any record yet.", source="terminal.freshness")
    stale = f[f["state"] != "fresh"]
    title = (f"All {len(f)} data sources are fresh." if stale.empty else
             f"{len(stale)} of {len(f)} data sources are stale or have no record.")
    lines = [f"{r['source']}: {'no record' if r['state'] == 'no record' else r['state']}"
             + (f", last update {str(r['last_success_utc'])[:16].replace('T', ' ')} UTC ({r['age_hours']:.0f} hours "
                f"ago, limit {r['limit_hours']:.0f})" if pd.notna(r["age_hours"]) else "")
             for r in stale.to_dict("records")]
    try:
        g = read_sql("SELECT MAX(created_at) AS t FROM goals_predictions", path=db_path)["t"].iloc[0]
    except Exception:  # noqa: BLE001 - an older database without the table
        g = None
    if g:
        lines.append(f"Goals predictions last saved {str(g)[:16].replace('T', ' ')} UTC.")
    table = pd.DataFrame({"Source": f["source"],
                          "Last update (UTC)": f["last_success_utc"].astype(str).str[:16].str.replace("T", " "),
                          "Age (hours)": f["age_hours"], "Limit (hours)": f["limit_hours"], "State": f["state"]})
    return Answer("freshness", title, lines, table, "Newest stored record per source (System Status uses the same).")


def _models_answer(db_path=None, now=None) -> Answer:
    lines = []
    try:
        from nba_edge.active_models import champion_banner
        lines.append(f"NBA active models: {champion_banner(short=False)}.")
    except Exception as exc:  # noqa: BLE001 - no model registry in this deployment
        lines.append(f"NBA active models could not be read ({type(exc).__name__}).")
    since = (_now(now) - timedelta(days=30)).isoformat(timespec="seconds")
    try:
        v = read_sql("SELECT model_version, COUNT(*) n FROM league_predictions WHERE created_at >= ? AND draw_prob IS "
                     "NOT NULL GROUP BY model_version ORDER BY n DESC", (since,), path=db_path)
    except Exception:  # noqa: BLE001
        v = pd.DataFrame()
    if len(v):
        lines.append("Football predictions in the last 30 days came from: "
                     + ", ".join(f"{r['model_version']} ({int(r['n'])})" for r in v.to_dict("records")) + ".")
    try:
        g = read_sql("SELECT model_version, COUNT(*) n FROM goals_predictions WHERE created_at >= ? GROUP BY "
                     "model_version", (since,), path=db_path)
    except Exception:  # noqa: BLE001
        g = pd.DataFrame()
    if len(g):
        lines.append("Saved goals predictions in the last 30 days: "
                     + ", ".join(f"{r['model_version']} ({int(r['n'])})" for r in g.to_dict("records")) + ".")
    return Answer("models", "Active models", lines,
                  source="The model registry (NBA) and the versions stored with recent predictions (football).")


# ---------------------------------------------------------------- accuracy
# matched against the normalised question, where "2.5" reads "2 5" (punctuation becomes a space)
GOALS_WORDS = (("h1o05", r"\b(?:first|1st)[- ]half over 0 5\b"), ("o05", r"\bover 0 5\b"), ("o15", r"\bover 1 5\b"),
               ("o25", r"\bover 2 5\b"), ("u35", r"\bunder 3 5\b"), ("u45", r"\bunder 4 5\b"),
               ("u55", r"\bunder 5 5\b"), ("btts", r"\bbtts\b|\bboth teams to score\b"))


def _named_games(found: NM.Found, sport: str, db_path=None) -> set[tuple[str, str]]:
    """(league, game id) of every stored match of the teams and leagues named, for one sport."""
    if sport == "NBA":
        g = read_sql("SELECT game_id, home_team, away_team FROM fixtures", path=db_path)
        rows = g.assign(match_key="nba:" + g["game_id"].astype(str), match=g["away_team"] + " @ " + g["home_team"])
    else:
        g = read_sql(f"SELECT league, game_id, home_name, away_name FROM league_games WHERE league IN "
                     f"({','.join('?' * len(NM.SOCCER))})", tuple(NM.SOCCER), path=db_path)
        rows = g.assign(match_key=g["league"] + ":" + g["game_id"].astype(str), match=g["home_name"] + " vs " + g["away_name"])
    teams = [t for t in found.teams if NM.sport_of(t) == sport]
    keys = [tuple(r["match_key"].split(":", 1)) for r in rows[["match_key", "match"]].to_dict("records")
            if r["match_key"].partition(":")[0] in found.leagues or any(NM.plays(t, r) for t in teams)
            or any(NM.plays(a, r) and NM.plays(b, r) for a, b in found.matches)]
    return set(keys)


def _accuracy_answer(text: str, db_path=None, now=None, names: NM.Catalog | None = None) -> Answer:
    from nba_edge import terminal as T
    from nba_edge.leagues.goals import EXTRA, MARKETS
    start, end, label = period(text, now)
    t = _norm(text)
    goal_codes = [c for c, pat in GOALS_WORDS if re.search(pat, t)]
    # "first-half over 0.5" also contains "over 0.5": keep full-match Over 0.5 only when it is named on its own
    if "h1o05" in goal_codes and "o05" in goal_codes and \
            not re.search(r"\bover 0 5\b", re.sub(r"\b(?:first|1st)[- ]half over 0 5\b", " ", t)):
        goal_codes.remove("o05")
    wants_goals = bool(goal_codes) or re.search(r"\bgoals?\b", t) is not None
    wants_nba = re.search(r"\b(?:nba|basketball)\b", t) is not None
    wants_fb = re.search(r"\b(?:football|soccer|1x2|match results?)\b", t) is not None
    wants_tennis = re.search(r"\btennis\b", t) is not None
    show_all = not (wants_goals or wants_nba or wants_fb or wants_tennis)
    # "How accurate are Premier League picks?": only the matches of the teams and leagues named
    lower = " " + " ".join(text.split()) + " "
    said = {"NBA"} if wants_nba and not wants_fb else {"Soccer"} if wants_fb and not wants_nba else set()
    found = NM.read(lower.lower(), lower, said, names)
    if found.asks:
        return Answer("accuracy", "I need one more detail for this.", found.asks, source="The names in your question.")
    only: dict[str, set] = {s: _named_games(found, s, db_path) for s in found.sports}
    if only:
        wants_nba, wants_fb, show_all = "NBA" in only, "Soccer" in only and not wants_goals, False
        label = f"{label}, {', '.join([*map(NM.league_label, found.leagues), *map(NM.team_label, found.teams)])}" \
            if not found.matches else f"{label}, {', '.join(f'{NM.short(a)} vs {NM.short(b)}' for a, b in found.matches)}"

    def named(df: pd.DataFrame, sport: str) -> pd.DataFrame:
        if sport not in only or not len(df):
            return df
        leagues = df["league"] if "league" in df else ["nba"] * len(df)
        return df[[(lg, str(g)) in only[sport] for lg, g in zip(leagues, df["game_id"], strict=True)]]
    rows, lines = [], []

    def add(name: str, df: pd.DataFrame, what: str):
        df = df[_in_period(df["game_date"], start, end)] if len(df) else df
        s = T.stated_vs_won(df)
        rows.append({"Predictions": name, "Settled": s["n"], "Won": s["won"], "Average stated chance": s["stated"],
                     "Gap (points)": None if s["gap"] is None else round(s["gap"] * 100, 1)})
        if s["n"]:
            lines.append(f"{name}: {s['n']:,} settled, {_pct(s['won'])} won; the stated chance averaged "
                         f"{_pct(s['stated'])} ({s['gap'] * 100:+.1f} points). {what}")
        else:
            lines.append(f"{name}: no settled predictions in {label}.")

    if show_all or wants_nba:
        add("NBA match winner", named(T.settled_nba(db_path), "NBA"), "The model's pick in each game, first prediction per game.")
    if show_all or (wants_fb and not goal_codes):
        add("Football match result (1X2)", named(T.settled_football(db_path), "Soccer"),
            "The most likely of home / draw / away, first prediction per match.")
    if show_all or wants_goals or wants_fb:
        try:
            g = read_sql("SELECT league, game_id, market, prob, hit, game_date, tipoff_utc FROM goals_predictions WHERE settled_at IS "
                         "NOT NULL AND hit IS NOT NULL", path=db_path)
        except Exception:  # noqa: BLE001 - an older database without the table
            g = pd.DataFrame(columns=["league", "game_id", "market", "prob", "hit", "game_date", "tipoff_utc"])
        g = named(g, "Soccer")
        g = g[_in_period(g["game_date"].fillna(g["tipoff_utc"]), start, end)] if len(g) else g
        labels = {**MARKETS, **EXTRA}
        for code in goal_codes or [c for c, _ in GOALS_WORDS]:
            x = g[g["market"] == code] if len(g) else g
            if not len(x) and not goal_codes:
                continue
            n = len(x)
            won, stated = (float(x["hit"].mean()), float(x["prob"].mean())) if n else (None, None)
            rows.append({"Predictions": f"Goals: {labels.get(code, code)}", "Settled": n, "Won": won,
                         "Average stated chance": stated,
                         "Gap (points)": None if not n else round((won - stated) * 100, 1)})
            lines.append(f"Goals {labels.get(code, code)}: {n:,} settled, {_pct(won)} came in; the saved estimate "
                         f"averaged {_pct(stated)}." if n else
                         f"Goals {labels.get(code, code)}: no settled saved predictions in {label} yet (goals "
                         "predictions are saved about 36 hours before kick-off and settled after the match).")
        if not goal_codes and (wants_goals or wants_fb) and not len(g):
            lines.append(f"Goals markets: no settled saved goals predictions in {label} yet.")
    if show_all or wants_tennis:
        from nba_edge.leagues import tennis
        m = tennis.picks(db_path)
        m = m[m["correct"].notna()].rename(columns={"prob": "pick_prob", "correct": "pick_won"})
        if wants_tennis or len(m):
            add("Tennis match winner", m, "The likelier player of each match. One that a player gave up does not count.")
    lines += found.notes
    table = pd.DataFrame(rows, columns=["Predictions", "Settled", "Won", "Average stated chance", "Gap (points)"])
    return Answer("accuracy", f"How often settled predictions won: {label}", lines, table,
                  "Settled stored predictions only. Gap = won minus stated chance (positive: came in more often than "
                  "stated). Past results do not guarantee future ones.")


# ---------------------------------------------------------------- saved slips
def _slips(text: str, db_path=None, saved_loaders: dict | None = None) -> tuple[list[tuple[str, dict]], list[str]]:
    from nba_edge.system_operator import saved as SV
    s = SV.load(db_path, **(saved_loaders or {}))
    t = _norm(text)
    items = []
    if not re.search(r"\bmixed\b", t):
        items += [("accumulator", x) for x in s.get("accumulators", [])]
    items += [("mixed slip", x) for x in s.get("mixed", []) if not x.get("removed_at")]
    notes = [f"Saved {'mixed slips' if k == 'mixed' else 'accumulators'} could not be read ({err})."
             for k, err in s.get("errors", {}).items()]
    return items, notes


def _slips_answer(text: str, db_path=None, now=None, saved_loaders=None) -> Answer:
    start, end, label = period(text, now)
    items, notes = _slips(text, db_path, saved_loaders)
    items = [(k, x) for k, x in items
             if bool(_in_period(pd.Series([x.get("created_at")]), start, end).iloc[0]) or start is None]
    if not items:
        return Answer("slips", f"No saved slips in {label}.", notes,
                      source="Saved accumulators and mixed slips, graded from stored scores.")
    status = pd.Series([x.get("status", "pending") for _k, x in items])
    won, lost, pend, void = (int((status == s).sum()) for s in ("won", "lost", "pending", "void"))
    legs = [leg for _k, x in items for leg in x.get("legs", [])]
    leg_status = pd.Series([leg.get("status", "pending") for leg in legs])
    lw, ll = int((leg_status == "won").sum()), int((leg_status == "lost").sum())
    done = won + lost
    lines = [f"{len(items)} saved slip(s) in {label}: {won} won, {lost} lost, {pend} still pending"
             + (f", {void} void" if void else "") + ".",
             f"Win rate of settled slips: {_pct(won / done) if done else 'n/a'}.",
             (f"Legs: {lw} won and {ll} lost out of {lw + ll} settled legs "
              f"({_pct(lw / (lw + ll)) if lw + ll else 'n/a'}).")]
    by_kind = {}
    for k, x in items:
        by_kind.setdefault(k, []).append(x.get("status", "pending"))
    if len(by_kind) > 1:
        lines += [f"{k.capitalize()}s: {v.count('won')} won, {v.count('lost')} lost, {v.count('pending')} pending."
                  for k, v in by_kind.items()]
    newest = sorted(items, key=lambda kx: str(kx[1].get("created_at") or ""), reverse=True)[:15]
    table = pd.DataFrame({
        "Type": [k for k, _x in newest],
        "Saved (UTC)": [str(x.get("created_at", ""))[:16].replace("T", " ") for _k, x in newest],
        "Name / code": [x.get("name") or x.get("booking_code") or x.get("id") for _k, x in newest],
        "Legs": [len(x.get("legs", [])) for _k, x in newest],
        "Legs won": [x.get("legs_won") for _k, x in newest],
        "Status": [x.get("status", "pending") for _k, x in newest]})
    return Answer("slips", f"How your saved slips did: {label}", lines + notes, table,
                  "Saved slips graded by the app from stored final scores (provisional; the bookmaker's result is "
                  "final). Removed mixed slips are not counted.")


def _final_score(leg: dict, db_path=None) -> str | None:
    from nba_edge.acc_quality import _split_key
    lg, gid, _code = _split_key(leg.get("key"))
    try:
        if lg == "nba":
            r = read_sql("SELECT home_team, away_team, home_score, away_score FROM fixtures WHERE game_id = ?", (gid,),
                         path=db_path)
            if len(r) and pd.notna(r["home_score"].iloc[0]):
                x = r.iloc[0]
                return (f"{N.nba(x['home_team'])} {int(x['home_score'])}-{int(x['away_score'])} "
                        f"{N.nba(x['away_team'])}")
        elif lg:
            r = read_sql("SELECT home_name, away_name, home_score, away_score FROM league_games WHERE league = ? AND "
                         "game_id = ?", (lg, gid), path=db_path)
            if len(r) and pd.notna(r["home_score"].iloc[0]):
                x = r.iloc[0]
                return (f"{N.team(lg, x['home_name'])} {int(x['home_score'])}-{int(x['away_score'])} "
                        f"{N.team(lg, x['away_name'])}")
    except Exception:  # noqa: BLE001 - a score that cannot be read is simply not shown
        return None
    return None


def _slip_loss_answer(text: str, db_path=None, saved_loaders=None) -> Answer:
    items, notes = _slips(text, db_path, saved_loaders)
    src = "The saved slip graded by the app from stored final scores (provisional)."
    if not items:
        return Answer("slip_loss", "No saved slips were found.", notes, source=src)
    lost = [(k, x) for k, x in items if x.get("status") == "lost"]
    if not lost:
        pend = sum(1 for _k, x in items if x.get("status") == "pending")
        return Answer("slip_loss", "None of your saved slips has lost.",
                      [f"{pend} saved slip(s) are still pending."] + notes if pend else notes, source=src)
    kind, slip = max(lost, key=lambda kx: str(kx[1].get("created_at") or ""))
    name = slip.get("name") or slip.get("booking_code") or slip.get("id")
    legs = slip.get("legs", [])
    bad = [leg for leg in legs if leg.get("status") == "lost"]
    title = (f"Your latest lost {kind}: {name}, saved {str(slip.get('created_at', ''))[:16].replace('T', ' ')} UTC "
             f"({slip.get('legs_won', 0)} of {len(legs)} legs won)")
    lines = [f"{len(bad)} leg(s) lost:"]
    for leg in map(N.row, bad):                                    # football names as on SportyBet
        prob = leg.get("prob", leg.get("model_prob"))
        score = _final_score(leg, db_path)
        lines.append(f"{leg.get('match')} - {leg.get('slip_outcome') or leg.get('market')}"
                     + (f" (system probability when saved {float(prob):.0%})" if prob is not None else "")
                     + (f": final score {score}" if score else ""))
    others = [leg for leg in legs if leg.get("status") in ("pending", "void")]
    if others:
        lines.append(f"{len(others)} other leg(s) were " + ", ".join(sorted({leg['status'] for leg in others})) + ".")
    if bad:
        probs = [float(leg.get("prob", leg.get("model_prob"))) for leg in legs
                 if leg.get("prob", leg.get("model_prob")) is not None]
        if probs:
            import math

            from nba_edge.accumulator import chance
            lines.append(f"Before kick-off the system gave the whole slip about a {chance(math.prod(probs))} chance "
                         "(legs treated as independent), so a loss was the more likely outcome."
                         if math.prod(probs) < 0.5 else
                         f"Before kick-off the system gave the whole slip about a {chance(math.prod(probs))} chance.")
    return Answer("slip_loss", title, lines + notes, source=src)


# ---------------------------------------------------------------- entry point
class _Skip(Exception):
    """A briefing part that was not asked for."""


def _today_window(now=None):
    from nba_edge.system_operator import constraints as C
    from nba_edge.system_operator import retrieval as R
    return R.window(C.Constraints(scope="today"), _now(now))


def briefing(db_path=None, now=None, saved_loaders=None, pool_fn=None, include_slips: bool = True) -> Answer:
    """The daily briefing, also shown on the home page ("Today at a glance"). ``include_slips=False`` leaves out the
    saved-slips line (for a place without a data store, where there are no saved slips to read)."""
    return _briefing_answer(db_path, now, saved_loaders, pool_fn, include_slips)


def _briefing_answer(db_path=None, now=None, saved_loaders=None, pool_fn=None, include_slips: bool = True) -> Answer:
    """Today's strongest existing selections, yesterday's settled results, slips still pending and stale data. Each
    part is read on its own: one that cannot be read is said plainly and the others are still shown."""
    lines, table, keys = [], None, []
    w = _today_window(now)
    day_label = w.label.removeprefix("today ").strip("()")                  # "Fri 18 Dec, Africa/Accra time"
    # 1. today's strongest selections: the existing pool, one per match, most likely first (nothing is predicted), without
    #    the ones that pay next to nothing unless there are no others
    try:
        from nba_edge import accumulator as A
        p = pool_fn(w.pool_days) if pool_fn is not None else A.pool(w.pool_days, now=_now(now), db_path=db_path)
        t = pd.to_datetime(p["t"], utc=True, errors="coerce") if len(p) else pd.Series(dtype="datetime64[ns, UTC]")
        p = p[(t >= w.start) & (t < w.end)] if len(p) else p
        from nba_edge.leagues import playable
        shut = playable.shut(p, db_path)
        p = p[~shut]
        if not len(p):
            lines.append(f"Today ({day_label}): no {'other ' if shut.any() else ''}selections kick off.")
        else:
            matches = p.drop_duplicates("match_key")
            sports = ", ".join(f"{n} {s}" for s, n in matches["sport"].value_counts().items())
            pays = p[A.worth(p) >= A.MIN_ODDS]
            best = N.rows((pays if len(pays) else p).sort_values("prob", ascending=False, kind="stable")
                          .drop_duplicates("match_key"))
            lines.append(f"Today ({day_label}): {len(p)} selections from {len(matches)} matches ({sports}). Strongest"
                         + (f" at odds of {A.MIN_ODDS:.2f} or more" if len(pays) else "") + ", one per match:")
            for r in best.head(5).to_dict("records"):
                price = f", price {r['price']:.2f}" if pd.notna(r.get("price")) else ""
                screener = r.get("source") == "goals screener"
                note = " - goals-screener estimate, not a saved prediction" if screener else ""
                lines.append(f"  {r['match']} - {r['market']}: {_pct(r['prob'])}{price}{note}")
                keys.append(r["key"])
            top = best.head(10)
            table = pd.DataFrame({"Kick-off (Ghana)": pd.to_datetime(top["t"], utc=True).dt.strftime("%H:%M"),
                                  "Sport": top["sport"], "Match": top["match"], "Selection": top["market"],
                                  "Stated chance": top["prob"], "Price": top["price"], "Source": top["source"]})
        if shut.any():
            lines.append(f"Left out: {int(shut.sum())} college basketball winner(s) that SportyBet probably locks (no "
                         f"price, or one under {playable.SHORTEST:.2f}). Today, More Leagues and the Accumulator Builder "
                         "have an Over/Under pick for college games.")
    except Exception as e:  # noqa: BLE001 - one part failing must not hide the others
        lines.append(f"Today's selections could not be read ({type(e).__name__}: {e}).")
    # 2. yesterday's settled predictions
    try:
        acc = _accuracy_answer("yesterday", db_path, now)
        done = acc.table[acc.table["Settled"] > 0]
        lines.append("Yesterday: no settled predictions." if done.empty else
                     "Yesterday: " + "; ".join(f"{r['Predictions']} {int(r['Won'] * r['Settled'] + 0.5)} of "
                                               f"{int(r['Settled'])} won" for r in done.to_dict("records")) + ".")
    except Exception as e:  # noqa: BLE001
        lines.append(f"Yesterday's results could not be read ({type(e).__name__}: {e}).")
    # 3. saved slips still pending
    try:
        if not include_slips:
            raise _Skip
        items, notes = _slips("", db_path, saved_loaders)
        pending = [(k, x) for k, x in items if x.get("status", "pending") == "pending"]
        names = ", ".join(str(x.get("name") or x.get("booking_code") or x.get("id")) for _k, x in pending[:5])
        lines.append(f"Slips: {len(pending)} saved slip(s) still pending" + (f" ({names}" + (", ..." if len(pending)
                     > 5 else "") + ")" if pending else "") + ".")
        from nba_edge import slip_reminders as SRM
        close = SRM.items([x for k, x in items if k == "accumulator"], [x for k, x in items if k == "mixed slip"])
        for c in close:
            lines.append(f"Close to winning: {SRM.name(c['kind'], c['slip'])}, {c['won']} of {c['total']} legs won, "
                         f"{len(c['left'])} left:")
            lines += [f"  {SRM.leg_line(leg, _now(now))}" for leg in c["left"]]
        lines += notes
    except _Skip:
        pass
    except Exception as e:  # noqa: BLE001
        lines.append(f"Saved slips could not be read ({type(e).__name__}: {e}).")
    # 4. data freshness
    try:
        fr = _freshness_answer(db_path, now)
        lines.append(f"Data: {fr.title}" + ("" if fr.title.startswith("All") or not fr.lines else
                                            " " + "; ".join(x for x in fr.lines if not x.startswith("Goals")) + "."))
    except Exception as e:  # noqa: BLE001
        lines.append(f"Data freshness could not be read ({type(e).__name__}: {e}).")
    day = _now(now).astimezone(ZoneInfo(w.tz))
    return Answer("briefing", f"Daily briefing: {day:%A %d %B %Y}", lines, table,
                  "The system's existing predictions and stored records only; nothing new is predicted, saved or "
                  "sent. Ask 'Give me 5 legs for today' to build a slip from today's selections.", keys)


def _help_answer() -> Answer:
    from nba_edge.system_operator import changes as CH
    from nba_edge.system_operator import constraints as C
    return Answer("help", "What you can ask", [
        "Today: 'What's today looking like?' or 'daily briefing'.",
        ("Predictions: 'Give me 6 NBA legs', 'Give me 5 over/under picks for today', 'Show me 10 football selections "
         "over 1.5 goals with minimum probability 60%', 'Build a 4-leg acca with combined odds above 5', '5 college over/under picks'."),
        ("Changing a list: " + ", ".join(f"'{x}'" for x in (*CH.EXAMPLES, *CH.SAID, "only wins", "safer", "undo"))
         + ". The usual ones are buttons under the list."),
        (f"Odds: a number of picks starts at {C.START_ODDS[0]:.2f}, as in the Accumulator Builder. Say 'odds of at least "
         "1.50' for higher ones, or 'any odds' to see every pick. '10 odds' gives as many picks as it takes to reach 10."),
        "Time of day: 'this evening', 'tonight', 'after 6pm', 'between 3pm and 6pm', in Ghana time.",
        (f"Accumulator Builder: one tap under a list of up to {C.MAX_LEGS} picks puts them there, one per match. You change and save "
         "them in the Builder."),
        ("Teams and leagues: 'Give me 5 Premier League legs', 'Show me Everton predictions', 'Lakers picks', '3 Premier League "
         "and 2 La Liga legs', '10 football legs, no Bundesliga'. Several countries share a league's name, so add the country "
         "('Ghana Premier League')."),
        "Saved slips: 'Show me my latest accumulator', 'Walk me through my mixed slip saved on 12 December'.",
        "Results: 'How did my accumulators do this month?', 'Why did my last accumulator lose?'.",
        "Accuracy: 'How accurate are NBA picks?', 'What is the hit rate of over 2.5 goals in the last 30 days?'.",
        ("The app: 'When was the data last updated?', 'Which models are active?', 'List all pages', 'What does "
         "the Market Evidence page show?', 'Which page shows closing-line value?'.")],
        source="Rules-based and read-only: answers come from the app's stored records and page descriptions.")


def answer(text: str, now=None, db_path: Path | None = None, saved_loaders: dict | None = None,
           nav_file: Path | None = None, pool_fn=None, names: NM.Catalog | None = None) -> Answer | None:
    """The answer to a question about the app, or None when the question is not one of the topics above. ``names``: the teams
    and leagues to read in it (``names.catalog``)."""
    topic = detect(text)
    a = _answer(topic, text, now, db_path, saved_loaders, nav_file, pool_fn, names)
    if topic in ("slips", "slip_loss", "briefing"):
        lower = " " + " ".join(str(text).split()) + " "
        if (found := NM.read(lower.lower(), lower, (), names)).any or found.asks and found.mentions:
            a.lines.append(f"This answer is for all your slips and picks: {found.said()} was not used to narrow it.")
    return a


def _answer(topic: str | None, text: str, now, db_path, saved_loaders, nav_file, pool_fn, names) -> Answer | None:
    if topic is None:
        return None
    if topic == "help":
        return _help_answer()
    if topic == "briefing":
        return _briefing_answer(db_path, now, saved_loaders, pool_fn)
    if topic == "pages":
        return _pages_answer(nav_file)
    if topic == "page":
        return _page_answer(text, nav_file)
    if topic == "freshness":
        return _freshness_answer(db_path, now)
    if topic == "models":
        return _models_answer(db_path, now)
    if topic == "accuracy":
        return _accuracy_answer(text, db_path, now, names)
    if topic == "slips":
        return _slips_answer(text, db_path, now, saved_loaders)
    return _slip_loss_answer(text, db_path, saved_loaders)
