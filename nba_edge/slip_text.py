"""A slip that somebody pasted, read into its picks: from SportGPT, a WhatsApp tip, SportyBet or this app.

Rules only: no AI and no network, and nothing is stored. A pick counts only if every word of it is understood. "Corners over 8.5",
"Arsenal over 1.5" and "1st Half - GG/NG" are not the goals of the match, so they come back without a pick and are never read as the
market that comes nearest. The same where nobody can tell which pick belongs to which match. Lines that were not used come back too:
nothing that was pasted gets lost in silence.

The text alone does not always say what a match is: "Arsenal - Everton" is one, "England - Premier League" is not. So the caller
answers two questions: ``match`` (do these two names belong to a match that the app has?) and ``team`` (is this a team?).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import date, timedelta
from itertools import islice, pairwise

from nba_edge import sportybet_names as N
from nba_edge.booking import matching as BM
from nba_edge.booking.matching import words

LONGEST, LINES, MOST = 20_000, 600, 60      # signs and lines that are read, and picks
NONE, WORDS, ORDER = "none", "words", "order"      # why a match has no pick: there is none, its words are unknown, or whose it is


@dataclass(frozen=True)
class Leg:
    home: str                       # the teams as written. ``away`` is empty if the text names only one of them
    away: str
    pick: str = ""                  # home, draw, away, dc1x, dc12, dcx2, over2.5, under2.5, h1over0.5 (first half), btts, nobtts
    said: str = ""                  # the words it was read from
    problem: str = ""               # without a pick: NONE, WORDS or ORDER
    odds: float | None = None
    day: date | None = None         # of the match, as far as the text has it, and its minute of the day in Ghana
    minute: int | None = None       # (below 0: the evening before)
    tight: bool = False             # a team and the pick stand side by side: "Everton Tackles over 3.5". A word too many may be of either


@dataclass(frozen=True)
class Slip:
    legs: tuple[Leg, ...] = ()
    odds: float | None = None       # the combined odds, if the text has them
    code: str = ""                  # a booking code in the text. What it holds cannot be seen from it
    rest: tuple[str, ...] = ()      # lines that were not used
    cut: bool = False               # the text goes on after the part that was read


# ---------------------------------------------------------------- the signs of a text
_SIGNS = str.maketrans({
    **dict.fromkeys("\u2010\u2011\u2212", "-"), **dict.fromkeys("\u2012\u2013\u2014\u2015", " - "),
    **dict.fromkeys("\u2022\u00b7\u2219\u25cf\u25aa\u25ab\u25e6\u2023\u00a6\u2502\u2503\t", " | "),      # dots, bars, arrows
    **dict.fromkeys("\u2192\u27a1\u279c\u2794\u21d2\u00bb\u203a>", " | "),
    **dict.fromkeys("\u2018\u2019\u00b4`", "'"), **dict.fromkeys("*~_\"\u201c\u201d\u201e", " "),
    "\u20e3": ". ", "\U0001f51f": "10. ", "\U0001f19a": " vs ", **{chr(0x2460 + i): f"{i + 1}. " for i in range(20)}})
_BLANK = ("So", "Sk", "Cs", "Co", "Cn", "Cc")      # emojis, flags and the like
_MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|"
          r"dec(?:ember)?)\b")
_CHAT = re.compile(r"\[[^\]]{5,40}\] ?[^:]{1,40}: ?|\d{1,2}[/.]\d{1,2}[/.]\d{2,4},? \d{1,2}:\d{2}(?::\d{2})?(?: ?[ap]\.?m\.?)? - "
                   r"(?![^:]* vs? )[^:]{1,40}: ?", re.IGNORECASE)
_NUMBERED = re.compile(                            # "1. Arsenal vs Everton", "Match 1:", "#1", and the dash of a list
    rf"\d{{1,2}} (?!{_MONTH})(?=\D.* vs? )|\d{{1,2}} ?[:-] (?=.* vs? )|\(?\d{{1,2}} ?[.)] ?(?!\d)|# ?\d{{1,2}}\b[.:)]? ?|(?:[|-] )+|"
    r"(?:match|game|tip|pick|bet|leg|event|selection|fixture|no|number) ?(?:no\.? ?|# ?)?\d{1,2}\b ?[:.)|-]* ?(?=.* vs? )", re.IGNORECASE)


def _clean(line: str) -> str:
    """The line without emojis, bold marks and hidden signs, with one kind of dash, quote and bar."""
    line = re.sub(r"(?<=[\s(])[\u2012-\u2015](?=\d)", "-", line[:400])                     # "Arsenal \u20131" is a handicap
    line = unicodedata.normalize("NFKC", line.translate(_SIGNS))
    kept = ("" if (kind := unicodedata.category(c)) in ("Cf", "Mn", "Me") else " " if kind in _BLANK else c for c in line)
    line = re.sub(r"(?<![\d.,])(\d{1,3}),(\d{1,2})(?![\d.,])", r"\1.\2", "".join(kept))      # 2,5 is 2.5
    line = re.sub(r"\s-+(?=[^\W\d])|(?<=[^\W\d])-+\s", " - ", line)
    line = re.sub(r"\s=+\s|=+ ?\|", " | ", re.sub(r"(?i)#(?=[^\W\d])|(?<=\svs)\.(?=\w)", " ", line))
    return " ".join(line.split())


def _trim(said: str) -> str:
    """Without the signs around it. A minus in front of a number stays: "-1" is a handicap, "1" the home win."""
    return re.sub(r"^(?:[\s|,.]|-(?!\d))+|[\s|,(-]+$", "", " ".join(said.split()))


# ---------------------------------------------------------------- the words of a pick
_HALF = re.compile(r"\b(?:1st|first) ?-? ?half\b|\b(?:1h|h1|fhg?)\b|\b(?:at |by )?half ?-? ?time\b|\bht\b")
_HEADS = {"goals": r"over ?/? ?under|o ?/ ?u|total goals?|goals? totals?|total points?|match goals|totals?",
          "result": r"1 ?x ?2|3 ?-? ?way|match result|(?:full ?-? ?time|ft) result|match winner|winner|result|money ?line|ml",
          "double": r"double ?-? ?chance|d ?/? ?c(?! united)",
          "both": r"gg ?/ ?ng|btts|bts|both (?:teams? )?(?:to )?score"}
_HEAD = {kind: re.compile(rf"\b(?:{x})\b") for kind, x in _HEADS.items()}
_LABEL = re.compile(r"(?:my |our |the )?(?:pick|tip|prediction|selection|bet|play)s? ?(?:[:|]|-(?!\d))", re.IGNORECASE)      # "Tip: 1"
_NOISE = re.compile(r"\b(?:full ?-? ?time|ft|90 ?min(?:ute)?s?|regular time|incl(?:uding|\.)?|overtime|ot|goals?|points?|pts|match|game|"
                    r"picks?|tips?|predictions?|selections?|bets?|markets?|outcomes?|options?|sure|banker|only|straight|str8|outright|"
                    r"best|vip|free|daily|today'?s?|tonight'?s?|tomorrow'?s?|(?:booking )?codes?|my|our|the|a|to|will|for|in|of)\b")
_LINE = re.compile(r"(over|ovr?|o|under|und?|u) ?(\d{1,3}(?:\.\d{1,2})?)|(\d{1,3}\.\d{1,2}) ?(over|under)")
_SIDES = {**dict.fromkeys(("1", "home", "home team", "hw"), "1"), **dict.fromkeys(("2", "away", "away team", "aw"), "2"),
          **dict.fromkeys(("x", "draw", "tie"), "x")}
_DOUBLES = {"1x": "dc1x", "x1": "dc1x", "x2": "dcx2", "2x": "dcx2", "12": "dc12"}


def _name(said: str) -> set[str]:
    return set(words(said))


def _side(said: str, home: str, away: str) -> str:
    """"1", "x" or "2" for "Home", "Arsenal", "Home Arsenal" or "Draw". Empty if it is neither team, could be both, or says more."""
    if said in _SIDES:
        return _SIDES[said]
    if m := re.fullmatch(r"(home|away|draw|[12x]) (.+)|(.+) (home|away|draw|[12x])", said):
        one = _SIDES[m[1] or m[4]]
        return one if len(said) > 3 and _side(m[2] or m[3], home, away) == one else ""       # "1 1" is a score or a handicap
    mine, teams = _name(said), {"1": _name(home), "2": _name(away)}
    if not any(len(w) > 1 and w.isalpha() for w in mine) or "+" in said:
        return ""
    if "/" in said and any(_name(x) in teams.values() for x in said.split("/")):         # "Arsenal/Everton": half-time and full-time
        return ""
    numbers = {k: len(re.findall(r"\d+", x)) for k, x in (("", said), ("1", home), ("2", away))}
    teams = {k: x for k, x in teams.items() if numbers[""] <= numbers[k]}                # "2 de Mayo 2" is not 2 de Mayo
    fits = [k for k, x in teams.items() if mine == x] or [k for k, x in teams.items() if mine <= x]
    return fits[0] if len(fits) == 1 else ""


def _double(said: str, home: str, away: str) -> str:
    """The double chance that these words mean: "Arsenal or draw", "home win or draw", "no draw", "any team to win"."""
    if re.fullmatch(r"no (?:draw|x)|(?:any|either)(?: team)? wins?", said):
        return "dc12"
    if not (m := re.fullmatch(r"(.+?)(?: wins?)? or (.+?)(?: wins?)?", said)):
        return ""
    return _DOUBLES.get("".join(sorted(_side(x, home, away) for x in m.groups())), "")


def read_pick(text: str, home: str = "", away: str = "") -> str:
    """The pick that these words mean for the match of the two teams, as in ``Leg.pick``. Empty if not every word is understood."""
    s = N.plain(text).lower()
    s = re.sub(r"\(? ?\btotal ?= ?[\d.]+ ?\)?", " ", s[m.end():] if (m := _LABEL.match(s)) else s)        # "Over/Under (total=1.5)"
    if re.search(r"(?:^|[\s(])[-+] ?\d|\d ?: ?\d|\bht ?/ ?ft\b|\btime ?/ ?full", s):                      # "Arsenal -1", "1:1"
        return ""
    s = " ".join(re.sub(r"[()\[\]:;,|!?&]+|(?<!\w)-+|-+(?!\w)|\.(?!\w)", " ", s).split())
    s = re.sub(r"\bno goal\b|\bn ?/ ?g\b", "ng", re.sub(r"\bgoal ?/? ?goal\b|\bg ?/ ?g\b", "gg", s))
    title = r"\b(over ?/ ?under|o ?/ ?u) ?(\d+(?:\.\d+)?)"
    s = re.sub(rf"{title}\b(?=.*\b(?:over|under) ?\2\b)", r"\1", s)                                      # "Over/Under 2.5: Over 2.5"
    s = re.sub(rf"{title} (over|under)$", r"\1 \3 \2", s)                                                # "Over/Under 2.5: Over"
    half, s = bool(_HALF.search(s)), _HALF.sub(" ", s)
    many, heads = re.search(r"\b(?:goals?|points?|pts)\b", s), set()
    for kind, head in _HEAD.items():
        s, n = head.subn(" ", s)
        heads |= {kind} if n else set()
    s = " ".join(_NOISE.sub(" ", s).split())
    pick = kind = ""
    if m := _LINE.fullmatch(s):
        line, over = float(m[2] or m[3]), (m[1] or m[4]).startswith("o")
        pick, kind = f"{'over' if over else 'under'}{line:g}" if line % 1 == .5 else "", "goals"        # at 2 a stake can come back
    elif many and (m := re.fullmatch(r"(\d)\+|(\d) or more|at least (\d)", s)):
        pick, kind = f"over{int(m[1] or m[2] or m[3]) - .5:g}", "goals"
    elif re.fullmatch(r"gg(?: yes)?|yes gg", s) or heads == {"both"} and s in ("", "yes"):
        pick, kind = "btts", "both"
    elif re.fullmatch(r"ng(?: yes)?|gg no|no gg", s) or heads == {"both"} and s == "no":
        pick, kind = "nobtts", "both"
    elif m := re.fullmatch(r"(?:(.+) )?(1x|x1|x2|2x|12)(?: (.+))?", s):                                 # "1X (Arsenal or draw)"
        pick, kind = _DOUBLES[m[2]], "double"
        pick = pick if {_double(x, home, away) for x in (m[1], m[3]) if x} <= {pick} else ""
    elif found := _double(re.sub(r" ?/ ?", " or ", s) if "double" in heads else s, home, away):         # not "Home/Draw" alone
        pick, kind = found, "double"
    elif found := _side(re.sub(r" ?\bwins?(?= [12]$|$)|^wins? (?!draw\b|x\b)", "", s), home, away):
        pick, kind = {"1": "home", "x": "draw", "2": "away"}[found], "result"
    if not pick or heads - {kind} or half and kind != "goals":
        return ""
    return f"h1{pick}" if half else pick


# Words about a market that are in no team's name: where the first one stands, the name beside it ends. "or", "and" ... go with them
_JOINED = r"(?<![\w.])(?:(?:or|and|with|plus|by|for|in|at|the|no|not) )*"
_MARK = re.compile(
    _JOINED + r"(?:(?:over|under)(?! ?-?(?:1[4-9]|2[0-3])\b(?!\.))(?: ?\d{1,3}(?:\.\d+)?)?|(?:ovr?|und?|[ou]) ?\d{1,3}\.\d+|gg|ng|"
    r"g ?/ ?g|btts|bts|(?:both |1st |first )?(?:teams? )?(?:to )?score(?:s|d|r|rs)?|(?:team )?goals?|team totals?|pts|points?|\d\+|"
    r"at least \d|\d or more|(?:1st |2nd |first |second )?(?:half|halves)|ht|ft|fhg?|[12]h|h[12]|full ?-? ?time|quarters?|q[1-4]|"
    r"periods?|minutes?|mins?|(?:injury|stoppage|extra) time|1 ?x ?2|1x|x1|x2|2x|3 ?-? ?way|double ?-? ?chance|dc(?! united)|dnb|no bet|"
    r"money ?line|ml|[12x] ?/ ?[12x]|handicap|hcp|spread|asian|[-+]\d+(?:\.\d+)?|\d ?[-:] ?\d|margin|exact|correct|multi ?-? ?goals?|"
    r"odd ?/ ?even|clean ?sheet|nil|qualify|anytime|race to|corners?|cards?|(?:total )?bookings?(?= ?(?:points?|over|under))|shots?|"
    r"offsides?|fouls?|penalt\w+|tackles?|saves?|throw ?-? ?ins?|(?:goal|free) ?-? ?kicks?|assists?|rebounds?|steals?|blocks?|threes|"
    r"3 ?-? ?pointers?|aces|sets?|yards|touchdowns?)(?!\w)", re.IGNORECASE)
_WEAK_MARK = re.compile(_JOINED + r"(?:home|away|draw|(?:to )?(?:win|wins|winner)|yes|no|any|either|both|total|result|or)(?!\w)",
                        re.IGNORECASE)
_ONLY = re.compile(r"1x|x1|x2|2x|12|[12x]|hw|aw", re.IGNORECASE)


# ---------------------------------------------------------------- odds, days and times
_PRICE = r"(\d{1,4}(?:\.\d{1,3})?)(?![\w.,]*\d|\w)"
_WHOLE = re.compile(rf"\b(?:combined|total|accumulated|overall|acca|accumulator|slip) odds? ?[:=-]? ?{_PRICE}", re.IGNORECASE)
_ODDS = re.compile(rf"@ ?{_PRICE}|\bodds? ?[:=-]? ?(?:of )?{_PRICE}|(?<![\w.]){_PRICE} odds?\b", re.IGNORECASE)
_AT_END = re.compile(r"(?<![\w.,/+-])\(? ?(\d{1,3}\.\d{1,3}) ?\)?$")                            # "GG 1.65", but not "Over 2.5"
_NO_PRICE = re.compile(r"(?:\b(?:over|under|ovr?|und?|o|u|total|line|handicap|hcp|spread|ah)|[-+/=]) ?\(?$", re.IGNORECASE)
_MONEY = re.compile(r"(?:\b(?:ghs|gh|ngn|usd|eur)|[\u20b5\u20a6$\u20ac\u00a3]) ?\d[\d.,]*|\b\d[\d.,]* ?(?:ghs|cedis?|ngn|naira|usd)\b",
                    re.IGNORECASE)
_PERCENT = re.compile(r"\(?\b\d{1,3}(?:\.\d+)? ?%\)?(?: ?(?:implied|chance|probability|confidence|sure))*", re.IGNORECASE)
_CODE = re.compile(r"(?i:sharecode=)([A-Za-z0-9]{4,12})|"
                   r"(?i:\bcode\b)(?: is)?[ :#=-]*((?=[A-Z]*\d)[A-Z0-9]{5,8}|(?<=[:#=-])[A-Z]{6}|(?<=[:#=-] )[A-Z]{6})\b")
_AROUND_CODE = re.compile(r"\b(?:sporty ?bet|1x ?bet|bookings?|codes?|ghana|gh|my|the|this|here|is|load|use|new|slip|ticket|for|on|in|"
                          r"today'?s?)\b|\W|_", re.IGNORECASE)
_URL = re.compile(r"\bhttps?://\S+|\bwww\.\S+", re.IGNORECASE)
_MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
_WEEKDAY = r"(?<!sheffield )(?<!sheff )(?:mon|tues?|wed(?:nes)?|thu(?:rs)?|fri|sat(?:ur)?|sun)(?:day)?"
_DAY = re.compile(rf"\b(?P<w>{_WEEKDAY}\.?,? +)?(?:(?P<y0>20\d\d)-(?P<m0>\d\d)-(?P<d0>\d\d)|"
                  rf"(?P<d1>\d{{1,2}}) ?(?P<sep>[/.-]) ?(?P<m1>\d{{1,2}})(?:(?P=sep)(?P<y1>\d{{4}}|\d{{2}}))?(?![\d.]*\d)|"
                  rf"(?P<d2>\d{{1,2}})(?:st|nd|rd|th)? (?:of )?(?P<m2>{_MONTH})\.?(?:,? (?P<y2>20\d\d))?|"
                  rf"(?P<m3>{_MONTH})\.? (?P<d3>\d{{1,2}})(?:st|nd|rd|th)?\b(?!:)(?:,? (?P<y3>20\d\d))?)", re.IGNORECASE)
_ZONES = {"gmt": 0, "utc": 0, "wat": 60, "bst": 60, "cet": 60, "cat": 120, "sast": 120, "cest": 120, "eat": 180}      # ahead of Ghana
_TIME = re.compile(rf"\b(?:(\d{{1,2}}):(\d{{2}})(?::\d{{2}})?|(\d{{1,2}})(?:[.](\d{{2}}))?(?= ?[ap]\.?m\b))(?: ?([ap])\.?m\b\.?)?"
                   rf"(?: ?\(?({'|'.join(_ZONES)})\b\)?)?(?: ?h(?:rs)?\b)?", re.IGNORECASE)
_IDLE = re.compile(rf"\b(?:kick ?-? ?off|k\.?o|time|date|gmt|{_WEEKDAY})\b[:.]?", re.IGNORECASE)


@dataclass
class _Line:
    raw: str
    text: str = ""                  # what is left of it without its number, odds, day and time
    block: int = 0                  # the lines between two empty ones, or from one number to the next
    odds: float | None = None
    day: date | None = None
    minute: int | None = None
    home: str = ""                  # of the line of a match
    away: str = ""
    said: str = ""                  # what the line says about a market
    title: bool = False             # "TODAY'S OVER 2.5 TIPS"
    tight: bool = False
    beside: tuple[str, ...] = ()    # taken for a competition, but with a word that isn't one


def _number(said: str) -> float | None:
    return x if 1 < (x := float(said)) < 100_000 else None


def _date(m: re.Match, today: date) -> date | None:
    """The day that is meant. Without a year the nearest one, and only if a slip of these days can mean it: "9/10" is often a score."""
    year, month, day = (m[f"{part}0"] or m[f"{part}1"] or m[f"{part}2"] or m[f"{part}3"] for part in "ymd")
    if m["m1"] and not (m["w"] or year or m["sep"] == "/"):
        return None                                                                               # 2.5 goals, or 2-1
    month = int(month) if month.isdigit() else _MONTHS.index(month[:3].lower()) + 1
    found = []
    for y in [int(year) % 100 + 2000] if year else [today.year - 1, today.year, today.year + 1]:
        try:
            found.append(date(y, month, int(day)))
        except ValueError:
            continue
    if m["sep"] == "/" and not (m["w"] or year or "0" in m[0]) and max(int(day), month) < 3 and not _TIME.search(m.string):
        return None                                                               # 1/1, 1/2: half-time and full-time. 01/01 is a day
    near = min(found, key=lambda d: abs((d - today).days), default=None)
    return near if near and (year or -14 <= (near - today).days <= 62) else None


def _take_day(line: _Line, today: date) -> None:
    """Take the day and the time out of the line's text."""
    for m in _DAY.finditer(line.text):
        if found := _date(m, today):
            line.day, line.text = found, f"{line.text[:m.start()]} {line.text[m.end():]}"
            break
    for word, days in (("today", 0), ("tonight", 0), ("tomorrow", 1)):
        if line.day is None and re.search(rf"\b{word}\b(?!')", line.text, re.IGNORECASE):
            line.day = today + timedelta(days=days)
            line.text = re.sub(rf"\b{word}\b", " ", line.text, flags=re.IGNORECASE)
    for m in _TIME.finditer(line.text):
        hour, minute, half = int(m[1] or m[3]), int(m[2] or m[4] or 0), (m[5] or "").lower()
        if minute < 60 and (1 <= hour <= 12 if half else hour < 24):
            line.minute = (hour % 12 + 12 * (half == "p") if half else hour) * 60 + minute - _ZONES.get((m[6] or "").lower(), 0)
            line.text = f"{line.text[:m.start()]} {line.text[m.end():]}"
            break
    line.text = _trim(_IDLE.sub(" ", line.text))


def _take_odds(line: _Line) -> None:
    """Take the odds out of the line's text."""
    line.text = _PERCENT.sub(" ", _MONEY.sub(" ", line.text))
    if m := _ODDS.search(line.text):
        line.odds, line.text = _number(m[1] or m[2] or m[3]), f"{line.text[:m.start()]} {line.text[m.end():]}"
    line.text, found = _trim(line.text), []
    while (m := _AT_END.search(line.text)) and not _NO_PRICE.search(line.text[:m.start()]):
        found.append(_number(m[1]))
        line.text = _trim(line.text[:m.start()])
    line.odds = line.odds or (found[0] if len(found) == 1 else None)                                # "1.50 4.20 6.50" is a list of prices
    if _MONEY_LINE.match(line.text):
        line.odds = None                                                                            # "To win 60.10"


# ---------------------------------------------------------------- the match of a line
_VS = re.compile(r"(?:^|\s)(?:v ?/ ?s|vs?\.?|versus|against)(?=\s|$)", re.IGNORECASE)
_DASH = re.compile(r" - | x | @ | \| |(?<=[^\W\d])[-/](?=[^\W\d])", re.IGNORECASE)      # also inside of names: only the caller knows
_APART = re.compile(r"[|;,()\[\]]+|(?<!\d):|:(?!\d)| - ")
_BRACKET = re.compile(r"\(([^()]{1,40})\)")
_CONTEST = re.compile(r"\b(?:league|liga|ligue|lig|serie|bundesliga|cup|copa|coupe|coppa|pokal|trophy|division|championship|premiership|"
                      r"superliga|super ?lig|premier|primera|primeira|segunda|eredivisie|eliteserien|allsvenskan|ekstraklasa|laliga|epl|"
                      r"efl|usl|mls|ucl|uel|uefa|fifa|caf|afcon|world|euros?|nations|conference|friendl\w+|qualif\w+|play-?offs?|group|"
                      r"round|stage|nba|ncaa\w*|nfl|nhl|atp|wta|football|soccer|basketball|tennis|hockey)\b", re.IGNORECASE)
_TITLE = re.compile(r"\b(?:tips|picks|predictions|selections|bets|today'?s|tomorrow'?s|daily|vip|free|specials?|bankers|slip|"
                    r"accumulators?|acca|ticket|rollover)\b", re.IGNORECASE)
_TALK = re.compile(r"\b(?:scored|conceded|won|lost|drew|have|has|had|averag\w+|unbeaten|meetings?|because|since|reasons?|analysis|form|"
                   r"stats?|h2h|last \d+|\d+ (?:out )?of (?:the(?:ir)? )?(?:last )?\d+)\b", re.IGNORECASE)
_MONEY_LINE = re.compile(r"(?:total )?stake|(?:potential|possible|max\w*|total|to) (?:win\w*|return\w*|payout)|payout|returns?|bonus|"
                         r"win bonus|gift|(?:ft |ht |final )?(?:score|result)s?\b(?=.*\d)|(?:ticket|bet|game|event|match|slip) ?(?:id|"
                         r"no|code|slip)|status|settled|(?:won|lost|void|pending|cash ?out|share|sport|market$|outcome$)(?!\w)",
                         re.IGNORECASE)


def _place(said: str) -> bool:
    """Whether these words name a country or a competition: "England", "Premier League"."""
    return bool(_CONTEST.search(said)) or not BM._title(said)[0]


def _cut(said: str, first: bool) -> tuple[str, list[str]]:
    """The team in one piece of text, and what the piece says about a market. ``first``: it is the team before the "vs"."""
    said = re.sub(r"^\d{1,2} (?=\D)", "", said) if first else said
    marks = sorted((m.span() for x in (_MARK, _WEAK_MARK) for m in x.finditer(said)))
    if _ONLY.fullmatch(said) or not re.search(r"[^\W\d_]{2}", said):
        return "", []
    if not marks:
        m = None if first else re.fullmatch(rf"(.+?) ({_ONLY.pattern})", said, re.IGNORECASE)      # "Everton 1"
        return (m[1], [m[2]]) if m else (said, [])
    head, tail = (x if re.search(r"[^\W\d_]", x) else "" for x in (_trim(said[:marks[0][0]]), _trim(said[max(end for _, end in marks):])))
    if not first:
        return head, [said[marks[0][0]:]] if head else []
    return (tail, [said[:-len(tail)]]) if tail else (head, [said] if head else [])                     # "GG Arsenal", "Arsenal to win"


def _pieces(said: str, first: bool, home: str, match: Callable[[str, str], bool]) -> list[str]:
    """One side of the "vs" in pieces. A bracket stays with the name before it if it can only be a part of that: "Belgrano (Cordoba)",
    "Miami (OH)", "Arsenal (W)", but not "Everton (GG)", "Everton (Arsenal)" or "Everton (England)"."""
    def inside(m: re.Match) -> str:
        what, before = m[1].strip(), _APART.split(said[:m.start()])[-1]
        if not first and match(home, f"{before} {what}"):
            return f" {what} "
        if first and _place(what) and not said[m.end():].strip():                       # "Arsenal (England)"
            return " "
        marked = _MARK.search(what) or _WEAK_MARK.search(what) or _ONLY.fullmatch(what) or _name(what) in (_name(home), _name(before))
        return m[0] if marked or _place(what) or not _NOISE.sub("", what.lower()).strip() else f" {what} "

    return [x for x in map(_trim, _APART.split(_BRACKET.sub(inside, said))) if x]


def _teams(said: str, match: Callable[[str, str], bool], loose: bool) -> tuple[str, str, str, bool, tuple[str, ...]] | None:
    """(home, away, what the line says besides, ``Leg.tight``, ``_Line.beside``) of a line that has a match. ``loose``: a dash between two
    names is enough, because no match of the text is written with "vs"."""
    sure = list(_VS.finditer(said))
    if len(sure) > 1:
        return None
    likely = []
    for cut in sure or islice(_DASH.finditer(said), 8):
        home, away, tight = "", "", False
        before = _pieces(said[:cut.start()], True, "", match)
        for i in range(len(before))[::-1]:
            home, more = _cut(before[i], True)
            if home:
                before[i:i + 1], tight = more, bool(more)
                break
        after = _pieces(said[cut.end():], False, home, match) if home else []
        for i, one in enumerate(after):
            away, more = _cut(one, False)
            if away:
                tight = tight or bool(more)
                away, again = _twice(away, home, match) if more or i + 1 < len(after) else (away, "")
                after[i:i + 1] = [f"{again} {more[0]}".strip(), *more[1:]] if more else [again] if again else []
                break
        if not away:
            continue
        # beside the teams: a pick, and a competition or a place, which is left out. Everything else has to be understood too
        own = [x for x in (*before, *after) if _MARK.search(x) or _WEAK_MARK.search(x) or not _place(x)]
        if cut[0].strip() == "@":                                                       # Lakers @ Celtics is played in Boston
            home, away = away, home
        found = home, away, " ".join(own), tight, tuple(
            x for x in (*before, *after) if x not in own and BM._title(_CONTEST.sub(" ", x))[0])
        if sure or match(home, away):
            return found
        if cut[0] == " - " and not any(map(_place, (home, away))) and all(x[0].isupper() and len(x.split()) < 5 for x in (home, away)):
            likely.append(found)
    return likely[0] if loose and len(likely) == 1 else None


# words that say little about whose name it is
_COMMON = re.compile(r"united|city|town|county|real|atletico|athletic|deportivo|deportes|sport\w*|club|union|racing|rovers|wanderers|"
                     r"rangers|albion|stars?|red|san|santa|st|nacional|universidad|dynamo|dinamo|inter|north|south|east|west|central|"
                     r"state|women|ladies|w|u?\d\d|under|youth|reserves|ii|b")


def _twice(away: str, home: str, match: Callable[[str, str], bool]) -> tuple[str, str]:
    """(the away team, the team that the pick is about) of "Leeds vs Fulham Fulham to win" and "Leeds vs Fulham Leeds over 1.5"."""
    parts, other, found = away.split(), _name(home), []
    for i in range(1, len(parts)):
        head, tail = " ".join(parts[:i]), " ".join(parts[i:])
        mine = _name(tail)
        if mine and (mine <= _name(head) or not match(home, away) and (
                mine == other or mine <= other and not all(map(_COMMON.fullmatch, mine)))):
            found.append((tail.lower() not in (home.lower(), head.lower()), i, head, tail))
    return min(found)[2:] if found else (away, "")


def _market(line: _Line, names: set[str]) -> str:
    """What a line without a match says about a market, or an empty text. ``names``: the words of every team in the text."""
    said = line.text
    label = _LABEL.match(said)
    if _ONLY.fullmatch(said[label.end():].strip() if label else said):
        return said
    marked, weak = _MARK.search(said), _WEAK_MARK.search(said)
    if not (marked or weak) or not label and (_TALK.search(said) or _MONEY_LINE.match(said) and not marked):
        return ""                                                                       # "Both teams scored in 5 of the last 6"
    left = {w for w in words(_NOISE.sub(" ", _WEAK_MARK.sub(" ", _MARK.sub(" ", said)).lower())) if len(w) > 1 and w not in names}
    return said if len(left) < (4 if marked else 2) else ""                             # "Let's win big today" is talk


def _heading(said: str) -> bool:
    """Whether a line that is not understood can be the name of a market: it is short, and neither a competition nor talk."""
    left = re.findall(r"[^\W\d_]+", _NOISE.sub(" ", said.lower()))
    return 0 < len(left) < 4 and not (_place(said) or _TALK.search(said) or _MONEY_LINE.match(said))


# ---------------------------------------------------------------- which line belongs to which match
def _read(said: list[str], home: str, away: str) -> list[tuple[str, int, int]] | None:
    """The picks in what is said about one match, each with its first and its last text (from 0). None if a part of it is not understood:
    "2nd half" above "Over 1.5" means something else than "Over 1.5"."""
    out, start = [], 0
    while start < len(said):
        for end in range(len(said), start, -1):
            if pick := read_pick(" ".join(said[start:end]), home, away):
                break
        else:
            return None
        if pick not in (x for x, *_ in out):
            out.append((pick, start, end))
        start = end
    return None if len({pick.startswith("h1") for pick, *_ in out}) > 1 else out


def _whole(title: str) -> bool:
    """Whether a title has nothing but picks: "OVER 2.5 TIPS", "GG and Over 1.5". "1ST HALF TIPS" is only a part of the picks below it."""
    return bool(read_pick(title)) or all(map(read_pick, re.split(r"(?i)\band\b|[&+,/|]", title)))


def _orders(lines: list[_Line], at: list[int], about: list[int]) -> list[list[list[int]]]:
    """The usual orders of a slip: for each of them, the lines about a market that belong to the 1st, 2nd ... match. ``at``: the lines
    of the matches. ``about``: those about a market, without the titles."""
    between = [[i for i in about if a < i < b] for a, b in pairwise(at)]
    lead, tail = [i for i in about if i < at[0]], [i for i in about if i > at[-1]]
    out = [[*between, tail], [lead, *between]]                                          # every pick after its match, or before it
    if lead and tail and all(len(x) == len(lead) + len(tail) for x in between):         # a part of it before and a part after, as SportyBet
        cut = [lead, *(y for x in between for y in (x[:len(tail)], x[len(tail):])), tail]
        out.append([a + b for a, b in zip(cut[::2], cut[1::2], strict=True)])
    if lead and not any(_strange(lines, m) for m in at):                                # one line above a list of matches
        out.append([[i for i in about if i < m][-1:] for m in at])
    return out


def _strange(lines: list[_Line], m: int) -> bool:
    """Whether the line below a match says something that is not understood at all: it may be the pick."""
    below = lines[m + 1] if m + 1 < len(lines) else None
    return bool(below and below.text and not (below.home or below.said or _place(below.text)))


def _share(lines: list[_Line], at: list[int]) -> tuple[list[list[tuple[str, int, int]] | str], list[list[int]]]:
    """The picks of each match (see ``_read``), or why it has none, and its lines about a market."""
    about = [i for i, x in enumerate(lines) if x.said and not x.home and not x.title]
    title = [next((i for i in range(m)[::-1] if lines[i].title), None) for m in at]     # the one above each match

    def way(order: list[list[int]], strict: bool = True) -> tuple[int, list, list] | None:
        if any(strict or not _whole(lines[i].said) for i in about if not any(i in x for x in order)):
            return None                                                                 # a pick, or a part of one, would be nobody's
        full, picks = [], []
        for m, rest, top in zip(at, order, title, strict=True):
            own = bool(rest or lines[m].said)
            if top is not None and (not _strange(lines, m) if _whole(lines[top].said) and not own else own and not _whole(lines[top].said)):
                rest = [top, *rest]
            full.append(rest)
            picks.append(_read([lines[i].said for i in (m, *rest) if lines[i].said], lines[m].home, lines[m].away))
        return sum(map(bool, picks)), picks, full

    ways, blocks = [], [lines[m].block for m in at]
    if len(set(blocks)) == len(at):                                                     # empty lines or numbers part the matches
        ways = [way([[i for i in about if lines[i].block == b] for b in blocks], strict=False)]
    if not (ways and ways[0] and ways[0][0] == len(at)):
        ways = [x for x in (*ways, *map(way, _orders(lines, at, about))) if x]
    if not ways:
        return [ORDER] * len(at), [[] for _ in at]
    best = [x for x in ways if x[0] == max(n for n, *_ in ways)]                        # two ways that read as many picks, but others:
    codes = [[x and [pick for pick, *_ in x] for x in picks] for _, picks, _ in best]   # nobody can tell
    return [ORDER if any(c[k] != codes[0][k] for c in codes) else WORDS if x is None else x or NONE
            for k, x in enumerate(best[0][1])], best[0][2]


def _solo(line: _Line, team: Callable[[str], bool]) -> Leg | None:
    """A tip that names one team only: "Arsenal to win", "Barcelona or draw", "GG Napoli". The pick is that of a match in which it is
    ``home``. "Real Madrid over 1.5" can mean the goals of Real Madrid or of both teams, so it has no pick."""
    said = " ".join(_APART.sub(" ", line.said).split())
    for first in (False, True):
        name = re.sub(r"(?i)^or | or$", "", _cut(said, first)[0])
        if name and team(name):
            rest = said.replace(name, " ")
            pick = read_pick(said, name) or (x if (x := read_pick(rest)) in ("btts", "nobtts") else "")
            if re.search(r"(?i)\b(?:home|away|hw|aw|[12]x?|x[12]|12)\b", rest):       # at home or away? The text names no other team
                pick = ""
            return Leg(name, "", pick, said, "" if pick else WORDS, line.odds, line.day, line.minute)
    return None


# ---------------------------------------------------------------- the whole text
def _split(said: str) -> list[str]:
    """The tips of a line that has several of them: "Arsenal vs Everton over 2.5, Chelsea vs Spurs GG"."""
    many = len(_VS.findall(said))
    for cut in (r"[|;]", r"[|;,]", r"[|;,+&]|\band\b"):
        parts = [x.strip() for x in re.split(cut, said) if x.strip()]
        if len(parts) > 1 and (all(len(_VS.findall(x)) < 2 for x in parts) if many > 1 else many == 0 and all(
                (_MARK.search(x) or _WEAK_MARK.search(x)) and (_cut(x, False)[0] or _cut(x, True)[0]) for x in parts)):
            return [y for x in parts for y in _split(x)]
    return [said]


def _whole_lines(text: str) -> list[tuple[str, str]]:
    """[(as pasted, cleaned)] of the lines, "" for an empty one. "Arsenal", "vs" and "Everton" on three lines are put together."""
    out = []
    for raw in text[:LONGEST].splitlines()[:LINES]:
        shown = re.sub(rf"^(?:{_CHAT.pattern})", "", _clean(raw), flags=re.IGNORECASE)
        above = out[-1][1] if out else ""
        if above and shown and (_VS.match(shown) and not _VS.search(above) or re.search(rf"(?:{_VS.pattern})$", above, re.IGNORECASE)):
            out[-1] = f"{out[-1][0]}\n{raw.strip()}", f"{out[-1][1]} {shown}"
        else:
            out.append((raw.strip(), shown))
    return out


def _lines(text: str, today: date) -> tuple[list[_Line], float | None, str]:
    """The lines with their odds, days and times taken out, the combined odds, and a booking code."""
    lines, total, code, block, asked, before = [], None, "", 0, "", 0
    pasted = _whole_lines(text)
    first = next((i for i, (_, x) in enumerate(pasted) if _VS.search(x) or _DASH.search(x)), 0)
    alone = {i: int(m[1]) for i, (_, x) in enumerate(pasted) if (m := re.fullmatch(r"\(?(\d{1,2})[.)]*", x))}
    counted = min(alone, default=first) < first and [*alone.values()] == [*range(1, len(alone) + 1)]    # 1, 2, 3 above the matches
    for i, (raw, shown) in enumerate(pasted):
        if m := _WHOLE.search(shown):
            total, shown = _number(m[1]) or total, _trim(shown.replace(m[0], " "))
        if m := _CODE.search(shown) or asked and re.fullmatch(r"([A-Z0-9]{5,8})()", shown):
            code, lines = code or m[1] or m[2], lines[:before] if asked == "alone" else lines      # also without "BOOKING CODE" above it
            shown = shown.replace(m[0], " ") if _AROUND_CODE.sub("", _URL.sub(" ", shown.replace(m[0], " "))) else ""
        asked, before = "", len(lines)
        if re.search(r"\bcodes?\b", shown, re.IGNORECASE):
            asked = "said" if _AROUND_CODE.sub("", shown) else "alone"
        shown = _URL.sub(" ", shown).strip()
        m = None if i in alone else _NUMBERED.match(shown)
        bare = ("" if counted else str(alone[i])) if i in alone else shown[m.end():] if m else shown
        if not bare or m and m[0].strip("|- "):                                         # an empty line, or the number of the next pick
            block += 1
        for part in _split(re.sub(r"^\(([^()]*)\)$", r"\1", bare)):
            line = _Line(raw, part, block)
            _take_odds(line)
            _take_day(line, today)
            if line.text or line.odds or line.day or line.minute is not None:
                lines.append(line)
    return lines, total, code


def _given(lines: list[_Line], at: list[int], what: str) -> list:
    """The day or the time (``what``) of every match: from its own line, or from a line of its own beside it. That line belongs to the match
    of its block. Without empty lines it stands below every match, or above it and counts until the next one: the first and the last
    match tell which. If they don't, nothing is guessed."""
    has = [i for i, x in enumerate(lines) if getattr(x, what) is not None and not x.home]
    of = {lines[m].block: m for m in at}
    leads = [i for i in has if of.get(lines[i].block, i + 1) > i]                       # a heading, or on top of its block
    apart, below, above = len(of) == len(at), any(i > at[-1] for i in has), any(i < at[0] for i in has)
    out = []
    for m, end in zip(at, [*at[1:], len(lines)], strict=True):
        near = []
        if apart:
            near = [i for i in has if lines[i].block == lines[m].block][:1] or [i for i in leads if i < m][-1:]
        elif below:
            near = [i for i in has if m < i < end] or [i for i in has if i < at[0]][-1:]
        elif above:
            near = [i for i in has if i < m][-1:]
        own = getattr(lines[m], what)
        out.append(own if own is not None else getattr(lines[near[0]], what) if near else None)
    return out


def read(text: str, match: Callable[[str, str], bool] = lambda home, away: False, team: Callable[[str], bool] = lambda name: False,
         today: date | None = None) -> Slip:
    """The picks of a pasted slip. ``match`` and ``team`` say what the app knows (see above), ``today`` is the day in Ghana."""
    text = str(text).rstrip()
    cut = len(text) > LONGEST or len(text.splitlines()) > LINES
    lines, total, code = _lines(text, today or date.today())
    if not code and len(lines) == 1 and re.fullmatch(r"(?=.*\d)[A-Z0-9]{5,8}|[A-Z]{6}", lines[0].text) and not team(lines[0].text):
        return Slip(code=lines[0].text, cut=cut)
    loose = not any(_VS.search(x.text) for x in lines)
    for line in lines:
        if found := _teams(line.text, match, loose):
            line.home, line.away, line.said, line.tight, line.beside = found
    for one, two in pairwise(lines):                                                    # the two teams of a match below each other
        if not (one.home or two.home) and one.text and two.text and match(one.text, two.text):
            one.home, one.away, one.odds, two.text = one.text, two.text, one.odds or two.odds, ""
    names = {w for x in lines for w in words(f"{x.home} {x.away}")}
    legs: dict[int, list[Leg]] = {}
    picked = any(re.match(r"(?i)picks? ?[:|]", x.text) for x in lines)                  # then "Outcome: Away" is how it ended
    for i, line in enumerate(lines):
        if not line.home and not (picked and re.match(r"(?i)(?:outcome|result)s? ?[:|]", line.text)) and (said := _market(line, names)):
            line.said, line.title = said, bool(_TITLE.search(said)) and not _LABEL.match(said)
            if not line.title and (tip := _solo(line, lambda x: team(x) and not set(words(x)) <= names)):
                legs[i], line.said = [tip], ""
    at = [i for i, x in enumerate(lines) if x.home]
    for i, line in enumerate(lines):
        if at and not (line.home or line.said or i in legs) and _heading(line.text):
            above, below = (next((x for x in side if x.home or x.said), None) for side in (lines[:i][::-1], lines[i + 1:]))
            if above and below and (above.home and not below.home or below.home and not above.home and any(x.said for x in lines[:at[0]])):
                line.said = line.text                                                   # "Tackles" above "Over 3.5": those are no goals
    odds = [i for i, x in enumerate(lines) if x.odds]
    if len(at) > 1 and len(odds) == 1 and not (lines[odds[0]].home or lines[odds[0]].said):
        total, lines[odds[0]].odds = total or lines[odds[0]].odds, None                 # the only odds, and of no pick: those of all
    shown = [i for i, x in enumerate(lines) if x.home or x.said or i in legs]
    for i in odds:                                                                      # odds on a line of their own go with the line above
        if i not in shown and shown and not lines[i].text:
            for x in [x for x in shown if x < i][-1:] if odds[0] > shown[0] else [x for x in shown if x > i][:1]:
                lines[x].odds = lines[x].odds or lines[i].odds
                if x in legs:
                    legs[x] = [replace(leg, odds=leg.odds or lines[i].odds) for leg in legs[x]]
    used = set(legs)
    picks, order = _share(lines, at) if at else ([], [])
    days, times = (_given(lines, at, what) if at else [] for what in ("day", "minute"))
    for k, (m, found) in enumerate(zip(at, picks, strict=True)):
        line, own = lines[m], [x for x in (m, *order[k]) if lines[x].said]
        problem, found = (found, [("", 0, len(own))]) if isinstance(found, str) else ("", found)
        used |= {m, *own}
        legs[m] = []
        for pick, start, end in found:
            paid = {lines[x].odds for x in ({m, *own} if len(found) == 1 else own[start:end])} - {None}
            legs[m].append(Leg(line.home, line.away, pick, " ".join(lines[x].said for x in own[start:end]), problem,
                               paid.pop() if len(paid) == 1 else None, days[k], times[k], line.tight))
    rest = dict.fromkeys(y for i, x in enumerate(lines) for y in (x.beside if i in used else [x.raw] if x.text else ()))
    all_ = tuple(leg for i in sorted(legs) for leg in legs[i])
    return Slip(all_[:MOST], total, code, tuple(rest), cut or len(all_) > MOST)
