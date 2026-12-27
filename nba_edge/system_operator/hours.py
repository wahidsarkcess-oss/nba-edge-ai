"""The time of day in a request, in Ghana time: "this evening", "tonight", "after 6pm", "between 3pm and 6pm", "at 20:00".

A time of day is a pair of minutes after midnight, from (included) and to (not included). One that ends before it begins goes
past midnight: "tonight" is 18:00 to 06:00, so the NBA games that begin at 01:00 in Ghana belong to it. Rules only; what is
not clear is asked about.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()  # this file as imported (freshness.py)

DAY = 24 * 60
NIGHT_ENDS = 6 * 60  # "tonight" and "after 6pm" reach to six in the morning
# the words for a part of the day; the hours are the Accumulator Builder's, and a night begins with its evening
MORNING, AFTERNOON, EVENING, NIGHT, SMALL_HOURS = (360, 720), (720, 1080), (1080, DAY), (1080, NIGHT_ENDS), (0, NIGHT_ENDS)
DAYTIME = (360, 1080)

Clock = tuple[int, int]


def text(clock: Clock) -> str:
    """ "18:00 to 23:59": the first and the last minute that count."""
    last = (clock[1] - 1) % DAY
    return f"{clock[0] // 60:02d}:{clock[0] % 60:02d} to {last // 60:02d}:{last % 60:02d}"


def contains(clock: Clock | None, minute: int) -> bool:
    """Whether a minute of the day falls in a time of day."""
    if clock is None:
        return True
    a, b = clock
    return a <= minute < b if a < b else minute >= a or minute < b


def valid(clock) -> bool:
    return (
        isinstance(clock, tuple)
        and len(clock) == 2
        and all(isinstance(m, int) and not isinstance(m, bool) for m in clock)
        and 0 <= clock[0] < DAY
        and 0 < clock[1] <= DAY
        and clock[0] != clock[1]
    )


@dataclass
class Hours:
    clock: Clock | None = None
    today: bool = False  # the words say today too: "tonight", "this evening"
    whole_day: bool = False  # "any time"
    spans: list[tuple[int, int]] = field(default_factory=list)  # the parts of the text that were read
    asks: list[str] = field(default_factory=list)


# one time: 6pm, 6:30 pm, 6.30pm, 18:00, noon, midnight
_TIME = re.compile(
    r"(?<![\w.:])(?:(?P<h>\d{1,2})(?:[:.](?P<m>\d{2}))?\s*(?P<ap>[ap])\.?\s?m\b\.?"
    r"|(?P<h24>\d{1,2}):(?P<m24>\d{2})(?::\d{2})?(?![\w:]|\.\d)"
    r"|(?P<word>noon|midday|midnight)\b)"
)
# the first time of a range may leave out am and pm: "6-9pm", "between 6 and 9pm"
_SHORT = r"(?<![\w.:/-])(?P<n>\d{1,2})(?:[:.](?P<nm>\d{2}))?(?=\s*(?:-|\u2013|to|and|till?|until)\s*\u00a7)"
_ZONE = (
    r"\s*(?:(?P<ours>gmt|utc|z\b|(?:in\s+)?(?:ghana|accra)(?:\s+time)?|(?:my|our|local)\s+time)"
    r"|(?P<other>(?:e[sd]?t|p[sd]?t|c[sd]t|bst|cet|cest|wat|eat|ist|sast)\b|(?:uk|us|usa|london|nigerian?|lagos|new\s+york|eastern|"
    r"pacific|european?|spanish|german|indian?|south\s+african?)\s+time))\b"
)
_ROUGHLY = r"(?:about|around|approx(?:imately)?)\s+"
_ABOUT = rf"(?:{_ROUGHLY})?"
_T = r"\u00a7\u00b7*"  # a time, once ``_marked`` has put a mark in its place
_BETWEEN = rf"(?:\b(?:between|from)\s+)?{_ABOUT}{_T}\s*(?:-|\u2013|&|\b(?:and|to|till?|until|up\s+to|through)\b)\s*{_ABOUT}{_T}"
# the negated words first: "no later than 9pm" holds "later than 9pm"
_NOT_BEFORE = rf"\b(?:not|no|never)\s+(?:before|earlier\s+than)\s+{_ABOUT}{_T}"
_NOT_AFTER = rf"\b(?:not|no|never)\s+(?:after|later\s+than)\s+{_ABOUT}{_T}"
_SINCE = (
    rf"\b(?:at\s+or\s+after|after|from|past|later\s+than|since|"
    rf"(?:start(?:s|ing)?|begin(?:s|ning)?)\s+(?:at|from))\s+{_ABOUT}{_T}(?:\s+(?:onwards?|and\s+(?:later|after|beyond)|or\s+later))?"
    rf"|{_T}\s*(?:\+|\bonwards?\b|\bupwards\b|\b(?:or|and)\s+(?:later|after|beyond)\b)"
)
_UNTIL = (
    rf"\b(?:before|earlier\s+than|until|till?|up\s+to|by)\s+{_ABOUT}{_T}"
    rf"|{_T}\s*\b(?:or|and)\s+(?:earlier|before)\b"
)
_AT = rf"(?:@\s*|\b(?:at|for)\s+)?(?:exactly\s+)?{_T}"

_THIS = r"(?P<this>\bthis\s+|\btoday'?s?\s+|\blater\s+(?:this|today)\s+)?"
_PARTS = (
    (rf"{_THIS}\b(?:early\s+|late\s+|mid[-\s]?)?mornings?\b", MORNING),
    (rf"{_THIS}\b(?:early\s+|late\s+|mid[-\s]?)?afternoons?\b", AFTERNOON),
    (rf"{_THIS}\b(?:early\s+|late\s+)?evenings?\b", EVENING),
    (r"(?P<this>\btonight'?s?\b|\blater\s+tonight\b)", NIGHT),
    (rf"{_THIS}\b(?:late[-\s]+nights?|over[-\s]?nights?|(?:small|early)\s+hours)\b", SMALL_HOURS),
    (rf"{_THIS}(?<!\blast\s)\bnight(?:[-\s]?time|s)?\b", NIGHT),
    (rf"{_THIS}\b(?:during\s+(?:the\s+)?day|day[-\s]?time)\b", DAYTIME),
)
_LEAD = r"(?:\b(?:in|for|during|at|on)\s+)?(?:\bthe\s+)?"
# "Good morning, give me 5 legs", "Evening boss, 5 legs": a greeting, not a time
_GREETING = (
    r"\bgood\s+(?:morning|afternoon|evening|night|day)\b"
    r"|^\s*(?:hi\s+|hello\s+|hey\s+)?(?:morning|afternoon|evening)\b(?!\s*(?:\d|legs?|picks?|games?|match(?:es)?|selections?|"
    r"predictions?|tips?|fixtures?|bets?|slips?|acca|accumulators?|football|soccer|nba|basketball|college|kick|only|and|or|to|"
    r"over|under|btts|both|double)\b)"
)
_WHOLE_DAY = (
    r"\b(?:at\s+)?any\s*time(?:\s+of\s+(?:the\s+)?day)?\b|\bany\s+hours?\b|\b(?:all|the\s+whole|the\s+entire|whole)\s+day\b"
    r"|\bwhatever\s+(?:the\s+)?time\b|\ball\s+(?:the\s+)?(?:times|hours|kick[-\s]?offs?)\b"
)


def _minute(m: re.Match) -> int | None:
    if m.group("word"):
        return 0 if m.group("word") == "midnight" else 720
    h, mi = int(m.group("h") or m.group("h24")), int(m.group("m") or m.group("m24") or 0)
    if m.group("ap"):
        if not 1 <= h <= 12:
            return None
        h = h % 12 + (12 if m.group("ap") == "p" else 0)
    return h * 60 + mi if (h < 24 or (h, mi) == (24, 0)) and mi < 60 else None


def _marked(s: str) -> tuple[str, list[tuple[int, int, int]], list[str]]:
    """The text with a mark of the same length in place of every time, the times (start, end, minute), and what to ask."""
    times, asks = [], []
    for m in _TIME.finditer(s):
        minute = _minute(m)
        if minute is None:
            asks.append(f"'{m.group(0).strip()}' is not a valid time. Please write it as 6pm or 18:00.")
            minute = 0
        a, b = m.start(), m.end()
        zone = re.match(_ZONE, s[b:])
        if zone:
            b += zone.end()
            if zone.group("other"):
                asks.append(
                    f"Times are read as Ghana time (GMT), not '{' '.join(zone.group('other').split())}'. Please give the time in Ghana."
                )
        times.append((a, b, minute % DAY if minute != DAY else 0))
    out = s
    for a, b in [t[:2] for t in times]:
        out = out[:a] + "\u00a7" + "\u00b7" * (b - a - 1) + out[b:]
    # "6-9pm": the 6 is in the evening too, as a range runs forward
    for m in reversed(list(re.finditer(_SHORT, out))):
        a, b, last = next(t for t in times if t[0] >= m.end())
        h, mi = int(m.group("n")), int(m.group("nm") or 0)
        if h > 23 or mi > 59 or not re.search(r"[ap]\.?\s?m", s[a:b]):
            continue
        near = [x for x in (h % 12 * 60 + mi, (h % 12 + 12) * 60 + mi) if h <= 12] or [h * 60 + mi]
        first = min(near, key=lambda x: (last - x) % DAY or DAY)
        times.append((m.start(), m.end(), first))
        out = out[: m.start()] + "\u00a7" + "\u00b7" * (m.end() - m.start() - 1) + out[m.end() :]
    return out, sorted(times), asks


def _joined(parts: list[Clock]) -> Clock | None:
    """ "Afternoon and evening" as one time of day, or None when a gap lies between them ("morning and evening"). A day is
    taken from six to six here, as a night belongs to the evening before it."""
    runs = sorted((first := (a - NIGHT_ENDS) % DAY + NIGHT_ENDS, first + ((b - a) % DAY or DAY)) for a, b in set(parts))
    a, b = runs[0]
    for x, y in runs[1:]:
        if x > b:
            return None
        b = max(b, y)
    return a % DAY, b % DAY or DAY


def read(s: str) -> Hours:
    """The time of day that a request (lower case) names. ``spans`` are the words that were used; "today" stays in the text."""
    out = Hours()
    for m in re.finditer(_GREETING, s):
        out.spans.append(m.span())
        s = s[: m.start()] + " " * (m.end() - m.start()) + s[m.end() :]
    for m in re.finditer(_WHOLE_DAY, s):
        out.whole_day = True
        out.spans.append(m.span())
        s = s[: m.start()] + " " * (m.end() - m.start()) + s[m.end() :]
    marked, times, asks = _marked(s)
    out.asks += asks
    at = {a: minute for a, _b, minute in times}

    def take(pattern: str) -> list[list[int]]:
        nonlocal marked
        got = []
        while (m := re.search(pattern, marked)) is not None:
            got.append([at[i] for i in range(m.start(), m.end()) if marked[i] == "\u00a7"])
            out.spans.append(m.span())
            marked = marked[: m.start()] + " " * (m.end() - m.start()) + marked[m.end() :]
        return got

    # the day named by its own word ends at midnight: "today after 6pm", as "today" is the calendar day
    calendar = re.search(r"\b(?:today|tomorrow)\b", s) is not None
    ranges = [(x, y) for x, y in take(rf"{_LEAD}(?:{_BETWEEN})")]
    since, until = [x[0] for x in take(_NOT_BEFORE)], [x[0] for x in take(_NOT_AFTER)]
    since += [x[0] for x in take(_SINCE)]
    until += [x[0] for x in take(_UNTIL)]
    roughly = [x[0] for x in take(rf"(?:\bat\s+)?\b{_ROUGHLY}{_T}")]
    single = roughly + [x[0] for x in take(_AT)]
    parts = []
    for pattern, clock in _PARTS:
        for m in re.finditer(_LEAD + pattern, marked):
            parts.append(clock)
            out.today = out.today or bool(m.group("this"))
            out.spans.append(m.span())
            marked = marked[: m.start()] + " " * (m.end() - m.start()) + marked[m.end() :]
    if len(ranges) + len(single) > 1 or len(set(since)) > 1 or len(set(until)) > 1 or (ranges or single) and (since or until):
        out.asks.append("Please give one time of day, for example 'after 6pm' or 'between 3pm and 6pm'.")
        return out
    clock = None
    if parts:
        clock = _joined(parts)
        if clock is None:
            out.asks.append("Please give one time of day, for example 'this evening' or 'between 3pm and 6pm'.")
            return out
        if clock[0] == clock[1]:  # "morning, afternoon, evening and night"
            clock, out.whole_day = None, True
    if ranges:
        a, b = ranges[0]
        if a == b:
            out.asks.append("The time of day begins and ends at the same time. Please give two different times.")
            return out
        clock = (a, b or DAY)
    elif single:  # "at 8pm": the matches of that hour; "around 8pm": of the hour before too
        clock = ((single[0] - 60 * bool(roughly)) % DAY, min(single[0] + 60, DAY))
    elif since or until:
        base = clock
        a = since[0] if since else base[0] if base else None
        b = (until[0] or DAY) if until else base[1] if base else None
        if since and until:
            pass
        elif since and b is None:
            b = DAY if calendar and a >= NIGHT_ENDS or a == NIGHT_ENDS else NIGHT_ENDS
        elif until and a is None:
            a = NIGHT_ENDS if b < NIGHT_ENDS else 0
        inside = base is None or all(contains(base, m % DAY) for m in (since or []))
        inside = inside and (base is None or all(contains(base, (m - 1) % DAY) for m in (until or [])))
        if a == b or not inside:
            out.asks.append("Those times do not fit together. Please give one time of day, for example 'after 6pm'.")
            return out
        clock = (a, b)
    out.clock = clock
    return out
