"""Rules-based request parser: plain words -> ``Constraints``. No LLM, no network, no secrets.

Each recognised phrase is consumed as it is read. Anything left that still holds a number is something the parser
could not place, and the request goes back as a short clarification instead of being guessed. A missing value that
the Accumulator Lab has a default for (window, minimum probability) uses that default and says so; a missing value
without one (how many selections an accumulator should have) is asked for.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from nba_edge.system_operator import constraints as C

N = r"(\d+(?:\.\d+)?)"
_MIN_WORDS = r"min(?:imum)?|at least|over|above|from|no less than|more than|greater than"
_MAX_WORDS = r"max(?:imum)?|at most|under|below|up to|no more than|less than|not above|not more than"
_QUAL = rf"(?P<q>{_MIN_WORDS}|{_MAX_WORDS})"
_COMBINED = r"(?:combined|total|accumulator|acca|overall|slip)\s+odds"
_INDIVIDUAL = r"(?:(?:individual|each|single|leg|per[- ]leg|per[- ]selection)\s+odds|odds\s+per\s+(?:leg|selection|pick))"
_COUNT_NOUN = r"(?:predictions?|selections?|legs?|picks?|games?|matches|fixtures|tips|bets)"
_COUNT_FILLER = r"(?:(?:nba|football|soccer|and|mixed|system|strongest|best|top|qualifying|more)\s+){0,5}"

EXAMPLES = ("Give me 12 NBA and football selections today, minimum combined odds 10.00 and maximum individual odds "
            "1.35", "Show me the strongest 8 system predictions", "Find system predictions between 1.10 and 1.35",
            "Build a 5-leg NBA accumulator for the next 3 days", "Show me my saved accumulator")

UNSUPPORTED = {"american football": "NFL", "nfl": "NFL", "nhl": "NHL", "hockey": "NHL", "college": "college basketball",
               "ncaa": "college basketball", "ncaab": "college basketball", "tennis": "tennis", "baseball": "baseball",
               "mlb": "baseball", "cricket": "cricket", "rugby": "rugby", "volleyball": "volleyball"}


@dataclass
class ParseResult:
    constraints: C.Constraints | None
    clarification: str | None = None
    notes: list[str] = field(default_factory=list)
    text: str = ""

    @property
    def ok(self) -> bool:
        return self.constraints is not None and self.clarification is None


class _Text:
    """The request, lower-cased, with consumed phrases blanked out."""

    def __init__(self, s: str):
        self.s = " " + re.sub(r"\s+", " ", s.lower().replace(",", " ").replace("×", "x")) + " "

    def take(self, pattern: str):
        """Every match of ``pattern``, each blanked out once read."""
        out = []
        while (m := re.search(pattern, self.s)) is not None:
            out.append(m)
            self.s = self.s[:m.start()] + " " * (m.end() - m.start()) + self.s[m.end():]
        return out

    def has(self, pattern: str) -> bool:
        return re.search(pattern, self.s) is not None


def _is_min(q: str | None) -> bool | None:
    if not q:
        return None
    return bool(re.fullmatch(_MIN_WORDS, q.strip()))


def _num(x: str) -> float:
    return float(x)


def parse(text: str | None) -> ParseResult:
    raw = (text or "").strip()
    if not raw:
        return ParseResult(None, "Tell me what to retrieve, for example: " + EXAMPLES[0] + ".", text=raw)
    t = _Text(raw)
    v: dict = {}
    notes: list[str] = []
    asks: list[str] = []

    # ---- intent words for saved slips (checked first: "my accumulator" is not a new proposal)
    walk = bool(t.take(r"\bwalk\s+(?:me\s+)?through\b"))
    saved = bool(t.take(r"\b(?:my|saved)\s+(?:saved\s+)?(?:accumulators?|accas?|slips?|mixed slips?)\b"))
    if walk or saved:
        leftover = re.findall(r"\d", t.s)
        intent = "walkthrough" if walk else "saved"
        c = C.Constraints(intent=intent, defaults_used=())
        if leftover and intent == "saved":
            notes.append("Numbers in a request for saved slips are ignored; every saved slip is shown.")
        return ParseResult(c, None, notes, raw)

    # ---- sports
    unsupported = sorted({name for w, name in UNSUPPORTED.items() if t.take(rf"\b{w}\b")})
    sports = []
    if t.take(r"\b(?:nba|basketball)\b"):
        sports.append("NBA")
    if t.take(r"\b(?:football|soccer|premier league|la liga|champions league)\b"):
        sports.append("Soccer")
    if unsupported:
        notes.append(f"{', '.join(unsupported)} {'is' if len(unsupported) == 1 else 'are'} not supported by the "
                     "operator (NBA and football only).")
        if not sports:
            asks.append("The operator works with NBA and football predictions only. Which of those do you want?")
    if sports:
        v["sports"] = tuple(sports)

    # ---- combined odds (before individual odds and counts, which share words)
    for m in t.take(rf"{_COMBINED}\s+(?:of\s+)?(?:between|from)\s+{N}\s+(?:and|to|-)\s+{N}"):
        v["min_combined_odds"], v["max_combined_odds"] = _num(m.group(1)), _num(m.group(2))
    for m in t.take(rf"\b{_QUAL}\s+(?:of\s+)?{_COMBINED}\s+(?:of\s+)?{N}"):
        v["min_combined_odds" if _is_min(m.group("q")) else "max_combined_odds"] = _num(m.group(2))
    for m in t.take(rf"{_COMBINED}\s+(?:of\s+)?{_QUAL}\s+{N}"):
        v["min_combined_odds" if _is_min(m.group("q")) else "max_combined_odds"] = _num(m.group(2))
    for m in t.take(rf"\b{N}\s*(?:\+|or more|and above|plus)\s*(?:{_COMBINED}|odds)\b"):
        v["min_combined_odds"] = _num(m.group(1))
    for m in t.take(rf"{_COMBINED}\s+(?:of\s+)?{N}\s*(?:\+|or more|and above|plus)"):
        v["min_combined_odds"] = _num(m.group(1))
    for m in t.take(rf"{_COMBINED}\s+(?:of\s+)?{N}\s*(?:or less|or below|max)\b"):
        v["max_combined_odds"] = _num(m.group(1))
    for m in t.take(rf"{_COMBINED}\s+(?:of\s+)?{N}|\b{N}\s+{_COMBINED}"):
        x = m.group(1) or m.group(2)
        asks.append(f"Should combined odds of {x} be a minimum or a maximum? (e.g. 'minimum combined odds {x}')")

    # ---- individual odds
    ind = rf"(?:{_INDIVIDUAL}|odds)"
    for m in t.take(rf"{ind}\s+(?:of\s+)?(?:between|from)\s+{N}\s+(?:and|to|-)\s+{N}"):
        v["min_odds"], v["max_odds"] = _num(m.group(1)), _num(m.group(2))
    for m in t.take(rf"\b{_QUAL}\s+(?:of\s+)?{ind}\s+(?:of\s+)?{N}"):
        v["min_odds" if _is_min(m.group("q")) else "max_odds"] = _num(m.group(2))
    for m in t.take(rf"{ind}\s+(?:of\s+)?{_QUAL}\s+{N}"):
        v["min_odds" if _is_min(m.group("q")) else "max_odds"] = _num(m.group(2))
    for m in t.take(rf"\bbetween\s+{N}\s+(?:and|to|-)\s+{N}(?:\s+odds)?"):   # "predictions between 1.10 and 1.35"
        a, b = _num(m.group(1)), _num(m.group(2))
        if a > 1.0 and b > 1.0 and "." in (m.group(1) + m.group(2)):
            v["min_odds"], v["max_odds"] = a, b
            notes.append(f"Read 'between {m.group(1)} and {m.group(2)}' as individual decimal odds.")
        else:
            asks.append(f"What does 'between {m.group(1)} and {m.group(2)}' refer to: individual odds, combined "
                        "odds or probability?")
    for m in t.take(rf"{ind}\s+(?:of\s+)?{N}|\b{N}\s+{ind}"):
        x = m.group(1) or m.group(2)
        asks.append(f"Should odds of {x} be a minimum or a maximum, and per selection or combined?")

    # ---- probability
    prob = r"(?:probability|chance|confidence|likelihood)"
    found = [(m.group("q"), m.group(2)) for pat in (
        rf"\b{_QUAL}\s+(?:of\s+)?{prob}\s+(?:of\s+)?{N}\s*%?", rf"{prob}\s+(?:of\s+)?{_QUAL}\s+{N}\s*%?",
        rf"\b{_QUAL}\s+{N}\s*%(?:\s*{prob})?") for m in t.take(pat)]
    found += [("min", m.group(1)) for m in t.take(rf"\b{N}\s*%\s*\+?\s*{prob}|\b{N}\s*%\s*\+")]
    for q, x in found:
        if not _is_min(q):
            asks.append("A maximum probability is not supported; the Accumulator Lab filters by a minimum.")
            continue
        p = _num(x)
        v["min_prob"] = p / 100 if p > 1 else p

    # ---- number of selections
    for m in t.take(rf"\b(?:top|strongest|best)\s+(\d+)\b|\b(\d+)\s*-?\s*{_COUNT_FILLER}{_COUNT_NOUN}\b"
                    rf"|\b(\d+)\s*-?\s*(?:leg|fold|selection)\s+(?:accumulator|acca|slip|multiple|parlay)\b"):
        v["count"] = int(next(g for g in m.groups() if g))

    # ---- dates
    if t.take(r"\b(?:today|tonight|this evening)\b"):
        v["scope"] = "today"
    if t.take(r"\btomorrow\b"):
        if v.get("scope") == "today":
            asks.append("Did you mean today or tomorrow? I can do one of them at a time, or 'the next 2 days'.")
        v["scope"] = "tomorrow"
    for m in t.take(r"\b(?:next|coming|over the next|within)\s+(\d+)\s+days?\b|\b(\d+)\s*-?\s*days?\b"):
        d = int(m.group(1) or m.group(2))
        if not 1 <= d <= C.MAX_DAYS:
            asks.append(f"The window can be 1 to {C.MAX_DAYS} days (the Accumulator Lab's range).")
        else:
            v["days"] = d
            if v.get("scope") in ("today", "tomorrow"):
                asks.append("Please give either a day (today / tomorrow) or a number of days, not both.")
    if t.has(r"\b(?:weekend|this week|next week|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b"):
        asks.append(f"Please say today, tomorrow or the next N days (up to {C.MAX_DAYS}).")

    # ---- markets
    markets = []
    if t.take(r"\b(?:match winners?|winners?|to win|moneylines?|home wins?|away wins?)\b"):
        markets.append("win")
    if t.take(r"\bdouble chances?\b"):
        markets.append("double_chance")
    if t.take(r"\bdraws?\b"):
        markets.append("draw")
    if markets:
        v["markets"] = tuple(markets)

    # ---- intent
    accumulator_words = t.take(r"\b(?:accumulators?|accas?|slips?|parlays?|multiples?|combine|combined|build|mixed|"
                               r"give me|get me)\b")
    list_words = t.take(r"\b(?:find|show|list|which|what|display)\b")
    combined = any(k in v for k in ("min_combined_odds", "max_combined_odds"))
    if accumulator_words or combined:
        intent = "proposal"
    elif list_words or "count" in v or v:
        intent = "list"
    else:
        intent = None

    leftover = re.findall(r"\d+(?:\.\d+)?", t.s)
    if leftover:
        asks.append(f"I couldn't tell what {', '.join(repr(x) for x in leftover)} refers to. Say e.g. "
                    "'12 selections', 'maximum individual odds 1.35' or 'minimum combined odds 10'.")
    if intent is None and not asks:
        asks.append("I couldn't find a request I can operate. Try: " + "; ".join(EXAMPLES[:3]) + ".")

    used = []
    if "sports" not in v:
        used.append("sports")
    if "days" not in v and v.get("scope", "window") == "window":
        used.append("days")
    if "min_prob" not in v:
        used.append("min_prob")
    if intent == "proposal" and "count" not in v:
        asks.append(f"How many selections should the accumulator have (1 to {C.MAX_LEGS})?")

    kw = {k: x for k, x in v.items()}
    try:
        c = C.validate(C.Constraints(intent=intent or "list", **kw, defaults_used=tuple(used))) if not asks else None
    except C.ConstraintError as exc:
        c, asks = None, [f"{p[0].upper()}{p[1:]}." for p in exc.problems]
    if asks:
        partial = None
        try:
            partial = C.Constraints(intent=intent or "list", **kw, defaults_used=tuple(used))
        except TypeError:   # pragma: no cover
            partial = None
        return ParseResult(partial, " ".join(dict.fromkeys(asks)), notes, raw)
    return ParseResult(c, None, notes, raw)
