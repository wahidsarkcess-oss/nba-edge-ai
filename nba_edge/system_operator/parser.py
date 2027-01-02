"""Rules-based request parser: plain words -> ``Constraints``. No LLM, no network, no secrets.

Each recognised phrase is consumed as it is read. Anything left that still holds a number is something the parser
could not place, and the request goes back as a short clarification instead of being guessed. A missing value with a
default (window, minimum probability, and the smallest odds where a number of selections is asked for) uses that default
and says so; a missing value without one (how many selections an accumulator should have) is asked for.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from nba_edge.system_operator import constraints as C
from nba_edge.system_operator import hours as H
from nba_edge.system_operator import names as NM

API = 7   # interface version; must equal freshness.EXPECTED_API (see freshness.py)
SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()   # this file as imported (freshness.py)

N = r"(\d+(?:\.\d+)?)"
_MIN_WORDS = (r"min(?:imum)?|at least|over|above|from|(?:no|not|nothing) (?:less|lower) than|"
              r"(?:not|nothing) (?:below|under)|(?:more|greater|higher) than")
_MAX_WORDS = (r"max(?:imum)?|at most|under|below|up to|(?:no|not|nothing) (?:more|greater|higher) than|"
              r"(?:not|nothing) (?:above|over)|(?:less|lower) than")
_QUAL = rf"(?P<q>{_MIN_WORDS}|{_MAX_WORDS})"
# the same after the number: "1.25+", "1.25 or more"; not before another number ("1.5 and over 2.5")
_UP = (r"(?:\+|(?:plus|upwards|(?:(?:or|and)\s+)?up(?!\s+to\b)|(?:or|and)\s+(?:more|above|over|higher|better))\b"
       r"(?!\s+\d+\.\d))")
_DOWN = r"(?:(?:or|and)\s+(?:less|below|under|lower)\b(?!\s+\d+\.\d))"
_COMBINED = r"(?:combined|total|accumulator|acca|overall|slip)\s+odds"
_INDIVIDUAL = r"(?:(?:individual|each|single|leg|per[- ]leg|per[- ]selection)\s+odds|odds\s+per\s+(?:leg|selection|pick))"
_COUNT_NOUN = r"(?:predictions?|selections?|legs?|picks?|games?|matches|fixtures|tips|bets)"
_COUNT_FILLER = (r"(?:(?:nba|football|soccer|and|mixed|system|strongest|safest|best|top|qualifying|more|good|great|nice|sweet|"
                 r"sure|solid|safe|strong|easy|new|fresh|random|juicy)\s+){0,5}")

EXAMPLES = ("Give me 12 NBA and football selections today, minimum combined odds 10.00 and maximum individual odds "
            "1.35", "Show me the strongest 8 system predictions", "Find system predictions between 1.10 and 1.35",
            "Build a 5-leg NBA accumulator for the next 3 days", "Give me 5 over/under picks for today",
            "Give me 5 Premier League legs", "Show me Everton predictions", "5 NBA picks tonight", "10 odds for today",
            "5 college over/under picks", "Show me my saved accumulator")

# college basketball in one word; "basketball" alone is the NBA
_COLLEGE = r"(?:college|ncaab|ncaa|cbb)"
_COLLEGE_LONG = r"\b(?:college|university|ncaa)\s+(?:men'?s?\s+)?(?:basketball|hoops)\b"
UNSUPPORTED = {rf"{_COLLEGE}\s+(?:american\s+)?football|ncaaf|cfb": "college football",
               rf"women'?s\s+{_COLLEGE}|ncaaw|wncaa": "women's college basketball",
               "american football": "NFL", "nfl": "NFL", "nhl": "NHL", "hockey": "NHL", "tennis": "tennis",
               "baseball": "baseball", "mlb": "baseball", "cricket": "cricket", "rugby": "rugby", "volleyball": "volleyball"}
_SPORT_WORDS = (("NBA", r"(?:nba|basketball)"), ("Soccer", r"(?:football|soccer)"), ("NCAAB", _COLLEGE))
_ANY_SPORT = "(?:" + "|".join(w for _s, w in _SPORT_WORDS) + ")"
_SPORT_LIST = rf"{_ANY_SPORT}(?:\s*(?:,|/|&|\band\b|\bor\b)\s*(?:the\s+)?{_ANY_SPORT})*"


@dataclass
class ParseResult:
    constraints: C.Constraints | None
    clarification: str | None = None
    notes: list[str] = field(default_factory=list)
    text: str = ""

    @property
    def ok(self) -> bool:
        return self.constraints is not None and self.clarification is None


# ---------------------------------------------------------------- what is not wanted
# "Don't show me any draws", "I hate Belgium", "no games from the NBA", "nothing before 6pm": said in one way ("no draws", "no Belgium", "no NBA",
# "not before 6pm") before anything else reads the text. Else what should be left out would be the only thing asked for.
NEVER = r"(?:do\s*n[o']?t|(?:wo|would)\s*n'?t|(?:will|would)\s+not|never)"
_WISHED = (r"(?:want\s+(?:you\s+)?to\s+(?:see|have|get|play|bet|pick|take|include|use|add|show|give|go)|want|like|need|trust|show|give|get(?!\s+rid\b)|"
           r"send|find|include|add|put|use|pick|choose|select|bet|go(?=\s+(?:below|above|under|over|for|with)\b)|play|"
           r"take(?!\s[^,;&]*\s(?:out|off|away)\b)|(?:start|begin|kick\s+off)(?=\s+(?:before|after|earlier|later)\b))")
_SOME_NOUN = rf"(?:{_COUNT_NOUN}|kick[-\s]?offs?|ones|teams?)"
# "nothing under 75%": a limit, and not a market ("no under 1.5")
_LIMIT = r"\s+(?:(?:below|above)\s+\d|(?:under|over)\s+\d+(?:\.\d+)?\s*(?:%|percent\b|odds?\b))"
# "any league but La Liga", "everything except draws": without it. "No league but La Liga", "nothing except draws": only that
_ANY_NOUN = rf"(?:{_SOME_NOUN}|types?\s+of\s+\w+|(?:sport|league|competition|division|team|club|market|nation|kind|type)s?|countr(?:y|ies))"
_ALL = (rf"(?:(?:every|any)(?:thing|one|body)|(?:all|any|every|each)(?:\s+(?:of|the|these|those|them|other)\b)*(?:\s+{_ANY_NOUN}\b)?)")
_BUT = r"(?:but(?:\s+for)?|except(?:ing)?(?:\s+for)?|excluding|other\s+than|apart\s+from|besides)"
# after "but" a name or a market, and no other wish ("all games but only NBA", "no draws but at least 75%")
_BUT_ONE = (r"(?=\s+[^\W_])(?!\s+(?:only|just|no|not|without|with|make|give|show|find|keep|add|change|replace|swap|switch|remove|drop|delete|take|leave|i|it|at|if|please|now|then|maximum|minimum|max|min|more|less|fewer|higher|lower|"
            r"safer?|riskier|(?:under|over|below|above)\s+[\d.]+\s*(?:%|percent\b|odds?\b)|\d)\b)")
# "I don't like these picks", "don't show me them": nothing is named that could be left out
_NO_NAME = (rf"(?!\s*$|\s*[,;.!?&]|\s+(?:(?:any\s+of\s+)?(?:it|them|this|that|these|those|the)|much|many|too\s+(?:much|many))\b"
            rf"(?:\s+(?:{_SOME_NOUN}|lists?|slip|acca|accumulator|at\s+all|again|now|please))*\s*(?:$|[,;.!?&]|\b(?:and|but|so)\b))")
_UNWANTED = (rf"\b(?:i(?:\s+am|'m)?\s+)?(?:(?:really|just|still|also)\s+)*(?:{NEVER}\s+(?:(?:ever|even|really)\s+)*{_WISHED}(?!\s+to\b)(?:\s+me\b)?|"
             r"hate|dislike|ca\s*n'?t\s+stand|not\s+(?:interested\s+in|into|a\s+fan\s+of)|(?:tired|sick)\s+of|"
             rf"(?:stay|keep|steer)\s+(?:away|clear)\s+(?:from|of)|no\s+need\s+(?:for|of)|{_ALL}\s+{_BUT}{_BUT_ONE}|(?:everything|anything|all)\s+{_BUT}(?={_LIMIT})|(?:(?:had|have)\s+)*(?<!not\s)enough\s+(?:of|with)|"
             rf"(?<!t\s)(?<!not\s)(?<!never\s)forget(?:\s+about)?)(?:\s+one(?=\s+(?:from|of|in)\b))?\b{_NO_NAME}")
# the words between "no" and what is not wanted: "no games from the NBA", "without any matches that start after 9pm"
_LEAVES_OUT = (r"\b(?:no(?:\s+one)?|not(?:\s+(?:a\s+single\s+)?one)?|never|without|nothing|none|excluding|exclude|except(?:\s+for)?|skip(?:ping)?|avoid(?:ing)?|ignor(?:e|ing)|minus|"
               r"leave\s+out|leaving\s+out|other\s+than|apart\s+from)")
_BETWEEN = (rf"(?:\s+(?:any(?:thing)?|all|the|these|those|more(?!\s+than\b)))*(?:\s+{_SOME_NOUN}\b)?(?:\s+(?:that|which|who)\b(?:\s+are\b)?)?"
            r"(?:\s+(?:start|begin|kick|play)(?:s|ing|ed)?\b(?:\s+off\b)?)?")
_NOT_FROM = (rf"{_LEAVES_OUT}{_BETWEEN}\s+(?:from|in|of|on|with|for|involving|during)(?:\s+(?:the|any|all))*(?=\s+\S)"
             r"(?!\s+(?:\d|(?:it|them|this|that|these|those|an?|same|at|less|more|lower|higher|min|max|chances?|probabilit\w*|confidence)\b))")
_NOT_AT = (rf"{_LEAVES_OUT}{_BETWEEN}(?=\s+(?:before|after|earlier\s+than|later\s+than|(?:(?:in|on|at|for|during)\s+)?(?:the\s+|this\s+)?(?:today|tonight|"
           r"tomorrow|(?:early\s+|late\s+)?(?:mornings?|afternoons?|evenings?|nights?)))\b)")
# "no draws, overs or NBA": each of them
_NO_ITEM = (r"(?!(?:or|nor|and|but|then|only|just|i|give|show|make|add|remove|replace|swap|change|keep|take|drop|with|without|no|not|for|from|more|less|fewer|than|safer|"
            r"riskier|other|others|new|different|higher|lower|bigger|better|earlier|later|another|at|in|on|maximum|minimum|max|min|odds|any|all|please|now|also)\b)")
_ITEM = (rf"{_NO_ITEM}(?!(?:today|tonight|tomorrow|next|this)\b)[^\W\d][\w'.-]*(?:\s+{_NO_ITEM}[^\W\d][\w'.-]*){{0,4}}")
_BUT_FOR = r"(?:without|excluding|exclude|except(?:\s+for)?|skip|avoid|ignore|minus|leave\s+out)"
_NONE_OF = (rf"\b(?:neither|no|not|{_BUT_FOR})\s+(?P<list>{_ITEM}(?:\s*,\s*{_ITEM})*(?:(?:\s*,)?\s+n?or\s+{_ITEM})+)",
            rf"\b{_BUT_FOR}\s+(?P<list>{_ITEM}(?:\s*,\s*{_ITEM})+(?:\s*,)?\s+and\s+{_ITEM})")       # after "no" a comma can start something new
_BARE_NO = (r"\b(?:(?:no|nothing|none)(?:\s+(?:any(?:thing)?|more(?!\s+(?:than|legs?|picks?|games?)\b)))+|(?:nothing|none|never)(?!\s+(?:but|else|other|new|"
            r"(?:under|over)(?!\s+[\d.]+\s+goals?\b)|above|below|less|more|lower|higher|greater|before|after|earlier|later|of|to|is|was|mind|remove|drop|delete|replace|change|swap|"
            r"switch|exclude|skip|avoid|ignore|leave|take|forget)\b))\b(?=\s+\S)")


# "leave Belgium out", "keep draws and NBA out of it"
_THING_OUT = r"\s+(?!out\b)((?:(?!\b(?:but|then|keep|leave|take|give|show|add|make|only)\b)[^,;.]){1,60}?)\s+out\b(?:\s+of\s+(?:it|this|that|them|the\s+list)\b)?"
_TAKE_OUT = r"(?:remov(?:e|ing)|drop(?:ping)?|delet(?:e|ing)|(?:take|throw|kick|cut)\s+out|get\s+rid\s+of)"
_LEAVE_OUT = rf"(?:{_TAKE_OUT}|exclude|leave\s+out|skip|avoid|ignore)"
_NOTHING_BUT = (rf"\b(?:i\s+)?(?:(?:(?:{NEVER}\s+(?:(?:ever|even|really)\s+)*{_WISHED}(?:\s+me)?|{_LEAVE_OUT}|{_BUT_FOR}|no|not)\s+(?:{_ALL}|{_ANY_NOUN})|nothing|none|nobody|no\s+one)"
                rf"\s+{_BUT}{_BUT_ONE}|(?:no|not\s+any|without(?:\s+any)?)\s+other\s+{_ANY_NOUN}\s+than(?=\s+[^\W\d]))")
# a remark and no wish: "NBA is locked", "draws are too risky", "SportyBet doesn't have La Liga". Without it they gave a list of only those
_SPORTY = r"(?:sporty(?:\s*bet)?|they)"
_CLOSED = r"(?:locked|closed|suspended|blocked|unavailable|missing)"
_REMARK = (r"\b(?!(?:it|this|that|these|those|they|which|who|there|nothing|none|legs?|picks?|selections?|odds)\b)[^\W\d][\w'.-]*"
           rf"(?:(?:\s+(?:is|are|was|were|looks?|seems?)|'s|'re)\s+(?:(?:all|already|now|too|so|very|really|just|quite|still)\s+)*"
           rf"(?:{_CLOSED}|risky|dangerous|unsafe|bad|weak|not\s+(?:(?:all|too|so|very|really)\s+)*(?:on\s+sporty(?:\s*bet)?|available|open|there|safe|good))|"
           rf"\s+(?:has|have)\s+(?:already\s+)?(?:started|been\s+{_CLOSED}))\b|"
           rf"\b{_SPORTY}\s+(?:(?:does|do|did)(?:n't|\s+not)\s+(?:have|show|offer|list)\b(?!\s+to\b)|(?:has|have)(?:n't|\s+not|\s+no)\b(?!\s+{_CLOSED}\b)|"
           rf"(?:(?:has|have|already|just)\s+)*(?:locks?|{_CLOSED})\b)|"
           r"\b(?:can't|cant|cannot|can\s+not|couldn't|could\s+not)\s+(?:find|see|book|play|add|open|(?:bet|stake)\s+on)\s+(?=[^\W\d])|"
           r"\bno\s+(?:odds|prices?|markets?)\s+(?:for|on)\s+(?=[^\W\d])")
# "all football picks but draws"
_ALL_OF = rf"(\b(?:all|any|every|each)(?:\s+(?!{_BUT}\b)[\w.'-]+){{1,4}}\s+)but{_BUT_ONE}"


def plainly(text: str) -> str:
    """A text with everything that is not wanted said as "no ..." or "without ...", and with the straight apostrophe."""
    def short(m: re.Match) -> str:
        rest = m.string[m.end():]
        if re.match(_LIMIT, rest, flags=re.IGNORECASE):
            return "nothing"
        if re.match(r"\s+(?:before|after|earlier|later)\b", rest, flags=re.IGNORECASE):
            return "not"
        return "without" if m.re.pattern == _UNWANTED and re.match(r"\s+(?:\w+\s+)?than\b", rest, flags=re.IGNORECASE) is None else "no"

    def each(m: re.Match) -> str:
        return ", ".join(f"no {x}" for x in re.split(r"(?:\s*,|\s+(?:n?or|and)\b)\s*(?:(?:n?or|and)\s+)?(?:no\s+|any\s+)?", m["list"]) if x)

    text = re.sub(r"\b(is|are|was|were)\s*n't\b", r"\1 not", text.replace("\u2019", "'"), flags=re.IGNORECASE)
    text = re.sub(rf"\b(?:leave|keep){_THING_OUT}", r"without \1", text, flags=re.IGNORECASE)
    text = re.sub(_ALL_OF, r"\1without", re.sub(_NOTHING_BUT, "only", text, flags=re.IGNORECASE), flags=re.IGNORECASE)
    for pattern in (_UNWANTED, _NOT_FROM, _NOT_FROM, _NOT_AT, rf"{_LEAVES_OUT}{_BETWEEN}(?={_LIMIT})", _BARE_NO):
        text = re.sub(pattern, short, text, flags=re.IGNORECASE)
    for pattern in _NONE_OF:
        text = re.sub(pattern, each, text, flags=re.IGNORECASE)
    return text


def _requested(raw: str) -> str:
    """A request for predictions in the fewer ways of ``plainly``. "Remove the draws" is "without the draws" here; on the page it takes picks
    out of the list (``changes``)."""
    s = re.sub(rf"\btake{_THING_OUT}", r"without \1", raw, flags=re.IGNORECASE)
    return plainly(re.sub(rf"\b{_TAKE_OUT}(?=\s+[^\W\d])", "without", s, flags=re.IGNORECASE))


class _Text:
    """The request, lower-cased, with consumed phrases blanked out, and what the user is told about its reading."""

    def __init__(self, s: str):
        self.notes: list[str] = []
        s = re.sub(r"\s*,[\s,]*|\s+", lambda m: "," if "," in m[0] else " ", unicodedata.normalize("NFC", s).replace("×", "x"))
        s = re.sub(r"\bgg\b(?:\s*/\s*ng\b)?", "BTTS", s, flags=re.IGNORECASE)      # SportyBet's "GG/NG": both teams to score
        s = re.sub(r"\bng\b", "BTTS no", s, flags=re.IGNORECASE)
        # "with odd above 1.25" means odds; the odd/even market keeps its name
        self.cased = " " + re.sub(r"\bodd\b(?!\s*(?:/|-|or|and)?\s*even\b|\s+goals?\b)", "odds", s, flags=re.I) + " "
        # ``cased``: as written, commas too, for names that are also words ("Nice") and lists of names
        self.s = re.sub(r"\s{2,}", " ", self.cased.lower().replace(",", " "))

    def take(self, pattern: str):
        """Every match of ``pattern``, each blanked out once read."""
        out = []
        while (m := re.search(pattern, self.s)) is not None:
            out.append(m)
            self.s = self.s[:m.start()] + " " * (m.end() - m.start()) + self.s[m.end():]
        return out

    def blank(self, a: int, b: int) -> None:
        self.s = self.s[:a] + " " * (b - a) + self.s[b:]

    def has(self, pattern: str) -> bool:
        return re.search(pattern, self.s) is not None


def _sport(word: str) -> str:
    return next(s for s, w in _SPORT_WORDS if re.fullmatch(w, word))


def _is_min(q: str | None) -> bool | None:
    if not q:
        return None
    return bool(re.fullmatch(rf"{_MIN_WORDS}|{_UP}", q.strip()))


def _num(x: str) -> float:
    return float(x)


_MONTH = (r"(january|february|march|april|may|june|july|august|september|october|november|december|"
          r"jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec)")
_ORD = r"(?:st|nd|rd|th)?"
_LAST_TIME = r"\blast\s+(?:night|evening|morning|afternoon|time)\b"     # "last Friday / week": the weekday check
# a month name left over once every full date was read ("may" only before a year: it is also a common verb)
_MONTH_ALONE = (r"\b(?:january|february|march|april|june|july|august|september|october|november|december|jan|feb|"
                r"mar|apr|jun|jul|aug|sept|sep|oct|nov|dec)\b|\bmay\s+\d{4}\b")
# "one" only next to a leg word: "the one I saved" is a pronoun
_NUMBER_WORD = (r"\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
                r"sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty)\b|\bone\s*-?\s*(?:legs?|folds?|selections?)\b")
_ORDER_WORD = r"\b(?:oldest|first|earliest|previous|before|second|earlier)\b"
_SLIP_NOUN = r"(?:accumulators?|accas?|(?:(?:mixed|sportybet)\s+)*slips?)"
# a latest-slip phrase names a saved slip, never a new accumulator ("the last 3 days" has no slip noun)
# ("the latest acca tips", "the latest slip of NBA picks" ask for predictions, as on main)
_LATEST_SLIP = (rf"\b(?:latest|last|newest|most\s+recent)\s+(?:saved\s+)?{_SLIP_NOUN}\b"
                r"(?!\s+(?:tips?|picks?|predictions?|selections?|games?|odds|of)\b)")
# "give me the latest accumulator" asks for a new one unless the slip is the user's own ("give me my latest slip")
_GIVE_VERB = r"\b(?:give|get|send|want|need|suggest|recommend)\b"
_OWNED = r"\b(?:my|mine|saved)\b"
# "my 4-leg acca", "the user's old saved 20-leg slip": words before a leg count that describe an existing slip
_SLIP_OWNER = (r"\b(?:my|our|your|his|her|their|old|previous|last|saved|deleted|existing|earlier|former)\s+"
               r"(?:(?:old|previous|last|saved|deleted|existing|earlier|former|nba|football|soccer|mixed)\s+){0,3}$")
# prediction filters ("for tonight", "with odds under 1.40", "for the next 3 days", "excluding ...") ask for new
# predictions: with them a latest-slip phrase is not a saved-slip lookup, and a filter is never a saved-slip detail.
# "saved today" is a saved detail, so a filter word straight after "saved" does not count
_PREDICTION_FILTER = (r"(?<!saved )(?<!saved on )(?<!saved at )\b(?:tonight|today|tomorrow|this\s+week(?:end)?|"
                      r"next\s+\d+\s+days?|(?:the\s+)?next\s+(?:few\s+)?days|odds|prices?|probabilit(?:y|ies)|"
                      r"confidence|excluding|exclude|except|without|skip(?:ping)?|nba|football|soccer|basketball|college|ncaab?|"
                      r"premier\s+league|la\s+liga|champions\s+league|fixtures?|matches|markets?|double\s+chance|"
                      r"between|under|over|above|below|minimum|maximum|at\s+least|at\s+most)\b"
                      r"|\b\d+\.\d+\b|\d+\s*%")
# a request for a new accumulator: a building verb, or a number of legs or selections without a showing verb.
# There a latest or gone phrase only describes the new accumulator ("give me a 4-leg accumulator like my last slip",
# "build an accumulator excluding deleted slips"); it never turns the request into a saved-slip lookup
_NEW_ACCA_VERB = r"\b(?:build|make|create|generate|construct|put\s+together)\b"
_SELECTION_COUNT = (r"\b\d+\s*-?\s*(?:(?:nba|football|soccer|(?:college\s+)?basketball|college|ncaab?|more|new|strong(?:est)?|"
                    r"safe|good)\s+)?"
                    r"(?:legs?|folds?|selections?|picks?|predictions?|games?|tips?)\b")
_SHOW_VERB = r"\b(?:show|display|open|view|see|walk)\b"
# a gone word after these describes what to leave out, not the slip being asked about
_EXCLUDING = (r"(?:excluding|exclude|except|without|skip(?:ping)?|ignor(?:e|ing)|not|no|apart\s+from|other\s+than|"
              r"minus|leave\s+out|leaving\s+out)\s+(?:the\s+|my\s+|any\s+|all\s+)?$")
# a slip described as gone or never saved: the word must belong to the slip itself ("a deleted accumulator", "the
# slip I deleted", "an accumulator that never existed"), never to a fixture, price or selection ("missing odds")
_GONE_WORD_ALONE = (r"(?:non[-\s]?existent|non[-\s]?existing|missing|deleted|removed|erased|wiped|fake|imaginary|"
                    r"made-?up|invented)")
# "trashed" and "binned" also describe teams and results ("the Lakers got trashed"): they count only next to a slip
_GONE_WORD = rf"(?:{_GONE_WORD_ALONE[3:-1]}|trashed|binned)"
_GONE_VERB = r"(?:deleted|removed|erased|wiped(?:\s+out)?|trashed|binned)"
# "cleared" and "got rid of" also describe games and teams ("the favourite cleared the spread"): they count only
# when a person did it to a slip ("the slip I cleared", "I got rid of my accumulator")
_CLEARED = r"(?:cleared(?:\s+out)?|got\s+rid\s+of)"
# what may follow a removal verb that ends the clause ("the slip I cleared yesterday", "... I deleted and ..."); an
# object after it means the verb was about something else ("my saved slips, I cleared my cache")
_CLAUSE_END = (r"(?=\s*$|\s+(?:(?:it|them)\b|and\b|but\b|so\b|then\b|because\b|by\b|from\b|before\b|after\b|"
               r"again\b|too\b|already\b|accidentally\b|earlier\b|just\b|recently\b|yesterday\b|today\b|this\b|"
               r"last\b|on\b|at\b|in\b|around\b|about\b|\d|\w+ly\b|\w+ago\b|ago\b|was\b|is\b|can\b|could\b|please\b|"
               r"show\b|walk\b|find\b))")
_ANY_GONE_VERB = rf"(?:{_GONE_VERB}|{_CLEARED})"
# "I deleted", "I've deleted", "we'd removed", "I just deleted", "I already removed", "I also deleted"
_PERSON_ADVERB = r"(?:\w+ly|just|already|also|even|then|now|both|all)"
_PERSON = (r"(?:(?:i|you|we|they|he|she)(?:['\u2019](?:ve|d))?|someone|somebody|my\s+\w+)\s+"
           rf"(?:{_PERSON_ADVERB}\s+)?(?:have\s+|had\s+|has\s+)?(?:{_PERSON_ADVERB}\s+)?")
# details may stand between the word and the slip: "the missing 4-leg accumulator", "a deleted saved mixed slip"
_GONE_FILLER = r"(?:(?:saved|the|my|\d+\s*-?\s*(?:legs?|folds?)|mixed|sportybet)\s+){0,3}"
# who removed it, and how: "I accidentally deleted", "my friend deleted", "someone removed"
_GONE_SUBJECT = (r"(?:(?:i|you|we|they|he|she|someone|somebody|my\s+\w+|the\s+\w+)\s+)?(?:\w+ly\s+)?"
                 r"(?:have\s+|had\s+|has\s+)?(?:\w+ly\s+)?")
_GONE_SLIP = (rf"\b{_GONE_WORD}\s+{_GONE_FILLER}{_SLIP_NOUN}\b"
              rf"|\b{_SLIP_NOUN}\s+(?:(?:that|which)\s+)?{_GONE_SUBJECT}{_GONE_VERB}\b"
              rf"|\b{_SLIP_NOUN}\s+(?:(?:that|which)\s+)?{_PERSON}{_CLEARED}{_CLAUSE_END}"
              rf"|\b{_PERSON}{_CLEARED}\s+{_GONE_FILLER}{_SLIP_NOUN}\b"
              # "an accumulator that was deleted", "my slip got removed", "the accumulator that went missing"
              rf"|\b{_SLIP_NOUN}\s+(?:(?:that|which)\s+)?(?:was|were|is|are|has\s+been|have\s+been|had\s+been|got)\s+"
              rf"(?:\w+ly\s+)?{_GONE_VERB}\b"
              rf"|\b{_SLIP_NOUN}\s+(?:(?:that|which)\s+)?"
              r"(?:went|has\s+gone|have\s+gone|had\s+gone|is|was|got|are|were)\s+missing\b"
              rf"|\b{_SLIP_NOUN}\s+(?:(?:that|which)\s+)?(?:(?:i|you|we|was|were|has|have|had|is|are)\s+)*"
              r"(?:does\s*n[o']?t\s+exist|do\s*n[o']?t\s+exist|did\s*n[o']?t\s+exist|never\s+(?:been\s+)?"
              r"(?:saved|existed|made|created)|(?:is|was)\s*n[o']?t\s+saved|no\s+longer\s+exists?)\b")
# "I saved my 4-leg accumulator at 18:20 and deleted it yesterday": the user says the slip they saved is gone
_NARRATED = (rf"\b(?:i|we)\s+(?:had\s+|have\s+)?saved\s+(?:(?:the|my|a|an|this|that|both|all|two|mixed|sportybet|"
             rf"\d+\s*-?\s*(?:legs?|folds?))\s+)*{_SLIP_NOUN}\b(?:\s+[\w:'-]+){{0,8}}?\s+(?:and|but|then)\s+"
             rf"(?:(?:then|later|afterwards)\s+)?(?:(?:i|we)\s+)?(?:\w+ly\s+)?{_ANY_GONE_VERB}\s+(?:it|them|both)\b")
# a clear statement that a slip was deleted or removed, active or passive: "I deleted my saved 4-leg accumulator",
# "the slip I removed", "At 07:59 the slip was deleted", "my slip got removed", "the accumulator went missing", "the
# slip from 12 December I deleted yesterday". A leg count or date in it describes the deleted slip, never a new one
_SLIP_DET = (r"(?:(?:the|my|this|that|these|those|a|an|our|his|her|their|both|all|two|three|of|and|or|saved|mixed|"
             r"sportybet|old|latest|last|\d+\s*-?\s*(?:legs?|folds?))\s+)*")
_PASSIVE_GONE = (rf"(?:(?:that|which)\s+)?(?:(?:was|were|is|are|got|has\s+been|have\s+been|had\s+been)\s+(?:\w+ly\s+)?"
                 rf"{_GONE_VERB}|(?:went|has\s+gone|have\s+gone|had\s+gone|got|was|is|are|were)\s+missing)\b")
_DELETION_STATEMENT = (rf"\b{_PERSON}{_ANY_GONE_VERB}\s+{_SLIP_DET}{_SLIP_NOUN}\b"
                       rf"|\b{_SLIP_NOUN}\s+(?:(?:that|which)\s+)?{_PERSON}{_ANY_GONE_VERB}{_CLAUSE_END}"
                       rf"|\b{_SLIP_NOUN}\s+{_PASSIVE_GONE}"
                       rf"|\b{_SLIP_NOUN}\s+{_GONE_VERB}{_CLAUSE_END}"
                       rf"|\b{_SLIP_NOUN}\s+(?:from|saved|made|created|placed)\s+"
                       r"(?:(?!(?:games?|fixtures?|matches|odds|legs?|predictions?|selections?|picks?|teams?|markets?|"
                       r"prices?|results?)\b)[\w:-]+\s+){0,6}?"
                       rf"(?:(?:and|that|which)\s+(?:{_PERSON})?|{_PERSON}){_ANY_GONE_VERB}{_CLAUSE_END}"
                       # "deleted my 4-leg accumulator yesterday": a statement without a subject
                       rf"|^\s*(?:(?:just|already|also)\s+)?{_ANY_GONE_VERB}\s+{_SLIP_DET}{_SLIP_NOUN}\b"
                       # "the 4-leg slip from 12 December was deleted", "the accas I saved on 12 December were removed"
                       rf"|\b{_SLIP_NOUN}\s+(?:(?:that|which)\s+)?(?:(?:i|we)(?:\s+had|\s+have)?\s+)?"
                       rf"(?:from|saved|made|created|placed|on|at)\s+"
                       rf"(?:(?:on|at|in|of|the|\d{{1,2}}(?::\d{{2}})?(?:st|nd|rd|th|am|pm)?|{_MONTH}|\d{{4}}|utc|gmt|"
                       rf"yesterday|today|this|last|morning|afternoon|evening|night)\s+){{1,6}}{_PASSIVE_GONE}"
                       rf"|{_NARRATED}")
# a deleted slip that only describes a new accumulator ("4 selections like the accumulator I deleted")
_LIKE_BEFORE = r"\b(?:like|unlike|similar\s+to|same\s+as|as|than|instead\s+of|replac(?:e|ing))\s+(?:\S+\s+){0,3}$"
# a request to undo a deletion or restore a slip: the operator is read-only and cannot do it
_RESTORE = (rf"\b(?:undo|reverse)\s+(?:the\s+)?(?:deletion|removal)\s+of\b|\b(?:undelete|restore|recover|bring\s+back)"
            rf"\s+(?:my\s+|the\s+|a\s+|that\s+)?(?:(?:deleted|removed|erased|lost|old|saved)\s+)*{_SLIP_NOUN}\b")
# a request to delete, remove or change a saved slip ("delete my latest accumulator", "remove the third leg of my
# accumulator", "show me my latest accumulator and delete it", "cancel my accumulator"): refused, as the operator is
# read-only. The slip may be named by its details ("delete my 07:59 slip", "delete booking code BC12345")
_SLIP_MODS = (rf"(?:(?:my|the|this|that|these|those|all|every|both|a|an|of|saved|latest|last|newest|most\s+recent|"
              rf"old|older|mixed|sportybet|\d+\s*-?\s*(?:legs?|folds?)|\d{{1,2}}:\d{{2}}(?:\s*(?:am|pm))?|utc|gmt|"
              rf"\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH}(?:\s+\d{{4}})?|{_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?"
              rf"(?:\s+\d{{4}})?|\d{{4}}-\d{{1,2}}-\d{{1,2}}|yesterday'?s?|today'?s?|two|three|four|other|another|"
              # a market named as the slip's detail: "my over 1.5 accumulator", "my BTTS acca", "my 1X2 slip"
              rf"(?:over|under)\s+\d+(?:\.\d+)?(?:\s+goals?)?|over\s*[/ ]\s*under|btts|1x2|1x|x2|double\s+chance|"
              rf"bet|current|existing)\s+)*")
_DELETE_VERB = (r"(?:delete|remove|erase|wipe(?:\s+out)?|trash|bin|scrap|purge|destroy|discard|clear(?:\s+out)?|"
                r"throw\s+(?:away|out)|get\s+rid\s+of)")
_MODIFY_VERB = (r"(?:cancel|void|edit|modify|amend|update|rename|alter|change|cash\s+out|settle|re-?settle|"
                r"duplicate|copy|clone|split|merge|combine|join|mark|double|triple|halve|increase|reduce|lower|raise|"
                r"top\s+up|resubmit|re-?place|rebet)")
# the slip nouns a change can name: a saved slip, or "my bet" / "my bet slip"
_CHANGED_NOUN = (rf"(?:{_SLIP_NOUN}|bets?|wagers?|betslips?"
                 r"|(?:(?<=my\s)|(?<=saved\s)|(?<=latest\s)|(?<=last\s))tickets?)")
_DELETE_COMMAND = (rf"\b{_DELETE_VERB}\s+{_SLIP_MODS}{_CHANGED_NOUN}\b"
                   rf"|\b{_DELETE_VERB}\s+(?:the\s+|my\s+|this\s+|that\s+)?(?:saved\s+)?(?:slip\s+)?"
                   r"(?:booking\s+code|id)\b"
                   # "delete everything I saved", "remove all my saved ones"
                   rf"|\b{_DELETE_VERB}\s+(?:everything|all|anything)\s+(?:(?:that\s+)?(?:i|we)(?:'ve|\s+have)?\s+"
                   r"(?:ever\s+)?saved|(?:my\s+)?saved|of\s+my\s+saved)\b"
                   rf"|\b{_DELETE_VERB}\s+(?:all\s+)?my\s+saved\s+(?:ones|stuff|bets?)\b"
                   # "save the 07:59 slip again", "re-save my accumulator": a write, refused in the same way
                   rf"|\bsave\s+{_SLIP_MODS}{_SLIP_NOUN}\s+again\b|\bre-?save\s+{_SLIP_MODS}{_SLIP_NOUN}\b")
# "cancel my accumulator", "void my latest slip", "edit the 07:59 slip": a change to a saved slip ("update the
# accumulator with tonight's games" alone may describe a new accumulator)
_MODIFY_COMMAND = rf"\b{_MODIFY_VERB}\s+(?P<mods>{_SLIP_MODS}){_CHANGED_NOUN}\b"
# a change to a saved slip's legs or stake: "remove leg 3 from the accumulator saved on 12 December", "add a leg to my
# latest accumulator", "change the stake on my mixed slip"; "the accumulator" alone may be a new accumulator
_LEG_CHANGE = (r"\b(?:delete|remove|erase|trash|clear|drop|take\s+out|take|cut|get\s+rid\s+of|swap|replace|change|"
               r"edit|add|insert|put|move|update|increase|reduce|lower|raise|double|triple|halve|set|split|"
               r"copy|duplicate|mark|cancel|void)\s+(?:[\w'-]+\s+){0,5}?"
               r"(?:from|off|out\s+of|of|in|on|to|into)\s+(?P<det>my|your|this|that|the)\s+"
               rf"(?P<mods>{_SLIP_MODS}){_SLIP_NOUN}\b")
# "show me my latest accumulator and remove leg 2": a change to the legs of the saved slip just named
_LEG_OP = (r"\b(?:delete|remove|drop|cut|swap|replace|change|edit|add|insert|take\s+out|get\s+rid\s+of)\s+"
           r"(?:the\s+|a\s+|another\s+|one\s+)?(?:(?:first|second|third|fourth|fifth|last|final|\d+(?:st|nd|rd|th)?)\s+)?"
           r"(?:legs?|selections?|picks?)(?:\s+\d+)?\b"
           r"|\b(?:change|double|triple|halve|increase|reduce|lower|raise|set|edit)\s+(?:the\s+|its\s+|my\s+)?stakes?\b"
           r"|\bmark\s+(?:it|them)\s+as\b|\b(?:duplicate|copy|clone|split|merge|cash\s+out|void|cancel|settle)\s+"
           r"(?:it|them)\b")
# "... and delete it", "... then remove it" after a saved slip was named
_DELETE_IT = rf"\b(?:{_DELETE_VERB}|{_MODIFY_VERB})\s+(?:it|them|this\s+one|that\s+one|both)\b"
# a change asked for after the saved slip is named: "my latest slip needs to be cancelled", "I'd like the stake on my
# latest accumulator doubled", "please get my latest slip settled", "my most recent accumulator, please void"
_CHANGED_FORM = (r"(?:cancell?ed|cancell?ing|voided|voiding|settled|settling|duplicated|duplicating|copied|copying|"
                 r"cloned|split|splitting|merged|merging|edited|editing|amended|amending|renamed|renaming|"
                 r"updated|updating|changed|changing|altered|modified|doubled|doubling|tripled|halved|increased|"
                 r"increasing|reduced|reducing|lowered|raised|topped\s+up|cashed\s+out|cashing\s+out|marked|"
                 r"resubmitted|rebet|deleted|deleting|removed|removing|erased|wiped|trashed|binned|scrapped|"
                 r"discarded|cleared|killed|nuked|ditched|dumped)")
# ("get" and "have" only open a request: "did the Lakers get trashed" is not one)
_ASKED_CHANGE = (r"(?:\b(?:needs?|should|must|has\s+to|have\s+to|got\s+to|can|could|would|will|wants?|like|please)"
                 r"|^\s*(?:get|have))\b(?:\s+[\w'\u2019:-]+){0,8}?\s+(?<!that )(?<!which )(?<!was )(?<!were )"
                 rf"(?:(?:be|been|get|got)\s+)?(?:\w+ly\s+)?(?<!excluding )(?<!exclude )(?<!except )(?<!without )"
                 rf"(?<!skipping )(?<!skip )(?<!ignoring )(?<!ignore )(?<!no )(?<!not )(?<!any )(?<!all )"
                 # "excluding deleted fixtures", "removed games", "combined odds" describe predictions, not the slip
                 rf"{_CHANGED_FORM}\b(?!\s+(?:fixtures?|games?|matches|odds|legs?|picks?|selections?|predictions?|"
                 r"markets?|teams?|players?|results?|prices?|lines?|tips?|data|scores?)\b)"
                 rf"|\bplease\s+(?:{_DELETE_VERB}|{_MODIFY_VERB})\s*(?:it|them)?\s*[.!?]?\s*$"
                 rf"|\b(?:kill|nuke|ditch|axe|zap|dump)\s+{_SLIP_MODS}{_CHANGED_NOUN}\b")
# "make a copy of my latest accumulator", "make my latest accumulator a 6-leg one", "make the stake on my slip 10":
# a change to a saved slip, though worded with a building verb
_BUILD_CHANGE = (rf"\b(?:make|create|generate|build|produce)\s+(?:me\s+)?(?:a\s+|an\s+)?(?:new\s+)?"
                 rf"(?:copy|duplicate|clone|replica|version)\s+of\s+{_SLIP_MODS}{_SLIP_NOUN}\b"
                 rf"|\bmake\s+(?:my|the\s+(?:saved|latest|last|newest))\s+{_SLIP_MODS}{_SLIP_NOUN}\s+"
                 r"(?:a|an|into|have|bigger|smaller|longer|shorter)\b"
                 rf"|\bmake\s+the\s+stakes?\s+(?:on|of|for)\s+{_SLIP_MODS}{_SLIP_NOUN}\b")
# words that point at a particular slip without saying which one (asked about only when no detail identifies it)
_UNNAMED_SLIP = (rf"\b{_GONE_WORD_ALONE}\b"
                 r"|\b(?:specific|particular|certain|another|other|different|unknown|older|old)\b"
                 r"|\b(?:does|do|did)\s*n[o']?t\s+exist\b|\bnever\s+(?:been\s+)?(?:saved|existed|made|created)\b"
                 r"|\bno\s+longer\s+exists?\b")
# a gone word that describes something else ("missing results", "deleted games") is not about the slip
_GONE_ANY = (rf"\b{_GONE_WORD_ALONE}\b(?!\s+(?:results?|odds|prices?|legs?|games?|fixtures?|matches|data|scores?|"
             r"selections?|picks?|lines?|markets?|teams?|players?))|\b(?:does|do|did)\s*n[o']?t\s+exist\b"
             r"|\bnever\s+(?:been\s+)?(?:saved|existed|made|created)\b|\b(?:is|was)\s*n[o']?t\s+saved\b"
             r"|\bno\s+longer\s+exists?\b")
_TIME_OF_DAY = r"\b(?:night|morning|afternoon|evening|tonight)\b"
# when a gone slip was removed is not when it was saved: "the slip I removed yesterday", "deleted at 18:20 today",
# "removed 2 days ago" name no saved date or time. Every date, time and period after the removal word is set aside
_WHEN_PART = (r"(?:yesterday|today|tonight|earlier(?:\s+today)?|just\s+now|recently|this\s+(?:morning|afternoon|"
              r"evening|week|month)|last\s+(?:night|week|month|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|morning|afternoon|evening|night|"
              r"(?:\d+|an?|a\s+few|few|several)\s+(?:minutes?|hours?|days?|weeks?|months?)\s+ago|"
              rf"(?:the\s+)?\d{{1,2}}{_ORD}\s+(?:of\s+)?{_MONTH}\b\.?(?:\s+\d{{4}})?|{_MONTH}\.?\s+\d{{1,2}}{_ORD}\b"
              r"(?:\s+\d{4})?|(?:the\s+)?\d{1,2}(?:st|nd|rd|th)\b|\d{4}-\d{1,2}-\d{1,2}|"
              r"\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.)?|\d{1,2}\s*(?:am|pm|a\.m\.|p\.m\.)|"
              r"(?:utc|gmt)|monday|tuesday|wednesday|thursday|friday|saturday|sunday)")
_WHEN_RUN = (rf"((?:(?:on|at|in|around|about)\s+)?{_WHEN_PART}"
             rf"(?:\s+(?:(?:on|at|in|around|about)\s+)?{_WHEN_PART}){{0,3}})(?!\w)")
# when a slip was removed, after the verb ("deleted yesterday", "I deleted the slip at 07:59") ...
_REMOVAL_WHEN = (rf"\b(?:{_ANY_GONE_VERB}|missing)\s+(?:(?:it|them)\s+|(?:(?:this|that|the|my|a|an|saved|mixed|"
                 rf"sportybet|\d+\s*-?\s*(?:legs?|folds?))\s+)*{_SLIP_NOUN}\s+)?{_WHEN_RUN}")
# ... or before it ("At 07:59 I deleted the slip", "Yesterday I removed my accumulator", "Last Friday I deleted")
_REMOVAL_BEFORE = (rf"\b{_WHEN_RUN}\s+(?={_PERSON}{_ANY_GONE_VERB}(?!\w)"
                   rf"|{_SLIP_DET}{_SLIP_NOUN}\s+{_PASSIVE_GONE})")
# a date or time that belongs to the saving, not the removal ("the slip saved at 07:59 I deleted yesterday")
_SAVE_LEAD = (rf"\b(?:saved|from|made|created|placed|built)\s+(?:(?:on|at|in|around|about)\s+)?"
              rf"(?:{_WHEN_PART}\s+(?:(?:on|at|in|around|about)\s+)?)*$")


def _take_removal_times(t: _Text) -> list[str]:
    """Every removal date or time, blanked out so it is never read as the slip's saved date or time."""
    out = []
    for pattern in (_REMOVAL_WHEN, _REMOVAL_BEFORE):
        pos = 0
        while (m := re.compile(pattern).search(t.s, pos)) is not None:
            if re.search(_SAVE_LEAD, t.s[:m.start(1)]):
                pos = m.start() + 1
                continue
            out.append(m.group(1))
            t.s = t.s[:m.start(1)] + " " * (m.end(1) - m.start(1)) + t.s[m.end(1):]
            pos = m.end(1)
    return out


def _not_excluded(pattern: str, s: str):
    """The first match of ``pattern`` that does not follow an excluding word ("except the deleted ones")."""
    return next((m for m in re.finditer(pattern, s) if not re.search(_EXCLUDING, s[:m.start()])), None)


# football markets that no stored prediction (and no pool row) has: named, never mapped to another market
_UNSUPPORTED_MARKETS = (
    (r"\bdraw\s+no\s+bet\b|\bdnb\b", "Draw No Bet"),
    ((r"\bboth\s+teams\s+(?:not\s+to|to\s+not|won'?t|will\s+not)\s+score\b|\bboth\s+teams\s+to\s+score\s*[-:]?\s*no\b"
      r"|\bbtts\s*[-:]?\s*no\b|\bno\s+btts\b"), "Both Teams To Score: No"),
    (r"\b(?:half[-\s]?time\s*/?\s*full[-\s]?time|ht\s*/\s*ft|htft)\b", "Half-time/Full-time"),
    (r"\b(?:half[-\s]?time|ht|first[-\s]half|1st[-\s]half)\s+(?:result|winner|1x2)\b", "Half-time result"),
    (r"\bcorners?\b", "Corners"),
    # "booking code" / "booking id" name a saved slip, not the cards market
    (r"\bcards?\b|\bbookings?\b(?!\s+(?:codes?|ids?|numbers?|refs?|references?)\b)", "Cards"),
    (r"\b(?:home|away)\s+team\s+(?:goals|totals?|over|under)\b|\bteam\s+(?:goals|totals?)\b", "Team goals"),
    # other markets SportyBet has: without these a request for them would be filled with the ordinary picks
    (r"\b(?:(?:asian|european)\s+)?handicaps?\b|(?<!the\s)\b(?:points?\s+)?spreads?\b|\b(?:against|cover(?:s|ing)?)\s+the\s+spread\b",
     "Handicap"),
    (r"\b(?:correct|exact)\s+(?:scores?|goals)\b", "Correct score"),
    (r"\bodds?\s*(?:/|-|or|and)\s*evens?\b|\bevens?\s*(?:/|-|or|and)\s*odds?\b", "Odd or even"),
    (r"\bwin(?:s|ning)?\s+(?:either|both|at\s+least\s+one)\s+hal(?:f|ves)\b", "Win either half"),
    (r"\b(?:highest|most)\s+scoring\s+half\b|\b(?:second|2nd)[-\s]half\b", "Second half"),
    (r"\bclean\s+sheets?\b|\bwin(?:s|ning)?\s+to\s+nil\b", "Clean sheet"),
    (r"\b(?:(?:any\s?time|first|1st|last)\s+)?(?:goal\s?)?scorers?\b", "Goalscorer"),
    (r"\bmulti[-\s]?goals?\b", "Multigoal"),
    (r"\b[12]\s?up\b(?!\s+to\b)", "1UP or 2UP"),
    (r"\b(?:total\s+)?shots?\s+(?:on|off)\s+(?:target|goal)\b|\btotal\s+shots\b", "Shots on target"),
    (r"\boff\s?sides?\b", "Offside"),
    (r"\bpenalt(?:y|ies)\b", "Penalty"),
    ((r"\bplayer\s+(?:props?|points?|assists?|rebounds?|goals?|specials?)\b|\bprops\b|\b(?:double|triple)[-\s]doubles?\b"
      r"|\b(?:three|3)[-\s]pointers?\b"), "Player prop"),
    (r"\b(?:(?:first|1st|second|2nd|third|3rd|fourth|4th|last)[-\s])?(?:quarters?|qtrs?)\b(?![-\s]?finals?\b)", "Quarter"),
)
_PROB_BEFORE = r"(?:probability|chance|confidence|likelihood)\s+(?:of\s+)?$"
# words that leave something out. A market to leave out is read by ``_markets_out``; what it cannot place is asked about
_NO = (r"(?:excluding|exclude|except(?:\s+for)?|without|no|not|skip(?:ping)?|remove|drop|avoid|ignor(?:e|ing)|minus|other\s+than|"
       r"apart\s+from|leave\s+out|leaving\s+out|(?:do\s*n[o']?t|don\u2019t)\s+(?:want|like|need|include|use|(?:give|show)\s+me))")
_NOT_WANTED = rf"\b{_NO}\s+(?:the\s+|any\s+|all\s+)?$"


# "over/under", "overs and unders", "o/u": every full-time goals line; with a line ("over/under 2.5") both sides of it;
# "overs" / "over picks" and "unders" / "under picks" one kind
_HALF = r"(?P<h>(?:first|1st)[-\s]half\s+|fh\s+)?"
_AND = r"\s*(?:/|-|&|\+|and|or|n)?\s*"
_OVER_UNDER = rf"(?:overs?{_AND}unders?|unders?{_AND}overs?|o\s*/\s*u|u\s*/\s*o)"
_PICK_NEXT = r"(?=\s+(?:goals?\s+)?(?:legs?|selections?|picks?|tips?|predictions?|bets?|markets?)\b)"
_OVERS, _UNDERS = rf"(?:overs\b|over{_PICK_NEXT})", rf"(?:unders\b|under{_PICK_NEXT})"
# "any odds", "whatever the odds", "no minimum odds", "odds don't matter": the user wants every pick, also those that
# pay next to nothing
_ANY_ODDS = (r"\b(?:(?:at|with|for|on)\s+)?(?:any|all|whatever|every)\s+(?:the\s+|kinds?\s+of\s+)?(?:odds?|prices?)\b"
             r"|\bwhatever\s+(?:it|they)\s+pays?\b|\b(?:regardless|irrespective)\s+of\s+(?:the\s+)?(?:odds|prices?)\b"
             r"|\b(?:no|without\s+(?:an?\s+)?)\s*(?:min(?:imum)?\s+(?:odds|price)|(?:odds|price)\s+(?:limits?|min(?:imum)?|"
             r"filters?))\b|\bno\s+matter\s+(?:what\s+)?(?:the\s+)?odds\b|\bodds\s+(?:do(?:es)?\s*n[o']?t|don\u2019t)\s+matter\b")


def _goal_lines_text() -> str:
    return ", ".join(f"{'first-half ' if h == 'first_half' else ''}{k.title()} {x:g}"
                     for h, k, x in sorted(C.GOAL_LINES, key=lambda g: (g[0] != "match", g[1] != "over", g[2])))


def _college_line(t: _Text, asks: list) -> None:
    """"Over 141.5" for a college game: the app sets that line itself, so a line of the user's own is asked about."""
    for m in t.take(rf"\b(?:{_OVER_UNDER}|{_OVERS}|{_UNDERS}|over|under|[ou])\s*(?P<x>\d{{2,3}}(?:\.\d+)?)(?!\s*%)(?:\s*points?\b)?"):
        if float(m.group("x")) > 9.5 and ("." in m.group("x") or float(m.group("x")) >= 100):
            asks.append(f"The line of a college over/under cannot be chosen ('{' '.join(m.group(0).split())}'): the app sets it for "
                        "every game, seven points on the safe side of the bookmaker's. Ask without a line, for example 'Give me "
                        "5 college overs'.")
        else:
            t.s = t.s[:m.start()] + m.group(0) + t.s[m.end():]       # "under 10 legs" is none


def _football_markets(t: _Text, asks: list) -> list:
    """The football markets a request names, as ``C.MARKETS`` keys. Lines are read as market lines only; a market or
    line that no stored prediction has is asked about (named, never swapped for another market)."""
    out = []
    supported = ("match result (1X2), double chance (1X, 12, X2), both teams to score (yes) and the goals lines "
                 + _goal_lines_text())

    def add(key: str, m) -> None:
        if re.search(_NOT_WANTED, t.s[:m.start()]):      # "not under 1.5" is said of odds too
            asks.append(f"Do you want to leave out a market ({C.MARKET_LABEL[key]}), or do you mean the odds? Say for example "
                        "'no under 5.5 goals' or 'minimum odds 1.5'.")
        else:
            out.append(key)
    for pattern, name in _UNSUPPORTED_MARKETS:
        if t.take(pattern):
            asks.append(f"{name} is not a market in the stored predictions, so no selections can be given for it and "
                        f"no other market was used instead. Available football markets: {supported}. Basketball has the match "
                        "winners, and over/under points for college games.")
    for m in t.take(r"\b(?:a\s+)?goals?\s+before\s+half[-\s]?time\b"):
        add("goals_" + C.GOAL_LINES[("first_half", "over", 0.5)], m)
    line = r"(?P<x>\d+(?:\.\d+)?)"
    # a line is a half goal ("over/under 2.5") or written with "goals"; "over under 5 picks" asks for five
    for m in t.take(rf"\b{_HALF}{_OVER_UNDER}\s*(?:(?P<x>\d+\.5)(?![\d.]|\s*%)(?:\s*goals?\b)?|{line.replace('x>', 'x2>')}\s*"
                    r"goals?\b)"):
        half, x = "first_half" if m.group("h") else "match", float(m.group("x") or m.group("x2"))
        sides = {k: C.GOAL_LINES.get((half, k, x)) for k in ("over", "under")}
        said = f"{'first-half ' if half == 'first_half' else ''}{x:g}"
        for side in filter(None, sides.values()):
            add(f"goals_{side}", m)
        missing = [k for k, side in sides.items() if side is None]
        if len(missing) == 2:
            asks.append(f"Over/under {said} is not a line in the stored predictions, so no selections can be given for "
                        f"it and no other line was used instead. Available goals lines: {_goal_lines_text()}.")
        elif missing:
            there = "under" if missing == ["over"] else "over"
            t.notes.append(f"{missing[0].title()} {said} goals is not in the stored predictions, so only {there} {said} "
                           "goals is used.")
    for m in t.take(rf"\b{_HALF}{_OVER_UNDER}\b(?:\s+goals?\b)?"):
        if m.group("h"):
            for (half, _kind, _x), side in C.GOAL_LINES.items():
                if half == "first_half":
                    add(f"goals_{side}", m)
        else:
            add("over_under", m)
    goal_line = (rf"\b(?P<h>(?:first|1st)[-\s]half\s+|fh\s+)?(?P<k>over|under)(?:s(?=\s*\d+\.5))?\s*{line}"
                 rf"(?P<g>\s*goals?\b)?(?!\s*%)"
                 rf"(?!\s*(?:odds|individual|combined|probability|chance|confidence)\b)"
                 rf"|\b(?P<k2>[ou]){line.replace('x>', 'x2>')}\b")
    while (m := next((m for m in re.finditer(goal_line, t.s) if not re.search(_PROB_BEFORE, t.s[:m.start()])),
                     None)) is not None:
        kind = {"o": "over", "u": "under"}.get(m.group("k2"), m.group("k2")) or m.group("k")
        x = m.group("x") or m.group("x2")
        half = "first_half" if m.group("h") else "match"
        # only a half-goal line ("over 1.5") or a line written with "goals" is a goals market; "over 2" stays unread
        if not (m.group("g") or m.group("h") or m.group("k2") or re.fullmatch(r"\d+\.5", x)):
            break
        prefix = t.s[:m.start()]
        t.s = prefix + " " * (m.end() - m.start()) + t.s[m.end():]
        side = C.GOAL_LINES.get((half, kind, float(x)))
        said = f"{'first-half ' if half == 'first_half' else ''}{kind.title()} {float(x):g}"
        if side is None and float(x) > 9.5:      # not a goals line: e.g. an NBA points total, not in the pool
            asks.append(f"{said} is not a market line in the operator's predictions (NBA totals are not in the "
                        f"Accumulator Lab pool), so nothing was used instead. Football goals lines: "
                        f"{_goal_lines_text()}.")
        elif side is None:
            asks.append(f"{said} goals is not a line in the stored predictions, so no selections can be given for it "
                        f"and no other line was used instead. Available goals lines: {_goal_lines_text()}."
                        + ("" if m.group("g") else " If you meant odds, say for example "
                           f"'{'minimum' if (kind == 'over') != bool(re.search(_NOT_WANTED, prefix)) else 'maximum'} odds {x}'."))
        else:
            add(f"goals_{side}", m)
    for pattern, key in ((_OVERS, "overs"), (_UNDERS, "unders")):      # after the lines: "over 1.5 picks" is one
        for m in t.take(rf"\b{pattern}(?:\s+goals?\b)?"):
            add(key, m)
    for m in t.take(r"\b(?:btts|both\s+teams\s+(?:to\s+)?score)(?:\s*[-:]?\s*yes)?\b")[:1]:
        add("btts", m)
    for code, key in (("1x", "dc_1x"), ("x2", "dc_x2"), ("12", "dc_12")):
        # "12" alone is a number of selections: it is a market only next to "double chance" or "dc"
        alone = rf"|\b{code}\b" if code != "12" else ""
        for m in t.take(rf"\b(?:double\s+chances?|dc)\s*[-:]?\s*{code}\b|\b{code}\s+double\s+chances?\b{alone}")[:1]:
            add(key, m)
    for m in t.take(r"\b1x2\b|\b(?:full[-\s]?time|match|ft)\s+results?\b")[:1]:
        add("result", m)
    # "football totals", "NBA total points": another name for over/under, unless a line of it was read ("over 2.5 total goals")
    totals = t.take(r"\btotal\s+(?:goals|points)\b|\b(?:goals?|points?)\s+totals?\b|\btotals\b")
    if totals and not out and not asks:
        add("over_under", totals[0])
    if t.take(r"\b(?:first|1st)[-\s]half\b"):
        asks.append("First-half picks are only over 0.5 goals. Say 'first half over 0.5 goals' to get those.")
    return out


# "2 over 1.5 and 2 BTTS", "3 NBA and 3 football": a number written right before a sport or market. Read as numbers
# per group only when two or more groups have one; a single number stays the request's number of selections
# the number is followed by a space (or "x "), so "1X2" is never read as 1 x X2
_GROUP_NUMBER = (r"(?<![\d.])\b(?P<n>\d{1,2})(?:\s*x)?\s+(?:(?:strongest|safest|best|top)\s+)?"
                 r"(?:(?:legs?|selections?|picks?|tips?)\s+(?:of\s+|from\s+|with\s+|on\s+|in\s+)?)?(?:the\s+)?")
# "over/under" beside a sport: "3 college overs and 2 football unders" are two markets
_GENERIC = ((_OVER_UNDER, "over_under", "points"), (_OVERS, "overs", "points_over"), (_UNDERS, "unders", "points_under"))
_POINTS_OF = {football: college for _pattern, football, college in _GENERIC}
_GROUP_PHRASES = (
    *((rf"{_COLLEGE}\s+{pattern}", college) for pattern, _football, college in _GENERIC),
    (rf"{_COLLEGE}\s+(?:match\s+)?(?:winners?|moneylines?)", "win"),
    (_COLLEGE, "NCAAB"),
    (r"(?:nba|basketball)", "NBA"),
    (r"(?:football|soccer)", "Soccer"),
    ((r"(?:(?P<h>(?:first|1st)[-\s]half\s+)?(?P<k>over|under)s?\s*(?P<x>\d+\.5)(?:\s*goals?)?|(?P<k2>[ou])(?P<x2>\d+\.5))"
      r"(?!\s*(?:%|odds|individual|combined|probability|chance))"), "goals"),
    (rf"{_OVER_UNDER}(?:\s*(?P<both>\d+\.5))?(?:\s*goals?)?(?!\s*\d)", "over_under"),
    (_OVERS, "overs"), (_UNDERS, "unders"),
    (r"(?:a\s+)?goals?\s+before\s+half[-\s]?time", "goals_first_half"),
    (r"(?:btts|both\s+teams\s+(?:to\s+)?score)(?:\s*[-:]?\s*yes)?", "btts"),
    (r"(?:double\s+chances?|dc)\s*[-:]?\s*(?P<dc>1x|x2|12)|(?P<dc2>1x|x2)", "dc"),
    (r"(?:double\s+chances?)", "double_chance"),
    (r"(?:1x2|match\s+results?|full[-\s]?time\s+results?)", "result"),
    (r"(?:match\s+winners?|moneylines?|(?:home\s+|away\s+|straight\s+)?wins?|winners?)", "win"),
    (r"(?:draws?)", "draw"),
)
_PER_MARKET = (r"\b(?:at\s+most|max(?:imum)?|no\s+more\s+than|up\s+to|only)?\s*(?P<n>\d{1,2})\s+"
               r"(?:selections?\s+|legs?\s+|picks?\s+)?(?:per|from\s+each|of\s+each|in\s+each|each)\s+market\b")
_DIFFERENT_MARKETS = (r"\b(?:(?:all|each|every)\s+)?(?:(?:from|in|across|on|with|using|of)\s+)?(?:(?!odds\b)\w+\s+)?"
                      r"(?:different|separate|distinct|various|varied)\s+markets?\b|\b(?:each|every)\s+(?:one\s+|leg\s+|"
                      r"selection\s+)?(?:from|in|on)\s+a\s+different\s+market\b|\bno\s+(?:repeated|duplicate|same)\s+"
                      r"markets?\b|\bnot\s+(?:all\s+)?(?:from\s+)?the\s+same\s+market\b")


def _beside(t: _Text) -> dict[str, set[str]]:
    """The sports that an over/under word stands beside: {"overs": {"NCAAB"}, "unders": {"Soccer"}} for "2 college overs,
    3 football unders", and both sports for "football and college overs". A word that stands beside none is not in it."""
    s = "".join("," if c == "," else x for c, x in zip(t.cased, t.s, strict=False))      # the commas end a phrase
    noun = r"(?:(?:goals?|points?|legs?|selections?|picks?|tips?|predictions?|bets?|markets?|games?|matches)\s+)?"
    out: dict[str, set[str]] = {}
    for pattern, key, _college in _GENERIC:
        for m in re.finditer(rf"\b(?P<before>{_SPORT_LIST})\s+{noun}(?:on\s+|with\s+)?{pattern}|\b{pattern}\s+{noun}"
                             rf"(?:(?:for|in|from|on|of|with)\s+)?(?:the\s+)?(?P<after>{_SPORT_LIST})\b", s):
            words = re.findall(_ANY_SPORT, m.group("before") or m.group("after"))
            out.setdefault(key, set()).update(map(_sport, words))
    return out


def _stored_markets(kind: str, m) -> list[str]:
    """The markets that a phrase of ``_GROUP_PHRASES`` names; none when its goals line is not stored."""
    if kind == "goals":
        k = {"o": "over", "u": "under"}.get(m.group("k2"), m.group("k2")) or m.group("k")
        side = C.GOAL_LINES.get(("first_half" if m.group("h") else "match", k, float(m.group("x") or m.group("x2"))))
        return [f"goals_{side}"] if side else []
    if kind == "goals_first_half":
        return ["goals_" + C.GOAL_LINES[("first_half", "over", 0.5)]]
    if kind == "over_under" and m.group("both"):
        return [f"goals_{s}" for k in ("over", "under") if (s := C.GOAL_LINES.get(("match", k, float(m.group("both")))))]
    if kind == "dc":
        return [{"1x": "dc_1x", "x2": "dc_x2", "12": "dc_12"}[m.group("dc") or m.group("dc2")]]
    return [kind]


# "without draws", "no under 5.5 goals", "no overs or unders": the markets to leave out, in one stretch of the text
_OUT_DET = (r"(?:(?:the|any|all|an?|more|of|in|from|with|on|legs?|picks?|selections?|games?|matches|predictions?|tips?|bets?)\s+)"
            r"{0,3}")
_OUT_NOUN = r"(?:\s+(?:goals?|legs?|picks?|selections?|games?|matches|predictions?|tips?|bets?|markets?)\b){0,2}"
_MARKET_PHRASES = tuple((p, kind) for p, kind in _GROUP_PHRASES if kind not in C.ALL_SPORTS and not p.startswith(_COLLEGE))
_ONE_OUT = (rf"{_OUT_DET}(?:{_ANY_SPORT}\s+)?(?:" + "|".join(re.sub(r"\(\?P<\w+>", "(?:", p) for p, _kind in _MARKET_PHRASES)
            + rf")(?![\w.]){_OUT_NOUN}(?!\s+no\s+bet\b)")
_OUT_MARKETS = (rf"\b(?P<no>{_NO})\s+(?P<what>(?<!\bnot\s)(?:{_ONE_OUT})|(?<=\bnot\s)(?!(?:over|under)s?\s*\d+\.5(?!\s*goals?\b))(?:{_ONE_OUT}))"
                rf"(?P<more>(?:\s*(?:,|&|/|\b(?:and|or|nor)\b)\s*(?:(?:no|not|without)\s+)?(?:{_ONE_OUT}))*)")


def _goes_on(t: _Text, end: int, names: NM.Catalog | None) -> None:
    """"Without draws and Arsenal", "no NBA or draws": what follows the "and" is left out too, so it gets a "no" of its own."""
    m = re.match(r"\s*(and|or|nor)\s+(?=\S)", t.s[end:])
    if m is None:
        return
    rest = t.s[end + m.end():]
    said = re.match(rf"(?:the\s+)?{_ANY_SPORT}\b|{_ONE_OUT}", rest) or next(
        (x for x in NM.read(rest, t.cased[end + m.end():], (), names).mentions if re.fullmatch(r"(?:the\s+)?", rest[:x.start])), None)
    after = said and rest[said.end() if isinstance(said, re.Match) else said.end:]
    if said and not re.match(r"\s+only\b", after):
        t.s = t.s[:end + m.start(1)] + "no".ljust(len(m[1])) + t.s[end + m.end(1):]


def _markets_out(t: _Text, asks: list, names: NM.Catalog | None) -> list[tuple[str, str | None]]:
    """The markets a request leaves out, each with the sport it names ("no college overs"), blanked in ``t``. After "no" a comma
    starts something new ("no draws, over 1.5 goals"); after "without" it goes on ("without draws, btts")."""
    out: list[tuple[str, str | None]] = []
    s = "".join("," if c == "," else x for c, x in zip(t.cased, t.s, strict=False))
    for m in list(re.finditer(_OUT_MARKETS, s)):
        end = m.end()
        if m.group("no") in ("no", "not") and "," in m.group("more"):
            end = m.start("more") + m.group("more").index(",")
        said, found = s[m.start("what"):end], []
        t.blank(m.start(), end)
        _goes_on(t, end, names)
        for pattern, kind in _MARKET_PHRASES:
            for x in list(re.finditer(rf"(?<![\w.])(?:(?P<sport>{_ANY_SPORT})\s+)?(?:{pattern})(?![\w.])", said)):
                said = said[:x.start()] + " " * (x.end() - x.start()) + said[x.end():]
                sport, keys = _sport(x.group("sport")) if x.group("sport") else None, _stored_markets(kind, x)
                if not keys:
                    t.notes.append(f"There are no {' '.join(x.group(0).split())} picks, so there is nothing to leave out.")
                elif kind in ("win", "result") and (sport or re.search(r"\b(?:home|away)\b", x.group(0))):
                    asks.append("Winners can only be left out all together. Say 'no match winners', or name a sport to leave out, for "
                                "example 'without NBA'.")
                found += [(k, sport) for k in keys]
        out += found
    return list(dict.fromkeys(out))


def _group_numbers(t: _Text, asks: list) -> tuple[list[tuple[str, int]], tuple[int, int, int] | None]:
    """Numbers per sport or market ("2 over 1.5 and 2 BTTS"), in the order written; the numbers are blanked so they
    are not read again as a number of selections (the sport and market words stay for the usual reading). A single one
    is no group: for a sport or a football market it comes back as (number, start, end) and is the number of selections
    when the request has no other ("5 unders for today", "5 football over 1.5 goals")."""
    found = []
    for pattern, kind in _GROUP_PHRASES:
        for m in re.finditer(_GROUP_NUMBER + f"(?:{pattern})" + r"(?![\w.])", t.s):
            keys = _stored_markets(kind, m)       # a line that is not stored: the market reading asks about it
            if len(keys) == 1 and not any(m.start("n") == f[2] for f in found):
                found.append((keys[0], int(m.group("n")), m.start("n"), m.end("n"), m.group(0)))
    if len({f[0] for f in found}) < 2:
        lone = [f for f in found if f[0] not in ("win", "draw", "result") or f[0] == "win" and "winner" in f[4]]
        return [], (lone[0][1:4] if len(lone) == 1 else None)
    found.sort(key=lambda f: f[2])
    out: dict[str, int] = {}
    for key, n, a, b, _phrase in found:
        if key in out and out[key] != n:
            asks.append(f"You gave two numbers for {C.group_label(key)}. Please give one.")
        out[key] = n
        t.s = t.s[:a] + " " * (b - a) + t.s[b:]
    return list(out.items()), None


# the number before a team or league: "5 Premier League", "3 legs from La Liga", "2 from Italy"
_NAME_NUMBER = (r"(?<![\d.])\b(\d{1,2})(?:\s*x)?\s+(?:(?:strongest|safest|best|top)\s+)?(?:(?:(?:nba|basketball|football|soccer)\s+)?"
                r"(?:legs?|selections?|picks?|tips?|games?|matches|predictions?)\s+(?:of\s+|from\s+|with\s+|on\s+|in\s+|for\s+)|"
                r"(?P<bare>from|in)\s+)?(?:the\s+)?$")
_SPORT_NUMBER = (r"(?<![\d.])\b(\d{1,2})(?:\s*x)?\s+(?:(?:legs?|selections?|picks?|tips?)\s+(?:of\s+|from\s+|in\s+)?|(?P<bare>from|in)\s+)?"
                 r"(?:the\s+)?"
                 rf"(nba|basketball|football|soccer|{_COLLEGE})\b(?!\s+(?:legs?|selections?|picks?|tips?|games?)\s+(?:from|in|of)\b)")
# "after 6 in England", "odds 5 from Spain", "between 2 and 4 in Spain": there the number counts no picks
_NO_COUNT_BEFORE = (r"(?:\b(?:after|before|until|till|by|at|from|odds?(?:\s+of)?|over|under|above|below|least|most|than|minimum|maximum|min|max|of|"
                    r"next|within)|\bbetween\s+[\d.]+\s+(?:and|to)|[-+@])\s*$")


def _counts_picks(m: re.Match, text: str) -> bool:
    return not m.group("bare") or re.search(_NO_COUNT_BEFORE, text[:m.start(1)]) is None


def _names(t: _Text, cat: NM.Catalog | None, v: dict, asks: list) -> tuple[NM.Found, tuple[int, int, int] | None]:
    """The teams and leagues a request names, as ``Constraints`` fields in ``v``, taken out of the text so that "Ligue 1" is
    never a number and "Man United vs Chelsea" never a market. Numbers per name ("3 Premier League and 2 La Liga") become
    ``name_counts``; a single one comes back as (number, start, end) for the usual reading."""
    said = {"NBA"} if t.has(r"\b(?:nba|basketball)\b") else set()
    said |= {"Soccer"} if t.has(r"\b(?:football|soccer)\b") else set()
    found = NM.read(t.s, t.cased, said, cat)
    asks += found.asks
    t.notes += found.notes
    numbers = {}
    for m in found.mentions:
        if (key := found.key(m)) and (n := re.search(_NAME_NUMBER, t.s[:m.start])) and _counts_picks(n, t.s):
            numbers[n.start(1), n.end(1)] = (key, int(n.group(1)), m)
    for a, b in found.spans:
        t.blank(a, b)
    sports = [(m.start(1), m.end(1), next(s for s, word in _SPORT_WORDS if re.fullmatch(word, m.group(3))), int(m.group(1)))
              for m in re.finditer(_SPORT_NUMBER, t.s) if (m.start(1), m.end(1)) not in numbers and _counts_picks(m, t.s)] if numbers else []
    lone = None
    if len(numbers) + len(sports) > 1:
        groups: dict[str, int] = {}
        for a, b, key, n in sorted([*((a, b, k, n) for (a, b), (k, n, _m) in numbers.items()), *sports]):
            if groups.setdefault(key, n) != n:
                asks.append(f"You gave two numbers for {C.name_group_label(key)}. Please give one.")
            t.blank(a, b)
        without = [m.text for m in found.mentions if (k := found.key(m)) and k not in groups]
        if without:
            asks.append(f"Please give a number for {', '.join(without)} too, or one number for all of them.")
        else:
            v["name_counts"] = tuple(groups.items())
    elif numbers:
        ((a, b), (_key, n, _m)), = numbers.items()
        lone = (n, a, b)
    for field_ in ("leagues", "teams", "matches", "not_leagues", "not_teams"):
        if x := getattr(found, field_):
            v[field_] = tuple(x)
    return found, lone


_SAVED_HELP = ("Name the saved slip by its date (for example 12 December 2026), time (07:59 UTC), number of legs "
               "(4-leg) or ID, as shown in 'Show me my saved accumulators'.")


def _month(name: str) -> int:
    return next(i for i, m in enumerate(C.MONTHS, 1) if m.startswith(name[:3]))


def _saved_query(t: _Text, mixed_kind: bool, kind: str | None = None, gone: str | None = None,
                 listing: bool = False, stated: bool = False,
                 narrated: bool = False) -> tuple[C.SavedQuery | None, str | None]:
    """Which saved slip the request names: (query, None), or (None, clarification). Every number must be placed;
    a request whose details cannot all be read is asked about, never answered with a different slip."""
    q: dict = {"kind": "mixed slip" if mixed_kind else kind}
    t.take(r"\b(?:mixed|sportybet)\s+(?:sportybet\s+)?slips?\b")
    if t.has(r"\b(?:called|named)\b"):
        return None, ("Saved slips cannot be looked up by name yet. " + _SAVED_HELP)
    if t.has(_LAST_TIME):
        return None, ("Please give the saved slip's date and time (for example 12 December 2026 at 21:10 UTC) "
                      "rather than 'last night' or similar. " + _SAVED_HELP)
    if t.has(r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|weekend|last\s+(?:week|month|year))\b"):
        return None, "Please give the saved slip's date rather than a weekday or week. " + _SAVED_HELP
    if t.take(r"\b(?:latest|newest|most\s+recent(?:ly)?|last)\b"):
        q["latest"] = True
    # a booking code can be letters only when the words "booking code" introduce it; an ID always has a digit
    refs = [m.group(1) for m in t.take(r"\bbooking\s+code\s*(?:is\s+|of\s+)?[:#]?\s*([a-z0-9]{4,32})\b")]
    refs += [m.group(1) for m in t.take(r"\b(?:id|code)\s*(?:is\s+|of\s+)?[:#]?\s*((?=[a-z]*\d)[a-z0-9]{4,32})\b")]
    if len({r.upper() for r in refs}) > 1:
        return None, "Please name one saved slip ID or booking code at a time."
    if refs:
        q["ref"] = refs[0].upper()
    if t.has(r"\b(?:booking\s+code|id)\b"):
        return None, ("Please put the ID or booking code straight after the words 'ID' or 'booking code', exactly as "
                      "shown in the saved-slips list. " + _SAVED_HELP)
    dates = []
    for m in t.take(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"):
        dates.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    for m in t.take(rf"\b(\d{{1,2}}){_ORD}\s+(?:of\s+)?{_MONTH}\b\.?(?:\s+(\d{{4}}))?"):
        dates.append((int(m.group(3)) if m.group(3) else None, _month(m.group(2)), int(m.group(1))))
    for m in t.take(rf"\b{_MONTH}\.?\s+(\d{{1,2}}){_ORD}\b(?:\s+(\d{{4}}))?"):
        dates.append((int(m.group(3)) if m.group(3) else None, _month(m.group(1)), int(m.group(2))))
    if t.has(r"\b\d{1,2}[/.]\d{1,2}(?:[/.]\d{2,4})?\b"):
        return None, ("A date written with numbers only (such as 12/11) can mean two different days. Please write the "
                      "month as a word, for example 12 December 2026.")
    rel = [0 for _ in t.take(r"\btoday\b")] + [-1 for _ in t.take(r"\byesterday\b")]
    if len(set(dates)) + len(set(rel)) > 1 and stated and gone:
        dates, rel = [], []                     # several deleted slips' dates: none identifies a saved slip
    if len(set(dates)) + len(set(rel)) > 1:
        return None, "Please give one date for the saved slip. " + _SAVED_HELP
    if dates:
        q["year"], q["month"], q["day"] = dates[0]
    if rel:
        q["relative_day"] = rel[0]
    times = []
    for m in t.take(r"\b(\d{1,2}):(\d{2})(?::\d{2})?\s*(am|pm|a\.m\.|p\.m\.)?(?![\w:])"):
        h, mi, ap = int(m.group(1)), int(m.group(2)), (m.group(3) or "").replace(".", "")
        if ap and not 1 <= h <= 12:
            return None, f"{m.group(0).strip()} is not a valid time. " + _SAVED_HELP
        h = (h % 12) + (12 if ap == "pm" else 0) if ap else h
        times.append(f"{h:02d}:{mi:02d}" if h < 24 and mi < 60 else "invalid")
    for m in t.take(r"\b(\d{1,2})\s*(am|pm|a\.m\.|p\.m\.)(?!\w)"):
        h, ap = int(m.group(1)), m.group(2).replace(".", "")
        if not 1 <= h <= 12:
            return None, f"{m.group(0).strip()} is not a valid time. " + _SAVED_HELP
        times.append(f"{(h % 12) + (12 if ap == 'pm' else 0):02d}")
    if "invalid" in times:
        return None, "That time is not valid. " + _SAVED_HELP
    if len(set(times)) > 1:
        return None, "Please give one time for the saved slip. " + _SAVED_HELP
    if times:
        q["time"] = times[0]
    if t.has(r"\b(?:est|edt|et|pst|pdt|pt|cst|cdt|bst|cet|cest|wat|eat|ist)\b"):
        return None, ("Saved slips are stored and listed in UTC (which is also Ghana time). Please give the time in "
                      "UTC, as shown in the saved-slips list.")
    t.take(r"\b(?:utc|gmt|z|ghana(?:\s+time)?|accra(?:\s+time)?)\b")
    legs = [int(m.group(1)) for m in t.take(r"\b(\d{1,2})\s*-?\s*(?:legs?|folds?|selections?|picks?)\b")]
    legs += [int(m.group(1)) for m in t.take(r"\bwith\s+(\d{1,2})\s+(?:legs?|selections?)\b")]
    if len(set(legs)) > 1 and stated and gone:
        legs = []                               # "my 4-leg and 20-leg accumulators" (deleted): asked about below
    if len(set(legs)) > 1:
        return None, "Please give one number of legs for the saved slip. " + _SAVED_HELP
    if legs:
        q["legs"] = legs[0]
    if t.has(_MONTH_ALONE):
        return None, "Please give the day as well as the month, for example 12 December 2026. " + _SAVED_HELP
    leftover = re.findall(r"\d+", t.s)
    if leftover:
        return None, (f"I could not tell what {', '.join(leftover)} refers to in a request for a saved slip, so "
                      "nothing was shown in its place. " + _SAVED_HELP)
    # descriptions without numbers that name a particular slip the operator cannot look up: asked about, never
    # answered with the latest slip
    if (m := re.search(_NUMBER_WORD, t.s)) is not None:
        return None, (f"Please write the number '{m.group(0).strip()}' in digits, for example '4-leg'. " + _SAVED_HELP)
    # a slip named by a date, time, number of legs, ID or booking code is looked up as asked; without any of them a
    # slip described as gone or as "the other one" cannot be identified. A listing of several slips ("my old saved
    # accumulators") lists them all as before, unless the slips are described as gone.
    identified = any(q.get(k) is not None for k in ("day", "relative_day", "time", "legs", "ref"))
    # the user said the slip was deleted: a leg count or a date alone may describe the deleted slip itself, so only
    # the time it was saved, its ID or its booking code can point at a slip that is still saved
    described = stated and gone and identified and q.get("time") is None and q.get("ref") is None
    if described or (narrated and gone):
        identified = False
    vague = re.search(_UNNAMED_SLIP, t.s)
    word = gone or (vague.group(0) if vague and not listing else None)
    if word and not identified:
        return None, (f"I cannot tell which saved slip you mean by '{word.strip()}', so nothing was shown. A "
                      "particular saved slip can only be found by its date, time, number of legs, ID or booking "
                      "code; a slip that was deleted or never saved cannot be shown. " +
                      ("You said you saved this slip and then deleted it, so it cannot be shown. If a slip is still "
                       "saved, ask to see it, for example 'Show me the accumulator saved at 18:20'. "
                       if narrated else
                       "A number of legs or a date alone may describe the deleted slip itself, so if the slip is "
                       "still saved, please add the time it was saved (for example 07:59 UTC), its ID or its booking "
                       "code. " if described else "") + _SAVED_HELP)
    if (m := re.search(_ORDER_WORD, t.s)) is not None:
        return None, (f"I cannot look up a saved slip by '{m.group(0).strip()}'. " + _SAVED_HELP)
    if (m := re.search(_TIME_OF_DAY, t.s)) is not None:
        return None, (f"Please give the time the slip was saved (for example 07:59 UTC) rather than "
                      f"'{m.group(0).strip()}'. " + _SAVED_HELP)
    return C.SavedQuery(**{k: v for k, v in q.items() if v is not None}), None


def _start_odds(v: dict) -> float | None:
    """The smallest odds a list of selections starts at: the first of ``C.START_ODDS`` that leaves room beside the
    user's own limits (a maximum, a minimum chance: "at least 85%" is worth 1.18 at most, a maximum for the combined
    odds), or None. The user's own minimum always counts instead, and goals lines named one by one ("over 0.5") are
    shown whatever they pay."""
    markets = v.get("markets", ())
    if (v.get("count") is None and v.get("reach_odds") is None) or v.get("min_odds") is not None or \
            (markets and not v.get("open_sports") and all(m in C.NAMED_LINES for m in markets)):
        return None
    room = min(v.get("max_odds", math.inf) / 1.2, 1 / v.get("min_prob", C.DEFAULT_MIN_PROB) / 1.06,
               (v.get("max_combined_odds", math.inf) / 1.1) ** (1 / max(v.get("count") or 1, 1)))
    return next((odds for odds in C.START_ODDS if odds <= room), None)


@dataclass
class _Said:
    """What a text names, before any default: ``v`` holds the ``Constraints`` fields it gives."""
    v: dict = field(default_factory=dict)
    asks: list[str] = field(default_factory=list)
    refused: str | None = None               # the request ends here
    any_odds: bool = False
    whole_day: bool = False                  # "any time"
    out: tuple[str, ...] = ()                # sports left out ("without NBA")


# "without NBA", "no football or college", "everything but college": sports to leave out
_SPORT_OUT = (r"\b(?:excluding|exclude|except(?:\s+for)?|without|skip(?:ping)?|avoid|ignor(?:e|ing)|minus|not|no|don'?t\s+want|"
              r"other\s+than|apart\s+from|leave\s+out|leaving\s+out|remove|drop|(?:everything|anything|all)\s+but)\s+"
              rf"(?:(?:any|the|from|in|all|of)\s+){{0,3}}(?P<sports>{_ANY_SPORT}\b(?:\s*(?:&|/|\b(?:or|nor|and)\b)\s*"
              rf"(?:(?:any|the|no)\s+)?{_ANY_SPORT}\b(?!\s+only\b))*)"
              r"(?:\s+(?:games?|matches|legs?|picks?|selections?|predictions?|teams?)\b)?")
_SURE = r"(?:sure|safe|solid|good|strong|straight|nice|sweet|clean|banker)"      # "2 sure odds"
_COLLEGE_NOTE = ("College picks are over/unders, because SportyBet locks most college winners. Say 'college winners' to see "
                 "those.")
NBA_TOTALS = "NBA over/under (total points) picks are not among the operator's predictions"
SPORTS_SAID = "NBA, football and college basketball"


def _sports_out(t: _Text, names: NM.Catalog | None) -> tuple[str, ...]:
    taken = t.take(_SPORT_OUT)
    for m in taken:
        _goes_on(t, m.end(), names)
    return tuple(dict.fromkeys(_sport(w) for m in taken for w in re.findall(_ANY_SPORT, m.group("sports"))))


# "not tomorrow", "no evening games"
_NOT_THEN = (r"\b(?:not|no|without|except(?:\s+for)?|excluding|skip|avoid|nothing|don'?t\s+want)\s+(?:(?:any|the|for|in|on|at|this|early|late)\s+)*"
             r"(?:today|tonight|tomorrow|mornings?|afternoons?|evenings?|nights?)\b(?:\s+(?:games?|match(?:es)?|picks?|kick[-\s]?offs?))?")


def _read(t: _Text, names: NM.Catalog | None, new_acca: bool = True) -> _Said:
    """Every field that a text names, by the rules of a request; what was read is blanked in ``t``."""
    said = _Said()
    v, asks, notes = said.v, said.asks, t.notes

    # ---- the time of day, before its numbers are taken for anything else
    if t.take(_NOT_THEN):
        asks.append("I can't leave out a day or a time of day. Please say when the matches should be, for example 'tomorrow' or 'after 6pm'.")
    hours = H.read(t.s)
    for a, b in hours.spans:
        t.blank(a, b)
    asks += hours.asks
    said.whole_day = hours.whole_day
    if hours.clock is not None:
        v["clock"] = hours.clock
    if hours.today:
        v["scope"] = "today"

    # ---- college basketball, before "basketball" and "football" are read as the NBA and soccer
    for m in list(re.finditer(_COLLEGE_LONG, t.s)):
        t.s = t.s[:m.start()] + "college".ljust(m.end() - m.start()) + t.s[m.end():]
    unsupported = {name for w, name in UNSUPPORTED.items() if "college" in name and t.take(rf"\b(?:{w})\b")}
    markets_out = _markets_out(t, asks, names)
    said.out = _sports_out(t, names)

    # ---- teams and leagues, before anything else takes their words or numbers
    found, name_number = _names(t, names, v, asks)
    for m in found.mentions:
        if m.left_out:
            _goes_on(t, m.end, names)
    said.out = tuple(dict.fromkeys((*said.out, *_sports_out(t, names))))
    markets_out += _markets_out(t, asks, names)

    if found.any and not new_acca and t.has(rf"\b(?:my|saved)\s+(?:saved\s+)?{_SLIP_NOUN}\b"):      # "my Arsenal slip"
        said.refused = (f"Saved slips cannot be looked up by team or league yet, so nothing was shown for "
                        f"{found.said()}. Say 'Show me my saved accumulators' to see all of them.")
        return said

    # ---- numbers per sport or market, and a limit per market (read before sports, markets and counts take the words)
    # "6 NBA selections" says the selections are NBA, and "double chance markets only" limits the market: neither
    # adds football (below), read before the numbers and words are taken
    nba_selections = t.has(r"\b\d+\s*-?\s*(?:nba|basketball)\s+(?:legs?|selections?|picks?|predictions?|games?|tips?|"
                           r"bets?)\b") or \
        t.has(r"\b(?:only|just)\s+(?:nba|basketball)\b|\b(?:nba|basketball)\s+only\b")
    market_only = t.has(r"\bmarkets?\s+only\b|\bonly\s+(?:the\s+)?(?:double|over|under|btts|both|draws?|1x|x2|"
                        r"first|goals?)\b|\b(?:over|under)\s*\d+(?:\.\d+)?(?:\s*goals?)?\s+only\b")
    said_goals = t.has(r"\bgoals?\b")
    joined = t.has(rf"\b{_COLLEGE}\b.*(?:\b(?:and|plus|with|also)\b|[&+])|(?:\b(?:and|plus|with|also)\b|[&+]).*\b{_COLLEGE}\b")
    beside = _beside(t)
    groups, lone = _group_numbers(t, asks)
    if name_number is not None and groups or v.get("name_counts") and (groups or lone):
        asks.append("Numbers can be given per team or league, or per market, not both in one request. Please ask for one of them.")
    elif name_number is not None and lone is not None and lone[1:] != name_number[1:]:
        asks.append(f"You asked for {name_number[0]} of a team or league and {lone[0]} of a market. Please give one number of "
                    "selections.")
    lone = lone or name_number
    for m in t.take(_PER_MARKET):
        v["max_per_market"] = int(m.group("n"))
    if t.take(_DIFFERENT_MARKETS):
        v.setdefault("max_per_market", 1)

    # ---- sports
    unsupported |= {name for w, name in UNSUPPORTED.items() if t.take(rf"\b(?:{w})\b")}
    sports = [s for s, w in _SPORT_WORDS if t.take(rf"\b{w}\b")]
    if found.sports:
        sports = [s for s in C.ALL_SPORTS if s in {*sports, *found.sports}]
    if unsupported:
        notes.append(f"{', '.join(sorted(unsupported))} {'is' if len(unsupported) == 1 else 'are'} not supported by the "
                     f"operator ({SPORTS_SAID} only)."
                     + (" The tennis picks are on the Tennis page and in the Accumulator Builder." if "tennis" in unsupported
                        else ""))
        if not sports:
            asks.append(f"The operator works with {SPORTS_SAID} predictions only. Which of those do you want?")
    if set(said.out) & set(sports or C.SPORTS):
        sports = [s for s in sports or C.SPORTS if s not in said.out]
        if not sports:
            asks.append(f"That leaves no sport. Which one do you want: {SPORTS_SAID.replace(' and ', ' or ')}?" if "NCAAB" in said.out
                        else "Without those only college basketball is left. If you want that, say for example 'Give me 5 college "
                             "over/under picks'.")
    if sports:
        v["sports"] = tuple(sports)

    # ---- combined odds (before individual odds and counts, which share words)
    wished: list[tuple[str, str]] = []       # "10 odds": the number, and the question if it is not the whole slip's
    plus = None                              # "10+ odds"
    for m in t.take(rf"{_COMBINED}\s+(?:of\s+)?(?:between|from)\s+{N}\s+(?:and|to|-)\s+{N}"):
        v["min_combined_odds"], v["max_combined_odds"] = _num(m.group(1)), _num(m.group(2))
    for m in t.take(rf"\b{_QUAL}\s+(?:of\s+)?{_COMBINED}\s+(?:of\s+)?{N}"):
        v["min_combined_odds" if _is_min(m.group("q")) else "max_combined_odds"] = _num(m.group(2))
    for m in t.take(rf"{_COMBINED}\s+(?:of\s+)?{_QUAL}\s+{N}"):
        v["min_combined_odds" if _is_min(m.group("q")) else "max_combined_odds"] = _num(m.group(2))
    for m in t.take(rf"\b{N}\s*{_UP}\s*(?P<what>{_COMBINED}|{_INDIVIDUAL}|odds)\b"):
        # "10+ odds" is the slip's; "1.25+ odds" is each selection's, as any two pay more than that together
        each = re.fullmatch(_INDIVIDUAL, m.group("what")) or (m.group("what") == "odds" and _num(m.group(1)) < 2)
        v["min_odds" if each else "min_combined_odds"] = _num(m.group(1))
        plus = None if each or m.group("what") != "odds" else _num(m.group(1))
    for m in t.take(rf"{_COMBINED}\s+(?:of\s+)?{N}\s*{_UP}"):
        v["min_combined_odds"] = _num(m.group(1))
    for m in t.take(rf"{_COMBINED}\s+(?:of\s+)?{N}\s*(?:{_DOWN}|max\b)"):
        v["max_combined_odds"] = _num(m.group(1))
    for m in t.take(rf"{_COMBINED}\s+(?:of\s+)?{N}|\b{N}\s+{_COMBINED}"):
        x = m.group(1) or m.group(2)
        ask = f"Should combined odds of {x} be a minimum or a maximum? (e.g. 'minimum combined odds {x}')"
        if m.group(2):
            wished.append((x, ask))
        else:
            asks.append(ask)

    # ---- individual odds
    ind = rf"(?:{_INDIVIDUAL}|odds|prices?)"
    chances: list[tuple[str | None, str]] = []
    # "no odds below 1.30", "no picks under 70%": a minimum
    for m in t.take(rf"\b(?:{_NO})\s+(?:any\s+|the\s+|more\s+)?(?:(?P<i>{ind})|{_COUNT_NOUN})\s+(?:(?:with|of|at|that\s+(?:are|pay|have)|"
                    rf"which\s+(?:are|pay|have)|priced|paying)\s+)?(?:(?P<i2>{ind})\s+)?(?:(?P<less>below|under|(?:less|lower|smaller)\s+"
                    r"than)|above|over|(?:more|higher|greater|bigger)\s+than)\s+(?P<x>\d+(?:\.\d+)?)(?![\d.]|\s*goals?\b)"
                    rf"(?:\s*(?P<pc>%)|\s+(?P<i3>{ind})\b)?"):
        if m.group("pc"):
            chances.append(("min" if m.group("less") else "max", m.group("x")))
        else:
            v["min_odds" if m.group("less") else "max_odds"] = _num(m.group("x"))
    for m in t.take(rf"{ind}\s+(?:of\s+)?(?:between|from)\s+{N}\s+(?:and|to|-)\s+{N}"):
        v["min_odds"], v["max_odds"] = _num(m.group(1)), _num(m.group(2))
    for m in t.take(rf"\b{_QUAL}\s+(?:of\s+)?{ind}\s+(?:of\s+)?{N}"):
        v["min_odds" if _is_min(m.group("q")) else "max_odds"] = _num(m.group(2))
    for m in t.take(rf"(?<!\d )\b{ind}\s+(?:(?:of|are|is|should|must|to|be|starting)\s+){{0,3}}{_QUAL}\s+{N}(?![\d.]|\s*goals?\b)"):
        v["min_odds" if _is_min(m.group("q")) else "max_odds"] = _num(m.group(2))
    for m in t.take(rf"\bbetween\s+{N}\s+(?:and|to|-)\s+{N}(?:\s+odds)?"):   # "predictions between 1.10 and 1.35"
        a, b = _num(m.group(1)), _num(m.group(2))
        if a > 1.0 and b > 1.0 and "." in (m.group(1) + m.group(2)):
            v["min_odds"], v["max_odds"] = a, b
            notes.append(f"Read 'between {m.group(1)} and {m.group(2)}' as individual decimal odds.")
        else:
            asks.append(f"What does 'between {m.group(1)} and {m.group(2)}' refer to: individual odds, combined "
                        "odds or probability? If it is the time of day, write it as 3pm or 15:00.")
    # "odds 1.25 to 1.60", "1.25-1.60"; without the word odds not from 1.5, which may be a goals line
    to = r"\s*(?:(?:and\s+)?up\s+to|to|-|\u2013)\s*(\d\.\d+)(?![\d.]|\s*(?:%|goals?\b))"
    for m in t.take(rf"{ind}\s+(?:of\s+)?(1\.\d+){to}|(?<![\d.])(?:from\s+)?(1\.(?!50?\b)\d+){to}(?:\s+{ind})?"):
        a, b = (g for g in m.groups() if g)
        v["min_odds"], v["max_odds"] = _num(a), _num(b)
        notes.append(f"Read '{a} to {b}' as individual decimal odds.")
    # "odds of 1.25 or more", "1.25 odds and above", "at least 1.25 odds": each selection's below 2, as above, or when
    # the words say so; "1.25+" and "not less than 1.25" too, as a goals line is written 1.5 and a chance with %
    side, x = rf"(?P<q>{_UP}|{_DOWN})", r"(?P<x>\d+(?:\.\d+)?)"
    for pat in (rf"(?P<i>{ind})\s+(?:(?:of|at)\s+)?{x}\s*{side}", rf"\b{x}\s*{side}\s*(?P<i>{ind})",
                rf"\b{x}\s+(?P<i>{ind})\s+{side}", rf"\b{_QUAL}\s+{x}\s+(?P<i>{ind})"):
        for m in t.take(pat):
            if _num(m.group("x")) < 2 or re.fullmatch(_INDIVIDUAL, m.group("i")):
                v["min_odds" if _is_min(m.group("q")) else "max_odds"] = _num(m.group("x"))
                continue
            ask = f"Should odds of {m.group('x')} be per selection or combined?"
            if _is_min(m.group("q")):
                wished.append((m.group("x"), ask))
            else:
                asks.append(ask)
    for pat in (rf"(?<![\d.])(?<!over )(?<!under )(?P<x>1\.\d\d)\s*{side}",
                rf"\b(?P<q>(?!over\b|under\b)(?:{_MIN_WORDS}|{_MAX_WORDS}))\s+(?P<x>1\.\d\d)",
                rf"\b(?P<q>(?!(?:(?:not|nothing)\s+)?(?:over|under)\b|from\b|up\s)(?:{_MIN_WORDS}|{_MAX_WORDS}))\s+(?P<x>1\.\d)"):
        for m in t.take(pat + r"(?![\d.]|\s*(?:%|goals?\b))"):
            v["min_odds" if _is_min(m.group("q")) else "max_odds"] = _num(m.group("x"))
            notes.append(f"Read '{m.group(0).strip()}' as individual decimal odds.")
    ask_odds = "Should odds of {x} be a minimum or a maximum, and per selection or combined?"
    for m in t.take(rf"\b{N}(?:\s*-\s*|\s+)(?:{_SURE}\s+)?odds\b(?!\s+per\b)"):
        wished.append((m.group(1), ask_odds.format(x=m.group(1))))
    for m in t.take(rf"{ind}\s+(?:of\s+)?{N}|\b{N}\s+{ind}"):
        asks.append(ask_odds.format(x=m.group(1) or m.group(2)))

    said.any_odds = bool(t.take(_ANY_ODDS))      # after the limits: "any odds above 1.10" is one

    # ---- football markets and their lines ("over 1.5", "under 3.5 goals", "BTTS", "1X"), read before probability
    # and counts so a line is never taken for odds, a probability or a number of legs
    college = "NCAAB" in sports
    if college:
        _college_line(t, asks)
    market_picks = _football_markets(t, asks)

    # ---- probability
    prob = r"(?:probability|chance|confidence|likelihood)"
    chances += [(m.group("q"), m.group(2)) for pat in (
        rf"\b{_QUAL}\s+(?:of\s+)?{prob}\s+(?:of\s+)?{N}\s*%?", rf"{prob}\s+(?:of\s+)?{_QUAL}\s+{N}\s*%?",
        rf"\b{_QUAL}\s+{N}\s*%(?:\s*{prob})?") for m in t.take(pat)]
    chances += [("min", m.group(1) or m.group(2)) for m in t.take(rf"\b{N}\s*%\s*(?:{_UP})?\s*{prob}|\b{N}\s*%\s*{_UP}")]
    for q, x in chances:
        if not _is_min(q):
            asks.append("A maximum probability is not supported; the Accumulator Lab filters by a minimum.")
            continue
        p = _num(x)
        v["min_prob"] = p / 100 if p > 1 else p

    # ---- number of selections
    # "give me 6 NBA legs, my 4-leg acca was deleted": a leg count that describes an existing slip ("my 4-leg acca")
    # is not the requested number; the requested one wins. Two different requested numbers are asked about.
    counts = []
    for m in t.take(rf"\b(?:top|strongest|safest|best)\s+(\d+)\b|\b(\d+)\s*-?\s*{_COUNT_FILLER}{_COUNT_NOUN}\b"
                    rf"|\b(\d+)\s*-?\s*(?:leg|fold|selection)\s+(?:accumulator|acca|slip|multiple|parlay)\b"):
        n = int(next(g for g in m.groups() if g))
        slip = m.group(3) is not None or re.match(rf"\s*(?:{_SLIP_NOUN}|multiples?|parlays?)\b", t.s[m.end():])
        counts.append((n, bool(slip) and re.search(_SLIP_OWNER, t.s[:m.start()]) is not None))
    requested = list(dict.fromkeys(n for n, describes in counts if not describes))
    if requested:
        v["count"] = requested[-1]
        if len(requested) > 1:
            asks.append(f"Please give one number of selections (you mentioned {', '.join(map(str, requested[:-1]))}"
                        f" and {requested[-1]}).")
    elif counts:
        v["count"] = counts[-1][0]
    elif lone is not None and "count" not in v:      # "5 unders for today", "4 BTTS tomorrow"
        n, a, b = lone
        v["count"] = n
        t.s = t.s[:a] + " " * (b - a) + t.s[b:]
    # "10 odds" without a number of selections is a slip that reaches 10; with one it could mean several things
    numbered = groups or {"count", "name_counts"} & set(v)
    reach = {_num(x) for x, _ask in wished}
    if plus is not None and not numbered and v.get("min_combined_odds") == plus and "max_combined_odds" not in v:
        reach.add(v.pop("min_combined_odds"))
    if numbered or {"min_combined_odds", "max_combined_odds"} & set(v) or any(x < 2 for x in reach):
        asks += [ask for _x, ask in wished]
    elif len(reach) == 1:
        v["reach_odds"] = reach.pop()
    elif reach:
        v["reach_odds"] = max(reach)
        asks.append(f"Which odds should the list reach: {', '.join(f'{x:g}' for x in sorted(reach))}? Please give one number.")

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
            asks.append(f"The window can be 1 to {C.MAX_DAYS} days: {C.WHY_DAYS}.")
        else:
            v["days"] = d
            if v.get("scope") in ("today", "tomorrow"):
                asks.append("Please give either a day (today / tomorrow) or a number of days, not both.")
    if t.has(r"\b(?:weekend|this week|next week|monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
             r"christmas|xmas|boxing\s+day|new\s+year)\b"):
        asks.append(f"Please say today, tomorrow or the next N days (up to {C.MAX_DAYS}).")

    # ---- markets
    markets = list(market_picks)
    if t.take(r"\b(?:match winners?|winners?|to win|moneylines?|(?:home|away|straight) wins?|wins)\b"):
        markets.append("win")
    if t.take(r"\bdouble chances?\b"):
        markets.append("double_chance")
    if t.take(r"\bdraws?\b"):
        markets.append("draw")
    counted = {k for k, _n in groups}
    # the sports that the over/under words may be about: those they stand beside, or every sport named
    over_under_of = {s for m in markets if m in _POINTS_OF for s in ((college and beside.get(m)) or sports)}
    points = not said_goals and "NBA" in over_under_of                    # the NBA's would be total points
    if college:
        markets = _with_college(markets, beside, "Soccer" in sports, counted)
    # "NBA and over 1.5 goals": a football market next to NBA alone means NBA selections and football selections of
    # that market. NBA keeps every NBA market unless an NBA market (match winner) is named too
    football_only = [m for m in markets if C.market_sports(m) == {"Soccer"}]
    counted_football = bool(counted & set(football_only))      # "2 NBA legs and 2 double chance"
    if sports == ["NBA"] and points and not counted_football:
        asks.append(f"{NBA_TOTALS}, so nothing was used instead. It has the NBA match winners, and over/under picks for "
                    "football goals and college basketball, for example 'Give me 5 football over/under picks'.")
    elif sports == ["NBA"] and football_only and not market_only and (counted_football or not nba_selections):
        sports = ["NBA", "Soccer"]
        if not any("NBA" in C.market_sports(m) for m in markets):
            v["open_sports"] = ("NBA",)
        notes.append(f"Football was added because {C.MARKET_LABEL[football_only[0]]} is a football market; NBA "
                     "selections are included as well.")
    elif college and football_only and "Soccer" not in sports:
        if counted_football or joined:
            sports = [s for s in C.ALL_SPORTS if s in {*sports, "Soccer"}]
            notes.append(f"Football was added because {C.MARKET_LABEL[football_only[0]]} is a football market; college "
                         "selections are included as well.")
        else:
            asks.append(f"{C.MARKET_LABEL[football_only[0]][0].upper()}{C.MARKET_LABEL[football_only[0]][1:]} is a football "
                        "market. College basketball has over/unders on points and winners, for example 'Give me 5 college "
                        "over/under picks'.")
    if college and not any("NCAAB" in C.market_sports(m) for m in markets):
        markets.append("points")
        if not asks:
            notes.append(_COLLEGE_NOTE)
    if markets:      # "3 NBA and 3 football over 1.5 picks"; beside college every sport without a market of its own is open
        v["open_sports"] = tuple(s for s in sports if s in v.get("open_sports", ()) or
                                 (s in counted or college and s not in over_under_of) and
                                 not any(s in C.market_sports(m) for m in markets))
    if not v.get("open_sports"):
        v.pop("open_sports", None)
    if sports:
        v["sports"] = tuple(sports)
    if markets:
        v["markets"] = tuple(dict.fromkeys(markets))
    if left := tuple(dict.fromkeys(x for m, sport in markets_out for x in (
            (m,) if m not in _POINTS_OF else (m,) * (sport != "NCAAB") + (_POINTS_OF[m],) * (sport in (None, "NCAAB")))
            if C.market_sports(x) & set(sports or C.SPORTS))):
        v["not_markets"] = left
    if points and "NBA" in sports and len(sports) > 1:
        used = " and ".join({"Soccer": "football goals", "NCAAB": "college over/unders"}[s] for s in sports if s != "NBA")
        notes.append(f"{NBA_TOTALS}: " + ("the NBA legs are match winners." if "NBA" in v.get("open_sports", ()) else
                                          f"only {used} were used."))
    if v.get("name_counts"):
        total = sum(n for _k, n in v["name_counts"])
        if v.setdefault("count", total) != total:
            asks.append(f"The numbers per team or league add up to {total}, but you asked for {v['count']} selections. Which "
                        "total do you want?")
    if groups:
        v["market_counts"] = tuple(groups)
        total = sum(n for _k, n in groups)
        if "count" not in v:
            v["count"] = total
        elif v["count"] != total:
            asks.append(f"The numbers per sport or market add up to {total}, but you asked for {v['count']} "
                        "selections. Which total do you want?")
        sports_named = {k for k in counted if k in C.ALL_SPORTS}
        if sports_named and "sports" in v:
            v["sports"] = tuple(x for x in C.ALL_SPORTS if x in set(v["sports"]) | sports_named)
    return said


def _with_college(markets: list[str], beside: dict[str, set[str]], football: bool, counted: set[str]) -> list[str]:
    """Over/unders in a request that names college basketball: its total points, and football's goals where football is named
    too. "College overs and football unders" gives each sport its own."""
    if counted & set(_POINTS_OF):                       # "2 overs and 3 college picks": the overs have a number of their own
        return markets + [k for k in C.POINTS if k in counted]
    if "over_under" not in beside and {"overs", "unders"} <= set(beside):      # "overs and 3 football unders" are two markets
        markets = [x for m in markets for x in (("overs", "unders") if m == "over_under" else (m,))]
    out = []
    for m in markets:
        of = beside.get(m, {"NCAAB", "Soccer"})
        out += [m] if m not in _POINTS_OF else [m] * (football and "Soccer" in of) + [_POINTS_OF[m]] * ("NCAAB" in of)
    return out


def _finish(v: dict, intent: str | None, any_odds: bool, asks: list[str], notes: list[str], raw: str) -> ParseResult:
    """The defaults for what was not said, and the checks."""
    v = dict(v)
    used = []
    start = None if any_odds else _start_odds(v)
    if start is not None:
        v["min_odds"] = start
        used.append("min_odds")
    elif any_odds and "min_odds" not in v:
        v["any_odds"] = True
        notes.append("Any odds: picks that pay next to nothing are included too.")
    if "sports" not in v:
        used.append("sports")
    if "days" not in v and v.get("scope", "window") == "window":
        used.append("days")
    if "min_prob" not in v:
        used.append("min_prob")
    if intent == "proposal" and "count" not in v and "reach_odds" not in v:
        asks.append(f"How many selections should the accumulator have (1 to {C.MAX_LEGS})? Or say '10 odds' for as many as it "
                    "takes to reach odds of 10.")
    try:
        c = C.validate(C.Constraints(intent=intent or "list", **v, defaults_used=tuple(used))) if not asks else None
    except C.ConstraintError as exc:
        c, asks = None, [f"{p[0].upper()}{p[1:]}." for p in exc.problems]
    if asks:
        partial = None
        try:
            partial = C.Constraints(intent=intent or "list", **v, defaults_used=tuple(used))
        except TypeError:   # pragma: no cover
            partial = None
        return ParseResult(partial, " ".join(dict.fromkeys(asks)), notes, raw)
    return ParseResult(c, None, notes, raw)


def parse(text: str | None, names: NM.Catalog | None = None) -> ParseResult:
    """``names``: the teams and leagues to read, by default the written ones (``names.catalog``)."""
    raw = (text or "").strip()
    if not raw:
        return ParseResult(None, "Tell me what to retrieve, for example: " + EXAMPLES[0] + ".", text=raw)
    t = _Text(raw)
    v: dict = {}
    notes = t.notes
    asks: list[str] = []

    # ---- intent words for saved slips (checked first: "my accumulator" is not a new proposal)
    mixed_kind = t.has(r"\b(?:mixed|sportybet)\s+(?:sportybet\s+)?slips?\b")
    # read before any words are consumed: "my latest saved slip" is the latest slip, "the slip I deleted" a gone one
    latest = re.search(_LATEST_SLIP, t.s)
    gone_m = _not_excluded(_GONE_SLIP, t.s)
    gone = re.search(rf"{_GONE_WORD}|{_ANY_GONE_VERB}|(?:does|do|did)\s*n[o']?t\s+exist|never\s+(?:been\s+)?\w+|"
                     r"(?:is|was)\s*n[o']?t\s+saved|no\s+longer\s+exists?", gone_m.group(0)).group(0) \
        if gone_m else None
    gone_any = _not_excluded(_GONE_ANY, t.s)
    plural = bool(re.search(r"\b(?:accumulators|accas|slips)\b", t.s))
    new_acca = t.has(_NEW_ACCA_VERB) or (t.has(_SELECTION_COUNT) and not t.has(_SHOW_VERB))
    # "I deleted my saved 4-leg accumulator": a statement about a deleted slip, whatever its leg count
    stated = next((m for m in re.finditer(_DELETION_STATEMENT, t.s)
                   if not re.search(_EXCLUDING, t.s[:m.start()]) and not re.search(_LIKE_BEFORE, t.s[:m.start()])),
                  None)
    # "give me 5 legs, I cleared my old slips from my phone", "give me 6 NBA legs, my 4-leg acca was deleted": an
    # explicit request for a number of legs, outside the deletion statement, asks for a new accumulator, as on main
    if stated and any(not (stated.start() <= m.start(1) < stated.end())
                      for m in re.finditer(rf"{_GIVE_VERB}\s+(?:me\s+|us\s+)?(?:(?:a|an|another|some)\s+)?"
                                           rf"({_SELECTION_COUNT[2:]})", t.s)):
        stated = None
    if stated and not t.has(_NEW_ACCA_VERB):
        new_acca = False
        if not gone:
            gone = re.search(rf"{_ANY_GONE_VERB}|missing", stated.group(0)).group(0)
    walk = bool(t.take(r"\bwalk\s+(?:me\s+)?through\b"))
    if new_acca and not walk:
        latest = gone = gone_any = stated = None
    if latest and not walk and t.has(_GIVE_VERB) and not t.has(_OWNED):
        latest = None
    # "the latest acca for tonight", "the latest accumulator with odds under 1.40": new predictions, as on main
    if latest and not walk and t.has(_PREDICTION_FILTER):
        latest = None
    leg_change = re.search(_LEG_CHANGE, t.s)
    # "remove NBA from the accumulator" can describe a new accumulator; "the accumulator saved on ..." is a saved one
    if leg_change and leg_change.group("det") == "the" and latest is None and \
            not re.search(r"\d|\b(?:saved|latest|last|newest|most)\b", leg_change.group("mods")) and \
            not t.has(r"\b(?:my|mine|saved|booking\s+code|id)\b"):
        leg_change = None
    slip_named = t.has(rf"\b{_SLIP_NOUN}\b") and (t.has(_OWNED) or latest is not None or walk or t.has(_SHOW_VERB))
    modify = re.search(_MODIFY_COMMAND, t.s)
    if modify and not re.search(r"\b(?:my|saved|latest|last|newest|most|this|that|these|those)\b|\d",
                                modify.group("mods")) and not t.has(_OWNED):
        modify = None
    owned_slip = slip_named or (t.has(rf"\b{_SLIP_NOUN}\b") and t.has(r"\b(?:my|mine|saved|latest|last|newest)\b"))
    if (not t.has(_NEW_ACCA_VERB) and (t.has(_DELETE_COMMAND) or modify or leg_change or
                                       (slip_named and (t.has(_DELETE_IT) or t.has(_LEG_OP) or t.has(_ASKED_CHANGE)))))\
            or (owned_slip and t.has(_BUILD_CHANGE)):
        return ParseResult(None, ("The operator is read-only, so it cannot delete, remove or change saved slips, and "
                                  "nothing was deleted or changed. To see a saved slip instead, name it by its date, "
                                  "time, number of legs, ID or booking code. " + _SAVED_HELP), notes, raw)
    if not (new_acca and not walk) and re.search(_RESTORE, t.s):
        return ParseResult(None, ("The operator is read-only, so it cannot undo a deletion or restore a slip, and a "
                                  "slip that was deleted cannot be shown. To see a saved slip, name it by its date, "
                                  "time, number of legs, ID or booking code. " + _SAVED_HELP), notes, raw)
    # a removal date is set aside before the saved-slip details are read, so it is never taken as the saved date
    removed_when = _take_removal_times(t) if gone or gone_any else []
    saved = bool(t.take(r"\b(?:my|saved)\s+(?:saved\s+)?(?:accumulators?|accas?|slips?|mixed slips?)\b"))
    # "the 4-leg accumulator saved on ...", "the slip I saved yesterday": a saved slip, never a new proposal
    saved = bool(t.take(r"\b(?:accumulators?|accas?|slips?)\s+(?:that\s+)?(?:i\s+)?saved\b")) or saved
    # "the latest slip", "my newest accumulator", "my most recent mixed slip": the latest saved slip, shown leg by leg
    saved = saved or gone is not None
    # "my newest accumulator" means a saved accumulator; "the latest slip" either kind; "mixed slip" a mixed slip
    acc_kind = "accumulator" if latest and not mixed_kind and re.search(r"\bacc", latest.group(0)) else None
    if walk or saved or latest:
        if (named := NM.read(t.s, t.cased, (), names)).any:
            notes.append(f"Saved slips cannot be looked up by team or league yet, so {named.said()} was not used.")
        intent = "walkthrough" if walk or latest else "saved"
        narrated = stated is not None and re.fullmatch(_NARRATED, stated.group(0)) is not None and not walk \
            and not t.has(_SHOW_VERB) and not t.has(r"\b(?:find|where|which)\b")
        query, ask = _saved_query(t, mixed_kind, acc_kind, gone, listing=intent == "saved" and plural,
                                  stated=stated is not None, narrated=narrated)
        shown = re.sub(r"^(?:on|in|around|about)\s+", "", removed_when[0].strip()) if removed_when else ""
        shown = re.sub(r"\b(?:utc|gmt)\b", lambda m: m.group(0).upper(),
                       re.sub(rf"\b(?:{_MONTH[1:-1]}|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
                              lambda m: m.group(0).capitalize(), shown))
        when = (f"'{shown}' is when the slip was removed, not when it was saved, so it was not used "
                "to look up a saved slip. ") if removed_when else ""
        if ask:
            return ParseResult(None, when + ask, notes, raw)
        if when:
            notes.append(when.strip())
        # reached only with identifying details (or a listing): a slip described as gone is never shown silently
        if word := gone or (gone_any.group(0) if gone_any else None):
            notes.append(f"You described the slip as '{word.strip()}': a slip that was deleted or never saved cannot "
                         "be shown. Only saved slips that match the details you gave are shown, if any.")
        try:
            c = C.validate(C.Constraints(intent=intent, defaults_used=(), saved_query=query))
        except C.ConstraintError as exc:
            return ParseResult(None, " ".join(f"{x[0].upper()}{x[1:]}." for x in exc.problems), notes, raw)
        return ParseResult(c, None, notes, raw)

    # ---- everything the request names
    if not removed_when and (plain := _requested(raw)) != raw:       # said in fewer ways, now that it is not about a saved slip
        t = _Text(plain)
        t.notes = notes
    if re.search(rf"\b{NEVER}\s+{_LEAVE_OUT}\b", raw.replace("\u2019", "'"), flags=re.IGNORECASE):       # "don't exclude Belgium"
        asks.append("Please say only what you want, or what to leave out, for example 'only Belgium' or 'without draws'.")
    if m := re.search(rf"\b(?P<many>(?:too|so|that)\s+(?:many|much))\s+(?!(?:{_COUNT_NOUN}|risk|money|odds?|of|to|as|for|time)\b)[^\W\d]", raw, flags=re.IGNORECASE):
        asks.append(f"The list can't go by '{m['many'].lower()}': say how many you want of each, for example '2 NBA and 3 football'.")
    if re.search(_REMARK, re.sub(r"\b(is|are|was|were)n't\b", r"\1 not", raw.replace("\u2019", "'"), flags=re.IGNORECASE), flags=re.IGNORECASE):
        return ParseResult(None, "If something should stay out of the list, please say it as 'without ...', for example '5 legs without draws'.",
                           notes, raw)
    said = _read(t, names, new_acca)
    if said.refused is not None:
        return ParseResult(None, said.refused, notes, raw)
    v = said.v
    asks += said.asks
    if "clock" in v and "scope" not in v and "days" not in v:
        v["scope"] = "today"
        notes.append("You gave a time without a day, so this is for today. Say 'tomorrow' or 'the next 3 days' for other days.")

    # ---- intent
    accumulator_words = t.take(r"\b(?:accumulators?|accas?|slips?|parlays?|multiples?|combine|combined|build|mixed|"
                               r"give me|get me)\b")
    list_words = t.take(r"\b(?:find|show|list|which|what|display)\b")
    combined = any(k in v for k in ("min_combined_odds", "max_combined_odds", "reach_odds"))
    if accumulator_words or combined:
        intent = "proposal"
    elif list_words or "count" in v or v:
        intent = "list"
    else:
        intent = None

    leftover = list(re.finditer(r"\d+(?:\.\d+)?", t.s))
    if leftover:
        time = any(re.search(r"\b(?:after|before|at|from|until|till|by)\s+$", t.s[:m.start()]) for m in leftover)
        asks.append(f"I couldn't tell what {', '.join(repr(m.group(0)) for m in leftover)} refers to. Say e.g. "
                    "'12 selections', 'maximum individual odds 1.35' or 'minimum combined odds 10'."
                    + (" If it is a time, write it as 6pm or 18:00." if time else ""))
    if v.get("max_per_market") is None and t.take(r"\b(?:different|separate|various)\s+(?:leagues?|competitions?|countries)\b"):
        notes.append("Picks from different leagues cannot be asked for yet. Name the leagues you want, for example '3 Premier "
                     "League and 2 La Liga legs'.")
    if intent is None and not asks:
        asks.append("I couldn't find a request I can operate. Try: " + "; ".join(EXAMPLES[:3]) + ".")
    return _finish(v, intent, said.any_odds, asks, notes, raw)
