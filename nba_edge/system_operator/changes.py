"""Changes to the list that is shown: "without Belgium", "replace number 3", "2 more", "add Arsenal", "tomorrow", "undo".

A change is read by rules, like a request, and moves only the filters of the request (``Constraints``). Whatever it does not
mention stays as it was: the filters, and with "more", "fewer", "add", "replace", "remove" and "without" also the picks of the
list (``Constraints.keep``). The list is then retrieved again in the one approved way (``proposal.build``): new picks are the
next that qualify, in the system's own order. So "replace number 3" leaves that match out and the next qualifying pick comes in.
No pick is changed, made up or chosen in another way, and what cannot be read for certain is asked about while the list stays.

``shown`` is the list as the user sees it, in order: dicts with key, match_key, sport, match, market, side, prob and price.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import pandas as pd

from nba_edge import accumulator as A
from nba_edge import sportybet_names as N
from nba_edge.system_operator import constraints as C
from nba_edge.system_operator import hours as H
from nba_edge.system_operator import names as NM
from nba_edge.system_operator import parser as P

SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()   # this file as imported (freshness.py)

EXAMPLES = ("without Belgium", "replace number 3", "2 more", "add Arsenal", "tomorrow", "higher odds")
HINT = "Try for example " + ", ".join(f"'{e}'" for e in EXAMPLES[:-1]) + f" or '{EXAMPLES[-1]}'."
# "higher odds": the Accumulator Builder's smallest odds per pick, and the highest minimum chance that leaves room for them
STEPS = ((1.10, 0.85), (A.MIN_ODDS, 0.75), (1.40, 0.60), (1.60, 0.50))
# "safer": the smallest chance of a pick. Nothing above the last one: picks of 90% and more pay next to nothing
SAFER = (0.75, 0.80, 0.85)
# what a list of "10 odds" can go by instead, for "higher odds" and "safer"
REACH = (2, 3, 5, 10, 20, 50, 100)


@dataclass
class Change:
    """What a text means for the list: ``constraints`` to retrieve it with, or ``ask`` (nothing changes; ``pending`` lets a
    short answer such as "2" complete the text), or ``action``: "undo" takes the last change back, "reset" goes back to the list
    as first asked for, "keep" leaves everything as it is. ``new`` is how many new picks the change asks for, of the kind ``of``;
    ``swap`` when they take the places of others; ``only_out`` says how to take those out without new ones. ``none`` is what to say
    when no pick is left."""
    constraints: C.Constraints | None = None
    said: list[str] = field(default_factory=list)
    ask: str | None = None
    action: str | None = None
    pending: dict | None = None
    new: int = 0
    of: str = ""
    swap: bool = False
    only_out: str = ""
    none: str = ""
    beats: float | None = None               # "higher odds": what the list is worth together, and the new one has to be worth more
    text: str = ""                           # what was read: an answer such as "2" as the change it completes ("2 more")
    unread: bool = False                     # nothing in the text could be read as a change


# ---------------------------------------------------------------- the words
_CARDINALS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen",
              "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty")
_ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth")
_CARD = rf"(?:\d{{1,2}}|{'|'.join(sorted(_CARDINALS, key=len, reverse=True))})"
_ORD = rf"(?:\d{{1,2}}(?:st|nd|rd|th)|{'|'.join(_ORDINALS)}|last)"
_NOUN = r"(?:predictions?|selections?|legs?|picks?|games?|matches|match|fixtures?|tips?|bets?|ones?)"
_REPLACE = r"(?:replace|swap(?:\s+out)?|change|switch(?:\s+out)?|exchange|substitute)"
_REMOVE = r"(?:remove|delete|drop|take\s+out|take\s+off|take\s+away|take|cut\s+out|cut|scrap|kick\s+out|get\s+rid\s+of|throw\s+out)"
_WITHOUT = r"(?:without|excluding|exclude|except(?:\s+for)?|leave\s+out|skip|avoid|ignore)"
_ADD = r"(?:add|include|including|put\s+in|put|plus|also)"
_KEEP = r"(?:only\s+keep|just\s+keep|keep)"
_LIST_WORD = r"(?:it|this|that|them|these|those|the\s+(?:whole\s+)?list|the\s+slip)"
# a number that counts picks: not 80%, 1.5, 3 odds, 2 goals, 3 days or 6pm
_NOT_COUNT = r"(?!\s*(?:%|\.\d|:|odds?\b|goals?\b|days?\b|hours?\b|am\b|pm\b|o'?clock\b|points?\b|percent\b))"
_MARK = r"(?:numbers?|nos?\b\.?|nr\.?|#)"
_PLACE = (rf"(?:(?:{_MARK}|picks?|legs?|games?|match(?:es)?|selections?|tips?|bets?|the)\s*)*"
          rf"(?:{_ORD}(?:\s+ones?\b(?!\s+and\b))?|{_CARD})\b{_NOT_COUNT}")
_PLACES = rf"{_PLACE}(?:(?:\s*(?:&|\+|/|-|\band\b|\bor\b|\bto\b)\s*|\s+){_PLACE})*(?:\s+{_NOUN}\b)?"
_OTHER_ONE = (r"(?:(?:an?|the|some|any)\s+)?(?:another|other|others|new|different|next|else|something|anything|fresh)\b(?:\s+(?:else|"
              rf"{_NOUN}))*")

_UNDO = (r"undo(?:\s+(?:it|that|this|the\s+last(?:\s+(?:one|change))?))?|(?:go\s+)?back|go\s+back\s+one|(?:the\s+)?previous(?:\s+(?:one|list))?"
         r"|revert|take\s+(?:it|that)\s+back|cancel(?:\s+(?:it|that|this|the\s+(?:last\s+)?change))?|as\s+(?:it\s+was\s+)?before|as\s+it\s+was"
         r"|(?:no\s+)?(?:put|bring)\s+(?:it|that|them)\s+back")
_RESET = (r"reset(?:\s+(?:it|all|everything|the\s+list))?|start\s+(?:again|over|afresh)|back\s+to\s+(?:the\s+)?(?:start|beginning|first\s+list|"
          r"original(?:\s+list)?)|(?:the\s+)?(?:original|first)\s+list|undo\s+(?:all|everything)")
_THINGS = r"(?:picks?|ones?|legs?|matches|games?|list|selections?|set|options?|choices?|tips?|bets?|slip|acca|accumulator|predictions?)"
_OTHERS = (rf"(?:(?:{_REPLACE}|refresh|shuffle|reshuffle)\s+(?:(?:them|it)\s+)?(?:all(?:\s+of\s+(?:them|it))?|everything|the\s+(?:whole\s+)?list|"
           r"every\s+(?:pick|leg|one)|them)|refresh|shuffle|reshuffle"
           rf"|(?:(?:some|a|an|the|all|completely|totally|entirely)\s+)*(?:other|others|different|new|fresh)(?:\s+{_THINGS})?"
           rf"|(?:something|anything)\s+(?:else|different|new)|another\s+(?:list|set|slip|acca|accumulator)|none\s+of\s+(?:these|those|them))")
_BIT = r"(?:(?:a\s+(?:bit|little)|much|even|little|slightly|way)\s+)*"
_SAFER = (rf"{_BIT}(?:safer|less\s+risky|lower\s+risk|less\s+risk|more\s+(?:secure|certain|likely)|surer|"
          rf"likelier|(?:lower|smaller|shorter|less)\s+(?:odds|prices?))(?:\s+{_THINGS})?")
_BOLDER = (rf"{_BIT}(?:riskier|more\s+risky?|higher\s+risk|(?:higher|bigger|better|larger|longer|more)\s+"
           rf"(?:odds|prices?)|(?:increase|raise|boost)\s+(?:the\s+)?odds|pay(?:s|ing)?\s+more)(?:\s+{_THINGS})?")
_MANY = rf"(?:(?:some|a\s+few|many|a\s+lot|lots|any|give\s+me|show\s+me|add|get\s+me|i\s+want|with)\s+)*(?:more|longer|bigger|extra)(?:\s+{_THINGS})?"
_FEW = rf"(?:(?:make\s+it|a\s+few|some|with)\s+)*(?:fewer|less|shorter|smaller)(?:\s+{_THINGS})?"
_FILLER = (r"(?:please|pls|plz|ok(?:ay)?|now|then|so|and|but|hey|hi|thanks?|thank\s+you|instead|for\s+me|give\s+me|show\s+me|get\s+me|send\s+me|"
           r"find\s+me|can\s+you|could\s+you|would\s+you|i(?:'d)?\s+(?:want|need|would\s+like|like)(?:\s+(?:you\s+)?to)?|let'?s|try|"
           rf"make|just|only|it|this|that|them|these|those|the|a|an|to|with|in|of|all|list|slip|too|as\s+well|also|(?!one\b){_NOUN})")
# a slip of the user's own is not the list on the page
_OWN_SLIP = (r"\b(?:my|saved)\b(?:\s+\S+){0,4}\s+(?:slips?|accas?|accumulators?)\b|\b(?:slip|acca|accumulator)s?\b(?:\s+\S+){0,3}\s+(?:i\s+)?saved\b|"
             r"\bbooking\s+codes?\b|\b(?:latest|last|newest)\s+(?:saved\s+)?(?:slip|acca|accumulator)\b")
_INSTEAD = r"instead\s+of|in\s+place\s+of|in\s+(?:the\s+)?place\s+of|rather\s+than"
_GONE = r"(?:(?P<is>is|was|are|were|got|has\s+been|have\s+been)\s+)?(?P<how>out|off|cancell?ed|postponed|called\s+off)"
_NOT_HERE = r"(?:save|book|bet|stake|load|send|share|copy|place\s+(?:it|this|(?:a|the|my)\s+bet))\b"
_STARTS = rf"\b(?P<verb>{_REPLACE}|{_REMOVE}|{_ADD}|{_KEEP})\b"


def _number(word: str) -> int:
    digits = re.match(r"\d+", word)
    return int(digits[0]) if digits else (_CARDINALS.index(word) if word in _CARDINALS else _ORDINALS.index(word)) + 1


def _places(text: str, n: int) -> list[int]:
    """The places a phrase names in a list of ``n``: "2 and 5" -> [2, 5], "3 to 5" -> [3, 4, 5], "the last two" -> [n-1, n],
    "the second one" -> [2]."""
    text = re.sub(rf"\b({_ORD})\s+ones?\b(?!\s+and\b)", r"\1", text)
    words = re.findall(rf"\b{_ORD}\b|\b{_CARD}\b|-|\bto\b", text)
    out: list[int] = []
    i = 0
    while i < len(words):
        w, after = words[i], words[i + 1:i + 3]
        if w in ("first", "last") and after and re.fullmatch(_CARD, after[0]):
            k = _number(after[0])
            out += range(1, k + 1) if w == "first" else range(n - k + 1, n + 1)
            i += 2
        elif w in ("-", "to"):
            i += 1
        else:
            first = n if w == "last" else _number(w)
            if len(after) == 2 and after[0] in ("-", "to"):
                out += range(first, (n if after[1] == "last" else _number(after[1])) + 1)
                i += 3
            else:
                out.append(first)
                i += 1
    return list(dict.fromkeys(out))


def _clean(text: str) -> str:
    return " ".join(re.sub(r"[?!,;]|\.(?!\d)", " ", str(text).lower().replace("\u2019", "'")).split())


def _bare(text: str) -> str:
    """A text without polite and empty words around it: "ok, make it safer please" -> "safer"."""
    s = _clean(text)
    while (x := re.sub(rf"^(?:{_FILLER})\s+(?=\S)|(?<=\S)\s+(?:{_FILLER})$", "", s)) != s:
        s = x
    return s


def _is(pattern: str, text: str) -> bool:
    return re.fullmatch(pattern, _clean(text)) is not None or re.fullmatch(pattern, _bare(text)) is not None


def is_change(text: str) -> bool:
    """Whether a text typed as a request can only mean a change to the list on the page: "without Belgium", "2 more", "replace
    number 3". What could be a request of its own ("5 NBA legs", "tomorrow", "over 1.5 goals") is not."""
    s = _clean(text)
    if not s or len(s) > 200 or re.search(_OWN_SLIP, s) or re.search(r"\b(?:give|show|find|build|make)\s+me\s+(?:an?\s+)?\d", s):
        return False
    if any(_is(p, text) for p in (_UNDO, _RESET, _OTHERS, _SAFER, _BOLDER, _MANY, _FEW)):
        return True
    s = re.sub(r"^(?:(?:please|pls|ok(?:ay)?|now|and|then|but|so|can\s+you|could\s+you)\s+)+", "", s)
    more = rf"(?:give\s+me\s+|show\s+me\s+)?(?:another\b|{_CARD}\s+(?:more|less|fewer|extra)\b(?!\s+than))"
    own = r"\b\d{1,2}\s*-?\s*(?:legs?|folds?|picks?|selections?)\b"         # "remove NBA and give me 5 legs" is a request
    return re.match(more, s) is not None or not re.search(own, s) and re.match(
        rf"(?:{_REPLACE}|{_REMOVE}|{_KEEP}|{_WITHOUT}|no|not|add|also|make\s+(?:it|this|that|them))\b", s) is not None


def is_question(text: str) -> bool:
    """"How accurate are NBA picks?" is no wish for NBA picks."""
    s = _clean(text)
    return str(text).strip().endswith("?") or re.match(r"(?:how|why|what|when|who|which|where|is|are|was|were|does|do|did|has|have)\b", s) is not None


# ---------------------------------------------------------------- the list while it is being changed
def named(c: C.Constraints) -> dict:
    """The fields the user has named so far, without the defaults: what ``parser._finish`` needs to build ``c`` again."""
    plain = C.Constraints(intent=c.intent)
    skip = {"intent", "timezone", "defaults_used", "saved_query", "any_odds", *c.defaults_used} | ({"days"} if c.scope != "window" else set())
    always = {"sports", "min_prob", "days"}
    return {f.name: x for f in fields(c) if f.name not in skip and ((x := getattr(c, f.name)) != getattr(plain, f.name) or f.name in always)}


class _Refused(Exception):
    """The change cannot be made; the message says why, or asks. ``pending``: see ``Change``."""

    def __init__(self, message: str, pending: dict | None = None, unread: bool = False):
        super().__init__(message)
        self.pending, self.unread = pending, unread


NONE_LEFT = "That would leave no pick. Say 'other picks' for a different list."


def kind_in_words(key: str) -> str:
    """"NBA", "football", "Spain - La Liga"."""
    return C.kind_label(key).replace("Football", "football")


def wider(c: C.Constraints) -> list[str]:
    """Changes that let more picks in, for the limits this request really has."""
    out = ["any time"] if c.clock is not None else []
    if c.scope != "window" or c.days < C.MAX_DAYS:
        out.append(f"the next {C.MAX_DAYS} days")
    out += [f"at least {least:.0%}" for least in (0.60, 0.50) if c.min_prob > least][:1]
    if c.min_odds is not None:
        out.append("any odds")
    return out


def _open(c: C.Constraints) -> bool:
    """A search without a number: it shows every pick that fits."""
    return c.count is None and c.reach_odds is None


def _higher(c: C.Constraints, rows: list[dict]) -> tuple[float, float] | None:
    """The next of ``STEPS`` for a list: above its smallest odds, and above what each of its picks is worth already."""
    least = float(A.worth(pd.DataFrame(rows)).min()) if rows else 1.0
    return next((step for step in STEPS if step[0] > max(c.min_odds or 1.0, least)), None)


def _lowest(c: C.Constraints, rows: list[dict]) -> float:
    """The chance of the riskiest pick of a list, as the page shows it."""
    return round(c.min_prob if _open(c) or not rows else min(r["prob"] for r in rows), 2)


def _safer(lowest: float) -> float | None:
    """The next of ``SAFER`` for a list: at least five points above its riskiest pick where there is such a step."""
    steps = [p for p in SAFER if p > lowest + 1e-9]
    return next((p for p in steps if p >= lowest + 0.05 - 1e-9), steps[-1] if steps else None)


def suggestions(c: C.Constraints, n: int, pending: dict | None = None, rows: list[dict] | None = None) -> list[str]:
    """Changes worth a button for a list of ``n`` picks, of which ``rows`` are drawn: the answers to an open question, ways to widen an
    empty list, or else the usual ones, as far as this list has them."""
    if pending is not None:
        return {"number": ["1", "2", "3"], "yes": ["yes", "no"], "choice": pending.get("choices", [])}.get(pending["kind"], [])
    if not n:
        return wider(c)
    out = []
    if c.count is not None:
        out += ["2 more"] * (n + 2 <= C.MAX_LEGS) + ["1 fewer"] * (n > 2)
    elif c.reach_odds is None and n > 5:
        out.append("make it 5")
    if c.reach_odds is not None:
        out += [f"{x[0]:g} odds" for x in (_reach(c.reach_odds, False), _reach(c.reach_odds, True)) if x]
    else:
        out += ["safer"] * (_safer(_lowest(c, rows or [])) is not None) + ["higher odds"] * (_higher(c, rows or []) is not None)
    out += ["other picks"] * (c.count is not None or c.reach_odds is not None)
    return out + ["tomorrow"] * (c.scope == "today")


def _reach(odds: float, up: bool) -> list[float]:
    """The next targets above or below the odds that a list goes by, the nearest first."""
    return [x for x in REACH if x > odds] if up else [x for x in reversed(REACH) if x < odds]


def widen_hint(c: C.Constraints) -> str:
    """" To widen it, say for example 'any time' or 'at least 60%'." Empty when the request is as wide as it can be."""
    ways = [f"'{w}'" for w in wider(c)[:2]]
    return f" To widen it, say for example {' or '.join(ways)}." if ways else ""


class _Working:
    """The request while a change is applied: ``v`` holds the fields named so far, ``rows`` the picks still in the list."""

    def __init__(self, c: C.Constraints, shown: list[dict]):
        self.before, self.v, self.rows = c, named(c), list(shown)
        self.intent, self.any_odds = c.intent, c.any_odds
        self.stay = True                     # the picks of the list stay; False: it is put together anew
        self.new, self.of, self.swap, self.only_out, self.none = 0, "", False, "", ""       # see ``Change``
        self.beats: float | None = None
        self.out: tuple[str, ...] = ()       # sports left out by this change
        self.said: list[str] = []
        self.notes: list[str] = []

    # ---- what the list holds now
    @property
    def open(self) -> bool:
        """A search without a number: it shows every pick that fits."""
        return self.v.get("count") is None and self.v.get("reach_odds") is None

    def sports(self) -> tuple[str, ...]:
        return self.v.get("sports", C.SPORTS)

    def kinds(self) -> list[str]:
        """The kinds with a number of their own ("2 NBA and 1 football", or added since)."""
        return [k for name in ("including", "name_counts", "market_counts") for k, _n in self.v.get(name, ())]

    def _pairs(self, rows: list[dict]) -> tuple:
        have = self.v.get("not_matches", ())
        new = tuple(dict.fromkeys((r["match_key"], str(N.row(r)["match"])[:200]) for r in rows))
        return have + tuple(p for p in new if p[0] not in {k for k, _n in have})

    def _counted(self, kinds: list[str]) -> dict[str, int]:
        """How many picks of the list are of each kind. A pick counts once, for the narrowest: a team before its league and
        sport."""
        narrow = sorted(kinds, key=lambda k: ("team:" not in k, "league:" not in k, "&" not in k, k in C.ALL_SPORTS))
        out = dict.fromkeys(narrow, 0)
        for r in self.rows:
            if (k := next((k for k in narrow if C.counts_for(k, r)), None)) is not None:
                out[k] += 1
        return out

    # ---- numbers of picks
    def _set(self, n: int, kinds: dict[str, int]) -> None:
        if not 1 <= n <= C.MAX_LEGS:
            raise _Refused(NONE_LEFT if n < 1 else f"An accumulator can have 1 to {C.MAX_LEGS} selections.")
        if self.v.pop("reach_odds", None):
            self.said.append("The list goes by its number of picks now, not by the odds to reach.")
        elif self.open and self.before.min_odds is None:        # "make it 5": the first five of those shown, whatever they pay
            self.any_odds = True
        for k in ("market_counts", "name_counts", "including"):
            self.v.pop(k, None)
        self.v["count"] = n
        if kinds := {k: x for k, x in kinds.items() if x > 0}:
            self.v["including"] = tuple(kinds.items())

    def set_size(self, n: int) -> None:
        if self.open:                        # an open search shows several picks of a match, a list with a number has one of each
            matches: dict = {}
            for r in self.rows:
                matches.setdefault(r["match_key"], r)
            self.rows = list(matches.values())
        if 1 <= n < len(self.rows):
            self.rows = self.rows[:n]
        self._set(n, self._counted(self.kinds()))

    def more(self, n: int) -> None:
        """"2 more", "1 fewer": of what fits the request."""
        if self.open and n > 0:
            raise _Refused("The list already has every pick that fits. Say 'make it 5' for the first five."
                           + widen_hint(self.before))
        self.new += max(n, 0)
        self.set_size(len(self.rows) + n)

    def more_of(self, wanted: list[tuple[str, int]]) -> None:
        """"2 more NBA", "add Arsenal": picks of these kinds, beside those in the list."""
        if self.open:
            raise _Refused("The list has no number of picks yet: it shows every one that fits. Say for example 'make it 5' first, or 'add "
                           "NBA' to see those too.")
        counted = self._counted([*self.kinds(), *(k for k, _n in wanted)])
        self.of = kind_in_words(wanted[0][0]) if len(wanted) == 1 and not self.new else ""
        for k, n in wanted:
            counted[k] += n
            self.new += n
        self._set(len(self.rows) + sum(n for _k, n in wanted), counted)

    def fewer_of(self, kind: str, n: int) -> None:
        fits = [r for r in self.rows if C.counts_for(kind, r)]
        if n > len(fits):
            raise _Refused(f"The list has {len(fits) or 'no'} {kind_in_words(kind)} pick{'s' * (len(fits) != 1)}, so nothing was changed.")
        self.take_out(fits[-n:], refill=False)

    def take_out(self, rows: list[dict], refill: bool) -> None:
        """Leaves the matches of some picks out. ``refill``: the next qualifying picks take their places."""
        self.v["not_matches"] = self._pairs(rows)
        self.rows = [r for r in self.rows if r not in rows]
        if self.open:
            return
        if refill:
            self.new, self.swap = self.new + len(rows), True
            return
        if not self.rows:
            raise _Refused(NONE_LEFT)
        self.set_size(len(self.rows))

    # ---- filters
    def widen(self, x: dict) -> None:
        """"Add La Liga" to a search without a number: it also shows these."""
        v = self.v
        back = [k for out, wanted in (("not_leagues", "leagues"), ("not_teams", "teams")) for k in x.get(wanted, ()) if k in v.get(out, ())]
        for out in ("not_leagues", "not_teams"):
            v[out] = tuple(k for k in v.get(out, ()) if k not in back)
        had, had_markets = self.sports(), v.get("markets", ())
        named_sports = {NM.sport_of(k) for k in (*v.get("leagues", ()), *v.get("teams", ()))}
        sports = [s for s in x.get("sports", ()) if s not in had]
        for k in ("leagues", "teams", "matches"):
            new = tuple(y for y in x.get(k, ()) if y not in back and NM.sport_of(y if isinstance(y, str) else y[0]) in {*named_sports, *sports})
            if new:
                v[k] = tuple(dict.fromkeys((*v.get(k, ()), *new)))
        v["sports"] = tuple(s for s in C.ALL_SPORTS if s in {*had, *sports})
        markets = tuple(dict.fromkeys((*had_markets, *x.get("markets", ())))) if had_markets or sports else ()
        if markets:
            v["markets"] = markets
            free = {s for s in had if s in v.get("open_sports", ()) or not had_markets} | \
                {s for s in sports if not any(s in C.market_sports(m) for m in x.get("markets", ()))}
            v["open_sports"] = tuple(s for s in v["sports"] if s in free)
        self.back_in(x)
        self._tidy()

    def back_in(self, x: dict) -> None:
        """What is asked for now is no longer left out."""
        v = self.v
        for out, wanted in (("not_leagues", "leagues"), ("not_teams", "teams")):
            v[out] = tuple(k for k in v.get(out, ()) if k not in x.get(wanted, ()))
        v["not_markets"] = tuple(m for m in v.get("not_markets", ()) if m not in x.get("markets", ()) and
                                 not any(C.leaves_all_out(C.Constraints(sports=C.ALL_SPORTS, not_markets=(m,)), y) for y in x.get("markets", ())))
        self._tidy()

    def _tidy(self) -> None:
        for k in ("leagues", "teams", "matches", "markets", "open_sports", "not_leagues", "not_teams", "not_markets", "including"):
            if k in self.v and not self.v[k]:
                self.v.pop(k)

    def leave_out(self, said: P._Said) -> None:
        """"Without Belgium", "no NBA", "no draws": filters that stay for the changes to come."""
        v, x = self.v, said.v
        for out, wanted in (("not_leagues", "leagues"), ("not_teams", "teams")):
            if not x.get(out):
                continue
            had = v.get(wanted, ())
            v[out] = tuple(dict.fromkeys((*v.get(out, ()), *x[out])))
            v[wanted] = tuple(k for k in had if k not in x[out])
            self._tidy()
            if had and not (v.get("leagues") or v.get("teams") or v.get("matches")):
                raise _Refused("That leaves no team or league. Say for example 'only La Liga' for another one.")
        if x.get("not_markets"):
            v["not_markets"] = tuple(dict.fromkeys((*v.get("not_markets", ()), *x["not_markets"])))
            probe = C.Constraints(sports=self.sports(), not_markets=v["not_markets"])
            had = v.get("markets", ())
            v["markets"] = tuple(m for m in had if not C.leaves_all_out(probe, m))
            if had and not v["markets"] and not v.get("open_sports"):
                raise _Refused("That leaves no market. Say for example 'only over 1.5 goals' for another one.")
            self._tidy()
        if said.out:
            left = tuple(s for s in self.sports() if s not in said.out)
            if not left:
                raise _Refused(f"That leaves no sport. Say for example 'only football' ({P.SPORTS_SAID} are the choice).")
            self.out = said.out
            if left != self.sports():
                self.only_sports(left)
        kinds = self.kinds()
        self.rows = [r for r in self.rows if self._still(r)]
        if gone := [k for k in kinds if not self._possible(k)]:            # the number of picks stays, for what is left
            self._set(self.v["count"], {k: n for k, n in self._counted(kinds).items() if k not in gone})

    def _probe(self) -> C.Constraints:
        return C.Constraints(sports=C.ALL_SPORTS, **{k: self.v[k] for k in ("not_leagues", "not_teams", "not_markets") if self.v.get(k)})

    def _still(self, r: dict) -> bool:
        """Whether a pick of the list is not left out."""
        probe = self._probe()
        return (r["sport"] in self.sports() or any(C.counts_for(k, r) for k in self.kinds() if self._possible(k))) and \
            r["sport"] not in self.out and probe.name_refusal(r) is None and not probe.leaves_out(r["sport"], r["side"])

    def _possible(self, kind: str) -> bool:
        probe, sport = self._probe(), C.kind_sport(kind)
        for p in kind.split("&"):
            what, _, rest = p.partition(":")
            if what == "team" and rest in probe.not_teams or what == "league" and set(rest.split("+")) <= set(probe.not_leagues) or \
                    p in C.MARKETS and C.leaves_all_out(probe, p):
                return False
        return sport is None or sport not in self.out

    def only_sports(self, sports: tuple[str, ...]) -> None:
        v = self.v
        v["sports"] = sports
        for k in ("leagues", "teams", "matches"):
            v[k] = tuple(x for x in v.get(k, ()) if NM.sport_of(x if isinstance(x, str) else x[0]) in sports)
        if v.get("markets"):
            kept = tuple(m for m in v["markets"] if C.market_sports(m) & set(sports))
            v["markets"] = kept
            v["open_sports"] = tuple(s for s in sports if kept and (s in v.get("open_sports", ()) or
                                                                    not any(s in C.market_sports(m) for m in kept)))
        self._tidy()

    def set(self, said: P._Said) -> None:
        """What a text names in place of what the list took: "only NBA", "tomorrow", "8 legs", "10 odds". The list is put together anew.
        Only a tighter limit ("at least 80%", "odds at most 1.40") leaves the picks that fit it in their places."""
        v, x = self.v, dict(said.v)
        self.stay = set(x) <= {"min_prob", "min_odds", "max_odds"} and x.get("min_odds", 99) >= (self.before.min_odds or 1.0) and \
            not (said.any_odds or said.whole_day)
        parts = any(x.get(k) for k in ("sports", "markets", "leagues", "teams", "matches"))
        if x.get("market_counts") or x.get("name_counts"):                 # "3 NBA and 2 football": the parts and their numbers
            for k in ("sports", "leagues", "teams", "matches", "markets", "open_sports", "market_counts", "name_counts", "including",
                      "count", "reach_odds", "max_per_market", "not_leagues", "not_teams", "not_markets"):
                v.pop(k, None)
        elif parts and self.kinds():
            for k in ("market_counts", "name_counts", "including"):
                v.pop(k, None)
        elif x.get("count") and self.kinds():
            self.set_size(x.pop("count"))
            self.stay = not x
        # ---- sports, names and markets
        if x.get("leagues") or x.get("teams") or x.get("matches"):
            for k in ("leagues", "teams", "matches"):
                v.pop(k, None)
        self.back_in(x)
        if x.get("sports"):
            self.only_sports(x["sports"])
        elif x.get("markets") and not any(C.market_sports(m) & set(self.sports()) for m in x["markets"]):
            self.only_sports(tuple(s for s in C.ALL_SPORTS if any(s in C.market_sports(m) for m in x["markets"])))
        if x.get("markets"):
            v.pop("open_sports", None)
        # ---- days, odds and numbers, of which the newest counts
        if "scope" in x:
            v.pop("days", None)
        elif "days" in x:
            v.pop("scope", None)
        if ("scope" in x or "days" in x) and "clock" not in x and v.get("clock") and not said.whole_day:
            self.notes.append(f"Still only matches that start at {H.text(v['clock'])}. Say 'any time' for the whole day.")
        if said.whole_day:
            v.pop("clock", None)
        if said.any_odds:
            v.pop("min_odds", None)
            self.any_odds = True
        if "min_odds" in x or "max_odds" in x:
            self.any_odds = False
            lo, hi = x.get("min_odds", v.get("min_odds")), x.get("max_odds", v.get("max_odds"))
            if lo is not None and hi is not None and lo > hi:
                v.pop("max_odds" if "min_odds" in x else "min_odds", None)
        if "min_combined_odds" in x or "max_combined_odds" in x:
            if v.pop("reach_odds", None):
                v["count"] = max(len(self.rows), 1)
            for k in ("min_combined_odds", "max_combined_odds"):
                v.pop(k, None)
            self.intent = "proposal"
        if "reach_odds" in x:
            for k in ("count", "market_counts", "name_counts", "including", "min_combined_odds", "max_combined_odds"):
                v.pop(k, None)
            self.intent = "proposal"
        if "count" in x:
            v.pop("reach_odds", None)
            if self.before.min_odds is None and self.before.count is None and self.before.reach_odds is None and "min_odds" not in x:
                self.any_odds = True
        if "max_per_market" in x:
            for k in ("market_counts", "including"):
                v.pop(k, None)
        for k in ("not_leagues", "not_teams", "not_markets"):
            if v.get(k) and x.get(k):
                x[k] = tuple(dict.fromkeys((*v[k], *x[k])))
        v.update(x)

    def _other_target(self, up: bool) -> _Refused:
        """A list of "10 odds" is as risky with any picks that are worth 10 together: it gets another target."""
        odds = self.v["reach_odds"]
        near = [f"{x:g} odds" for x in _reach(odds, up)[:2]] or [f"{2 * odds:g} odds"] * up
        if not near:
            return _Refused(f"This list goes by what its picks are worth together, and odds of {odds:g} are about as low as that can go. "
                            "Fewer picks are safer: say for example '1 fewer'.")
        return _Refused((f"This list goes by what its picks are worth together, about {odds:g} now. Which odds should it reach?" if up else
                         f"Other picks that are worth about {odds:g} together are about as risky. Lower odds are safer.")
                        + f" Say for example '{near[0]}'.", {"kind": "choice", "choices": near, "fill": "{} odds"})

    def higher(self) -> None:
        """"Higher odds": the Accumulator Builder's next choice of the smallest odds per pick."""
        if self.v.get("reach_odds"):
            raise self._other_target(True)
        self.stay, step = False, _higher(self.before, self.rows)
        if step is None:
            raise _Refused(f"{STEPS[-1][0]:.2f} per pick is the Accumulator Builder's highest step. For more, say for example 'odds of at "
                           "least 1.80 and at least 50%'.")
        self.v["min_odds"], self.any_odds = step[0], False
        self.none = f"No pick that fits is worth odds of {step[0]:.2f} or more, so the list stays as it was."
        self.beats = None if self.open or not self.rows else float(A.worth(pd.DataFrame(self.rows)).prod())
        if self.v.get("max_odds", step[0]) < step[0]:
            self.v.pop("max_odds")
        if (self.v.get("min_prob") or C.DEFAULT_MIN_PROB) > step[1]:
            self.v["min_prob"] = step[1]
            self.notes.append(f"Picks at odds of {step[0]:.2f} or more are rarely likelier than {1 / step[0]:.0%}, so the minimum chance is "
                              f"{step[1]:.0%} now.")

    def safer(self) -> None:
        """"Safer": a higher minimum chance. Lower smallest odds alone would not do: strong favourites come first whatever they pay."""
        if self.v.get("reach_odds"):
            raise self._other_target(False)
        lowest = _lowest(self.before, self.rows)
        if (least := _safer(lowest)) is None:
            raise _Refused(f"Every pick of this list is at least {lowest:.0%} likely by the system's own chance, and likelier ones pay next "
                           "to nothing." + (" Fewer picks are safer too: say for example '1 fewer'." if len(self.rows) > 1 and not self.open
                                            else ""))
        self.set(P._Said(v={"min_prob": least}))
        if (self.before.starts_at is None and self.v.get("min_odds") or 1.0) > 1 / least / 1.06:      # limits that hardly a pick fits
            self.v.pop("min_odds")
        pays = None if self.any_odds else P._start_odds(self.v)
        self.notes.append(f"Only picks of {least:.0%} or more by the system's own chance now. Likelier picks pay less"
                          + (f": this list starts at odds of {pays:.2f}." if pays and pays != self.before.min_odds else "."))


# ---------------------------------------------------------------- reading a change
def _slice(t: P._Text, a: int, b: int) -> P._Text:
    x = P._Text("")
    x.s, x.cased = f" {t.s[a:b]} ", f" {t.cased[a:b]} "
    return x


def _read(x: P._Text, names) -> P._Said:
    said = P._read(x, names)
    if said.refused or said.asks:
        ask = " ".join(dict.fromkeys([said.refused] if said.refused else said.asks))
        which = re.match(r"'([^']+)' can mean ", ask)                       # "Miami": the answer is a name
        raise _Refused(ask, {"kind": "name", "of": which[1]} if which else None)
    return said


_KINDS = ("sports", "leagues", "teams", "matches", "markets")
_OUT_KINDS = ("not_leagues", "not_teams", "not_markets")


def _nothing(x: P._Text, words: str) -> _Refused:
    """The text cannot be read; a misspelt name comes with a suggestion, which "yes" takes."""
    hint = " ".join(n for n in x.notes if "Did you mean" in n)
    near = re.search(r"'([^']+)'\.? .*Did you mean ([^?']+)\?", hint)
    pending = {"kind": "yes", "of": near[1], "with": near[2]} if near and " or " not in near[2] else None
    hint = f"Did you mean {near[2]}?" if near else HINT
    return _Refused(f"I couldn't read '{' '.join(words.split())}' as a change to this list, so nothing was changed. {hint}", pending,
                    unread=True)


def _by_words(rows: list[dict], text: str) -> list[dict]:
    """The picks whose match has a team with these words in its name: for college teams, and names that are not clear by themselves."""
    ignore = {"the", "a", "game", "games", "match", "matches", "pick", "picks", "leg", "legs", "one", "ones", "and", "out", "team", "from", "of",
              "vs", "in", "no", "not", "without", "more", "please", "to", "win", "number"}
    wanted = {w for w in NM.words(text) if w not in ignore}
    hits = [r for r in rows if wanted and any(wanted <= set(NM.words(side)) for label in (r["match"], N.row(r)["match"])
                                              for side in re.split(r"\s+(?:vs|@)\s+", str(label)))]
    if len(hits) > 1:
        places = NM._listed([str(rows.index(r) + 1) for r in hits], "and")
        raise _Refused(f"That fits numbers {places}. Which one do you mean? Say its number, for example 'replace number "
                       f"{rows.index(hits[0]) + 1}'.")
    return hits


def _fitting(rows: list[dict], x: dict) -> list[dict]:
    """The picks of the list that a text names by team, league, sport or market."""
    probe = C.Constraints(intent="list", sports=C.ALL_SPORTS, **{k: x[k] for k in ("leagues", "teams", "matches") if x.get(k)})
    return [r for r in rows if (not probe.named or r["sport"] in probe.named_sports) and probe.name_refusal(r) is None
            and (not x.get("sports") or r["sport"] in x["sports"])
            and (not x.get("markets") or r["sport"] in x.get("open_sports", ()) or
                 any(C.has_market(m, r["sport"], r["side"]) for m in x["markets"]))]


def _kinds_said(x: dict) -> list[str]:
    """The kinds of pick that a text names, as keys of ``Constraints.including``: "NBA", "league:laliga", "team:epl:Arsenal&btts"."""
    who = [f"team:{t}" for t in x.get("teams", ())] + [f"team:{a}&team:{b}" for a, b in x.get("matches", ())]
    who += ["league:" + "+".join(x["leagues"])] if x.get("leagues") else []
    sports, markets = x.get("sports", ()), x.get("markets", ())
    if who:
        return [f"{k}&{m}" for k in who for m in markets] or who
    free = [s for s in sports if not markets or s in x.get("open_sports", ())]
    out = list(free)
    for m in markets:
        of = [s for s in sports if s in C.market_sports(m) and s not in free]
        out += [m] if not of or C.market_sports(m) <= set(of) else [f"{s}&{m}" for s in of]
    return list(dict.fromkeys(out))


def _picks_in_words(rows: list[dict]) -> str:
    return "; ".join(f"{N.row(r)['match']}" for r in rows)


def _numbered(w: _Working, text: str, shown: list[dict]) -> list[dict]:
    """The picks at the places a phrase names; a place the list does not have is refused."""
    places = _places(text, len(shown))
    wrong = [i for i in places if not 1 <= i <= len(shown)]
    if wrong or not places:
        raise _Refused(f"The list has {len(shown)} pick{'s' if len(shown) != 1 else ''}, so there is no number {wrong[0] if wrong else 0}.")
    return [r for i in places if (r := shown[i - 1]) in w.rows]


def _numbers(rows: list[dict], shown: list[dict]) -> str:
    """"number 3", "numbers 2 and 4"."""
    places = sorted(shown.index(r) + 1 for r in rows)
    return f"number{'s' * (len(places) > 1)} {NM._listed([str(i) for i in places], 'and')}"


def _say_out(w: _Working, rows: list[dict], shown: list[dict], refill: bool) -> None:
    if not rows:
        return
    said, several = _numbers(rows, shown), len(rows) > 1
    fill = "" if refill or w.open else f" Say '{len(rows)} more' to fill the place{'s' * several}."
    w.said.append(f"{said[0].upper()}{said[1:]} {'are' if several else 'is'} out: {_picks_in_words(rows)}.{fill}")
    if refill and not w.open:
        w.only_out = f"Say 'remove {said}' to only take {'them' if several else 'it'} out."


def _object(w: _Working, verb: str, x: P._Text, names, shown: list[dict]) -> None:
    """"Replace ..." and "remove ...": numbers, teams, leagues, sports or markets of the list."""
    refill = re.fullmatch(_REPLACE, verb) is not None
    words, wanted = x.s, None
    new = re.search(r"\s(?:with|for|by|to|into)\s+(?P<new>\S.*)$", x.s)
    if new and refill:
        if not re.fullmatch(rf"\s*{_OTHER_ONE}\s*", new["new"]):
            wanted = _slice(x, new.start("new"), len(x.s))
        x = _slice(x, 0, new.start())
    gone = P._Said()
    if (m := re.match(rf"\s*(?P<which>{_PLACES})(?:\s+(?:out|off|away|only))?\s*$", x.s)) is not None:
        if only_number := re.fullmatch(rf"\s*(?P<n>{_CARD})\s+(?!one\b){_NOUN}\s*", m["which"]):      # "remove 2 picks": how many
            if refill:
                raise _Refused("Which ones? Say their numbers, for example '2 and 4'.", {"kind": "places", "fill": f"{verb} number {{}}"})
            return w.more(-_number(only_number["n"]))
        rows = _numbered(w, m["which"], shown)
    else:
        try:
            said = _read(x, names)
        except _Refused:
            if not (rows := _by_words(w.rows, words)):
                raise
        else:
            if any(said.v.get(k) for k in _KINDS):
                rows, gone = _fitting(w.rows, said.v), said
            elif not (rows := _by_words(w.rows, x.cased)):
                raise _nothing(x, f"{verb} {words}")
        if not rows:
            raise _Refused("No pick of this list fits that, so nothing was changed. Say its number, for example 'replace number 2', or "
                           "'without ...' to leave something out from now on.")
        swap = wanted is not None and gone.v.get("sports") and not any(gone.v.get(k) for k in ("leagues", "teams", "matches", "markets"))
        if swap and (other := _read(wanted, names)).v.get("sports"):                   # "replace football with NBA"
            keep = {s for s in w.sports() if s not in gone.v["sports"]} | set(other.v["sports"])
            n = len(w.rows)
            w.set(P._Said(v={**other.v, "sports": tuple(s for s in C.ALL_SPORTS if s in keep)}))
            if not w.open:
                w.v["count"] = n
            return
    if wanted is None:
        w.take_out(rows, refill)
        _say_out(w, rows, shown, refill)
        if not refill and any(gone.v.get(k) for k in _KINDS):          # "remove the Belgian games": they do not come back later either
            size = w.v.get("count")
            only_sport = not any(gone.v.get(k) for k in ("leagues", "teams", "matches", "markets"))
            markets = gone.v.get("markets", ()) if not (gone.v.get("leagues") or gone.v.get("teams") or gone.v.get("matches")) else ()
            left = {"not_leagues": gone.v.get("leagues", ()) if not gone.v.get("markets") else (),
                    "not_teams": gone.v.get("teams", ()) if not gone.v.get("markets") else (), "not_markets": markets}
            w.leave_out(P._Said(v={k: s for k, s in left.items() if s}, out=tuple(gone.v.get("sports", ())) if only_sport else ()))
            if size:
                w.v["count"] = size
        return
    said = _read(wanted, names)
    if not (kinds := _kinds_said(said.v)):
        raise _Refused(f"{WHOLE} Please change them on their own, for example 'tomorrow'.") if _whole(said) else _nothing(wanted, wanted.s)
    if len(kinds) > 1:
        raise _Refused("Please name one kind of pick to take the place, for example 'replace number 2 with an NBA pick'.")
    if w.open:
        raise _Refused("The list shows every pick that fits, so there is no place to fill. Say for example 'only NBA' or 'without draws', or "
                       "'make it 5' first.")
    w.v["not_matches"] = w._pairs(rows)
    w.rows = [r for r in w.rows if r not in rows]
    w.back_in(said.v)
    w.more_of([(kinds[0], len(rows))])
    _say_out(w, rows, shown, True)


def _keep(w: _Working, x: P._Text, change_rest: bool, shown: list[dict]) -> None:
    m = re.match(rf"\s*(?:only\s+|just\s+)?(?P<which>{_PLACES})(?:\s+only)?\s*$", x.s)
    if m is None:
        raise _nothing(x, f"keep {x.s}")
    if (first := re.fullmatch(rf"\s*(?:the\s+)?(?:first|top)\s+({_CARD})(?:\s+{_NOUN})?\s*", m["which"])) and not change_rest:
        return w.set_size(_number(first[1]))
    if re.fullmatch(rf"\s*{_CARD}(?:\s+{_NOUN})?\s*", m["which"]) and not change_rest:
        n = _number(re.search(_CARD, m["which"])[0])
        raise _Refused(f"Do you want {n} picks, or only number {n}? Say 'make it {n}' or 'keep number {n}'.")
    keep = _numbered(w, m["which"], shown)
    rest = [r for r in w.rows if r not in keep]
    if rest:
        w.take_out(rest, change_rest)
    w.said.append(f"Kept: {_picks_in_words(keep)}.")


_MORE = (rf"\b(?P<n>{_CARD}|a\s+couple(?:\s+of)?)\s+(?:more|extra|additional|further)\b(?!\s+(?:than|odds))(?:\s+{_NOUN}\b)?",
         rf"\banother\s+(?P<n>{_CARD})\b{_NOT_COUNT}(?:\s+{_NOUN}\b)?",
         rf"\b(?:another|an?\s+(?:extra|additional))\b(?!\s+(?:list|set|slip|acca|accumulator)\b)(?:\s+(?:one|{_NOUN})\b)?")
_FEWER = (rf"\b(?P<n>{_CARD})\s+(?:less|fewer)\b(?!\s+than)(?:\s+{_NOUN}\b)?",)
_WANT = r"i(?:'d)?\s+(?:want|need|would\s+like|like|prefer)|give\s+me|show\s+me|get\s+me|let'?s\s+have|have"
_SIZE = (rf"\s*(?:(?:{_WANT}|only|just|top|the|first|best|strongest|safest|down|up|to|about|around|at\s+most|in\s+total)\s+)*(?P<n>{_CARD})\b{_NOT_COUNT}"
         rf"(?:\s+{_NOUN}\b)?(?:\s+(?:only|instead|please|in\s+total|altogether|now))*\s*")
_ONE_OF = rf"\s*(?:(?P<n>{_CARD})\b{_NOT_COUNT}|(?:an?|some(?:thing|one)|any(?:thing|one))\b)(?:\s+{_NOUN}\b)?(?:\s+(?:of|from|in|with)\b)?"


def _relative(x: P._Text) -> int | None:
    """"2 more", "another one", "1 fewer": the number, taken out of the text."""
    x.s = re.sub(rf"\b({_CARD})\b{_NOT_COUNT}((?:\s+(?!or\b|and\b|than\b)[a-z]\S*){{1,3}})\s+(more|fewer|less)\s*$", r"\1 \3\2 ", x.s)      # "2 NBA more"
    for patterns, sign in ((_MORE, 1), (_FEWER, -1)):
        for p in patterns:
            if (m := re.search(p, x.s)) is not None:
                n = m.groupdict().get("n")
                x.blank(*m.span())
                return sign * (1 if n is None else 2 if n.startswith("a") else _number(n))
    return None


def _several(w: _Working, x: P._Text, names) -> bool:
    """"Add 2 NBA and 1 football", "2 more NBA and 1 more La Liga": numbers for several kinds at once."""
    y = _slice(x, 0, len(x.s))
    y.take(r"\b(?:more|another|extra)\b")
    if len(re.findall(rf"\b{_CARD}\b{_NOT_COUNT}", y.s)) < 2:
        return False
    try:
        said = _read(y, names)
    except _Refused:
        return False
    if not (parts := said.v.get("name_counts") or said.v.get("market_counts")):
        return False
    w.back_in(said.v)
    w.more_of(list(parts))
    return True


def _plain(w: _Working, x: P._Text, names, shown: list[dict], raw: str, adding: bool = False) -> None:
    """A part of a change without a verb of its own, or one that adds something."""
    words = x.s
    without = re.search(rf"\b(?:{_WITHOUT}|(?:no|not|don'?t\s+(?:want|like))(?=\s+(?:the\s+)?(?:{_MARK}|pick\s|leg\s)))\s+(?P<which>{_PLACES})", x.s)
    off = re.search(rf"(?P<which>\b(?:{_MARK}\s*|(?:the\s+)?(?={_ORD}\b)){_PLACES})\s+{_GONE}\b", x.s)
    done = False
    if not (without or off) and (gone := re.fullmatch(rf"\s*(?P<what>\S.*?)\s+{_GONE}\s*", x.s)):      # "Belgium out", "the Arsenal game is off"
        return _object(w, "replace" if _refills(gone) else "remove", _slice(x, *gone.span("what")), names, shown)
    if m := without or off:                                          # "without number 3", "number 3 is postponed"
        rows = _numbered(w, m["which"], shown)
        x.blank(*m.span())
        refill = without is not None or _refills(m)
        w.take_out(rows, refill)
        _say_out(w, rows, shown, refill)
        done = True
    adding = adding or bool(x.take(r"\b(?:too|as\s+well|in\s+addition|also)\b"))
    if (adding or re.search(r"\bmore\b", x.s)) and _several(w, x, names):
        return
    if re.fullmatch(rf"\s*(?:{_MANY})\s*", x.s) or adding and re.fullmatch(rf"\s*(?:some|a\s+few|any)?\s*(?:(?!one\b){_NOUN})?\s*", x.s):
        raise _Refused("How many more? Say a number, for example '2 more'.", {"kind": "number", "fill": "{} more"})
    n = _relative(x)
    if n is None and adding and (m := re.match(_ONE_OF, x.s)):       # "add 2", "add an NBA pick", "add something from Spain"
        n = _number(m["n"]) if m["n"] else 1
        x.blank(*m.span())
    if n is None and not adding and (m := re.fullmatch(_SIZE, x.s)):
        if re.fullmatch(rf"\s*{_CARD}\s*", x.s) and not re.search(
                rf"make|cut|reduce|shorten|trim|bring|extend|increase|raise|set|{_REPLACE}\s+{_LIST_WORD}", raw.lower()):
            k = _number(m["n"])
            raise _Refused(f"Do you want {k} picks, or to change number {k}? Say 'make it {k}' or 'replace number {k}'.")
        return w.set_size(_number(m["n"]))
    x.take(rf"\b(?:instead|only|just)\b(?=\s*$)|^\s*(?:only|just|with|for|to|from|and|but|then)\b(?=\s+\S)|\b(?:{_LIST_WORD}|in)\s*$")
    try:
        said = _read(x, names)
    except _Refused as exc:
        if exc.pending is None or not (rows := _by_words(w.rows, words)):
            raise
        return _out_by_words(w, rows, shown)
    v = said.v
    if number := re.search(r"\d[0-9.]*", x.s):
        raise _Refused(f"I couldn't tell what '{number[0]}' refers to, so nothing was changed. {HINT}")
    whole = {k: s for k, s in v.items() if k not in (*_KINDS, "open_sports", *_OUT_KINDS)}
    if v.get("markets") and not v.get("sports"):
        v["markets"] = tuple(dict.fromkeys(y for m in v["markets"] for y in _here(m, w.sports())))
    if any(v.get(k) for k in _OUT_KINDS) or said.out:
        out = {k: v.pop(k) for k in _OUT_KINDS if v.get(k)}
        if out.get("not_markets"):
            out["not_markets"] = tuple(dict.fromkeys(y for m in out["not_markets"] for y in (m, *_here(m, w.sports()))
                                                     if C.market_sports(y) & {*w.sports(), *(C.kind_sport(k) for k in w.kinds())}))
        if said.out:
            v.pop("sports", None)
        match = [r for r in w.rows if len(out.get("not_teams", ())) == 2 and all(NM.plays(t, r) for t in out["not_teams"])]
        if match:                                                    # "without Arsenal vs Everton": that match
            w.take_out(match, True)
            _say_out(w, match, shown, True)
        elif any(out.values()) or said.out:
            w.leave_out(P._Said(v=out, out=said.out))
        done = True
    kinds = _kinds_said(v)
    if n is not None:
        if whole or said.whole_day or said.any_odds:
            raise _Refused(f"{WHOLE} Please change them on their own, for example 'tomorrow', and then say '2 more'.")
        if len(kinds) > 1:
            raise _Refused("Please ask for one kind at a time, for example '2 more NBA', or give each a number: 'add 2 NBA and 1 football'.")
        if kinds and n < 0:
            w.fewer_of(kinds[0], -n)
        elif kinds:
            w.back_in(v)
            w.more_of([(kinds[0], n)])
        else:
            w.more(n)
    elif kinds and adding:
        if whole:
            raise _Refused(f"Please change one thing at a time. {HINT}")
        _add(w, v, kinds, words)
    elif kinds or whole or said.any_odds or said.whole_day:
        w.set(P._Said(v={**whole, **{k: v[k] for k in (*_KINDS, "open_sports") if v.get(k)}}, any_odds=said.any_odds, whole_day=said.whole_day))
    elif not done:
        if re.search(rf"\b(?:{_WITHOUT}|no|not|don'?t\s+(?:want|like))\s", words) and (rows := _by_words(w.rows, words)):
            return _out_by_words(w, rows, shown)
        raise _nothing(x, words)
    college = "NCAAB" in w.sports() and "NCAAB" in w.before.sports
    w.notes += [note for note in x.notes if "Football was added" not in note and not (college and note == P._COLLEGE_NOTE)]


def _refills(m: re.Match) -> bool:
    """"Number 3 is postponed" asks for another pick, "number 3 out" does not."""
    return m["is"] is not None or m["how"] not in ("out", "off")


WHOLE = "Days, times, odds and chances are the same for the whole list."


def _whole(said: P._Said) -> bool:
    """Whether a text names something that counts for the whole list: days, times, odds, chances."""
    return any(k not in (*_KINDS, "open_sports", *_OUT_KINDS) for k in said.v) or said.any_odds or said.whole_day


def _swapped(t: P._Text) -> tuple[P._Text, P._Text | None] | None:
    """The old and the new of "Arsenal instead of number 3", "another one for number 3", "instead of Real Madrid give me Arsenal". The
    new is None when a text only says what should not be there ("instead of Belgium")."""
    take = rf"(?:{_WANT}|{_ADD}|use|take|pick|choose)"
    m = re.fullmatch(rf"\s*(?:{take}\s+)*(?P<new>\S.*?)\s+(?:{_INSTEAD}|for(?=\s+(?:the\s+)?(?:{_MARK}|{_ORD}\b)))\s+(?P<old>\S.*?)\s*", t.s) or \
        re.fullmatch(rf"\s*(?:{_INSTEAD})\s+(?P<old>\S.*?)(?:\s+(?:{take}\s+)+(?P<new>\S.*?))?\s*", t.s)
    if m is None:
        return None
    a, b = m.span("old")
    if m["new"] is None and "," in t.cased[a:b]:                      # "instead of Real Madrid, Arsenal"
        comma = a + t.cased[a:b].index(",")
        return _slice(t, a, comma), _slice(t, comma + 1, b)
    return _slice(t, a, b), _slice(t, *m.span("new")) if m["new"] is not None else None


def _instead(w: _Working, old: P._Text, new: P._Text | None, names, shown: list[dict], raw: str) -> None:
    """"Arsenal instead of number 3" replaces that pick. "Tomorrow instead of today" and "3 legs instead of 5" set the new one, whatever
    the list had before."""
    if new is None:
        return _plain(w, P._Text(f"without {old.cased.strip()}"), names, shown, raw)
    sizes = [re.fullmatch(_SIZE, x.s) for x in (new, old)]
    if all(sizes):
        n, had = (_number(m["n"]) for m in sizes)
        if had != len(shown) and all(re.fullmatch(rf"\s*{_CARD}\s*", x.s) for x in (new, old)):
            raise _Refused(f"Do you want {n} picks, or another one for number {had}? Say 'make it {n}' or 'replace number {had}'.")
        return w.set_size(n)
    if re.fullmatch(rf"\s*{_OTHER_ONE}\s*", new.s) is None and _whole(said := _read(_slice(new, 0, len(new.s)), names)):
        limits = {"days", "min_prob", "min_odds", "max_odds", "reach_odds", "min_combined_odds", "max_combined_odds"} & set(said.v)
        if not _names_picks(old, names) or limits and re.fullmatch(rf"\s*{_CARD}\s*", old.s):       # "10 odds instead of 5"
            return _plain(w, new, names, shown, raw)
    _object(w, "replace", P._Text(f"{old.cased.strip()} with {new.cased.strip()}"), names, shown)


def _names_picks(x: P._Text, names) -> bool:
    """Whether a text means picks of the list: numbers, teams, leagues, sports or markets."""
    if re.fullmatch(rf"\s*{_PLACES}\s*", x.s):
        return True
    try:
        said = _read(_slice(x, 0, len(x.s)), names)
    except _Refused as exc:
        return exc.pending is not None
    return any(said.v.get(k) for k in _KINDS)


def _out_by_words(w: _Working, rows: list[dict], shown: list[dict]) -> None:
    w.take_out(rows, True)
    _say_out(w, rows, shown, True)


def _add(w: _Working, v: dict, kinds: list[str], words: str) -> None:
    """"Add Arsenal" is one pick; "add NBA" to a list with a number of picks is asked about."""
    if w.open:
        before = {k: x for k, x in w.v.items()}
        w.widen(v)
        if w.v == before:
            raise _Refused("The list already shows those, so nothing was changed.")
        return
    back = [k for out, wanted in (("not_leagues", "leagues"), ("not_teams", "teams")) for k in v.get(wanted, ()) if k in w.v.get(out, ())]
    if back and set(back) == {*v.get("leagues", ()), *v.get("teams", ())}:           # after "without Belgium"
        w.stay = False
        return w.back_in(v)
    if all(k.startswith("team:") for k in kinds):
        there = [r for r in w.rows if any(C.counts_for(k, r) for k in kinds)]
        if there and len(kinds) == 1:
            raise _Refused(f"That is in the list already: number {w.rows.index(there[0]) + 1}, {_picks_in_words(there[:1])}, "
                           f"{N.row(there[0])['market']}.")
        w.back_in(v)
        return w.more_of([(k, 1) for k in kinds])
    if len(kinds) > 1:
        raise _Refused("How many of each? Say for example 'add 2 NBA and 1 football'.")
    raise _Refused(f"How many {kind_in_words(kinds[0])} picks do you want to add?",
                   {"kind": "number", "fill": f"add {{}} {' '.join(words.split())}"})


def _here(market: str, sports: tuple[str, ...]) -> tuple[str, ...]:
    """"Overs" in a list of college picks are its total points; in a list of both sports they are both."""
    if market not in P._POINTS_OF or "NCAAB" not in sports:
        return (market,)
    return (P._POINTS_OF[market],) if "Soccer" not in sports else (market, P._POINTS_OF[market])


_YES = r"(?:yes|yeah|yep|yh|y|sure|ok(?:ay)?|correct|right|exactly)(?:\s+please)?"


def _answered(raw: str, pending: dict) -> str | None:
    """A short answer to the last question, put into the text it was asked about: "2" after "How many more?" is "2 more". Empty when
    the answer is no; None when the text is something else."""
    s, kind, asked = _clean(raw), pending.get("kind"), pending.get("text", "")
    if re.fullmatch(r"(?:no|nope|nah|never\s+mind|nothing|leave\s+it|no\s+thanks?|none)(?:\s+thanks?)?", s):
        return ""
    if kind == "number" and (m := re.fullmatch(
            rf"(?:(?:just|only|maybe|about|ok(?:ay)?|yes|add)\s+)*({_CARD}|a\s+couple)(?:\s+(?:more|please|of\s+(?:them|those)|{_NOUN}))*", s)):
        return pending["fill"].format(2 if m[1].startswith("a ") else _number(m[1]))
    if kind == "places" and re.fullmatch(_PLACES, s):
        return pending["fill"].format(s)
    if kind == "choice" and (m := re.fullmatch(r"(?:(?:just|only|maybe|about|ok(?:ay)?|yes)\s+)*(\d{1,3}(?:\.\d+)?)", s)):
        return pending["fill"].format(m[1])
    if kind == "choice" and re.fullmatch(_YES, s):
        return pending["choices"][0]
    if kind == "yes" and re.fullmatch(_YES, s):
        return re.sub(re.escape(pending["of"]), lambda _m: pending["with"], asked, count=1, flags=re.I)
    if kind == "name" and not re.search(rf"\d|\b(?:{_WITHOUT}|no|not|more|{_REPLACE}|{_REMOVE}|{_ADD}|{_KEEP}|only)\b", s) and len(s.split()) <= 5 \
            and not any(_is(p, raw) for p in (_UNDO, _RESET, _OTHERS, _SAFER, _BOLDER)) and s not in ("today", "tonight", "tomorrow"):
        return re.sub(re.escape(pending["of"]), lambda _m: raw, asked, count=1, flags=re.I)
    return None


def read(text: str, c: C.Constraints, shown: list[dict], names: NM.Catalog | None = None, pending: dict | None = None) -> Change:
    """What ``text`` changes in the list ``shown``, which was retrieved with ``c``. ``pending``: from the question before, if any."""
    raw = " ".join(str(text or "").split())
    if pending and (full := _answered(raw, pending)) is not None:
        if not full:
            return Change(action="keep")
        raw = full
    if not raw:
        return Change(ask=f"Say what to change. {HINT}")
    if len(raw) > 300:
        return Change(ask=f"That is too long for a change. {HINT}")
    if re.search(_OWN_SLIP, _clean(raw)):
        return Change(ask="This changes the list above, not a slip you saved. Saved slips are on My Slips, and the operator only reads them.")
    if _is(_UNDO, raw):
        return Change(action="undo")
    if _is(_RESET, raw):
        return Change(action="reset")
    if re.match(_NOT_HERE, _bare(raw)):
        return Change(ask="The operator only makes the list: it saves, books and sends nothing. The button under the list puts the picks into "
                          "the Accumulator Builder, where you can save them or get a booking code.")
    names = replace(names or NM.catalog(), near=tuple(shown))
    w = _Working(c, shown)
    try:
        if _is(_OTHERS, raw):
            if w.open:
                raise _Refused("The list already has every pick that fits, so there are no others." + widen_hint(c))
            w.stay, w.new, w.swap = False, len(w.rows), True
            w.v["not_matches"] = w._pairs(w.rows)
        elif _is(_SAFER, raw):
            w.safer()
        elif _is(_BOLDER, raw):
            w.higher()
        elif _is(_MANY, raw):
            raise _Refused("How many more? Say a number, for example '2 more'.", {"kind": "number", "fill": "{} more"})
        elif _is(_FEW, raw):
            raise _Refused("How many picks should the list have?", {"kind": "number", "fill": "make it {}"})
        else:
            _parts_of(w, raw, names, list(shown))
        if w.stay and w.rows and not w.open:
            w.v["keep"] = tuple(r["key"] for r in w.rows)
        else:
            w.v.pop("keep", None)
        got = P._finish(w.v, w.intent, w.any_odds, [], [], raw)
    except _Refused as exc:
        return Change(ask=" ".join(str(exc).split()), pending=exc.pending and {"text": raw, **exc.pending}, unread=exc.unread)
    if not got.ok:
        return Change(ask=f"That does not fit the rest of this list: {got.clarification} Nothing was changed.")
    said = list(dict.fromkeys([*w.said, *w.notes]))
    if replace(got.constraints, keep=()) == replace(c, keep=()) and not w.new:
        return Change(ask=" ".join([*said, "The list is like that already, so nothing was changed."]))
    return Change(got.constraints, said, new=w.new, of=w.of, swap=w.swap, only_out=w.only_out, none=w.none, beats=w.beats, text=raw)


def _parts_of(w: _Working, raw: str, names, shown: list[dict]) -> None:
    """Reads a change part by part: each verb ("replace", "remove", "add", "keep") starts a new one."""
    t = P._Text(raw.replace("\u2019", "'"))
    t.s = re.sub(r"[!?;]|\.(?!\d)", " ", t.s)
    t.take(rf"^\s*(?:(?:{_FILLER})\s+)+(?=(?:{_REPLACE}|{_REMOVE}|{_ADD}|{_KEEP}|{_WITHOUT}|no|not)\b)")
    # "make it 8", "change it to tomorrow", "cut it down to 4" set something; they replace or remove no pick
    t.take(rf"\bmake\s+{_LIST_WORD}(?=\s+\S)|\b(?:{_REPLACE}|make|set)\s+(?:{_LIST_WORD}\s+)?(?:to|into)\b|\b(?:cut|reduce|shorten|trim|bring|extend|"
           rf"increase|raise|lower|expand|move|go)\s+(?:{_LIST_WORD}\s+)?(?:back\s+)?(?:down\s+|up\s+)?to\b")
    if swapped := _swapped(t):
        return _instead(w, *swapped, names, shown, raw)
    rest = r"\b(?:and\s+)?(?:replace|change|swap|switch)\s+(?:the\s+|all\s+)*(?:rest|others|remaining(?:\s+ones?)?|other\s+(?:ones|picks|legs))\b"
    change_rest = bool(t.take(rest))
    cuts = [m for m in re.finditer(_STARTS, t.s) if not re.search(r"\b(?:don'?t|not|no)\s+$", t.s[:m.start()])
            and not (re.fullmatch(_ADD, m["verb"]) and m["verb"] != "add" and not t.s[m.end():].strip())]
    edges = [0, *(m.start() for m in cuts), len(t.s)]
    if head := t.s[edges[0]:edges[1]].strip():
        if re.fullmatch(rf"(?:{_FILLER}|and|\s)+", head) is None:
            _plain(w, _slice(t, edges[0], edges[1]), names, shown, raw)
        elif not cuts:
            raise _nothing(_slice(t, edges[0], edges[1]), raw)
    for m, end in zip(cuts, edges[2:], strict=True):
        x = _slice(t, m.end(), end)
        x.take(r"\b(?:and|then|also|but|please|pls)\s*$")
        verb = " ".join(m["verb"].split())
        if not x.s.strip():
            raise _nothing(x, raw)
        if re.fullmatch(_KEEP, verb):
            _keep(w, x, change_rest, shown)
        elif re.fullmatch(_ADD, verb):
            _plain(w, x, names, shown, raw, adding=True)
        else:
            x.take(r"\b(?:out|off|away)\s*$")
            _object(w, verb, x, names, shown)
