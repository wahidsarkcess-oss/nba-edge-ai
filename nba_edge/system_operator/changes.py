"""Changes to the list that is shown: "without Belgium", "replace number 3", "2 more", "add Arsenal", "tomorrow", "undo".

A change is read by rules, like a request, and moves only the filters of the request (``Constraints``). Whatever it does not
mention stays as it was: the filters, and with "more", "fewer", "add", "replace", "remove" and "without" also the picks of the
list (``Constraints.keep``). The list is then retrieved again in the one approved way (``proposal.build``): new picks are the
next that qualify, in the system's own order. So "replace number 3" leaves that match out and the next qualifying pick comes in.
No pick is changed, made up or chosen in another way, and what cannot be read for certain is asked about while the list stays.

``shown`` is the list as the user sees it, in order: dicts with key, match_key, sport, match, market, side, prob and price.
"""

from __future__ import annotations

import difflib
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
SAID = ("number 3 is locked",)                   # shown with them on the page and in its help: for a match that SportyBet has closed
HINT = "Try for example " + ", ".join(f"'{e}'" for e in EXAMPLES[:-1]) + f" or '{EXAMPLES[-1]}'."
# "higher odds": the Accumulator Builder's smallest odds per pick, and the highest minimum chance that leaves room for them
STEPS = ((1.10, 0.85), (A.MIN_ODDS, 0.75), (1.40, 0.60), (1.60, 0.50))
# "safer": the smallest chance of a pick. Nothing above the last one: picks of 90% and more pay next to nothing
SAFER = (0.75, 0.80, 0.85)
# what a list of "10 odds" can go by instead, for "higher odds" and "safer"
REACH = (2, 3, 5, 10, 20, 50, 100)
LONGEST = 300                              # letters of a change


@dataclass
class Change:
    """What a text means for the list: ``constraints`` to retrieve it with, or ``ask`` (nothing changes; ``pending`` lets a
    short answer such as "2" complete the text), or ``action``: "undo" takes the last change back, "reset" goes back to the list
    as first asked for, "keep" leaves everything as it is. ``new`` is how many new picks the change asks for, of the kind ``of``;
    ``swap`` when they take the places of others; ``only_out`` says how to take those out without new ones, ``to_fill`` how to fill the
    places that it leaves. ``none`` is what to say when no pick is left."""
    constraints: C.Constraints | None = None
    said: list[str] = field(default_factory=list)
    ask: str | None = None
    action: str | None = None
    pending: dict | None = None
    new: int = 0
    of: str = ""
    swap: bool = False
    only_out: str = ""
    to_fill: str = ""
    none: str = ""
    than: float | None = None                # "replace the weakest": its chance, to say when the new pick is less likely still
    beats: float | None = None               # "higher odds": what the list is worth together, and the new one has to be worth more
    text: str = ""                           # what was read: an answer such as "2" as the change it completes ("2 more")
    unread: bool = False                     # nothing in the text could be read as a change
    same: bool = False                       # read, but the list is like that already


# ---------------------------------------------------------------- the words
# what asks for something, said as "give me ..." (``_plainer``): "i'll take ...", "show me ...", "i want ..."
_WANT = r"i(?:'d)?\s+(?:want|need|would\s+like|like|prefer)|give\s+me|show\s+me|get\s+me|let'?s\s+have|have"
_CARDINALS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen",
              "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty")
_ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth")
# the others that a list of fifty needs, which are read in digits (``_digits``)
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}
_LATER = {word: 11 + i for i, word in enumerate(("eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth",
                                                 "eighteenth", "nineteenth", "twentieth"))} | {"thirtieth": 30, "fortieth": 40, "fiftieth": 50}
_CARD = rf"(?:\d{{1,2}}|{'|'.join(sorted(_CARDINALS, key=len, reverse=True))})"
_ORD = rf"(?:\d{{1,2}}(?:st|nd|rd|th)|{'|'.join(_ORDINALS)}|last)"
_NOUN = r"(?:predictions?|selections?|legs?|picks?|games?|matches|match|fixtures?|tips?|bets?|ones?)"
_REPLACE = r"(?:replace|swap(?:\s+out)?|change|switch(?:\s+out)?|exchange|substitute)"
_REMOVE = r"(?:remove|delete|drop|take\s+out|take\s+off|take\s+away|cut\s+out|cut|scrap|kick\s+out|get\s+rid\s+of|throw\s+out)"
_WITHOUT = r"(?:without|excluding|exclude|except(?:\s+for)?|leave\s+out|skip|avoid|ignore)"
_ADD = r"(?:add|include|including|put\s+in|put(?!\s+together)|plus|also)"
_KEEP = r"(?:only\s+keep|just\s+keep|keep)"
_LIST_WORD = r"(?:it|this|that|them|these|those|the\s+(?:whole\s+)?list|the\s+slip)"
# a number that counts picks: not 80%, 1.5, 3 odds, 2 goals, 3 days or 6pm
_NOT_COUNT = r"(?!\s*(?:%|\.\d|:|odds?\b|goals?\b|days?\b|hours?\b|am\b|pm\b|o'?clock\b|points?\b|percent\b))"
_MARK = r"(?:numbers?|nos?\b\.?|nr\.?|#)"
_PLACE = (rf"(?:(?:{_MARK}|picks?|legs?|games?|match(?:es)?|selections?|tips?|bets?|the)\s*)*"
          rf"(?:{_ORD}(?:\s+ones?\b(?!\s+and\b))?+|{_CARD})\b{_NOT_COUNT}")        # "second one" is one place, never also "second" and "one"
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
           rf"|(?:something|anything)\s+(?:else|different|new)|another\s+(?:list|set|slip|acca|accumulator)|none\s+of\s+(?:these|those|them)"
           rf"|(?:i\s+)?(?:(?:really|just)\s+)*(?:{P.NEVER}\s+(?:want|like|need|trust)|hate|dislike)\s+(?:any\s+of\s+)?(?:it|them|this|that|(?:these|those|the)"
           r"(?:\s+(?:picks|ones|legs|matches|games|list|selections|choices|tips|bets|slip|acca|accumulator))?)(?:\s+(?:at\s+all|list|slip|acca|accumulator))?"
           r"|(?:they|these|those|this|it|the\s+(?:list|picks|legs|games))\s+(?:is|are|looks?)\s+(?:(?:all|too|very|so|really|just)\s+)*(?:bad|terrible|awful|rubbish|trash|useless|garbage|"
           r"no\s+good|not\s+(?:very\s+|so\s+)?good))")
# the least likely and the likeliest picks of the list, by the system's own chance
_WEAK = (r"(?:weakest|riskiest|worst|(?:least|most\s+un)\s*(?:likely|safe|certain|sure)|most\s+(?:risky|dangerous)|lowest\s+(?:chance|probability)|"
         r"(?:risky|riskier|weak|weaker|bad|dangerous|unlikely)(?=\s+(?:picks|ones|legs|games|matches|selections|tips|bets)\b))")
_STRONG = r"(?:strongest|safest|best|likeliest|surest|most\s+(?:likely|certain|secure)|highest\s+(?:chance|probability))"
_RANKED = (rf"\b(?:(?:the|my|your|its)\s+)?(?:{_NOUN}\s+with\s+(?:the\s+)?)?(?:(?P<n>{_CARD})\s+)?(?:(?P<weak>{_WEAK})|{_STRONG})\b(?!\s+(?:odds|prices?)\b)"
           rf"(?:\s+(?P<m>{_CARD})\b)?(?:\s+(?P<sport>{P._ANY_SPORT})\b)?(?:\s+(?P<noun>{_NOUN})\b)?(?:\s+(?:of|from|in)\s+(?:the\s+list|them|these|those|it|this|all)\b)?")
_BIT = r"(?:(?:a\s+(?:bit|little)|much|even|little|slightly|way|some(?:thing)?|any(?:thing)?)\s+)*"
_SAFE_WORD = (rf"{_BIT}(?:safer|less\s+risky|lower\s+risk|less\s+risk|more\s+(?:secure|certain|likely)|surer|likelier|"
              r"(?:lower|smaller|shorter|less)\s+(?:odds|prices?))")
_BOLD_WORD = (rf"{_BIT}(?:riskier|more\s+risky?|higher\s+risk|(?:higher|bigger|better|larger|longer|more)\s+(?:odds|prices?)|"
              r"(?:increase|raise|boost)\s+(?:the\s+)?odds|pay(?:s|ing)?\s+more)")
_SAFER, _BOLDER = rf"{_SAFE_WORD}(?:\s+{_THINGS})?", rf"{_BOLD_WORD}(?:\s+{_THINGS})?"
_MANY = rf"(?:(?:some|a\s+few|many|a\s+lot|lots|any|give\s+me|show\s+me|add|get\s+me|i\s+want|with)\s+)*(?:more|longer|bigger|extra)(?:\s+{_THINGS})?"
_FEW = rf"(?:(?:make\s+it|a\s+few|some|with)\s+)*(?:fewer|less|shorter|smaller)(?:\s+{_THINGS})?"
# a wish that is worded as a question
_ASKS_FOR = r"(?:(?:how|what)\s+about|(?:is|are)\s+there|do\s+you\s+have|have\s+you\s+got|(?:can|could|may)\s+(?:i|we)\s+(?:get|have|see))"
_FILLER = (rf"(?:{_ASKS_FOR}|please|pls|plz|ok(?:ay)?|now|then|so|and|but|hey|hi|thanks?|thank\s+you|instead|for\s+me|give\s+me|show\s+me|get\s+me|"
           r"send\s+me|find\s+me|can\s+you|could\s+you|would\s+you|i(?:'d)?\s+(?:want|need|would\s+like|like)(?:\s+you\s+to)?|let'?s|try|"
           rf"make|just|only|it|this|that|them|these|those|same|the|a|an|to|with|in|of|all|list|slip|too|as\s+well|also|(?!one\b){_NOUN})")
# a text of such words only. Every word can be read in one way and is not tried again: else a text of 60 times "and" would take for ever
_ONLY_FILLER = rf"\s*+(?:(?:{_FILLER})\b\s*+)*+"
# nothing to change
_FINE = (r"(?:(?:that'?s|this\s+is|it'?s|looks?|sounds?|very|all|so|the|well|ok(?:ay)?|fine|good|great|nice|cool|perfect|super|excellent|alright|right|"
         r"thanks?|thank\s+you|thx|cheers|sure|yes|yeah|no|nope|done|same|never\s*mind|nothing|it|job|much|lot|now|again)\b\s*)+|"
         r"(?:i\s+)?(?:like|love|want)\s+(?:it|this|that|them)|"
         r"(?:i(?:'ll|\s+will)?\s+)?(?:keep|leave)\s+(?:it|this|that|them|these|(?:them\s+)?all|everything|the\s+(?:list|picks|rest|others))"
         r"(?:\s+(?:all|like\s+(?:this|that)|as\s+(?:it|they)\s+(?:is|are)|alone))?")
_WHEN = rf"(?:(?:some(?:thing)?|anything|a\s+bit|much|an?|only|with|at)\s+)*(?:earlier|later)(?:\s+(?:{_THINGS}|times?|kick-?\s?offs?))?"
# "more NBA", "fewer wins", "a longer list for tomorrow": not "more than 2", "more likely" or "less odds"
_SOME_MORE = (r"\s*(?:(?:(?:some|a\s+few|any|many|lots?\s+of|even|with)\s+)*(?P<way>more|extra|fewer|less)\s+"
              r"(?!than\b|odds?\b|prices?\b|risk|secure|certain|likely)|"
              r"(?:an?\s+|the\s+)?(?:longer|bigger|larger|shorter|smaller)\s+(?:list|slip|acca|accumulator|set)\s+)(?=\S)")
_BOUND = (rf"(?:at\s+(?:most|least)|(?:(?:no|not)\s+)?(?:more|less|fewer)\s+than|(?:max|min)(?:imum)?(?:\s+of)?|up\s+to|not\s+(?:over|under))\s+"
          rf"{_CARD}\b")
# a slip of the user's own is not the list on the page
_OWN_SLIP = (r"\b(?:my|saved)\b(?:\s+\S+){0,4}\s+(?:slips?|accas?|accumulators?)\b|\b(?:slip|acca|accumulator)s?\b(?:\s+\S+){0,3}\s+(?:i\s+)?saved\b|"
             r"\bbooking\s+codes?\b|\b(?:latest|last|newest)\s+(?:saved\s+)?(?:slip|acca|accumulator)\b")
_INSTEAD = r"instead\s+of|in\s+place\s+of|in\s+(?:the\s+)?place\s+of|rather\s+than"
_GONE = r"(?:(?P<is>is|was|are|were|got|has\s+been|have\s+been)\s+)?(?P<how>out|off|cancell?ed|postponed|called\s+off)"
_NOT_HERE = (r"(?:save|book|bet|stake|load|send|share|copy|place\s+(?:it|this|(?:a|the|my)\s+bet))\b|(?:sporty\s*bet\s+|booking\s+)?codes?"
             r"(?:\s+for\s+(?:it|this|that|them|these))?$")
_BET_ON_IT = r"(?:(?:please|now|can\s+you|i\s+want\s+to|let'?s)\s+)*(?:bet|stake)\s+(?:on\b|it\b|this\b|that\b|them\b|these\b|\d)"
# wishes for the whole list that stand inside another one: "safer picks from Spain", "other picks for tomorrow"
_INSIDE = {"safer": _SAFE_WORD, "higher odds": _BOLD_WORD,
           "other picks": r"(?:(?:completely|totally|entirely)\s+)*(?:(?:something|anything)\s+(?:else|different|new)|other|others|different|new|fresh)"}
# what sets the number of picks or moves it, without saying of which kind
_RESIZED = (rf"(?:make\s+{_LIST_WORD}|(?:{_REPLACE}|make|set|cut|reduce|shorten|trim|bring|extend|increase|raise|lower|expand|move|go)\s+"
            rf"(?:{_LIST_WORD}\s+)?(?:back\s+)?(?:down\s+|up\s+)?(?:to|into))\s+(?:only\s+|just\s+)?{_CARD}\b{_NOT_COUNT}(?:\s+{_NOUN})?")
_ALL_OF_IT = rf"(?:(?:{_REMOVE}|clear|empty)\s+(?:(?:them\s+)?all(?:\s+of\s+them)?|everything|the\s+(?:whole\s+|entire\s+)?list)|clear)"
_STARTS = rf"\b(?P<verb>{_REPLACE}|{_REMOVE}|{_ADD}|{_KEEP})\b"


# "take Madrid out", "kick number 3 and 4 out of it"
_TAKEN_OUT = (r"\b(?:take|throw|kick|cut|get|pull|i(?:'d)?\s+(?:want|like|need))\s+(?!out\b|off\b|away\b|rid\b)((?:(?!\b(?:but|then|keep|leave|take|give|show|add|make|only)\b)[^,;.]){1,60}?)"
              r"\s+(?:out|off|away)\b(?:\s+(?:of\s+)?(?:it|this|that|them|the\s+(?:list|slip|acca))\b)?")
_ASKED = (r"\b(?:i(?:'d)?\s+(?:want|need|would\s+like|like|prefer)|(?:i(?:'ll|\s+will)|let\s+me|let'?s)\s+(?:take|have|use|pick|choose|select)|"
          r"(?:show|get|send|find)\s+me)\b(?!\s+(?:to|you|it|this|that|them|these|those|all|both|more|fewer|less)\b)(?=\s+\S)")
_TAKEN = (r"(^|[,;&+]|\b(?:and|but|then|please|so)\b)(\s*)(?:(?:take|use|have)(?=\s)|(?:pick|choose|select)(?=\s+[^\W\d]))"
          r"(?!\s+(?:it|this|that|them|these|those|out|off|away|a\s+look|[^,;&]*\bback)\b)")
# "no football, show me NBA", "football out, NBA in": one change, as a list without any sport can't be
_SWAP = (rf"(?:{_REMOVE}|{_WITHOUT}|no|not)\s+(?:(?:the|any|all)\s+)*(?P<old>{P._ANY_SPORT})(?:\s+{_NOUN})?\s*"
         rf"(?:,|(?:[,;]\s*)?\bbut\b|(?:[,;]\s*)?(?:\b(?:and|then|so)\s+)?(?=(?:only|just|add|give\s+me|with)\b))\s*"
         rf"(?:(?:only|just|add|give\s+me|with|the|some)\s+)*(?:(?P<n>{_CARD})\s+)?(?P<new>{P._ANY_SPORT})(?:\s+(?:{_NOUN}|only|instead))*")
# a change that is not wanted: "don't remove Madrid"
_LEFT_ALONE = (rf"(?:(?:please|pls|ok(?:ay)?|but|and|no|i)\s+)*{P.NEVER}\s+(?:(?:ever|you|want\s+(?:you\s+)?to)\s+)*(?:{_REPLACE}|{_REMOVE}|{_WITHOUT}|take|touch|lose|"
               r"reset|undo|move|leave)\b.*")

_NO_MORE = (rf"(?:(?:please|no|but|and|i)\s+)*{P.NEVER}\s+(?:(?:add|include|give\s+me|show\s+me|want|need|put)\s+)(?:(?:any|anything|{_CARD}|some)\s+)*"
            rf"(?:more|extra|others?|else|new|another)(?:\s+(?:{_THINGS}|ones?))?")

# what is said about a pick: "is fine", "looks too risky", "is not on SportyBet"
_IS = r"(?:'s|'re|\s+(?:is|are|was|were|looks?|seems?|sounds?))"
_VERY = r"(?:(?:all|too|very|so|really|quite|pretty|just|simply|much|way|far|still|that|a\s+(?:bit|little))\s+)*"
_THERE = r"(?:on|in|at)\s+(?:sporty(?:\s*bet)?|it|there|(?:the|my)\s+app)"
_SHUT = r"(?:locked|closed|suspended|blocked|unavailable|missing|removed)"
_GOOD = (rf"{_IS}\s+(?:{_VERY}(?:fine|good|ok(?:ay)?|great|nice|perfect|cool|safe|sure|likely|solid|strong|"
         rf"a\s+(?:good|great|safe|nice)\s+(?:one|{_NOUN}))|(?:still\s+)?(?:open|available|{_THERE})|not\s+{_VERY}(?:risky|dangerous|bad|{_SHUT}))"
         r"(?:\s+(?:too|as\s+well|for\s+me))?")
_ALREADY = r"(?:already|(?:right\s+)?now)"
_LOCKED = (rf"(?:(?:{_IS}|\s+(?:has|have|got))?(?:\s+(?:already|now|been|just|being|all))*\s+(?:{_SHUT}|started|kicked\s+off|finished|gr[ae]yed\s+out|"
           rf"(?<=\shas\s)no\s+(?:odds|prices?|markets?)|(?<=\shave\s)no\s+(?:odds|prices?|markets?)|"
           rf"not\s+(?:there|available|found|listed|offered|open|showing|shown|visible|playable|{_THERE})|"
           rf"can(?:'?t|\s*not)\s+be\s+(?:found|played|booked|seen|added|picked|selected|opened))"
           rf"(?:\s+(?:yet|any\s*more|already|(?:for\s+|right\s+)?now|at\s+the\s+moment|today|again|{_THERE}))*|"
           # "start over" and "playing tonight" say nothing of the kind
           rf"{_IS}(?:\s+{_ALREADY})*\s+(?:(?:over|gone|live|in\s+play)(?:\s+{_ALREADY})*|(?:(?<=already\s)playing|playing(?=\s+{_ALREADY}))(?:\s+{_ALREADY})*))")
_BAD = (rf"(?:(?:{_IS}\s+(?:{_VERY}(?:risky|dangerous|unsafe|bad|weak|hard|difficult|tricky|unlikely)|"
        rf"not\s+{_VERY}(?:good|great|safe|sure|likely|convincing)|not(?=\s*(?:$|[,;.!?])))|{_LOCKED})(?:\s+(?:too|as\s+well))?)")
_VERBS = rf"(?:{_REPLACE}|{_REMOVE}|{_ADD}|{_KEEP}|{_WITHOUT}|give|show|make|no|not|{_CARD}\s+(?:more|less|fewer))"
_APPROVED = (rf"(?!{_CARD}\s|(?:no|none|nothing)\b)(?:(?!(?:{_VERBS}|more|less|fewer|only|just|another|other|safer|higher|lower)\b)\S+\s+){{0,7}}?"
             rf"(?!(?:{_VERBS}|more|less|fewer)\b)\S+?{_GOOD}")
# texts that change nothing
_NONE_BAD = rf"(?:nothing|none(?:\s+of\s+(?:them|these|those))?|no\s+{_NOUN})(?:{_IS})\s+{_VERY}(?:{_SHUT}|risky|dangerous|bad)"
_NOTHING = (_LEFT_ALONE, _NO_MORE, _APPROVED, _NONE_BAD)
_NOT_SURE = r"i'm not sure about (?P<what>\S.*)"

# ---------------------------------------------------------------- what stays is named, and not what goes
_REST = rf"(?:(?:the|all|my)\s+)*(?:rest|others|remaining(?:\s+{_THINGS})?|other\s+{_THINGS})\b(?:\s+of\s+(?:them|it|the\s+list)\b)?"
_ALL = rf"(?:{P._ALL}|(?:them|it)\s+all|the\s+(?:whole\s+)?list)"
_AND = r"(?:[\s,;&]|\b(?:and|but|then|so)\b)+"
_STAYS = (rf"(?P<stays>(?:(?!\b(?:{_VERBS}|rest|others?|remaining)\b)[^;.!?]){{1,100}}?)(?=\s*(?:$|[;.!?]|{_AND}{_VERBS}\b))")
_SAME = r"(?:\s+(?:as\s+(?:it|they)\s+(?:is|are)|alone|the\s+same))?"
_KEPT_REST = rf"(?:(?:{_KEEP}|leave)\s+{_REST}{_SAME}|{_REST}(?:{_GOOD}|\s+(?:stays?|can\s+stay)))"
_BUT_KEEP = rf"(?:\s+{P._BUT}(?:\s+{_KEEP})?|{_AND}(?:{_KEEP}|leave|not|{P.NEVER}\s+(?:{_REPLACE}|{_REMOVE}|touch)))\s+(?:(?:only|just)\s+)?"
_STAYING = (
    # "remove everything except Madrid", "change all but number 1 and 2", "drop the rest, keep Madrid"
    (rf"\b(?P<verb>{_REPLACE}|{_REMOVE}|clear)\s+(?:{_ALL}|{_REST}){_BUT_KEEP}{_STAYS}", ""),
    (rf"\b(?:{_KEEP}|leave)\s+(?:{_ALL}|{_REST})\s+{P._BUT}\s+{_STAYS}", r"remove \g<stays>"),                # "keep all but Madrid"
    # "Madrid is good, change the rest", "only number 1 and 2, drop the others"
    (rf"^(?:(?:{_KEEP}|only|just|leave|i\s+(?:(?:only|just|really)\s+)*(?:like|love|want|need|keep))\s+)?{_STAYS}{_AND}(?P<verb>{_REPLACE}|{_REMOVE})\s+{_REST}", ""),
    # "the rest is fine, replace number 3", "replace number 3, the rest is fine"
    (rf"^{_KEPT_REST}{_AND}(?=\S)", ""), (rf"(?<=\S)(?<!\bthe)(?<!\ball)(?<!\bmy){_AND}{_KEPT_REST}\s*$", ""))
_ONLY_THE_REST = rf"(?P<verb>{_REPLACE}|{_REMOVE})\s+{_REST}"

# ---------------------------------------------------------------- what is said about a pick, and about the list
_ENDS = r"(?=\s*(?:$|[,;.!?]|\b(?:and|but|so|then)\b))"
_DAY = r"(?:today|tonight|tomorrow|(?:this|the)\s+(?:morning|afternoon|evening|weekend)|(?:mon|tues|wednes|thurs|fri|satur|sun)day)"
_IT = r"(?:it|they|this|that|these|those|there|(?:the|this|my|your)\s+(?:list|slip|acca|accumulator|picks|legs|games))\b"
# the words of one wish before what is said about them
_ABOUT = (rf"(?:^|(?<=[,;])|(?<=\band)|(?<=\bbut)|(?<=\bthen))\s*(?P<what>(?!(?:{_IT}|(?:the\s+)?odds|and|but|then|so|if|because)\b)"
          rf"(?:(?!\b(?:{_VERBS}|more|less|fewer|only|just|safer|higher|lower|but|then|because|since|if)\b)[^,;.!?]){{1,60}}?)")
# "I can't find number 3", "SportyBet doesn't have Madrid"
_WHAT = r"(?P<what>[^,;.!?]{1,60}?)"
_SPORTY = r"(?:sporty(?:\s*bet)?|they)"
_HAS_NOT = r"(?:(?:does|do|has|have)\s*n'?t|(?:does|do|has|have)\s+not|(?:has|have)\s+no)\s+(?:(?:have|show|offer|list|got)\s+)?"
_MISSING = (rf"\b(?:(?:{_SPORTY}|there)\s+(?:is|are|has|have)\s+)?no\s+(?:odds|prices?|markets?)\s+(?:for|on|at)\s+{_WHAT}(?:\s+{_THERE})?{_ENDS}",
            rf"\b(?:i\s+)?(?:can(?:'?t|\s*not)|could(?:n't|\s+not))\s+(?:find|see|book|play|add|pick|select|choose|open|(?:bet|stake)\s+on)\s+{_WHAT}"
            rf"(?:\s+{_THERE})?{_ENDS}",
            rf"\b{_SPORTY}\s+(?:{_HAS_NOT}|(?:(?:has|have|already|just|now)\s+)*(?:locks?|{_SHUT})\s+){_WHAT}(?:\s+{_THERE})?{_ENDS}",
            rf"\bnone\s+of\s+(?P<what>them|these|those)\s+(?:is|are)\s+(?:{_THERE}|there|available|open){_ENDS}")
# "3, 5 and 7 are locked", "Madrid, Brugge and Inter are locked": all of them
_WORD = (rf"(?!(?:{_VERBS}|more|less|fewer|only|just|safer|higher|lower|and|but|then|are|were|looks?|seems?|ha(?:ve|s)|not|can)\b)"
         r"[^\W\d][\w'.-]*+")
_ONE_NAME = rf"(?!{_DAY}\b){_WORD}(?:\s++{_WORD}){{0,4}}+"            # never gives a letter back: long texts stay quick to read
_LISTED_UP = (rf"(?:{_MARK}\s*)?{_CARD}\b(?:(?:\s*,\s*(?:(?:and|&)\s+)?|\s*&\s*|\s+and\s+)(?:{_MARK}\s*)?{_CARD}\b)+(?={_BAD}{_ENDS})|"
              rf"\b{_ONE_NAME}(?:\s*+,\s*+{_ONE_NAME})++(?:\s*+,)?+\s*+and\s++{_ONE_NAME}(?=\s+(?:are|were|look|seem|have|not|can)\b)"
              rf"(?={_BAD}{_ENDS})")
# "2 are locked", "some of them are not on SportyBet", "the locked ones": the app can't see which, so it asks. All of them: other picks
_THEM = r"(?:them|these|those|the\s+(?:picks|legs|games|matches|selections))"
_SOME_OF = (rf"(?:(?:{_CARD}|some|most|many|several|half|a\s+(?:few|couple|lot))(?:\s+of\s+{_THEM}|\s+{_NOUN}\b)|some|most|many|several|a\s+(?:few|couple|lot)|"
            rf"{_CARD}(?=\s+(?:are|were|have|look|seem)\b))")
_ALL_OF_THEM = rf"(?:(?:all|any)(?:\s+of)?(?:\s+{_THEM})?|every(?:thing|one)|they|{_THEM})"
_NONE_GOOD = rf"(?:nothing|none(?:\s+of\s+{_THEM})?|no\s+{_NOUN}){_GOOD}"
_ALL_BUT = (rf"{_ALL_OF_THEM}{_BAD}\s+{P._BUT}\s+(?P<stays>\S.*)", rf"{_ALL_OF_THEM}\s+{P._BUT}\s+(?P<stays>\S.*?)(?<!\bnot){_BAD}",
            rf"{_SPORTY}\s+(?:only\s+(?:has|have)|(?:has|have)\s+only)\s+(?P<stays>\S.*)",
            rf"only\s+(?P<stays>\S.*?){_IS}\s+(?:(?:still|now)\s+)*(?:open|available|there|{_THERE}|not\s+{_SHUT})(?:\s+{_THERE})?")
# "SportyBet says 3 is locked", "also 3 is locked", "locked: 3 and 4", "3. Brugge is locked"
_IT_SAYS = (rf"^(?:i\s+(?:think|see|guess|believe)|(?:{_SPORTY}|it|(?:the|my)\s+app)\s+(?:says?|shows?|(?:tells?|told)\s+me))(?:\s+that)?\s+"
            rf"(?=.*(?:{_BAD}|{_GOOD}))")
_ONLY_THESE = rf"\b(?:also|only|just)\s+(?=[^,;.!?]{{1,60}}?{_BAD}{_ENDS})"
_NO_NAME = rf"(?!(?:and|or|to|is|are|has|have|dey|still|just|already|now|markets?|{_NOUN})\b)"
_SHUT_ARE = rf"^(?:{_SHUT}|not\s+{_THERE})\s*:?\s*(?=(?:{_MARK}\s*)?\d)"
_AND_NAME = (rf"(^|[,;&]\s*|\band\s+)(?:{_MARK}\s*(\d{{1,2}})\s*(?:[.):\u2013-]\s*|\(\s*|\s+)|(\d{{1,2}})\s*[.):\u2013-]\s*)"
             rf"(?=[^\W\d]){_NO_NAME}([^,;.!?()]{{1,60}}?)(?:\s+to\s+win)?\)?(?={_BAD}{_ENDS})")
# "number 3 is locked, replace it with Arsenal", "Madrid is too risky, give me another"
_NO_GOOD = (rf"(?:(?:i\s+)?(?:{P.NEVER}\s+(?:want|like|need|trust)|hate|dislike)\s+(?P<no>[^,;.!?]{{1,60}}?)|"
            rf"(?P<what>(?:(?!\b(?:{_VERBS})\b)[^,;.!?]){{1,60}}?)(?:{_BAD}|\s+{_GONE}))")
_CHANGE_IT = (rf"^(?:{_NO_GOOD}{_AND}|(?P<place>{_PLACES})\s*[,;]\s*)(?:(?P<verb>{_REPLACE}|{_REMOVE})\s+(?:it|them|that|this)\b|"
              r"(?P<take>(?:take|throw|kick|get)\s+(?:it|them|that|this)\s+(?:out|off|away))\b)")
_ANOTHER = rf"^{_NO_GOOD}{_AND}(?:(?:give|show|get|find)\s+me|i\s+want|add|with)\s+{_OTHER_ONE}(?:\s+instead)?\s*$"
# a reason: "replace number 3, it's too risky"
_BECAUSE = (rf"(?<=\S)(?:{_AND}|\s+(?:because|since|as|cause|cos)\s+)(?:it|they|this|that|these|those)"
            rf"(?:{_BAD}|{_GOOD}|{_IS}\s+{_VERY}(?:long|short|big|small|many|few|low|high)){_ENDS}")
_ANY = r"[^,;.!?\d]{1,50}?"
_RATHER = (rf"^(?:i\s+prefer|i'd\s+prefer|(?:i'd\s+|i\s+would\s+)?rather(?:\s+have)?)\s+(?P<new>{_ANY})\s+(?:to|than|over|instead\s+of)\s+(?P<old>{_ANY})\s*$",
           rf"^(?P<new>{_ANY}){_IS}\s+{_VERY}better\s+than\s+(?P<old>{_ANY})\s*$")
# a doubt: "I'm not sure about number 3", "Madrid pays too little"
_LOW = rf"{_VERY}(?:low|small|little|bad|poor|short)"
_I_DOUBT = (r"i(?:'?m|\s+am)\s+not\s+(?:(?:so|very|really|too|that)\s+)*sure\s+(?:about|of)|i\s+have\s+(?:my\s+|some\s+)?doubts?\s+(?:about|on)|"
            r"i(?:'?m|\s+am)\s+worried\s+about")
_UNSURE = (rf"\b(?:{_I_DOUBT})\s+(?P<what>\S[^,;.!?]*?){_ENDS}", rf"\b(?:the\s+)?odds\s+(?:of|for|on)\s+{_WHAT}{_IS}\s+{_LOW}{_ENDS}")
_PAYS_LITTLE = rf"{_ABOUT}(?:\s+(?:has|have)\s+{_LOW}\s+odds|\s+pays?\s+(?:{_VERY}(?:little|badly)|nothing)|{_IS}\s+{_VERY}(?:low|small|high)){_ENDS}"
# what is said about the whole list, and the change that it asks for
_TOO_MUCH = rf"{_VERY}(?<=\btoo\s)"
_THE_LIST = rf"(?:{_IT}(?:{_IS}|\s+(?:has|have))\s+)?"
_ODDS = rf"(?:(?:the|these|those|all|my|its)\s+)*(?:odds|prices?|payout|returns?)(?:{_IS})?\s+{_VERY}"
_OF_THEM = rf"(?:\s+(?:of\s+them|{_THINGS}))?"
_TOO = {
    "safer": rf"{_THE_LIST}(?:{_TOO_MUCH}(?:risky|dangerous|unsafe|bold|much\s+risk)|not\s+safe(?:\s+enough)?)",
    "lower odds": rf"{_ODDS}(?<=\btoo\s)(?:high|big|large)",
    "higher odds": (rf"(?:{_THE_LIST}(?:{_TOO_MUCH}(?:safe|boring)|not\s+risky\s+enough)|(?:{_IT}\s+)?pays?\s+too\s+little|"
                    rf"{_ODDS}(?:(?<=\btoo\s)(?:low|small|short|little|bad|poor)|not\s+(?:good|high|big)\s+enough))"),
    "fewer": rf"(?:{_THE_LIST}{_TOO_MUCH}(?:many|much|long|big){_OF_THEM}|(?:shorten|trim|reduce)(?:\s+{_LIST_WORD})?)",
    "more": (rf"(?:{_THE_LIST}(?:{_TOO_MUCH}(?:few|short|small){_OF_THEM}|not\s+(?:long|big|many)\s+enough|not\s+enough(?:\s+{_THINGS})?)|"
             rf"(?:extend|lengthen|expand)(?:\s+{_LIST_WORD})?)")}
_HAS = r"(?:\b(?:there\s+(?:are|is)|(?:i|we|you|it|they)\s+(?:have|has|got|see|gave\s+me)|(?:it|that|this)'?s)\s+)?"


def _staying(text: str) -> str:
    """"Remove everything except Madrid" -> "keep Madrid", "number 3 is fine, change the others" -> "keep number 3 and change the rest"."""
    def keep(m: re.Match) -> str:
        stays = re.sub(rf"{_GOOD}$", "", m["stays"].strip(" ,"), flags=re.IGNORECASE)
        return f"keep {stays}{' and change the rest' if re.fullmatch(_REPLACE, m['verb'], flags=re.IGNORECASE) else ''}"

    for pattern, new in _STAYING:
        text = re.sub(pattern, new or (keep if "<verb>" in pattern else ""), text, count=1, flags=re.IGNORECASE)
    return text


def _told(text: str) -> str:
    """What is said about a pick or about the list, as the change it asks for: "number 3 is locked", "NBA is too risky", "too many legs",
    "the odds are too low"."""
    if is_question(text):
        return text

    def sub(pattern: str, new, s: str) -> str:
        return re.sub(pattern, new, s, flags=re.IGNORECASE)

    def before(m: re.Match) -> str:                                   # what stands before the words that ``_ABOUT`` names
        return m[0][:m.start("what") - m.start()]

    s = sub(r"\b(is|are|was|were)\s*n't\b", r"\1 not", text)
    for pattern in _MISSING:
        s = sub(pattern, r"\g<what> is locked", s)
    s = sub(_IT_SAYS, "", s)
    if re.fullmatch(_NONE_GOOD, s, flags=re.IGNORECASE):
        return "other picks"
    for pattern in _ALL_BUT:
        if m := re.fullmatch(pattern, s, flags=re.IGNORECASE):
            stays, several = m["stays"], re.search(r"\b(?:are|were|have)\b|'re\b", s, flags=re.IGNORECASE)
            how_many = re.fullmatch(_SOME_OF, stays, flags=re.IGNORECASE) or (re.fullmatch(_CARD, stays, flags=re.IGNORECASE) and (several or not stays.isdigit()))
            return "replace the others" if how_many else f"replace everything except {stays}"                 # "only 2 are open": which ones?
    s = sub(_SHUT_ARE, "without ", sub(_ONLY_THESE, "", s))
    s = sub(rf"\bno\.?\s*(?=\d{{1,2}}\b[^;.!?]{{0,40}}?{_BAD}{_ENDS})", "number ", s)                       # "no. 3 is locked"
    s = sub(_AND_NAME, lambda m: f"{m[1]}number {m[2] or m[3]} {m[4]}", s)
    s = sub(_LISTED_UP, lambda m: re.sub(r"\s*,\s*(?:(?:and|&)\s+)?", " and ", m[0]), s)
    if re.fullmatch(rf"{_ALL_OF_THEM}{_LOCKED}", s, flags=re.IGNORECASE):
        return "other picks"
    s = sub(rf"(?:^|(?<=[,;])|(?<=\bbut))\s*{_SOME_OF}{_LOCKED}{_ENDS}", " without those legs", s).strip()
    s = sub(rf"\b(?:the\s+)?{_SHUT}\s+(?:ones|picks|legs|games|matches|selections)\b", "those legs", s)
    s = sub(rf"^(?:if\s+(?=.*{_BAD})|(?:what|how)\s+about\s+(?={_PLACES}\s*\??$))", "", s)
    s = sub(_BECAUSE, "", s)
    if m := re.match(_CHANGE_IT, s, flags=re.IGNORECASE):
        s = f"{m['verb'] or 'remove'} {m['no'] or m['what'] or m['place']}{s[m.end():]}"
    elif m := re.match(_ANOTHER, s, flags=re.IGNORECASE):
        s = f"replace {m['no'] or m['what']}"
    for pattern in _RATHER:
        s = sub(pattern, r"replace \g<old> with \g<new>", s)
    had = s
    for word, pattern in _TOO.items():
        s = sub(rf"(?:^|(?<=[,;])|(?<=\bbut)|(?<=\band)|(?<=\bso))(\s*){pattern}{_ENDS}", rf"\g<1>{word}", s)
    if s != had:                                                      # "too many, make it 3"
        s = sub(rf"^(?:fewer|more)\s*[,;]\s*(?:(?:and|so|then)\s+)?(?=(?:.*\s)?{_CARD}\b)", "", s)
    limit = rf"\s+(\d+\.\d+)(?:\s+odds)?{_IS}\s+{_VERY}"
    s = sub(rf"\b(?:odds\s+)?(?:under|below|less\s+than){limit}(?:low|small|little){_ENDS}", r"odds at least \1", s)
    s = sub(rf"\b(?:odds\s+)?(?:over|above|more\s+than){limit}(?:high|big|large|much){_ENDS}", r"odds at most \1", s)
    s = sub(rf"{_HAS}\btoo\s+(?:many|much)\s+(?=[^\W\d])", "fewer ", s)
    s = sub(rf"{_HAS}\b(?:too\s+few|not\s+enough)\s+(?=[^\W\d])", "more ", s)
    for pattern in _UNSURE:
        s = sub(pattern, r"i'm not sure about \g<what>", s)
    s = sub(_PAYS_LITTLE, lambda m: f"{before(m)}i'm not sure about {m['what']}", s)
    s = sub(rf"(^|[,;]\s*|\b(?:and|but|so)\s+)({_CARD})(?:\s+{_NOUN})?{_IS}\s+(?:enough|plenty){_ENDS}", r"\1make it \2", s)
    s = sub(rf"^({_DAY}){_GOOD}$", r"\1", s)
    also = rf"(?:{_AND}(?P<also>(?:(?!\b(?:{_VERBS})\b)[^,;.!?]){{1,40}}?)(?:{_IS})?\s+(?:too|as\s+well|also){_ENDS})?"
    named = rf"\s*{_MARK}\s*{_CARD}\s+{_NO_NAME}[^\W\d]"                                         # "number 3 Brugge": both have to fit
    s = sub(rf"{_ABOUT}{_BAD}{_ENDS}{also}", lambda m: f"{before(m)}{'replace' if re.match(named, m['what'], flags=re.IGNORECASE) else 'without'} "
            f"{m['what']}{' and ' + m['also'] if m['also'] else ''}", s)
    return sub(rf"(?<=\d){_AND}without\s+(?={_MARK}\s*{_CARD}\b)", " and ", s)                  # "without number 3, without number 4"


def _plainer(text: str) -> str:
    """A text in fewer ways of saying it: what is not wanted as "no ..." or "without ..." (``parser.plainly``), "take ... out" as "remove
    ...", and "I want ...", "show me ..." or "take ..." as "give me ..."."""
    if re.fullmatch(rf"{_NO_MORE}|{_NONE_BAD}", _clean(text)):
        return text
    s = P.plainly(_staying(_told(" ".join(text.replace("\u2019", "'").split()))))
    s = re.sub(r"\bi\s+(?:only|just)\s+(?:want|need|like|love)\b|\bi\s+(?:want|need|like|love)\s+(?:only|just)\b", "only", s, flags=re.IGNORECASE)
    which = rf"(?=\s+(?:the\s+)?(?:{_MARK}\s*{_CARD}\b|{_ORD}\s+(?:ones?|{_NOUN})\b))"
    s = re.sub(rf"(^|[,;]\s*|\b(?:and|but|then|ok(?:ay)?)\s+)(?:only|just){which}", r"\1keep", s, flags=re.IGNORECASE)              # "only number 3"
    s = re.sub(rf"\b(?:no|not){which}|\bminus(?=\s+[^\W\d])", "without", s, flags=re.IGNORECASE)
    s = re.sub(_TAKEN_OUT, r"remove \1", " ".join(s.split()), flags=re.IGNORECASE)
    if re.fullmatch(_LEFT_ALONE, _clean(s)) is None:
        s = re.sub(_TAKEN, r"\1\2give me", re.sub(_ASKED, "give me", s, flags=re.IGNORECASE), flags=re.IGNORECASE)
    s = re.sub(rf"^give\s+me\s+(?={_CARD}$)", "", s, flags=re.IGNORECASE) if re.match(r"\s*(?:i'll\s+)?take\b", text, flags=re.IGNORECASE) else \
        re.sub(rf"^(?:pick|choose|select)\s+(?={_CARD}$)", "", s, flags=re.IGNORECASE)
    s = re.sub(rf"\bdrop\s+(?:{_LIST_WORD}\s+)?(?:back\s+)?(?:down\s+)?to\s+(?={_CARD}\b)", "cut it to ", s, flags=re.IGNORECASE)
    if m := re.fullmatch(rf"(?P<out>{P._ANY_SPORT})(?:\s+{_NOUN})?\s+out[\s,;&]+(?:and\s+)?(?P<in>{P._ANY_SPORT})(?:\s+{_NOUN})?\s+in", s, flags=re.IGNORECASE):
        return f"replace {m['out']} with {m['in']}"
    if m := re.fullmatch(_SWAP, s, flags=re.IGNORECASE):
        return f"only {m['n']} {m['new']} picks" if m["n"] else f"replace {m['old']} with {m['new']}"
    return s


def _digits(text: str) -> str:
    """The numbers above twenty that are written as words, and the places above the tenth, in digits: "twenty-five" -> "25", "the thirty
    first" -> "the 31st". Else "number twenty seven" would be the numbers 20 and 7."""
    def said(m: re.Match) -> str:
        if (later := (m["later"] or "").lower()):
            return f"{_LATER[later]}th"
        tens, one = _TENS[m["tens"].lower()], (m["one"] or "").lower()
        if not one:
            return str(tens) if tens > 20 else m[0]
        n = _number(one)
        return f"{tens + n}{({1: 'st', 2: 'nd', 3: 'rd'}.get(n, 'th')) if one in _ORDINALS else ''}"

    ones = "|".join((*_CARDINALS[:9], *_ORDINALS[:9]))
    return re.sub(rf"\b(?:(?P<tens>{'|'.join(_TENS)})(?:(?:\s*-\s*|\s+)(?P<one>{ones}))?|(?P<later>{'|'.join(_LATER)}))\b", said, text,
                  flags=re.IGNORECASE)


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
    return _core(_clean(text))


def _core(s: str) -> str:
    while (x := re.sub(rf"^(?:{_FILLER})\s+(?=\S)|(?<=\S)\s+(?:{_FILLER})$", "", s, flags=re.IGNORECASE)) != s:
        s = x
    return s


def _is(pattern: str, text: str) -> bool:
    return re.fullmatch(pattern, _clean(text)) is not None or re.fullmatch(pattern, _bare(text)) is not None


def is_change(text: str) -> bool:
    """Whether a text typed as a request can only mean a change to the list on the page: "without Belgium", "2 more", "replace
    number 3", "remove 2 legs". What could be a request of its own ("5 NBA legs", "tomorrow", "over 1.5 goals") is not."""
    if len(str(text)) > 200:
        return False
    raw = _plainer(_digits(text))
    s = _clean(raw)
    if not s or re.search(_OWN_SLIP, s) or re.search(
            r"\b(?:give|show|find|build|make)\s+me\s+(?:an?\s+)?\d+\b(?!\s+(?:more|extra|fewer|less)\b)", s):
        return False
    if any(_is(p, raw) for p in (_UNDO, _RESET, _OTHERS, _SAFER, _BOLDER, _MANY, _FEW, _NOT_SURE, *_NOTHING)):
        return True
    if len(parts := steps(raw)) > 1:
        return all(is_change(part) for part in parts)
    s = re.sub(r"^(?:(?:please|pls|ok(?:ay)?|now|and|then|but|so|can\s+you|could\s+you)\s+)+", "", s)
    more = (rf"(?:give\s+me\s+|show\s+me\s+)?(?:another\b|{_CARD}\s+(?:more|less|fewer|extra)\b(?!\s+than)|"
            rf"(?:{_CARD}|an?)\s+{_NOUN}\s+(?:more|less|fewer|extra)\b(?!\s+(?:than|likely|risky|odds)\b))")
    if any(re.match(p, s) for p in (more, _SOME_MORE, _RESIZED, rf"(?:only|just)\s+{_CARD}\s+{_NOUN}$")):
        return True
    # "remove the last 2 legs", "add 2 legs from Spain": of this list. "Remove NBA and give me 5 legs" is a request
    s = re.sub(rf"^({_REPLACE}|{_REMOVE}|{_KEEP}|{_ADD})\s+(?:(?:the|only|just|first|last|top|{_WEAK}|{_STRONG})\s+)*{_CARD}\b", r"\1", s)
    return re.search(r"\b\d{1,2}\s*-?\s*(?:legs?|folds?|picks?|selections?)\b", s) is None and (re.match(
        rf"(?:{_REPLACE}|{_REMOVE}|{_KEEP}|{_WITHOUT}|{_ADD}|no|not|make\s+(?:it|this|that|them))\b", s) or
        re.search(rf"\b(?:{_INSTEAD})\b", s)) is not None


def steps(text: str, pending: dict | None = None) -> list[str]:
    """The wishes of a text that are followed one after the other, because they go by the list as it is then: "without Belgium and 2 more"
    -> ["without Belgium", "2 more"], "tomorrow but safer" -> ["tomorrow", "safer"]. Parts that are one wish stay together: "only NBA and
    La Liga", "2 more, tomorrow", "without Belgium and add Arsenal"."""
    raw = _digits(" ".join(str(text or "").split()))
    if len(raw) > LONGEST:                                           # ``read`` says so
        return [raw]
    raw = _plainer((pending and _answered(raw, pending)) or raw)
    if re.search(_OWN_SLIP, _clean(raw)):
        return [raw]
    at, a = [], 0
    for m in [*re.finditer(r"[,;&+]|\b(?:and|but|then)\b", raw, flags=re.IGNORECASE), None]:
        b = m.start() if m else len(raw)
        if re.fullmatch(_ONLY_FILLER, _clean(raw[a:b])) is None:
            at.append((a, b))
        a = m.end() if m else b
    out: list[tuple[int, int, str]] = []
    for a, b in at:
        kind = _wish(raw[a:b])
        if out and kind == "more" and out[-1][2] == "" and re.search(_LIMITS, _clean(raw[out[-1][0]:a])) is None:
            out[-1] = (out[-1][0], b, kind)                          # "NBA, 2 more"
        elif out and out[-1][2] == "change" and re.fullmatch(rf"(?:give\s+me\s+)?(?:{_CARD}\s+)?{_OTHER_ONE}", _clean(raw[a:b])) and \
                re.match(rf"(?:{_KEEP}|{_REPLACE})\b", _clean(raw[out[-1][0]:a])):
            out[-1] = (out[-1][0], b, "change")                      # "keep 1 and 2, other picks", "change number 3, give me another one"
        elif out and kind == "count" and out[-1][2] == "change" and re.match(r"\s*give\s+me\b", raw[a:b], flags=re.IGNORECASE) and \
                re.search(_LIMITS, _clean(raw[a:b])) is None:        # "remove Madrid and give me one from Italy"
            out[-1] = (out[-1][0], b, "change")
        elif out and out[-1][2] in _WITH[kind] and not (
                kind == "" and out[-1][2] in ("add", "change") and re.search(_LIMITS, _clean(raw[a:b]))):
            out[-1] = (out[-1][0], b, out[-1][2])
        else:
            out.append((a, b, kind))
    wishes = [raw[a:b].strip() for a, b, _kind in out]
    once = [x for i, x in enumerate(wishes) if not (i and any(_is(p, x) and _is(p, wishes[i - 1]) for p in (_SAFER, _BOLDER, _OTHERS)))]
    against = any(_is(_SAFER, x) for x in wishes) and any(_is(_BOLDER, x) for x in wishes)           # "safer but higher odds": asked about
    return once if len(wishes) > 1 and not against else [raw]            # "too risky, give me safer ones" is one wish, said twice


# days, times, odds and chances: what counts for a whole list
_LIMITS = (r"\d\s*(?:%|odds?\b|am\b|pm\b)|\b(?:odds?|percent|today|tonight|tomorrow|days?|morning|afternoon|evening|night|weekend|any\s*time|"
           r"before|after)\b")


# a part of this sort -> the sorts of a part before it that it goes with
_WITH = {"whole": (), "size": (), "more": (), "only": ("only",), "out": ("out", "add", "only", ""), "add": ("out", "add", "change"),
         "change": ("out", "add", "change"), "count": ("add", "more", "only", "count", ""),
         "": ("out", "add", "change", "more", "only", "count", "")}


def _wish(part: str) -> str:
    """The sort of wish that a part of a text is: "whole" ("safer", "other picks", "undo"), "size" ("make it 5"), "more" ("2 more NBA"),
    "out" ("without ..."), "add", "change" ("remove", "replace", "keep"), "only", "count" ("3 from Spain"), or nothing of its own ("NBA",
    "tomorrow", "3")."""
    if any(_is(p, part) for p in (_SAFER, _BOLDER, _OTHERS, _UNDO, _RESET, _NOT_SURE, *_NOTHING)):
        return "whole"
    if _is(_RESIZED, part) or re.fullmatch(rf"(?:only|just)\s+{_CARD}\b{_NOT_COUNT}(?:\s+{_NOUN})?", _clean(part)):
        return "size"
    s = re.sub(rf"^(?:(?:please|also|now|then|can\s+you|could\s+you|{_WANT}|add)\s+)+(?=\S)", "", _clean(part))
    if re.match(rf"(?:another\b|{_CARD}\s+(?:more|extra|additional|fewer|less)\b(?!\s+than\b))", s):
        return "more"
    s = re.sub(rf"^(?:(?:please|also|now|then|can\s+you|could\s+you|{_WANT})\s+)+(?=\S)", "", _clean(part))
    starts = {"out": rf"(?:{_WITHOUT}|no|not|don'?t)\b(?!\s+(?:more|less|before|after|below|under)\b)", "add": rf"(?:{_ADD})\b",
              "change": rf"(?:{_REPLACE}|{_REMOVE}|{_KEEP})\b", "only": r"(?:only|just)\b",
              "count": rf"{_CARD}\b{_NOT_COUNT}\s+(?!(?:{_NOUN}|and|or)\s*$|x\b)\S"}
    return next((kind for kind, pattern in starts.items() if re.match(pattern, s)), "")


def within(pending: dict | None, all_steps: list[str], i: int) -> dict | None:
    """A question about step ``i`` of a text as a question about all of it, so that the answer completes the whole text."""
    if pending is None or len(all_steps) == 1:
        return pending

    def whole(part: str) -> str:
        return " and ".join([*all_steps[:i], part, *all_steps[i + 1:]])

    return {**pending, "text": whole(pending["text"])} | ({"fill": whole(pending["fill"])} if "fill" in pending else {}) | \
        ({"choices": [whole(x) for x in pending["choices"]]} if "choices" in pending else {})


def is_question(text: str) -> bool:
    """"How accurate are NBA picks?" and "is Arsenal in it?" are no wish for a change; "how about Arsenal?" and "can you replace number
    3?" are."""
    s = _clean(text)
    you = r"(?:you|i|we|they|he|she|it|the|these|those|this|that|any|my|your|all)\b"
    return re.match(rf"(?:how|why|what|when|who|whose|which|where|is|are|was|were|will|does|did|has)\b|(?:do|have|had|should|would|could)\s+{you}", s) \
        is not None and re.match(rf"(?:{_ASKS_FOR}|(?:could|would)\s+you)\b", s) is None


# ---------------------------------------------------------------- the list while it is being changed
def named(c: C.Constraints) -> dict:
    """The fields the user has named so far, without the defaults: what ``parser._finish`` needs to build ``c`` again."""
    plain = C.Constraints(intent=c.intent)
    skip = {"intent", "timezone", "defaults_used", "saved_query", "any_odds", *c.defaults_used} | ({"days"} if c.scope != "window" else set())
    always = {"sports", "min_prob", "days"}
    return {f.name: x for f in fields(c) if f.name not in skip and ((x := getattr(c, f.name)) != getattr(plain, f.name) or f.name in always)}


class _Refused(Exception):
    """The change cannot be made; the message says why, or asks. ``pending``: see ``Change``."""

    def __init__(self, message: str, pending: dict | None = None, unread: bool = False, same: bool = False):
        super().__init__(message)
        self.pending, self.unread, self.same = pending, unread, same


NONE_LEFT = "That would leave no pick. Say 'other picks' for a different list."


def kind_in_words(key: str) -> str:
    """"NBA", "football", "Spain - La Liga", and "Spain" for all leagues of a country."""
    leagues = C.kind_label(key).split(", ")
    if key.startswith("league:") and len(leagues) > 1 and len(countries := {name.split(" - ")[0] for name in leagues}) == 1:
        return countries.pop()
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
        return {"number": ["1", "2", "3"], "yes": ["yes", "no"]}.get(pending["kind"]) or pending.get("choices", [])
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

    def __init__(self, c: C.Constraints, shown: list[dict], seen: list[dict] | None = None):
        self.before, self.v, self.rows = c, named(c), list(shown)
        self.seen = self.rows[:] if seen is None else list(seen)     # the list on the page: its numbers are those the user means
        self.intent, self.any_odds = c.intent, c.any_odds
        self.stay = True                     # the picks of the list stay; False: it is put together anew
        self.new, self.of, self.swap, self.only_out, self.none = 0, "", False, "", ""       # see ``Change``
        self.added: dict[str, int] = {}      # new picks of a kind, asked for so far
        self.plus, self.opened = 0, 0        # new picks of any kind, and places that this change has emptied
        self.left = 0                        # picks taken out for good, without new ones
        self.beats: float | None = None      # see ``Change``, as for ``than``
        self.than: float | None = None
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

    def place(self, r: dict) -> int:
        """The number of a pick in the list that the user sees; 0 for one that is new since."""
        return next((i for i, x in enumerate(self.seen, 1) if x["key"] == r["key"]), 0)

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
    def _size(self) -> int:
        """The number of picks after the change so far. What is added fills a place that the same change has emptied: "without Barcelona and
        add Arsenal"."""
        return len(self.rows) + self.plus + max(self.opened, sum(self.added.values()))

    def _kinds_now(self) -> dict[str, int]:
        counted = self._counted([*self.kinds(), *self.added])
        for k, n in self.added.items():
            counted[k] += n
        return counted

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
        self._set(n, self._kinds_now())
        self.opened, self.plus = 0, max(n - len(self.rows) - sum(self.added.values()), 0)

    def more(self, n: int) -> None:
        """"2 more", "1 fewer": of what fits the request."""
        if self.open and n > 0:
            raise _Refused("The list already has every pick that fits. Say 'make it 5' for the first five."
                           + widen_hint(self.before))
        self.new += max(n, 0)
        self.set_size(self._size() + n)

    def more_of(self, wanted: list[tuple[str, int]]) -> None:
        """"2 more NBA", "add Arsenal": picks of these kinds, beside those in the list."""
        if self.open:
            raise _Refused("The list has no number of picks yet: it shows every one that fits. Say for example 'make it 5' first, or 'add "
                           "NBA' to see those too.")
        self.of = kind_in_words(wanted[0][0]) if len(wanted) == 1 and not self.new else ""
        before = sum(self.added.values())
        self.new -= min(self.opened, before + sum(n for _k, n in wanted)) - min(self.opened, before)         # they fill places emptied by this change
        for k, n in wanted:
            self.added[k] = self.added.get(k, 0) + n
            self.new += n
        self._set(self._size(), self._kinds_now())

    def fewer_of(self, kind: str, n: int) -> list[dict]:
        fits = [r for r in self.rows if C.counts_for(kind, r)]
        if n > len(fits):
            raise _Refused(f"The list has {len(fits) or 'no'} {kind_in_words(kind)} pick{'s' * (len(fits) != 1)}, so nothing was changed.")
        self.take_out(fits[-n:], refill=False)
        return fits[-n:]

    def take_out(self, rows: list[dict], refill: bool) -> None:
        """Leaves the matches of some picks out. ``refill``: the next qualifying picks take their places."""
        self.v["not_matches"] = self._pairs(rows)
        self.rows = [r for r in self.rows if r not in rows]
        if self.open:
            return
        if refill:
            self.new, self.swap, self.opened = self.new + len(rows), True, self.opened + len(rows)
            return
        if not self._size():
            raise _Refused(NONE_LEFT)
        self._set(self._size(), self._kinds_now())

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
        kinds, n = self.kinds(), len(self.rows)
        self.rows = [r for r in self.rows if self._still(r)]
        self.opened += n - len(self.rows)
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
        which = re.match(r"'([^']+)' can mean (.+?)\. Which one ", ask)                       # "Miami": the answer is a name
        raise _Refused(ask, {"kind": "name", "of": which[1], "with": re.split(r", | or ", which[2])} if which else None)
    return said


_KINDS = ("sports", "leagues", "teams", "matches", "markets")
_OUT_KINDS = ("not_leagues", "not_teams", "not_markets")


def _nothing(x: P._Text, words: str, rows: list[dict], name: bool = False) -> _Refused:
    """The text cannot be read; a misspelt name comes with a suggestion, which "yes" takes. ``name``: the text has the place for one."""
    hint, pending = HINT, None
    if (near := _meant(x, rows)) is None:
        unknown = [word for word in re.findall(r"[^\W\d_]{3,}", x.cased) if word.lower() not in NM._VOCAB and word.lower() in words.lower()]
        if name and unknown:
            return _Refused(f"I don't know '{' '.join(unknown)}' as a team, country or league, so nothing was changed. Please check the spelling.",
                            unread=True)
    else:
        of, meant = near
        hint = f"Did you mean {NM._listed(meant)}?"
        pending = {"kind": "yes", "of": of, "with": meant[0]} if len(meant) == 1 else {"kind": "name", "of": of, "with": meant}
    return _Refused(f"I couldn't read '{' '.join(words.split())}' as a change to this list, so nothing was changed. {hint}", pending,
                    unread=True)


def _meant(x: P._Text, rows: list[dict]) -> tuple[str, list[str]] | None:
    """A misspelt name in a text, and what it may stand for: a team, country or league of the list, else one that the app knows."""
    there = {" ".join(NM.words(name)): name for r in rows for match in (r["match"], N.row(r)["match"]) for name in
             (*re.split(r"\s+(?:vs|@)\s+", str(match)), *str(r.get("competition") or "").split(" - "))}
    at = [m.span() for m in re.finditer(r"[^\W_]+(?:['\u2019.][^\W_]+)*", x.cased)]
    best, found = 0.0, None
    for i, (a, _b) in enumerate(at):
        for _a, b in at[i:i + 4]:
            said = " ".join(NM.words(x.cased[a:b]))
            if len(said) > 3 and (near := difflib.get_close_matches(said, there, 1, 0.8)) and near[0] != said and \
                    (close := difflib.SequenceMatcher(None, near[0], said).ratio()) > best:
                best, found = close, (x.cased[a:b], [there[near[0]]])
    if found is None:
        for word in re.findall(r"'([^']+)'", " ".join(n for n in x.notes if "Did you mean" in n)):
            if (hint := re.search(r"Did you mean ([^?]+)\?", NM.suggest(word))) is not None:
                return word, [name.strip("'") for name in re.split(r", | or ", hint[1])][:4]
    return found


def _two_wishes(left: str, raw: str, one_pick: bool = False) -> _Refused | None:
    """"Safer picks from Spain" is two wishes, and "replace number 3 with a safer pick" is one that the app does not know: asked about
    instead of following only a part. ``left``: what was not read."""
    for wish, word in _INSIDE.items():
        if re.search(rf"\b{word}\b(?!\s+than\b)", left) is None or (m := re.search(rf"\b{word}\b", raw, flags=re.IGNORECASE)) is None:
            continue
        rest = " ".join(f"{raw[:m.start()]} {raw[m.end():]}".split()).strip(" ,;&+")
        rest = re.sub(rf"\s+(?:with|for|by|to|into)(?:\s+(?:an?|the|some))?(?:\s+{_NOUN})?$", "", rest, flags=re.IGNORECASE)
        rest = "1 more" if re.fullmatch(rf"(?:{_ADD})(?:\s+(?:an?|one))?(?:\s+{_NOUN})?", rest, flags=re.IGNORECASE) else _core(rest)
        if re.fullmatch(_CARD, rest.lower()):                        # "2 safer picks"
            rest = f"make it {rest}"
        elif re.fullmatch(rf"(?:{_MARK}|the)?\s*{_PLACE}", rest.lower()):                     # "make number 2 safer"
            rest, one_pick = f"replace {rest}", True
        if wish == "safer" and _is(_BOLDER, rest):
            return _which("Likelier picks pay less, so the list can't be both.", wish, rest)
        if re.match(r"(?:from|in)\s", rest):                          # "only from Spain"
            rest = f"only {rest}"
        if one_pick and wish != "other picks":
            return _which(f"{wish[0].upper()}{wish[1:]} is a wish for the whole list, not for one pick.", wish, rest)
        return _which("These are two changes. Which one first?", wish, rest)
    return None


def _by_words(w: _Working, text: str) -> list[dict]:
    """The picks whose match has a team with these words in its name: for college teams, and names that are not clear by themselves."""
    ignore = {"the", "a", "game", "games", "match", "matches", "pick", "picks", "leg", "legs", "one", "ones", "and", "out", "team", "from", "of",
              "vs", "in", "no", "not", "without", "more", "please", "to", "win", "number"}
    wanted = {x for x in NM.words(text) if x not in ignore}
    hits = [r for r in w.rows if wanted and any(wanted <= set(NM.words(side)) for label in (r["match"], N.row(r)["match"])
                                              for side in re.split(r"\s+(?:vs|@)\s+", str(label)))]
    if len(hits) > 1:
        places = [str(i) for r in hits if (i := w.place(r))]
        raise _Refused(f"That fits numbers {NM._listed(places, 'and')}. Which one do you mean? Say its number, for example 'replace number "
                       f"{places[0]}'." if len(places) > 1 else f"That fits {len(hits)} picks. Please change one thing at a time.")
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
    """The matches of these picks. Of more than five only the first ones: the list itself shows the rest."""
    names = [f"{N.row(r)['match']}" for r in rows]
    return "; ".join(names if len(names) <= 5 else names[:3]) + (f" and {len(names) - 3} more" if len(names) > 5 else "")


def _numbered(w: _Working, text: str, shown: list[dict]) -> list[dict]:
    """The picks at the places a phrase names; a place the list does not have is refused."""
    places = _places(text, len(shown))
    wrong = [i for i in places if not 1 <= i <= len(shown)]
    if wrong or not places:
        raise _Refused(f"The list has {len(shown)} pick{'s' if len(shown) != 1 else ''}, so there is no number {wrong[0] if wrong else 0}.")
    picks = [r for i in places for r in w.rows if r["key"] == shown[i - 1]["key"]]
    if len(picks) < len(places):
        gone = [shown[i - 1] for i in places if shown[i - 1]["key"] not in {r["key"] for r in picks}]
        raise _Refused(f"{_numbers(gone, shown).capitalize()} {'are' if len(gone) > 1 else 'is'} out already after the first part of that. "
                       "Please change one thing at a time.")
    return picks


def _numbers(rows: list[dict], shown: list[dict]) -> str:
    """"number 3", "numbers 2 and 4", "numbers 21 to 30"; empty for picks that came in while a text of several wishes was followed."""
    keys = {r["key"] for r in rows}
    places = [i for i, r in enumerate(shown, 1) if r["key"] in keys]
    if len(places) != len(rows):
        return ""
    if len(places) > 5 and places[-1] - places[0] == len(places) - 1:
        return f"numbers {places[0]} to {places[-1]}"
    return f"number{'s' * (len(places) > 1)} {NM._listed([str(i) for i in places], 'and')}"


def _say_out(w: _Working, rows: list[dict], shown: list[dict], refill: bool) -> None:
    if not rows:
        return
    said, several = _numbers(rows, shown), len(rows) > 1
    w.left += 0 if refill or w.open else len(rows)
    w.said.append(f"{said.capitalize()} {'are' if several else 'is'} out: {_picks_in_words(rows)}." if said else f"Out: {_picks_in_words(rows)}.")
    if refill and said and not w.open:
        w.only_out = f"Say 'remove {said}' to only take {'them' if several else 'it'} out."


def _object(w: _Working, verb: str, x: P._Text, names, shown: list[dict], raw: str) -> None:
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
                raise _Refused("Which ones? Say their numbers, for example '2 and 4'.", {"kind": "places", "fill": f"{verb} number {SLOT}"})
            return w.more(-_number(only_number["n"]))
        rows = _numbered(w, m["which"], shown)
    else:
        some = re.match(rf"\s*(?:(?:the|only|just)\s+)*(?P<n>{_CARD}|an?)\b{_NOT_COUNT}(?:\s+of(?:\s+(?:the|my|these|those))?)?\s+(?=\S)", x.s)
        if some:                                                     # "remove 1 NBA pick", "one of the Spanish games"
            x.blank(*some.span())
        try:
            said = _read(x, names)
        except _Refused:
            if not (rows := _by_words(w, words)):
                raise
        else:
            if any(said.v.get(k) for k in _KINDS):
                rows, gone = _fitting(w.rows, said.v), said
                marked = re.search(rf"{_MARK}\s*(?P<n>{_CARD})\b", words)
                if marked and [w.place(r) for r in rows] != [(n := _number(marked["n"]))]:           # "number 2, the Real Madrid game"
                    raise _Refused(f"Number {n} of the list is {_picks_in_words(shown[n - 1:n]) or 'not there'}, so nothing was changed. Please "
                                   "say only the number, or only the name.")
                numbers = re.findall(r"\d+", x.s)
                if numbers and {str(w.place(r)) for r in rows} != set(numbers):               # not "number 3, the Real Madrid game"
                    raise _Refused(f"I couldn't tell what '{numbers[0]}' refers to, so nothing was changed. {HINT}")
                if some and rows:
                    if (n := 1 if some["n"].startswith("a") else _number(some["n"])) > len(rows):
                        raise _Refused(f"The list has only {len(rows)} of those, so nothing was changed.")
                    if refill and n < len(rows):
                        raise _Refused(f"{_numbers(rows, shown).capitalize()} fit that. Which ones? Say their numbers, for example 'replace "
                                       f"number {w.place(rows[-1])}'.", {"kind": "places", "fill": f"{verb} number {SLOT}"})
                    rows = rows[-n:]                                 # the least likely of them, and no rule for later ones
                    gone = gone if refill else P._Said()
            elif not (rows := _by_words(w, x.cased)):
                raise _two_wishes(x.s, f"{verb} {words}", True) or _nothing(x, f"{verb} {words}", w.rows, True)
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
        raise _Refused(f"{WHOLE} Please change them on their own, for example 'tomorrow'.") if _whole(said) else \
            _two_wishes(wanted.s, raw, True) or _nothing(wanted, wanted.s, w.rows, True)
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


def _which(question: str, *choices: str) -> _Refused:
    """A question with a few answers, each of which is a change of its own."""
    return _Refused(f"{question} Say {NM._listed([f"'{x}'" for x in choices])}.", {"kind": "choice", "choices": list(choices)})


def _keep(w: _Working, x: P._Text, names, shown: list[dict], others: list[int | None]) -> None:
    """"Keep number 1 and 2", "keep Madrid", "keep the first 3". ``others``: the rest is changed, perhaps to a number of picks."""
    m = re.match(rf"\s*(?:only\s+|just\s+)?(?P<which>{_PLACES})(?:\s+only)?\s*$", x.s)
    if m is None:
        y = _slice(x, 0, len(x.s))
        y.take(r"^\s*(?:only|just)\b")
        said = _read(y, names)
        if not any(said.v.get(k) for k in _KINDS) or _whole(said) or said.out or any(said.v.get(k) for k in _OUT_KINDS):
            raise _nothing(x, f"keep {x.s}", w.rows)
        if not (keep := _fitting(w.rows, said.v)):
            raise _Refused("No pick of this list fits that, so nothing was changed. Say its number, for example 'keep number 2'.")
    else:
        if (first := re.fullmatch(rf"\s*(?:the\s+)?(?:first|top)\s+({_CARD})(?:\s+{_NOUN})?\s*", m["which"])) and not others:
            return w.set_size(_number(first[1]))
        if (n := re.fullmatch(rf"\s*(?P<n>{_CARD})(?P<noun>\s+{_NOUN})?\s*", m["which"])) and not others:
            k = _number(n["n"])
            if n["noun"]:                                            # "keep 3 legs"
                return w.set_size(k)
            raise _which(f"Do you want {k} pick{'s' * (k != 1)}, or only number {k}?", f"make it {k}", f"keep number {k}")
        keep = _numbered(w, m["which"], shown)
    rest = [r for r in w.rows if r not in keep]
    if rest:
        w.take_out(rest, bool(others))
    if others and others[0] not in (None, len(rest)):
        w.more(others[0] - len(rest))
        w.new = others[0]
    w.said.append(f"Kept: {_picks_in_words(keep)}.")


_MORE = (rf"\b(?P<n>{_CARD}|a\s+couple(?:\s+of)?)\s+(?:more|extra|additional|further)\b(?!\s+(?:than|odds))(?:\s+{_NOUN}\b)?",
         rf"\banother\s+(?P<n>{_CARD})\b{_NOT_COUNT}(?:\s+{_NOUN}\b)?",
         rf"\b(?:another|an?\s+(?:extra|additional))\b(?!\s+(?:list|set|slip|acca|accumulator)\b)(?:\s+(?:one|{_NOUN})\b)?")
_FEWER = (rf"\b(?P<n>{_CARD})\s+(?:less|fewer)\b(?!\s+than)(?:\s+{_NOUN}\b)?",)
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
        return _object(w, "replace" if _refills(gone) else "remove", _slice(x, *gone.span("what")), names, shown, raw)
    if without and re.fullmatch(rf"{_CARD}\s+(?!ones?\b){_NOUN}", without["which"].strip()):          # "without 2 legs from Spain"
        raise _Refused("Which ones? Say their numbers, for example '2 and 4'.", {"kind": "places", "fill": f"without number {SLOT}"})
    if m := without or off:                                          # "without number 3", "number 3 is postponed"
        rows = _numbered(w, m["which"], shown)
        x.blank(*m.span())
        refill = without is not None or _refills(m)
        w.take_out(rows, refill)
        _say_out(w, rows, shown, refill)
        done = True
    adding = adding or bool(x.take(r"\b(?:too|as\s+well|in\s+addition|also)\b"))
    if (bound := re.search(rf"\b{_BOUND}{_NOT_COUNT}", x.s)) and _names_picks(_slice(x, bound.end(), len(x.s)), names):
        raise _Refused("The list can't go by a largest or smallest number of one kind. Say how many you want of each, for example '2 NBA and "
                       "3 football'.")
    if (adding or re.search(r"\bmore\b", x.s)) and _several(w, x, names):
        return
    if re.fullmatch(rf"\s*(?:{_MANY})\s*", x.s) or adding and re.fullmatch(rf"\s*(?:some|a\s+few|any)?\s*(?:(?!one\b){_NOUN})?\s*", x.s):
        raise _Refused("How many more? Say a number, for example '2 more'.", {"kind": "number", "fill": "{} more"})
    n, some = _relative(x), None
    if n is None and (some := re.match(_SOME_MORE, x.s)):            # "more NBA", "fewer wins"
        words = " ".join(x.cased[some.end():].split())
        x.blank(*some.span())
        adding = adding or some["way"] in ("more", "extra")
    if n is None and adding and not some and (m := re.match(_ONE_OF, x.s)):       # "add 2", "add an NBA pick", "add something from Spain"
        n = _number(m["n"]) if m["n"] else 1
        x.blank(*m.span())
    if n is None and not adding and (m := re.fullmatch(_SIZE, x.s)):
        if re.fullmatch(rf"\s*{_CARD}\s*", x.s) and not re.search(
                rf"make|cut|reduce|shorten|trim|bring|extend|increase|raise|set|{_REPLACE}\s+{_LIST_WORD}", raw.lower()):
            k = _number(m["n"])
            raise _which(f"Do you want {k} pick{'s' * (k != 1)}, or to change number {k}?", f"make it {k}", f"replace number {k}")
        return w.set_size(_number(m["n"]))
    x.take(rf"\b(?:instead|only|just)\b(?=\s*$)|^\s*(?:only|just|with|for|to|from|and|but|then)\b(?=\s+\S)|\b(?:{_LIST_WORD}|in)\s*$")
    try:
        said = _read(x, names)
    except _Refused as exc:
        if exc.pending is None or not (rows := _by_words(w, words)):
            raise
        return _out_by_words(w, rows, shown)
    v = said.v
    if (two := _two_wishes(x.s, raw, adding)) is not None:
        raise two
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
        elif len(out.get("not_teams", ())) == 2 and re.search(r"\s(?:vs?|versus|against)\s", words):
            raise _Refused("That match is not in this list, so nothing was changed.")
        elif any(out.values()) or said.out:
            w.leave_out(P._Said(v=out, out=said.out))
        done = True
    kinds = _kinds_said(v)
    if n is not None:
        if set(whole) == {"count"}:
            raise _Refused(f"I couldn't tell what '{whole['count']}' refers to, so nothing was changed. {HINT}")
        if whole or said.whole_day or said.any_odds:
            raise _Refused(f"{WHOLE} Please change them on their own, for example 'tomorrow', and then say '2 more'.")
        if len(kinds) > 1:
            raise _Refused("Please ask for one kind at a time, for example '2 more NBA', or give each a number: 'add 2 NBA and 1 football'.")
        if kinds and n < 0:
            _say_out(w, w.fewer_of(kinds[0], -n), shown, False)
        elif kinds:
            w.back_in(v)
            w.more_of([(kinds[0], n)])
        else:
            w.more(n)
    elif some and (whole or said.any_odds or said.whole_day):         # "more games tomorrow"
        raise _Refused(f"{WHOLE} Please change them on their own, for example 'tomorrow', and then say '2 more'.")
    elif kinds and some and not adding:
        if w.open:
            raise _Refused("The list shows every pick that fits. Say for example 'without draws' or 'make it 5'.")
        raise _Refused(f"How many {kind_in_words(kinds[0])} picks should go?", {"kind": "number", "fill": f"{SLOT} fewer {words}"})
    elif kinds and adding:
        if whole or said.any_odds or said.whole_day:
            raise _Refused(f"Please change one thing at a time. {HINT}")
        _add(w, v, kinds, words)
    elif kinds or whole or said.any_odds or said.whole_day:
        if not w.open and not said.any_odds and not said.whole_day and re.search(r"\b(?:only|just|make|nothing\s+but)\b", raw.lower()) is None:
            _add_or_only(w, v, kinds, whole, raw, names)
        w.set(P._Said(v={**whole, **{k: v[k] for k in (*_KINDS, "open_sports") if v.get(k)}}, any_odds=said.any_odds, whole_day=said.whole_day))
    elif not done:
        if re.search(rf"\b(?:{_WITHOUT}|no|not|don'?t\s+(?:want|like))\s", words) and (rows := _by_words(w, words)):
            return _out_by_words(w, rows, shown)
        raise _nothing(x, words, w.rows, adding or re.search(rf"\b(?:{_WITHOUT}|no|not|only|just|from)\s", raw.lower()) is not None)
    college = "NCAAB" in w.sports() and "NCAAB" in w.before.sports
    w.notes += [note for note in x.notes if "Football was added" not in note and not (college and note == P._COLLEGE_NOTE)]


def _refills(m: re.Match) -> bool:
    """"Number 3 is postponed" asks for another pick, "number 3 out" does not."""
    return m["is"] is not None or m["how"] not in ("out", "off")


def _team(team: str, names) -> str:
    """A team in the fewest words that are read as this team again: "Arsenal", but "Everton (England)" beside Everton in Chile."""
    return said if NM.read((said := NM.short(team)).lower(), said, (), names).teams == [team] else NM.team_label(team)


def _add_or_only(w: _Working, v: dict, kinds: list[str], whole: dict, raw: str, names) -> None:
    """"Arsenal" and "2 NBA" alone can mean one more for the list, or a list of only those: asked about."""
    teams = bool(kinds) and all(k.startswith("team:") for k in kinds) and not whole
    if not teams and not (kinds and set(whole) == {"count"} and whole["count"] < len(w.rows) + w.opened):
        return
    if w.v != named(w.before):                                       # "Arsenal and no draws"
        raise _Refused("Please change one thing at a time: what should be out, and then for example 'add Arsenal' or 'only Arsenal'.")
    if not teams:
        who = _core(" ".join(re.sub(r"[?!]", " ", raw).split()))
        raise _which(f"Do you want to add {who} to the list, or a list of only {who}?", f"add {who}", f"only {who}")
    who = NM._listed([_team(t, names) for t in v.get("teams", ())] +
                     [f"{_team(a, names)} vs {_team(b, names)}" for a, b in v.get("matches", ())], "and")
    if (there := [r for r in w.rows if any(C.counts_for(k, r) for k in kinds)]) and (i := w.place(there[0])):
        raise _which(f"{_picks_in_words(there[:1])} is number {i} of this list. What do you want to do with it?", f"replace number {i}",
                     f"remove number {i}", f"only {who}")
    raise _which(f"Do you want to add {who} to the list, or only {who}?", f"add {who}", f"only {who}")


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
            raise _which(f"Do you want {n} pick{'s' * (n != 1)}, or another one for number {had}?", f"make it {n}", f"replace number {had}")
        return w.set_size(n)
    if re.fullmatch(rf"\s*{_OTHER_ONE}\s*", new.s) is None and _whole(said := _read(_slice(new, 0, len(new.s)), names)):
        limits = {"days", "min_prob", "min_odds", "max_odds", "reach_odds", "min_combined_odds", "max_combined_odds"} & set(said.v)
        if not _names_picks(old, names) or limits and re.fullmatch(rf"\s*{_CARD}\s*", old.s):       # "10 odds instead of 5"
            return _plain(w, new, names, shown, raw)
    _object(w, "replace", P._Text(f"{old.cased.strip()} with {new.cased.strip()}"), names, shown, raw)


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
            number = f"number {i}, " if (i := w.place(there[0])) else ""
            raise _Refused(f"That is in the list already: {number}{_picks_in_words(there[:1])}, {N.row(there[0])['market']}.", same=True)
        w.back_in(v)
        return w.more_of([(k, 1) for k in kinds])
    if len(kinds) > 1:
        raise _Refused("How many of each? Say for example 'add 2 NBA and 1 football'.")
    raise _Refused(f"How many {kind_in_words(kinds[0])} picks do you want to add?",
                   {"kind": "number", "fill": f"add {SLOT} {' '.join(words.split())}"})


def _here(market: str, sports: tuple[str, ...]) -> tuple[str, ...]:
    """"Overs" in a list of college picks are its total points; in a list of both sports they are both."""
    if market not in P._POINTS_OF or "NCAAB" not in sports:
        return (market,)
    return (P._POINTS_OF[market],) if "Soccer" not in sports else (market, P._POINTS_OF[market])


SLOT = "{}"                                                         # where an answer goes into the text that it completes


_YES = r"(?:yes|yeah|yep|yh|y|sure|ok(?:ay)?|correct|right|exactly)(?:\s+please)?"


def _answered(raw: str, pending: dict) -> str | None:
    """A short answer to the last question, put into the text it was asked about: "2" after "How many more?" is "2 more". Empty when
    the answer is no; None when the text is something else."""
    if len(raw) > LONGEST:
        return None
    s, kind, asked = _clean(raw), pending.get("kind"), pending.get("text", "")

    def fill(answer) -> str:
        return pending["fill"].replace(SLOT, str(answer), 1)

    if re.fullmatch(r"(?:no|nope|nah|never\s+mind|nothing|leave\s+it|no\s+thanks?|none)(?:\s+thanks?)?", s):
        return ""
    if kind == "number" and (m := re.fullmatch(
            rf"(?:(?:just|only|maybe|about|ok(?:ay)?|yes|add)\s+)*({_CARD}|a\s+couple)(?:\s+(?:more|please|of\s+(?:them|those)|{_NOUN}))*", s)):
        return fill(2 if m[1].startswith("a ") else _number(m[1]))
    if kind == "places" and re.fullmatch(_PLACES, s):
        return fill(s)
    if kind == "choice" and "fill" in pending and (m := re.fullmatch(r"(?:(?:just|only|maybe|about|ok(?:ay)?|yes)\s+)*(\d{1,3}(?:\.\d+)?)", s)):
        return fill(m[1])
    if kind == "choice" and "fill" in pending and re.fullmatch(_YES, s):
        return pending["choices"][0]
    if kind == "yes" and re.fullmatch(_YES, s):
        return re.sub(re.escape(pending["of"]), lambda _m: pending["with"], asked, count=1, flags=re.IGNORECASE)
    if kind == "name" and not re.search(rf"\d|\b(?:{_WITHOUT}|no|not|more|{_REPLACE}|{_REMOVE}|{_ADD}|{_KEEP}|only)\b", s) and len(s.split()) <= 5 \
            and not any(_is(p, raw) for p in (_UNDO, _RESET, _OTHERS, _SAFER, _BOLDER)) and s not in ("today", "tonight", "tomorrow"):
        return re.sub(re.escape(pending["of"]), lambda _m: raw, asked, count=1, flags=re.IGNORECASE)
    return None


def read(text: str, c: C.Constraints, shown: list[dict], names: NM.Catalog | None = None, pending: dict | None = None,
         seen: list[dict] | None = None) -> Change:
    """What ``text`` changes in the list ``shown``, which was retrieved with ``c``. ``pending``: from the question before, if any.
    ``seen``: the list that the user sees and whose numbers count, when an earlier step of the text has changed it already."""
    raw = _digits(" ".join(str(text or "").split()))
    if pending and (full := _answered(raw, pending)) is not None:
        if not full:
            return Change(action="keep")
        raw = full
    if len(raw) <= LONGEST:
        raw = _plainer(raw)
    if not raw:
        return Change(ask=f"Say what to change. {HINT}")
    if len(raw) > LONGEST:
        return Change(ask=f"That is too long for a change. {HINT}")
    if re.search(_OWN_SLIP, _clean(raw)) and not re.match(_NOT_HERE, _bare(raw)):
        return Change(ask="This changes the list above, not a slip you saved. Saved slips are on My Slips, and the operator only reads them.")
    if _is(_UNDO, raw):
        return Change(action="undo")
    if _is(_RESET, raw):
        return Change(action="reset")
    if not _bare(raw) or any(_is(p, raw) for p in (_FINE, *_NOTHING)):
        return Change(action="keep")
    if re.match(_NOT_HERE, _bare(raw)) or re.match(_BET_ON_IT, _clean(raw)):
        return Change(ask="The operator only makes the list: it saves, books and sends nothing. The button under the list puts the picks into "
                          "the Accumulator Builder, where you can save them or get a booking code.")
    names = replace(names or NM.catalog(), near=tuple(shown))
    w = _Working(c, shown, seen)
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
        elif _is(_ALL_OF_IT, raw):
            raise _Refused(NONE_LEFT)
        elif _is(_WHEN, raw):
            raise _Refused("Please say the time, for example 'before 6pm' or 'after 6pm'.")
        else:
            _parts_of(w, raw, names, w.seen)
        if w.stay and w.rows and not w.open:
            w.v["keep"] = tuple(r["key"] for r in w.rows)
        else:
            w.v.pop("keep", None)
        got = P._finish(w.v, w.intent, w.any_odds, [], [], raw)
    except _Refused as exc:
        pending = exc.pending and {"text": raw, **exc.pending}
        if pending and pending["kind"] == "name":                    # one button for each name it can be
            pending["choices"] = [re.sub(re.escape(pending["of"]), lambda _m, name=name: name, raw, count=1, flags=re.IGNORECASE)
                                  for name in pending.pop("with")[:4]]
        return Change(ask=" ".join(str(exc).split()), pending=pending, unread=exc.unread, same=exc.same)
    if not got.ok:
        return Change(ask=f"That does not fit the rest of this list: {got.clarification} Nothing was changed.")
    said = list(dict.fromkeys([*w.said, *w.notes]))
    if replace(got.constraints, keep=()) == replace(c, keep=()) and not w.new:
        return Change(ask=" ".join([*said, "The list is like that already, so nothing was changed."]), same=True)
    to_fill = f"Say '{w.left} more' to fill the place{'s' * (w.left > 1)}." if w.left and not (w.added or w.plus) else ""
    return Change(got.constraints, said, new=w.new, of=w.of, swap=w.swap, only_out=w.only_out, to_fill=to_fill, none=w.none, beats=w.beats, than=w.than, text=raw)


def _one_more(x: P._Text, names) -> bool:
    """Whether a text asks for picks to add ("Arsenal", "an NBA pick", "one from Italy"), and not for a list of only those ("Spain",
    "tomorrow")."""
    number = re.match(rf"\s*(?:{_ONE_PICK}|another\b|{_CARD}\b{_NOT_COUNT})(?:\s+(?:from|in|of)\b)?", x.s)
    try:
        said = _read(_slice(x, number.end() if number else 0, len(x.s)), names)
    except _Refused:
        return number is not None
    kinds = _kinds_said(said.v)
    return bool(kinds) and not _whole(said) and not said.out and (number is not None or all(k.startswith("team:") for k in kinds))


def _only_a_place(w: _Working, words: str, shown: list[dict]) -> None:
    """"Number 3", "the last one": what should happen to it? "3" alone and "the first 3" are read elsewhere."""
    m = re.fullmatch(rf"\s*(?:give\s+me\s+)?(?P<which>{_PLACES})\s*", words)
    if m is None or re.fullmatch(rf"(?:the\s+)?(?:(?:first|top)\s+)?(?!ones?\b){_CARD}(?:\s+{_NOUN})?", m["which"].strip()):
        return
    rows = _numbered(w, m["which"], shown)
    if said := _numbers(rows, shown):
        raise _which(f"{said.capitalize()} {'are' if len(rows) > 1 else 'is'} {_picks_in_words(rows)}. What do you want to do with "
                     f"{'them' if len(rows) > 1 else 'it'}?", f"replace {said}", f"remove {said}", f"keep {said}")


_ONE_PICK = r"(?:an?|one|some(?:thing|one))\b"
_THIS_ONE = (rf"(?:please\s+|ok(?:ay)?\s+)*(?P<verb>{_REPLACE}|{_REMOVE}|{_WITHOUT}|{_KEEP}|no|not)\s+"
             rf"(?:(?:it|this|that)(?:\s+{_NOUN})?|(?P<many>these|those)\s+{_NOUN})(?:\s+(?:please|out))?")


def _ranked(w: _Working, raw: str) -> str:
    """"Replace the weakest" -> "replace number 9", "keep the best 3" -> "keep number 1, 2 and 10": by the system's own chance."""
    m = re.search(_RANKED, raw, flags=re.IGNORECASE)
    if m is None or re.match(r"\s*(?:from|in|of|for|with)\s", raw[m.end():], flags=re.IGNORECASE) and re.match(rf"(?:{_REPLACE})\b", raw, flags=re.IGNORECASE) is None:
        return raw
    verb = re.match(rf"(?:{_REPLACE}|{_REMOVE}|{_KEEP}|{_WITHOUT}|no)\b", raw, flags=re.IGNORECASE)
    number = m["n"] or m["m"]
    alone = _core(_clean(raw)) == _core(_clean(m[0]))
    if not verb and not (alone or re.fullmatch(r"(?:give\s+me|only|just)\s*", raw[:m.start()], flags=re.IGNORECASE) and not raw[m.end():].strip()):
        return raw
    if w.open:
        if m["weak"] is None and number:                             # "the best 5" of all that fit: the first five
            return raw
        raise _Refused("The list shows every pick that fits. Say for example 'make it 5' first.")
    rows = [r for r in w.rows if not m["sport"] or r["sport"] == P._sport(m["sport"].lower())]
    if not number and m["noun"] and re.fullmatch(r"\w+s", m["noun"].lower()) and len(rows) > 1:
        raise _Refused("How many of them?", {"kind": "number", "fill": f"{raw[:m.start()]}the {SLOT} {'weakest' if m['weak'] else 'safest'}"
                                                                          f"{' ' + m['sport'] if m['sport'] else ''} picks{raw[m.end():]}"})
    n = _number(number.lower()) if number else 1
    if n > len(rows):
        raise _Refused(f"The list has {len(rows) or 'no'} {m['sport'] + ' ' if m['sport'] else ''}pick{'s' * (len(rows) != 1)}, so nothing was changed.")
    # of two that are as likely, the later one is the weaker one
    order = sorted(rows, key=lambda r: (round(float(r["prob"]), 6), -rows.index(r)), reverse=m["weak"] is None)[:n]
    places = sorted(w.place(r) or 0 for r in order)
    if not all(places):
        raise _Refused("One of them came in just now and has no number yet. Please say that on its own, after the first change.")
    said = f"number {NM._listed([str(i) for i in places], 'and')}"
    if not verb:
        if m["weak"] is None:
            return f"keep {said}"
        raise _which(f"{'They are' if n > 1 else 'It is'} {said}{'' if n > 1 else f', at {order[0]['prob']:.0%}'}: {_picks_in_words(order)}. What do you want "
                     f"to do with {'them' if n > 1 else 'it'}?", f"replace {said}", f"remove {said}")
    if m["weak"]:
        w.than = min(float(r["prob"]) for r in order)
    return f"{raw[:m.start()]}{said}{raw[m.end():]}"


def _reworded(raw: str) -> str:
    """Ways to say it that are another change in other words: "Real Madrid out, Arsenal in", "make number 3 an NBA pick"."""
    s = re.sub(r"(?:[.!?,\s]|\b(?:please|pls|plz|now|thanks?|thank\s+you)\b)+$", "", raw, flags=re.IGNORECASE) or raw
    ask = r"[\s,;&+]*(?:\b(?:and|but|then)\s+)*\bgive\s+me\s+"        # "replace Madrid, i want Arsenal", "keep number 1 and give me 4 others"
    if m := re.fullmatch(rf"(?P<old>(?:{_REPLACE})\b(?:(?!\b(?:with|for|by|to|into|give\s+me)\b).)+?){ask}(?P<new>\S.*)", s, flags=re.IGNORECASE):
        s = f"{m['old']} with {m['new']}"
    if m := re.fullmatch(rf"(?P<keep>(?:{_KEEP})\b(?:(?!\b(?:give\s+me|{_REPLACE})\b).)+?)(?:{ask}|[\s,;&+]+(?:(?:and|but|then)\s+)*)(?:(?P<n>{_CARD})\s+)?{_OTHER_ONE}", s,
                         flags=re.IGNORECASE):
        s = f"{m['keep']} and change the rest" + (f" to {m['n']}" if m["n"] else "")
    verb = rf"(?:{_REPLACE}|{_REMOVE}|{_ADD}|{_KEEP}|{_WITHOUT})\b"
    if re.match(verb, s, flags=re.IGNORECASE) is None:
        m = re.fullmatch(r"(?P<a>\S.*?)\s+(?P<how>in|out|off)\b[\s,;&]*(?:and\s+|with\s+)?(?P<b>\S.*?)\s+(?P<then>in|out|off)", s, flags=re.IGNORECASE)
        if m and (m["how"].lower() == "in") != (m["then"].lower() == "in"):
            out, new = (m["b"], m["a"]) if m["how"].lower() == "in" else (m["a"], m["b"])
            return f"remove {out} and add {new}"
        if m := re.fullmatch(r"(?P<new>\S.*?)\s+in", s, flags=re.IGNORECASE):
            return f"add {m['new']}"
        s = re.sub(rf"^make\s+(?P<which>(?:{_MARK}\s*|pick\s+|leg\s+|the\s+){_PLACE})\s+(?=\S)", r"replace \g<which> with ", s, flags=re.IGNORECASE)
        s = re.sub(rf"^(?P<which>{_MARK}\s*{_CARD})\s+to\s+(?=\S)", r"replace \g<which> with ", s, flags=re.IGNORECASE)
    if m := re.fullmatch(r"(?:(?:bring|put|take|add|with|have)\s+)?(?P<what>\S.*?)\s+(?:back(?:\s+in)?|again)", s, flags=re.IGNORECASE):
        return f"add {m['what']}"                                    # "bring Belgium back"
    s = re.sub(r"\b(with|for|to|add|instead\s+of)\s+an?\s+(?:home\s+)?win\b", r"\1 wins", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(higher|bigger|better|longer|larger|more|lower|smaller|shorter|less)\s+(odds|prices?)\s+than\b", r"\2 \1 than", s, flags=re.IGNORECASE)
    return re.sub(r"\b(?:likelier|safer|surer|more\s+likely)\s+than\s+(?=\d+\s*(?:%|percent))", "at least ", s, flags=re.IGNORECASE)


def _parts_of(w: _Working, raw: str, names, shown: list[dict]) -> None:
    """Reads a change part by part: each verb ("replace", "remove", "add", "keep") starts a new one, and so does "give me" after one."""
    if (m := re.fullmatch(_ONLY_THE_REST, _clean(raw))) and w.rows:
        raise _Refused("Which ones should stay? Say their numbers, for example '1 and 2'.",
                       {"kind": "places", "fill": f"keep number {SLOT}{' and change the rest' * (re.fullmatch(_REPLACE, m['verb']) is not None)}"})
    if re.search(rf"{_BAD}\s+{P._BUT}\s+\S", raw, flags=re.IGNORECASE):                                 # "NBA is locked except Boston"
        raise _Refused("Please say only what should go, for example 'without NBA' or 'replace number 3'.")
    if m := re.fullmatch(_NOT_SURE, raw.strip(" .!?,"), flags=re.IGNORECASE):
        _only_a_place(w, m["what"].lower(), shown)
        raise _which("If you don't want that in the list, tap or say it.", f"without {m['what']}")
    if (m := re.fullmatch(_THIS_ONE, _clean(raw))) and w.rows:       # "remove this one"
        raise _Refused("Which ones? Say their numbers, for example '2 and 4'." if m["many"] else f"Which one? Say its number, for example '{len(w.rows)}'.",
                       {"kind": "places", "fill": f"{m['verb']} number {SLOT}"})
    t = P._Text(_reworded(_ranked(w, raw)))
    t.s = re.sub(r"[!?;]|\.(?!\d)", " ", t.s)
    t.take(rf"^\s*(?:(?:{_FILLER})\s+)+(?=(?:{_REPLACE}|{_REMOVE}|{_ADD}|{_KEEP}|{_WITHOUT}|no|not)\b)")
    # "make it 8", "change it to tomorrow", "cut it down to 4" set something; they replace or remove no pick
    t.take(rf"\bmake\s+{_LIST_WORD}(?=\s+\S)|\b(?:{_REPLACE}|make|set)\s+(?:{_LIST_WORD}\s+)?(?:to|into)\b|\b(?:cut|reduce|shorten|trim|bring|extend|"
           rf"increase|raise|lower|expand|move|go)\s+(?:{_LIST_WORD}\s+)?(?:back\s+)?(?:down\s+|up\s+)?to\b")
    if swapped := _swapped(t):
        return _instead(w, *swapped, names, shown, raw)
    rest = r"\b(?:and\s+)?(?:replace|change|swap|switch)\s+(?:the\s+|all\s+)*(?:rest|others|remaining(?:\s+ones?)?|other\s+(?:ones|picks|legs))\b(?:\s+to\s+(?P<n>"
    rest += rf"{_CARD})\b)?"
    others = [int(_number(m["n"])) if m["n"] else None for m in t.take(rest)]
    cuts = [m for m in re.finditer(_STARTS, t.s) if not re.search(r"\b(?:don'?t|not|no)\s+$", t.s[:m.start()])
            and not (re.fullmatch(_ADD, m["verb"]) and m["verb"] != "add" and not t.s[m.end():].strip())]
    no = re.search(rf"\b(?:{_WITHOUT}|no|not)\b", t.s)
    first = min([m.start() for m in [*cuts, no] if m], default=len(t.s))
    cuts = sorted([*cuts, *(m for m in re.finditer(r"\bgive\s+me\b(?=\s+\S)", t.s) if m.start() > first)], key=lambda m: m.start())
    edges = [0, *(m.start() for m in cuts), len(t.s)]
    if head := t.s[edges[0]:edges[1]].strip():
        if re.fullmatch(_ONLY_FILLER, head) is None:
            x = _slice(t, edges[0], edges[1])
            if not cuts:
                _only_a_place(w, x.s, shown)
            # "give me one from Italy", "give me Arsenal and remove Madrid"; "give me 7" is a size
            one = re.match(rf"\s*(?P<ask>give\s+me\s+)?(?P<one>{_ONE_PICK}\s+)?(?=\S)", x.s)
            if one["ask"] and (one["one"] or cuts):
                x.blank(*one.span("ask"))
            _plain(w, x, names, shown, raw, adding=bool(one["one"] or one["ask"] and cuts) and _one_more(x, names))
        elif not cuts:
            raise _nothing(_slice(t, edges[0], edges[1]), raw, w.rows)
    for m, end in zip(cuts, edges[2:], strict=True):
        x = _slice(t, m.end(), end)
        x.take(r"\b(?:and|then|also|but|please|pls)\s*$")
        verb = " ".join(m.groupdict().get("verb", "").split())
        if not x.s.strip():
            raise _nothing(x, raw, w.rows)
        if not verb:                                                 # "remove Madrid and give me Arsenal"
            _plain(w, x, names, shown, raw, adding=_one_more(x, names))
        elif re.fullmatch(_KEEP, verb):
            _keep(w, x, names, shown, others)
        elif re.fullmatch(_ADD, verb):
            _plain(w, x, names, shown, raw, adding=True)
        else:
            x.take(r"\b(?:out|off|away)\s*$")
            _object(w, verb, x, names, shown, raw)
