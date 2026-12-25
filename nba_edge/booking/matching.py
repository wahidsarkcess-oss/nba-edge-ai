"""Whether an event of the bookmaker is the match of a pick: by its two teams and its competition.

Where an event stands in the provider's answer proves nothing, and "exact" there only means that both teams fit the question it was
found for. So the names are compared here once more. Bookmakers write them in many ways ("Man Utd", "Bodoe/Glimt", "1. FC Koln"),
therefore two names are one team if one of them has everything that the other one says, accents, "FC" and the like aside. "Sheffield
United" and "Sheffield Wednesday" each say something that the other doesn't, so they are two. In doubt it is another team: the pick is
refused, and the owner reads what the bookmaker calls the match.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from difflib import SequenceMatcher
from functools import cache, lru_cache

from nba_edge import sportybet_names as N
from nba_edge.leagues import LEAGUES

Name = tuple[str, ...]                          # see words()
LONGEST = 200                                   # characters of a name that are looked at
_KEPT = lru_cache(maxsize=20_000)               # what was found out about a name: every club is looked at again for every event

# ---------------------------------------------------------------- teams
_SAME = {"utd": "united", "man": "manchester", "nottm": "nottingham", "saint": "st", "sint": "st", "sankt": "st", "koln": "cologne",
         "munchen": "munich", "moskva": "moscow", "praha": "prague", "gothenburg": "goteborg", "kobenhavn": "copenhagen",
         "turkiye": "turkey", "czechia": "czech", "oh": "ohio", "u": "university", "univ": "university"}
# what a club is, small words, and two states: no team is told from another by these
_FILLER = frozenset("fc cf afc sc ac as cd ca ud sd cs us ss ssc sv vfb vfl tsv tsg fsv spvgg rc rcd og ogc aj ea fk sk nk hnk gnk kf ks "
                    "kks pfc rfk bk if ik ifk ff il kv kvc krc ka rsc club clube royal royale republic rep a de da do dos del della di la "
                    "le les los las el al the of and y et calcio futbol football fotball futebol fl ny ole".split())
_RESERVES = frozenset({"b", "ii", "iii"})              # the second team of a club
# words that make another college of a name, for the names that begin alike
_ANOTHER = frozenset("state tech m t southern central eastern valley pine baptist christian atlantic gulf international city ohio fort "
                     "upstate corpus orleans lowell".split())
_ALSO = {("internazionale",): ("inter", "milan")}      # "Inter Milan": the app's "Inter" and "AC Milan" have half of it each


def words(name) -> Name:
    """The words that tell a team from others: 'F.C. København' -> ('kobenhavn',), 'Vaalerenga IF' and 'Vålerenga' -> ('valerenga',).
    None for what is not a text."""
    return _split(name[:LONGEST]) if isinstance(name, str) else ()


@_KEPT
def _split(name: str) -> Name:
    found = re.findall(r"[^\W_]+", re.sub(r"['’`.]", "", N.plain(name).lower()))
    found = (re.sub(r"(?<=[aou])e|(?<=a)a", "", w) for w in found)
    return tuple(w for w in (_SAME.get(w, w) for w in found) if w not in _FILLER)


def _alike(a: str, b: str, loose: bool, shared: bool) -> bool:
    """Whether a word is another one cut short, or written in another way: Lyon and Lyonnais, Dinamo and Dynamo. If more of the names is
    ``shared``, a few letters are enough: Atl. Madrid. Without ``loose`` nothing else counts: Iceland is not Ireland, and Jackson
    State not Jacksonville State."""
    short, long = sorted((a, b), key=len)
    if short.isdigit() or long.isdigit():
        return False
    if not loose:
        return shared and long.startswith(short) and (2 < len(short) < 5 or long == "state")
    return long.startswith(short) and len(short) > (1 if shared else 3) or (
        len(short) > 3 and SequenceMatcher(None, short, long).ratio() >= .8)


def _stands_for(word: str, words: list[str], loose: bool, shared: bool) -> list[str]:
    """Those of the ``words`` whose first letters ``word`` is: QPR, NC State; also with the U of a university (LSU, UConn). Two letters
    are not enough if nothing else is ``shared``: RB is Leipzig's, not Real Betis."""
    if not loose and len(word) > 4 and word[0] == "u" and words and words[0].startswith(word[1:]):
        return words[:1]
    if word == "st" or not shared and (not loose or len(word) < 3):
        return []
    runs = (words[i:j] for i in range(len(words)) for j in range(i + 2, len(words) + 1))
    letters = "".join(w[0] for w in words)
    whole = words if len(words) > 1 and word in (f"u{letters}", f"{letters}u") else []
    return next((x for x in runs if "".join(w[0] for w in x) == word), whole)


@_KEPT
def _compare(one: Name, two: Name, loose: bool) -> tuple[tuple[tuple[str, float], ...], Name, Name]:
    """The words that two names share, each with 1 if it is the same word and .9 if it is only alike, and those that only the first or
    only the second name has. ``loose`` is for football clubs."""
    both = [(w, 1) for w in one if w in two]
    a, b = [w for w in one if w not in two], [w for w in two if w not in one]
    if a and "".join(a) == "".join(b):                                   # Trail Blazers and Trailblazers
        return tuple(both + [(w, 1) for w in a]), (), ()
    for x in list(a):
        if y := next((y for y in b if _alike(x, y, loose, bool(both))), None):
            both.append((x, .9))
            a.remove(x)
            b.remove(y)
    for short, long in ((a, b), (b, a)):
        for x in list(short):
            if meant := _stands_for(x, long, loose, bool(both)):
                both += [(w, .9) for w in (x, *meant)]
                short.remove(x)
                long[:] = [w for w in long if w not in meant]
    return tuple(both), tuple(a), tuple(b)


@cache
def _clubs(*leagues: str) -> tuple[tuple[frozenset[Name], ...], Counter]:
    """The football clubs that the app knows in these leagues, each with its names, and how many of them have a word in their name."""
    clubs = {frozenset(map(words, pair)) for league in leagues for pair in N._teams(league).values()}
    clubs = {names | {_ALSO[n] for n in names if n in _ALSO} for names in clubs}
    return tuple(clubs), Counter(w for names in clubs for w in {w for n in names for w in n})


@cache
def _leagues_there(league: str) -> tuple[str, ...]:
    """The leagues that the app has in the country of this one."""
    country = N.COMPETITIONS.get(league, "").partition(" - ")[0]
    return tuple(k for k, shown in N.COMPETITIONS.items() if shown.partition(" - ")[0] == country)


@_KEPT
def _same_club(ours: tuple[Name, ...], theirs: Name, league: str) -> bool:
    """Whether one of our spellings fits, or all of them together, and no other club of that country fits better, word for word: so
    Dundee is not Dundee United, though one name has everything of the other. A part of a name that another club of the same league has
    too is nobody's: "United"."""
    clubs, common = _clubs(*_leagues_there(league))

    def score(name: Name, least: float = .9) -> float:
        """How well a name fits theirs, from 0 (two clubs) to 1. A word that many clubs have ("United") counts little."""
        both, a, b = _compare(name, theirs, True)
        if a and b or not both or _RESERVES.intersection((*a, *b)) or min(alike for _, alike in both) < least:
            return 0
        weigh = [1 / max(1, common[w]) for w in (*(w for w, _ in both), *a, *b)]
        return sum(x * alike for x, (_, alike) in zip(weigh, both, strict=False)) / sum(weigh)

    best = max(map(score, (*ours, tuple(dict.fromkeys(w for n in ours for w in n)))))
    others = (x for names in clubs if not names & set(ours) for x in names if not set(x).isdisjoint(theirs))
    rivals = (x for names in _clubs(league)[0] if not names & set(ours) for x in names)
    return best > 0 and not any(score(x, 1) > best for x in others) and (best == 1 or not any(set(theirs) <= set(x) for x in rivals))


def same_team(ours: Iterable[str], theirs, league: str) -> bool:
    """Whether the bookmaker's name is that of our team. ``ours``: its spellings in the app. ``league``: the app's key for its league."""
    names, other = tuple(dict.fromkeys(filter(None, map(words, ours)))), words(theirs)
    if not names or not other:
        return False
    if league not in ("nba", "ncaab", "nations"):
        return _same_club(names, other, league)
    for name in names:
        both, a, b = _compare(name, other, False)
        shared, rest = {w for w, _ in both}, {*a, *b}
        if not shared or a and b:
            continue
        if league == "nba":                                 # the last word tells them apart: two teams are from Los Angeles
            same = name[-1] in shared
        elif league == "nations":
            same = "northern" not in rest                   # Ireland
        else:                                               # Duke is Duke Blue Devils, but Kansas neither Kansas State nor Arkansas
            same = name[0] in shared and not rest & _ANOTHER and bool(shared - _ANOTHER or len(rest) < 2)
        if same:
            return True
    return False


# ---------------------------------------------------------------- competitions
# a country and other words for it. Those of the app's competitions come first, written as in sportybet_names.COMPETITIONS
_PLACES = """england english; scotland scottish; spain spanish; italy italian italia; germany german; france french; portugal portuguese;
netherlands dutch holland; belgium belgian; turkiye turkey turkish; greece greek; denmark danish; norway norwegian; sweden swedish;
russia russian; ghana ghanaian; south_africa south_african; saudi_arabia saudi; japan japanese; china chinese; usa united_states;
brazil brazilian brasil brasileiro brasileirao; argentina argentine argentinian; mexico mexican; colombia colombian; chile chilean;
peru peruvian; ecuador ecuadorian; paraguay paraguayan; bolivia bolivian; venezuela venezuelan; uruguay uruguayan; egypt egyptian;
wales welsh; northern_ireland; ireland irish; austria austrian; switzerland swiss; poland polish; czech_republic czech czechia;
slovakia slovak; hungary hungarian; romania romanian; bulgaria bulgarian; serbia serbian; croatia croatian; slovenia slovenian;
bosnia; montenegro; macedonia; albania albanian; kosovo; cyprus cypriot; malta maltese; luxembourg; iceland icelandic; finland finnish;
estonia; latvia; lithuania; moldova; faroe_islands; andorra; gibraltar; san_marino; ukraine ukrainian; belarus; kazakhstan; armenia;
azerbaijan; georgia; israel israeli; iran; iraq; jordan; kuwait; bahrain; qatar; united_arab_emirates uae; oman; lebanon; syria; yemen;
india indian; bangladesh; pakistan; indonesia; malaysia; thailand thai; vietnam; singapore; hong_kong; korea korean; australia
australian; new_zealand; uzbekistan; morocco; algeria; tunisia; libya; sudan; nigeria nigerian; kenya; uganda; tanzania; ethiopia;
zambia; zimbabwe; angola; mozambique; botswana; namibia; rwanda; cameroon; ivory_coast; senegal; mali; togo; benin; burkina_faso;
congo; canada canadian; costa_rica; honduras; guatemala; el_salvador; nicaragua; panama; jamaica; trinidad; dominican_republic;
asia asian afc; africa african caf; south_america conmebol; north_america concacaf"""
_PLACE = {word.replace("_", " "): line.split()[0].replace("_", " ") for line in _PLACES.split(";") for word in line.split()}
_ANY_PLACE = re.compile(rf"\b(?:{'|'.join(sorted(_PLACE, key=len, reverse=True))})\b")
# further names of competitions, where a bookmaker may use one that others have too
_NAMES = {"laliga": "primera division", "laliga2": "segunda, segunda division, laliga hypermotion",
          "argentina": "primera division, liga profesional", "bolivia": "primera division", "paraguay": "primera division",
          "peru": "primera division", "liga_mx": "primera division", "ecuador": "serie a", "brasileirao": "serie a",
          "colombia": "primera a", "psl": "premier division, premier league",
          "saudi": "professional league", "scot_prem": "premier league", "j1": "j league", "mls": "major league soccer",
          "conference": "europa conference league", "ncaab": "ncaa"}
_CUP = frozenset("cup copa coppa coupe pokal taca beker trophy shield friendly friendlies supercup supercopa supercoppa".split())


def _title(text: str) -> tuple[frozenset[str], set[str]]:
    """The words of a competition's name without its country, and the countries it names."""
    text = re.sub(r"\bla ?liga ?", "laliga ", " ".join(re.findall(r"[^\W_]+", N.plain(text).lower())))
    words = [re.sub(r"^(\d+)(?:st|nd|rd|th)$", r"\1", w) for w in _ANY_PLACE.sub(" ", text).split() if w not in ("uefa", "europe")]
    return frozenset({"one": "1", "two": "2"}.get(w, w) for w in words), {_PLACE[x] for x in _ANY_PLACE.findall(text)}


@cache
def _competitions(football: bool) -> dict[str, tuple[str, tuple[frozenset[str], ...]]]:
    """{the app's key: (its country, "" if it has none; its names)}."""
    shown = {k: N.COMPETITIONS[k].split(" - ", 1) for k in N.COMPETITIONS} if football else {k: ["USA", k] for k in ("nba", "ncaab")}
    out = {}
    for key, (place, name) in shown.items():
        names = [name, LEAGUES.get(key, {}).get("label", name), *_NAMES.get(key, name).split(", ")]
        out[key] = _PLACE.get(place.lower(), ""), tuple(dict.fromkeys(filter(None, (_title(n)[0] for n in names))))
    return out


def another_competition(league: str, theirs) -> bool:
    """Whether the bookmaker clearly names another competition than ours (``league``: the app's key for it): one of another country, a
    cup, or another one that the app knows. Names differ too much to ask for the same one, so what is not known is no contradiction."""
    known = _competitions(league not in ("nba", "ncaab"))
    if league not in known or not isinstance(theirs, str):
        return False
    words, places = _title(theirs)
    if places and known[league][0] not in places:
        return True
    fits = {k: max((len(n) for n in names if n <= words), default=0) for k, (place, names) in known.items()
            if not places or place in places}
    best = max(fits.values())
    return fits[league] < best if best else bool(words & _CUP)
