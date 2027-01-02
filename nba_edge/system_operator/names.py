"""Team and league names in a request: "5 Premier League legs", "Everton predictions", "Arsenal vs Chelsea".

The names are the ones the app already holds: the football teams and competitions of ``sportybet_names`` (ESPN's and
SportyBet's writing), the NBA teams, and the teams of the stored matches (``stored_teams``), with short forms worked out
from them ("Newcastle", "Bayern") and a hand-written list of nicknames ("Spurs", "Man U"). Rules only: no AI, no network.

A name is never guessed and never dropped in silence:

  * one that can mean several teams or leagues is asked about ("Spurs"), unless the request says which (the sport, the
    country) or one meaning is by far the usual one ("Premier League" is England's, and the user is told so);
  * a competition the app does not cover ("FA Cup") and a name it does not know ("Zamalek") are named back;
  * other words the operator does not use are listed, so that a misspelt "tommorow" is not lost.

A league is its key in ``LEAGUES``. A team is "league:ESPN's name" ("epl:Everton") or "nba:code" ("nba:LAL"): the league
says which country's Everton it is, and its matches in the UEFA cups count as well (``plays``).
"""

from __future__ import annotations

import difflib
import hashlib
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from nba_edge import sportybet_names as N
from nba_edge.leagues import LEAGUES, SOCCER
from nba_edge.teams import NBA_TEAMS, tricode_for

SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()  # this file as imported (freshness.py)

CUPS = ("ucl", "europa", "conference")
COUNTRY = {k: v.split(" - ")[0] for k, v in N.COMPETITIONS.items()}  # league key -> country, as shown
_BY_COUNTRY: dict[str, tuple[str, ...]] = {}
for _k, _c in COUNTRY.items():  # each country's top division comes first
    if not _c.startswith("International"):
        _BY_COUNTRY[_c] = (*_BY_COUNTRY.get(_c, ()), _k)
_COUNTRY_WORDS = {
    "England": "english",
    "Scotland": "scottish scots",
    "Spain": "spanish",
    "Italy": "italian",
    "Germany": "german",
    "France": "french",
    "Netherlands": "dutch holland",
    "Portugal": "portuguese",
    "Belgium": "belgian",
    "Turkiye": "turkey turkish",
    "Greece": "greek",
    "Denmark": "danish",
    "Norway": "norwegian",
    "Sweden": "swedish",
    "Russia": "russian",
    "Ghana": "ghanaian ghanian",
    "South Africa": "south_african",
    "Saudi Arabia": "saudi",
    "Japan": "japanese",
    "China": "chinese",
    "USA": "american united_states",
    "Brazil": "brazilian",
    "Argentina": "argentinian argentine",
    "Mexico": "mexican",
    "Colombia": "colombian",
    "Chile": "chilean",
    "Peru": "peruvian",
    "Ecuador": "ecuadorian",
    "Paraguay": "paraguayan",
    "Bolivia": "bolivian",
    "Venezuela": "venezuelan",
}
# countries whose leagues the app does not have
_OTHER_COUNTRIES = {
    "Nigeria": "nigerian",
    "Egypt": "egyptian",
    "Kenya": "kenyan",
    "Uganda": "ugandan",
    "Tanzania": "tanzanian",
    "Cameroon": "cameroonian",
    "Ivory Coast": "ivorian",
    "Senegal": "senegalese",
    "Morocco": "moroccan",
    "Algeria": "algerian",
    "Tunisia": "tunisian",
    "Zambia": "zambian",
    "Zimbabwe": "zimbabwean",
    "Ethiopia": "ethiopian",
    "Rwanda": "rwandan",
    "Togo": "togolese",
    "Burkina Faso": "burkinabe",
    "DR Congo": "congolese",
    "Angola": "angolan",
    "Austria": "austrian",
    "Switzerland": "swiss",
    "Poland": "polish",
    "Czech Republic": "czech",
    "Croatia": "croatian",
    "Serbia": "serbian",
    "Romania": "romanian",
    "Hungary": "hungarian",
    "Bulgaria": "bulgarian",
    "Ukraine": "ukrainian",
    "Israel": "israeli",
    "Cyprus": "cypriot",
    "Finland": "finnish",
    "Iceland": "icelandic",
    "Ireland": "irish",
    "Wales": "welsh",
    "Northern Ireland": "northern_irish",
    "Slovakia": "slovak",
    "Slovenia": "slovenian",
    "India": "indian",
    "Australia": "australian",
    "South Korea": "korean",
    "Iran": "iranian",
    "Iraq": "iraqi",
    "Qatar": "qatari",
    "Indonesia": "indonesian",
    "Malaysia": "malaysian",
    "Thailand": "thai",
    "Vietnam": "vietnamese",
    "Uruguay": "uruguayan",
    "Costa Rica": "costa_rican",
    "Canada": "canadian",
}

_LEAGUE_NAMES = {
    "epl": "epl, prem, the prem, bpl, barclays premier league, english top flight",
    "championship": "efl championship, sky bet championship",
    "league_one": "efl league one, league 1",
    "national_league": "vanarama national league, conference national",
    "scot_prem": "spfl, scottish prem",
    "laliga": "la liga, liga, primera division spain",
    "laliga2": "la liga 2, segunda, segunda division, la liga two",
    "serie_a": "calcio",
    "bundesliga": "bundesliga 1",
    "bundesliga2": "bundesliga 2, second bundesliga, 2nd bundesliga, bundesliga two, zweite bundesliga",
    "ligue1": "ligue un",
    "ligue2": "ligue deux",
    "primeira": "primeira, liga portugal, portuguese liga",
    "belgium": "jupiler pro league, jupiler league, belgian league",
    "super_lig": "turkish super league, superlig",
    "greece": "greek super league",
    "ghana": "gpl, ghanaian premier league",
    "psl": "psl, betway premiership, dstv premiership",
    "saudi": "saudi league, saudi professional league, roshn league",
    "j1": "j league, j1",
    "china": "csl",
    "mls": "major league soccer",
    "usl": "usl",
    "brasileirao": "brasileirao, brasileiro, brazil serie a, brazilian serie a",
    "argentina": "argentine primera, liga profesional",
    "liga_mx": "liga mx, ligamx, mexican league",
    "ucl": "champions league, uefa champions league, ucl",
    "europa": "europa league, uefa europa league, uel, europa",
    "conference": "conference league, uefa conference league, europa conference league, uecl",
    "nations": "nations league, uefa nations league",
}
# a league's name that several countries use: every meaning, the usual one first; None means there is no usual one
_SHARED = {
    "premier league": (("epl", "ghana", "russia"), "epl"),
    "championship": (("championship", "scot_champ", "usl"), "championship"),
    "serie a": (("serie_a", "brasileirao"), "serie_a"),
    "bundesliga": (("bundesliga",), "bundesliga"),
    "super league": (("greece", "china"), None),
    "premiership": (("scot_prem", "psl"), None),
    "pro league": (("belgium", "saudi"), None),
    "primera division": (("argentina", "chile", "venezuela"), None),
    "primera": (("argentina", "chile", "venezuela", "paraguay", "bolivia"), None),
    "division profesional": (("paraguay", "bolivia"), None),
    "liga 1": (("peru", "ligue1"), None),
    "superliga": (("denmark",), "denmark"),
    "national league": (("national_league",), "national_league"),
}
_TOP_DIVISION = ("league", "top division", "top flight", "first division", "top league")  # after a country's name
_BIG_FIVE = ("epl", "laliga", "serie_a", "bundesliga", "ligue1")
# competitions people ask for that the app does not cover
_NOT_COVERED = {
    "FA Cup": "fa cup, emirates fa cup",
    "Carabao Cup": "carabao cup, efl cup, league cup, carabao",
    "Community Shield": "community shield",
    "League Two": "league two, efl league two",
    "Copa del Rey": "copa del rey, copa rey",
    "Coppa Italia": "coppa italia",
    "DFB Pokal": "dfb pokal, dfb cup, german cup, pokal",
    "Coupe de France": "coupe de france, french cup",
    "Scottish Cup": "scottish cup",
    "World Cup": "world cup, fifa world cup, world cup qualifiers, world cup qualifying",
    "Club World Cup": "club world cup",
    "Africa Cup of Nations": "afcon, africa cup of nations, african cup of nations, nations cup",
    "Euros": "euros, euro qualifiers, european championship",
    "Copa America": "copa america",
    "Supercopa": "supercopa, super cup",
    "Copa Libertadores": "copa libertadores, libertadores",
    "Copa Sudamericana": "copa sudamericana, sudamericana",
    "CAF Champions League": "caf champions league, african champions league, caf cl",
    "CAF Confederation Cup": "caf confederation cup, confederation cup",
    "AFC Champions League": "afc champions league, asian champions league",
    "MTN FA Cup": "mtn fa cup, ghana fa cup",
    "Nigeria's NPFL": "npfl",
    "Ekstraklasa": "ekstraklasa",
    "Women's football": "womens, women, wsl, womens super league, nwsl",
    "Club friendlies": "friendlies, friendly, club friendlies",
}

# nicknames and short forms that the team's own names do not give; one written for several teams is asked about
_TEAM_NAMES = {
    "epl:Manchester United": "man united, man u, manu, man utd, mufc, red devils, manchester utd",
    "epl:Manchester City": "man city, mancity, mcfc, man c",
    "epl:Tottenham Hotspur": "spurs, thfc",
    "epl:Arsenal": "gunners, afc arsenal",
    "epl:Nottingham Forest": "forest, notts forest, nottm forest, nottingham",
    "epl:Aston Villa": "villa",
    "epl:Crystal Palace": "palace",
    "epl:Newcastle United": "nufc, magpies",
    "epl:Liverpool": "lfc",
    "epl:Chelsea": "cfc",
    "epl:Brighton & Hove Albion": "brighton and hove",
    "championship:West Ham United": "westham, hammers",
    "championship:West Bromwich Albion": "west brom, wba",
    "championship:Queens Park Rangers": "queens park rangers",
    "championship:Wolverhampton Wanderers": "wolverhampton",
    "championship:Sheffield United": "sheff utd, sheff united, sheffield utd",
    "league_one:Sheffield Wednesday": "sheff wed, sheff wednesday",
    "league_one:Milton Keynes Dons": "mk dons",
    "laliga:Real Madrid": "madrid, los blancos, rma",
    "laliga:Barcelona": "barca, fcb barcelona, blaugrana",
    "laliga:Atletico Madrid": "madrid, atletico, atleti",
    "laliga:Athletic Club": "bilbao, athletic club bilbao",
    "laliga:Real Betis": "betis",
    "laliga:Celta Vigo": "celta",
    "laliga:Rayo Vallecano": "rayo",
    "laliga:Real Sociedad": "sociedad",
    "laliga:Deportivo": "deportivo la coruna, la coruna",
    "serie_a:AC Milan": "milan",
    "serie_a:Internazionale": "inter milan, internazionale milano",
    "serie_a:Juventus": "juve",
    "serie_a:Napoli": "naples",
    "bundesliga:Bayern Munich": "bayern, bayern munchen, fc bayern",
    "bundesliga:Borussia Dortmund": "dortmund, bvb",
    "bundesliga:Bayer Leverkusen": "leverkusen",
    "bundesliga:RB Leipzig": "leipzig",
    "bundesliga:Borussia Monchengladbach": "gladbach, monchengladbach, m gladbach",
    "bundesliga:Eintracht Frankfurt": "frankfurt",
    "bundesliga:Werder Bremen": "bremen, werder",
    "bundesliga:Mainz": "mainz 05",
    "bundesliga:Schalke 04": "schalke 04",
    "bundesliga:Hamburg SV": "hamburg, hsv",
    "bundesliga2:Hannover 96": "hannover, hanover",
    "bundesliga2:Hertha Berlin": "hertha",
    "ligue1:Paris Saint-Germain": "psg, paris sg, paris st germain, paris",
    "ligue1:Paris FC": "paris",
    "ligue1:Marseille": "olympique marseille, om",
    "ligue1:Lyon": "olympique lyonnais, ol",
    "ligue1:Lille": "losc",
    "ligue2:Saint-Etienne": "st etienne",
    "eredivisie:PSV Eindhoven": "psv, eindhoven",
    "eredivisie:AZ Alkmaar": "az",
    "primeira:Sporting CP": "sporting lisbon",
    "primeira:FC Porto": "porto",
    "belgium:Club Brugge": "brugge, club bruges, bruges",
    "belgium:KAA Gent": "gent, ghent",
    "super_lig:Galatasaray": "gala",
    "super_lig:Fenerbahce": "fener",
    "super_lig:Istanbul Basaksehir": "basaksehir",
    "scot_prem:Heart of Midlothian": "hearts",
    "scot_prem:Hibernian": "hibs",
    "ghana:Asante Kotoko": "kotoko, kumasi asante kotoko, porcupine warriors",
    "ghana:Hearts of Oak": "accra hearts, accra hearts of oak, phobia",
    "ghana:Bibiani Gold Stars": "gold stars",
    "ghana:Medeama": "medeama sc",
    "psl:Kaizer Chiefs": "chiefs, amakhosi",
    "psl:Orlando Pirates": "pirates, buccaneers, orlando",
    "psl:Mamelodi Sundowns": "sundowns, mamelodi",
    "saudi:Al Hilal": "hilal",
    "saudi:Al Nassr": "nassr, al nasr",
    "saudi:Al Ittihad": "ittihad",
    "mls:Inter Miami CF": "miami",
    "mls:Orlando City SC": "orlando",
    "mls:New York City FC": "nycfc, new york",
    "mls:Red Bull New York": "ny red bulls, new york",
    "mls:LA Galaxy": "galaxy, los angeles",
    "mls:LAFC": "los angeles",
    "brasileirao:Flamengo": "mengao",
    "argentina:Boca Juniors": "boca",
    "argentina:River Plate": "river",
    "bolivia:The Strongest": "strongest la paz, strongest bolivia",
    "nba:GSW": "golden state, dubs, gs warriors",
    "nba:CLE": "cavs",
    "nba:DAL": "mavs",
    "nba:MIN": "twolves, wolves",
    "nba:PHI": "sixers, 76ers, philly",
    "nba:POR": "blazers, trail blazers, trailblazers",
    "nba:OKC": "okc",
    "nba:NOP": "pels, new orleans",
    "nba:MEM": "grizz",
    "nba:LAC": "la clippers, clips, los angeles",
    "nba:LAL": "la lakers, los angeles",
    "nba:SAS": "spurs",
    "nba:MIL": "",
    "nba:BKN": "new york, brooklyn",
    "nba:NYK": "new york, ny knicks",
    "nba:MIA": "miami",
    "nba:ORL": "orlando",
}

# parts of a club's name that say what it is, not which one: left off for the short form, never a name of their own
_TAGS = frozenset(
    """fc afc cf sc ac as cd ca ud rc rcd rcs sv vfb vfl tsg spvgg fk bk if ff il ik kf ks nk sk rsc krc kv kvc kaa
    club cp us usl ss fco ec cr se cs csd ldu fbc cyc sd ae ad cdt pae apo pot gnk hnk pfc kks scu aj de da do del of the""".split()
)
_SUFFIXES = frozenset(
    """united city town rovers wanderers athletic county albion hotspur argyle utd harriers moors
    istanbul thessaloniki enschede lisbon madeira gigantes""".split()
)
_NOT_ALONE = frozenset(
    """real united city town sporting union racing deportivo atletico athletic nacional independiente
    inter internacional nations vision start strongest dynamo dinamo spartak lokomotiv universidad universitario
    santa san st royal standard borussia eintracht fortuna young dreams heart holy golden gold north south east west new
    forest villa palace river gent central juniors club olympique stade sport boys republic san antonio al la el los las
    le de red bull bulls academia libertad estudiantes gimnasia white green black crystal saint preston end alianza
    cruz azul unidos""".split()
)
_NEVER = frozenset({"nations", "start"})  # Ghana's Nations FC and Norway's IK Start need more than that
# real names that are also ordinary words ("5 nice legs"): a name only when written with a capital inside a sentence
_WEAK = frozenset(
    {
        "nice",
        "lens",
        "reading",
        "derby",
        "sporting",
        "racing",
        "america",
        "blooming",
        "aurora",
        "forest",
        "palace",
        "villa",
        "river",
        "liga",
        "women",
        "friendly",
        "om",
        "ol",
        "az",
        "gala",
        "phobia",
        "clips",
        "galaxy",
        "europa",
        "always ready",
    }
)

# words of ordinary requests, those the parser reads included. A word that is neither here nor a name is reported
_VOCAB = frozenset(
    """a about above acca accas accra accumulator accumulators across after again against ahead all almost
    along already also am american an and another any anybody anyone anything apart app april are around as ask asked at august
    available average avoid away back balanced banker bankers basketball be because been before being below best bet bets
    better between big bigger biggest boss both brief briefing bro brother btts build bundle but by can certain chale
    chance chances charley cheap check choose clear close clubs code college combination combine combined coming
    competition competitions confidence confident considering contain containing cool correct could count create current
    currently daily data date dates day days dc dear december decent decimal deliver detail details did different
    dis display dnb do does doing don done double doubles draw draws duplicate during each earlier early easy either else
    engine enough equal especially evening event events ever every everyone everything evens except exclude excluded
    excluding existing expected fancy favorite favorites favourite favourites february few fh fifteen fifty filter filters find fine
    first five fixture fixtures fold folds following football for form forward four free friday from ft full fulltime
    game games generate get getting ghana give given giving go goal goals going gonna good got great greater group grab guys
    had half halftime handful happening has have having he hello help her here hey hi high higher highest him his hit home
    honest hope hot hour hours how however ht i id idea ideas if ignore ignoring im important in include included includes
    including individual info information insight instead interesting into involve involved involving is it its january
    july june just keep kick kickoff kickoffs kicks kindly know largest last late later latest least leave leaving leg
    legs less let lets like likelihood likely limit limits line lines list listed little ll long longer look looking looks
    lot lots low lower lowest made make makes making many march market markets match matches matchup matchups matter max
    maximum may maybe me mean midnight might min mind mine minimum minus minutes missing mix mixed model models moderate moment
    monday money moneyline moneylines month months more morning most much multi multiple multiples must my name named need
    needed needs never new newest next night nice nine no non none noon normal not nothing november now number numbers o october
    odd odds of off offer oh ok okay old older on once one ones only open opponent opposite or order other others ou our out
    outcome outright over overall overs own paid parlay parlays part particular pay paying pays people per percent
    percentage perfect perhaps period pick picked picks place play played player players playing plays please pls plus plz points
    popular possible predict predicted prediction predictions prefer preferably previous price priced prices probabilities
    probability probable probably profitable proper provide put qualifying question quick quickly raw ready real really
    reasonable recent recently recommend recommendation recommendations record reference regarding regardless related reliable remaining
    remove request requested result results return returns rid right risk risky round run s safe safer safest same saturday
    saved say schedule scheduled score scores scoring season second see select selected selection selections send september
    seven share she short should show showing shows side sides simple since single singles sir six skip skipping slip slips
    small smallest so soccer some someone something soon sorry specific sport sports sportybet stake start starting starts
    stats still store stored straight strong stronger strongest stuff such suggest suggestion suggestions suggested sunday
    super sure sweet system t table take tell ten than thank thanks that the their them then there these they
    thing things think third this those three threefold through thursday til till time times tip tips to today todays together
    tomorrow tomorrows tonight tonights too top total totals trusted try tuesday twelve twenty two u ultra under unders
    underdog underdogs until up upcoming update updated upon us use useful user using usual utc v valid value various ve very
    via view vs wai walk wan wanna want wanted wants was watch way we wednesday week weekend weekly weeks well were what
    whatever whats when where whether which while who whole why will win winner winners winning wins wish with within without
    won wondering worth would wrong x yes yesterday yet you your yours zero 1x x2 1x2 12
    even odd africa vip premium guaranteed genuine expert computer smart sharp profit matchday christmas xmas boxing eve year years fair
    add adding added change changed changing cancel cancelled swap split set read live used using use example cash cashout
    sat sun mon tue tues wed thu thur thurs fri jan feb mar apr jun jul aug sept sep oct nov dec active status stale source sources
    accuracy accurate actually rate rates hit strike success track good often reliable performance perform performed performing far
    settled came come lost lose losing pending stated all_time page pages section sections tab show explain covers cover covered
    ways twice eight eleven thirteen fourteen sixteen seventeen eighteen nineteen eighty ninety seventy sixty forty thirty
    asap both_teams score_first teams team league leagues cup country countries division nba ncaa ncaab nfl nhl mlb hockey tennis baseball
    cbb cricket rugby volleyball corner corners card cards booking bookings handicap handicaps asian european spread spreads halves quarter
    exact scorer scorers goalscorer goalscorers anytime clean sheet sheets nil multigoal multigoals target shot shots offside offsides
    prop props assists rebounds pointers
    quarters overtime extra penalties penalty yellow lineup lineups injury injuries news starters accrual unders ods
    repeated repeat clear cleared clearing delete deleted deleting removed removing erased phone rid trashed binned lost gone wiped missing
    old save saving somewhere abeg nor abi charlie boss chief pal mate dude folks dear quickly solid juicy fire random fresh fold
    wager wagers betslip betslips ticket tickets builder build-up lab operator edge ai""".split()
)
_COUNT_NOUN = r"(?:predictions?|selections?|legs?|picks?|games?|match(?:es|up)?|fixtures?|tips?|bets?|accumulators?|accas?|slips?|parlays?)"
_LEAD_IN = r"(?:from|in|for|on|of|with|involving|featuring|about|including|include|only|just|vs?|versus|against|by)"
_JOIN = r"(?:and|or|plus|&|/|\+|with|nor)"
_VERSUS = r"(?:vs?\.?|versus|against|@|x|-|\u2013)"
_LEFT_OUT = (
    r"\b(?:excluding|exclude|except(?:\s+for)?|without|skip(?:ping)?|avoid|ignor(?:e|ing)|minus|not|no|don'?t\s+want|"
    r"nothing|other\s+than|apart\s+from|leave\s+out|leaving\s+out|remove)\s+(?:(?:any(?:thing)?|more|the|from|in|with|"
    r"involving|of|all|include|including|picks?|legs?|games?|matches|teams?|for)\s+){0,3}$"
)

# "take the Lakers out", "the Lakers game was postponed"
_LEFT_OUT_AFTER = r"\s+(?:(?:games?|match(?:es)?)\s+)?(?:out\b|(?P<off>(?:was|is|are|were|got|has\s+been)\s+(?:cancell?ed|postponed|off|called\s+off|abandoned))\b)"


def words(s) -> tuple[str, ...]:
    """The words of a name, lower case, without accents: "Queen's Park" -> ("queen", "s", "park")."""
    return tuple(re.findall(r"[a-z0-9]+", N.plain(str(s)).lower()))


# ---------------------------------------------------------------- teams and leagues
def split_team(team: str) -> tuple[str, str]:
    league, _, name = team.partition(":")
    return league, name


def sport_of(name: str) -> str:
    """The pool sport of a team ("nba:LAL" -> "NBA") or a league key."""
    return "NBA" if name.partition(":")[0] == "nba" else "Soccer"


def valid_team(team) -> bool:
    if not isinstance(team, str) or not 4 < len(team) <= 90:
        return False
    league, name = split_team(team)
    return name in NBA_TEAMS if league == "nba" else league in SOCCER and bool(name.strip())


def league_label(league: str) -> str:
    return N.competition(league)


def team_label(team: str) -> str:
    """The team as SportyBet writes it, with its country or the NBA: "Everton (England)"."""
    league, name = split_team(team)
    if league == "nba":
        return f"{NBA_TEAMS.get(name, name)} (NBA)"
    where = COUNTRY.get(league, "")
    return N.team(league, name) + (f" ({where})" if where and not where.startswith("International") else "")


def short(team: str) -> str:
    """``team_label`` without the country."""
    league, name = split_team(team)
    return NBA_TEAMS.get(name, name) if league == "nba" else N.team(league, name)


def _row_teams(row) -> tuple[str, tuple[str, ...]]:
    """A pool row's league key and its two teams as stored (NBA teams as codes), home team first for football."""
    league = str(row.get("match_key") or row.get("key") or "").partition(":")[0]
    label = str(row.get("match") or "")
    if league == "nba":
        return league, tuple(tricode_for(x) or x for x in reversed(label.split(" @ ")))
    return league, tuple(re.split(r" vs? ", label, maxsplit=1))


def plays(team: str, row) -> bool:
    """Whether a pool row is a match of ``team``: the same name in a league of the same country, or in a UEFA cup."""
    home, name = split_team(team)
    league, teams = _row_teams(row)
    if home == "nba" or league == "nba":
        return home == league and name in teams
    if words(name) not in {words(x) for x in teams}:
        return False
    return COUNTRY.get(home) == COUNTRY.get(league) or (league in CUPS and home in (*N._EUROPE, *CUPS))


def side_team(row) -> str | None:
    """The team that a match-winner row picks (as stored, NBA as its code), or None for another market."""
    teams = _row_teams(row)[1]
    if row.get("side") not in ("home", "away") or len(teams) != 2:
        return None
    return teams[0] if row["side"] == "home" else teams[1]


def stored_teams(db_path: Path | None = None) -> tuple[tuple[str, str], ...]:
    """(league, ESPN's name) of every team in the app's stored football matches, the latest seen first. Read-only; empty
    when the matches cannot be read (the names written down in the app are used then)."""
    from nba_edge.db import read_sql

    try:
        df = read_sql(
            f"SELECT league, home_name AS name, MAX(game_date) AS d FROM league_games WHERE league IN "
            f"({','.join('?' * len(SOCCER))}) AND home_name IS NOT NULL GROUP BY league, home_name "
            "ORDER BY d DESC, league, name",
            tuple(SOCCER),
            path=db_path,
        )
    except Exception:  # noqa: BLE001 - names are looked up in the written lists instead
        return ()
    return tuple(zip(df["league"].astype(str), df["name"].astype(str), strict=True))


@dataclass(frozen=True)
class Catalog:
    teams: dict  # words -> {team: level}; the highest level counts
    leagues: dict  # words -> (options, usual): each option a tuple of league keys
    countries: dict  # words -> country
    other: dict  # words -> the name of a competition or country that is not covered
    national: dict  # country words -> "nations:Spain"
    longest: int
    spellings: tuple[str, ...]  # for "Did you mean ...?"
    near: tuple = ()  # rows of a list being changed: of several teams with one name, the one that is in it is meant


def _short_forms(name: str) -> list[tuple[tuple[str, ...], int]]:
    """[(words, level)] for a club's name: whole 3, without "FC" and the like 2, without "United" and the like 1."""
    bare = re.sub(r"\s*\([^)]*\)", "", name)
    out = [(words(name), 3), (words(name.replace("'", "").replace(".", "")), 3), (words(bare), 2)]
    if "&" in name:
        out.append((words(name.replace("&", "and")), 3))
    w = words(bare)
    while len(w) > 1 and (w[0] in _TAGS or w[0].isdigit()):
        w = w[1:]
    while len(w) > 1 and (w[-1] in _TAGS or w[-1].isdigit()):
        w = w[:-1]
    out.append((w, 2))
    cut = w
    while len(cut) > 1 and cut[-1] in _SUFFIXES:
        cut = cut[:-1]
    out.append((cut, 1))
    return [
        (x, lv)
        for x, lv in out
        if x
        and (lv == 3 or len(" ".join(x)) > 2)
        and not (len(x) == 1 and (x[0] in _TAGS or x[0].isdigit() or x[0] in (_NOT_ALONE if lv < 3 else _NEVER)))
    ]


@lru_cache(maxsize=8)
def catalog(stored: tuple[tuple[str, str], ...] = ()) -> Catalog:
    """Every name the operator knows; ``stored`` adds the teams of the stored matches (``stored_teams``)."""
    teams: dict[tuple[str, ...], dict[str, int]] = {}

    def add(w: tuple[str, ...], team: str, level: int) -> None:
        # words of any request ("odds", "the strongest") are never a team, unless a capital can tell them apart
        if w and w != ("man",) and (" ".join(w) in _WEAK or not all(x in _VOCAB or len(x) < 2 for x in w)):
            at = teams.setdefault(w, {})
            at[team] = max(level, at.get(team, 0))

    known: dict[tuple[str, tuple[str, ...]], str] = {}  # (country, words of ESPN's name) -> team
    for lg in SOCCER:
        if lg in CUPS or lg not in N.COMPETITIONS:
            continue
        for espn, sporty in dict.fromkeys(N._teams(lg).values()):
            team = f"{lg}:{espn}"
            known[COUNTRY[lg], words(espn)] = team
            for w, lv in _short_forms(espn):
                add(w, team, lv + (lv == 3))  # ESPN's whole name before SportyBet's: "Everton" is England's
            for w, lv in _short_forms(sporty):
                add(w, team, lv)
    europe = {w: t for (c, w), t in known.items() if c in {COUNTRY[x] for x in N._EUROPE}}
    for w, (espn, sporty) in {words(e): (e, s) for e, s in N._teams("cups").values()}.items():
        if w not in europe:
            europe[w] = team = f"ucl:{espn}"
            for x in (espn, sporty):
                for f, lv in _short_forms(x):
                    add(f, team, lv)
    national = {}
    for lg, name in stored:
        w = words(name)
        if lg == "nations":
            national.setdefault(w, f"nations:{name}")
        elif lg in CUPS:
            if w not in europe:
                europe[w] = team = f"{lg}:{name}"
                for f, lv in _short_forms(name):
                    add(f, team, lv)
        elif (COUNTRY.get(lg), w) not in known:
            known[COUNTRY.get(lg), w] = team = f"{lg}:{name}"
            for f, lv in _short_forms(name):
                add(f, team, lv - 1)  # an earlier season's team gives way to a current one
    for code, name in NBA_TEAMS.items():
        w = words(name)
        add(w, f"nba:{code}", 4)
        add(w[-1:], f"nba:{code}", 3)
        add(w[:-1], f"nba:{code}", 1)
    for team, names in _TEAM_NAMES.items():
        for x in filter(None, map(str.strip, names.split(","))):
            add(words(x), team, 3)

    leagues: dict[tuple[str, ...], tuple[tuple[tuple[str, ...], ...], tuple[str, ...] | None]] = {}
    for lg, title in N.COMPETITIONS.items():
        own = [title, title.split(" - ")[1], LEAGUES[lg]["label"], *_LEAGUE_NAMES.get(lg, "").split(",")]
        for x in filter(None, map(words, own)):
            leagues[x] = (((lg,),), (lg,))
    for lg, names in _LEAGUE_NAMES.items():  # what people write wins over another league's label
        for x in filter(None, map(words, names.split(","))):
            leagues[x] = (((lg,),), (lg,))
    for name, (keys, usual) in _SHARED.items():
        leagues[words(name)] = (tuple((k,) for k in keys), (usual,) if usual else None)
    for x in ("top 5 leagues", "top five leagues", "big five leagues", "big 5 leagues", "top 5 european leagues"):
        leagues[words(x)] = ((_BIG_FIVE,), _BIG_FIVE)
    countries = {
        tuple(x.split("_")): c
        for c, extra in _COUNTRY_WORDS.items()
        for x in (c.lower().replace(" ", "_"), *extra.split())
    }
    other = {words(x): name for name, xs in _NOT_COVERED.items() for x in xs.split(",")}
    other |= {
        tuple(x.split("_")): c
        for c, extra in _OTHER_COUNTRIES.items()
        for x in (c.lower().replace(" ", "_"), *extra.split())
    }
    longest = max(map(len, (*teams, *leagues, *countries, *other)))
    spellings = tuple(sorted({" ".join(w) for w in (*teams, *leagues, *countries) if len(" ".join(w)) > 3}))
    return Catalog(teams, leagues, countries, other, national, longest, spellings)


# ---------------------------------------------------------------- reading a request
@dataclass
class Mention:
    start: int
    end: int
    text: str
    kind: str  # league | country | team | other
    options: tuple = ()  # league: tuples of league keys; team: teams
    usual: tuple | None = None  # the option meant when nothing else decides (leagues)
    country: str | None = None
    left_out: bool = False  # "except Arsenal"
    generic: bool = False  # a league's name that several countries use


@dataclass
class Found:
    leagues: list[str] = field(default_factory=list)
    teams: list[str] = field(default_factory=list)
    matches: list[tuple[str, str]] = field(default_factory=list)
    not_leagues: list[str] = field(default_factory=list)
    not_teams: list[str] = field(default_factory=list)
    mentions: list[Mention] = field(default_factory=list)  # what was read, in the order written
    spans: list[tuple[int, int]] = field(default_factory=list)  # the parts of the text that were used
    asks: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def sports(self) -> set[str]:
        return {sport_of(x) for x in (*self.leagues, *self.teams, *(t for m in self.matches for t in m))}

    @property
    def any(self) -> bool:
        return bool(self.leagues or self.teams or self.matches)

    def key(self, m: Mention) -> str | None:
        """The group of a mention for "3 Premier League and 2 La Liga": "league:epl", "team:epl:Everton"."""
        if m.left_out or m.kind == "other" or len(m.options) != 1:
            return None
        return "team:" + m.options[0] if m.kind == "team" else "league:" + "+".join(m.options[0])

    def said(self) -> str:
        return ", ".join(f"'{m.text}'" for m in self.mentions)


# the words a misspelling of which would change what is shown
_KEY_WORDS = ("tomorrow", "tonight", "today", "football", "basketball", "soccer", "accumulator", "without", "excluding")


def _listed(xs: Iterable[str], last: str = "or") -> str:
    xs = list(xs)
    return xs[0] if len(xs) == 1 else f"{', '.join(xs[:-1])} {last} {xs[-1]}"


class _Reader:
    def __init__(self, text: str, cased: str | None, cat: Catalog, sports: set[str]):
        self.s, self.cat, self.sports = text, cat, sports
        self.cased = cased if cased is not None and len(cased) == len(text) else None
        self.commas = (self.cased or text).lower()           # as ``text``, with the commas that it no longer has
        self.commas = self.commas if len(self.commas) == len(text) else text
        self.tokens = [(m.start(), m.end(), N.plain(m.group(0)).lower()) for m in re.finditer(r"\w+", text)]
        letters = [w for w in re.findall(r"[^\W\d_]+", self.cased or "") if len(w) > 1]
        # capitals say something only when not every word has one
        self.capitals = bool(letters) and sum(w[0].isupper() for w in letters[1:]) <= max(1, 0.6 * len(letters))

    def capital(self, i: int) -> bool:
        a = self.tokens[i][0]
        return (
            bool(self.cased)
            and self.capitals
            and i > 0
            and self.cased[a].isupper()
            and not re.search(r"[.!?]\s*$", self.cased[:a])
        )

    def gap(self, a: int, b: int) -> str:
        return self.commas[a:b].strip()

    # ---- known names
    def names(self) -> list[Mention]:
        out, i = [], 0
        while i < len(self.tokens):
            for n in range(min(self.cat.longest, len(self.tokens) - i), 0, -1):
                m = self._at(i, n)
                if m is not None:
                    out.append(m)
                    i += n
                    if (
                        i < len(self.tokens)
                        and self.tokens[i][2] == "s"
                        and self.gap(m.end, self.tokens[i][0]) in ("'", "\u2019")
                    ):
                        m.end = self.tokens[i][1]  # "Everton's"
                        i += 1
                    break
            else:
                i += 1
        return self._joined(out)

    def _at(self, i: int, n: int) -> Mention | None:
        toks = self.tokens[i : i + n]
        w = tuple(t[2] for t in toks)
        a, b = toks[0][0], toks[-1][1]
        if n > 1 and any(
            not re.fullmatch(r"[\s.'\u2019&/\-]*", self.commas[x[1] : y[0]]) for x, y in zip(toks, toks[1:], strict=False)
        ):
            return None
        said = " ".join((self.cased or self.s)[a:b].split())
        after = self.s[b:]
        if " ".join(w) in _WEAK and not (self.capital(i) and re.search(r"[a-z]", w[0])):
            return None
        # "Bundesliga 2 legs": the number belongs to the legs when the request has no other
        if (
            n > 1
            and w[-1].isdigit()
            and re.match(rf"\s*-?\s*{_COUNT_NOUN}\b", after)
            and not re.search(r"\d", self.s[:a] + after)
            and w[:-1] in self.cat.leagues
        ):
            return None
        if w == ("2", "bundesliga") and "." not in self.s[a:b]:
            return None  # "2 Bundesliga legs" are two legs
        if w in self.cat.other:
            return Mention(
                a,
                b,
                self.cat.other[w],
                "other",
                country=self.cat.other[w] if self.cat.other[w] in _OTHER_COUNTRIES else None,
            )
        if w in self.cat.leagues:
            options, usual = self.cat.leagues[w]
            return Mention(a, b, said, "league", options, usual, generic=" ".join(w) in _SHARED)
        if w in self.cat.countries:
            if re.match(r"\s+(?:time|football\b)" if w == ("american",) else r"\s+time\b", after):
                return None  # "today Ghana time", "American football"
            c = self.cat.countries[w]
            return Mention(a, b, said, "country", (_BY_COUNTRY[c],), _BY_COUNTRY[c], country=c)
        if w in self.cat.teams:
            top = max(self.cat.teams[w].values())
            return Mention(a, b, said, "team", tuple(t for t, lv in self.cat.teams[w].items() if lv == top))
        if (
            n == 1
            and self.cased
            and self.capitals
            and len(w[0]) == 3
            and w[0].upper() in NBA_TEAMS
            and self.cased[a:b].isupper()
            and w[0] != "min"
        ):
            return Mention(a, b, said, "team", (f"nba:{w[0].upper()}",))
        return None

    def _joined(self, ms: list[Mention]) -> list[Mention]:
        """ "Ghana's Premier League", "Premier League of Ghana", "Spanish league", "Santos (Brazil)": one name each."""
        out: list[Mention] = []
        for m in ms:
            prev = out[-1] if out else None
            between = self.gap(prev.end, m.start) if prev else "x"
            near = re.fullmatch(r"(?:(?:of|in|from|the|'s|\u2019s|\(|-)\s*){0,2}", between) is not None
            one = self._merge(prev, m) if prev and near else None
            if one is not None:
                out[-1] = one
            else:
                out.append(m)
        for m in out:
            if m.kind == "country" or (m.kind == "other" and m.country):
                more = re.match(
                    rf"\s+(?P<top>{'|'.join(_TOP_DIVISION)})\b|\s+(?:football|soccer|leagues|teams|clubs|divisions)\b",
                    self.s[m.end :],
                )
                if more:
                    m.end += more.end()
                    m.text = " ".join((self.cased or self.s)[m.start : m.end].split())
                    if more.group("top") and m.kind == "country":
                        m.options = (m.options[0][:1],)  # "Spanish league": the top division
                    if m.kind == "other":
                        m.text = self.cat.other.get(words(m.country), m.country)
            elif m.kind in ("team", "league"):
                more = re.match(r"\s+(?:fc|afc|cf|sc|football\s+club)\b", self.s[m.end :]) if m.kind == "team" else None
                m.end += more.end() if more else 0
        return out

    def _merge(self, a: Mention, b: Mention) -> Mention | None:
        text = " ".join((self.cased or self.s)[a.start : b.end].split())
        for c, x in ((a, b), (b, a)):
            if x.kind == "league" and x.generic and c.kind == "other" and c.country:
                return Mention(a.start, b.end, f"{c.country}'s leagues", "other", country=c.country)
            if c.kind != "country":
                continue
            if x.kind == "league":
                keep = tuple(o for o in x.options if set(o) <= set(_BY_COUNTRY[c.country]))
                if keep:
                    return Mention(a.start, b.end, text, "league", keep, keep[0])
                if x.generic:  # "Spanish Premier League": the country's top division
                    top = (_BY_COUNTRY[c.country][:1],)
                    return Mention(a.start, b.end, text, "league", top, top[0])
            if x.kind == "team" and len(x.options) > 1 or (x.kind == "team" and x is a):
                words_ = tuple(t[2] for t in self.tokens if x.start <= t[0] < x.end)
                all_ = self.cat.teams.get(words_, dict.fromkeys(x.options, 1))
                keep = {t: lv for t, lv in all_.items() if COUNTRY.get(split_team(t)[0]) == c.country}
                if keep:
                    top = max(keep.values())
                    return Mention(a.start, b.end, text, "team", tuple(t for t, lv in keep.items() if lv == top))
        return None

    # ---- words that are neither a name nor part of an ordinary request
    def unknown(self, ms: list[Mention]) -> list[tuple[int, int, bool]]:
        """[(start, end, as a name)]: runs of words that nothing here reads. "As a name" is where a team or league would
        stand: before "legs" and the like, after "from", "for" or "vs", or with a capital. Others are listed only where
        they open the request before a number ("zamalek 5 legs") or look like a misspelt name or key word: verbs and side
        remarks are none of the user's concern."""
        used = [(m.start, m.end) for m in ms]
        runs: list[list[int]] = []
        for i, (a, b, w) in enumerate(self.tokens):
            if w in _VOCAB or re.search(r"\d", w) or len(w) < 2 or any(x <= a < y for x, y in used):
                continue
            if runs and runs[-1][1] == i - 1 and not re.search(r"[^\s.'\u2019&\-]", self.commas[self.tokens[i - 1][1] : a]):
                runs[-1][1] = i
            else:
                runs.append([i, i])
        out = []
        for i, j in runs:
            a, b = self.tokens[i][0], self.tokens[j][1]
            as_name = (
                any(self.capital(k) for k in range(i, j + 1))
                or re.match(rf"\s*-?\s*(?:{_COUNT_NOUN}|leagues?|cup|division|vs?|versus|fc|united|city)\b", self.s[b:])
                is not None
                or re.search(rf"\b{_LEAD_IN}\s+(?:the\s+)?$", self.s[:a]) is not None
                or any(m.end <= a and re.fullmatch(_JOIN, self.gap(m.end, a)) for m in ms)
            )
            if re.search(r"\b(?:code|id|called|named)\s*[:#]?\s*$", self.s[:a]):
                continue  # a saved slip's own code or name
            word = " ".join(t[2] for t in self.tokens[i : j + 1])
            if (
                as_name
                or (not self.s[:a].strip() and re.match(r"\s+\d", self.s[b:]))
                or len(word) > 4
                and (
                    difflib.get_close_matches(word, _KEY_WORDS, 1, 0.8)
                    or difflib.get_close_matches(word, self.cat.spellings, 1, 0.88)
                )
            ):
                out.append((a, b, as_name))
        return out


def suggest(text: str, cat: Catalog | None = None) -> str:
    """ "Did you mean Everton?" for a misspelt name or word, or an empty text."""
    cat = cat or catalog()
    w = " ".join(words(text))
    if len(w) < 4:
        return ""
    near = difflib.get_close_matches(w, _KEY_WORDS, 1, 0.8) or difflib.get_close_matches(w, cat.spellings, 1, 0.8)
    if not near:
        return ""
    x = tuple(near[0].split())
    if x in cat.teams:
        top = max(cat.teams[x].values())
        said = _listed([team_label(t) for t, lv in cat.teams[x].items() if lv == top][:3])
    elif x in cat.leagues:
        said = _listed([league_label(o[0]) for o in cat.leagues[x][0]][:3])
    else:
        said = f"'{near[0]}'"
    return f" Did you mean {said}?"


COVERS = f"It has {len(SOCCER)} football competitions and the NBA."


def read(text: str, cased: str | None = None, sports: Iterable[str] = (), cat: Catalog | None = None) -> Found:
    """The teams and leagues of a request (``text`` in lower case, ``cased`` the same text as written). ``sports`` are the
    sports it names itself: they decide between the Spurs of London and of San Antonio."""
    cat = cat or catalog()
    r = _Reader(text, cased, cat, set(sports))
    ms = r.names()
    found = Found(mentions=ms)
    unknown = r.unknown(ms)
    for a, b, as_name in list(unknown):  # "Chicago Bears", "Arsenal Tula": not the team whose name it begins with
        near = [m for m in ms if m.kind == "team" and m.end <= a and not r.gap(m.end, a)] if as_name else []
        if near:
            i = unknown.index((a, b, as_name))
            unknown[i] = (near[-1].start, b, True)
            ms.remove(near[-1])
    for a, b, _as_name in list(unknown):  # "Kazakh Premier League": not England's
        m = next((m for m in ms if m.start >= b and not r.gap(b, m.start) and m.kind == "league" and m.generic), None)
        if m is not None:
            m.kind, m.start, m.text = "other", a, " ".join((r.cased or text)[a : m.end].split())
            unknown.remove((a, b, _as_name))
    _nations(r, ms, cat)
    for m in ms if cat.near else ():
        if m.kind == "team" and len(m.options) > 1:
            m.options = tuple(t for t in m.options if any(plays(t, row) for row in cat.near)) or m.options
    left = False
    for i, m in enumerate(ms):
        lead = re.search(_LEFT_OUT, text[: m.start])
        # "without Arsenal, Everton and Leeds", "without Arsenal vs Everton"
        joined = i > 0 and re.fullmatch(rf"[,\s]*(?:{_JOIN}|{_VERSUS})?(?:\s*the)?", r.gap(ms[i - 1].end, m.start)) is not None
        after = re.match(_LEFT_OUT_AFTER, text[m.end :])
        gone = after is not None and (
            after.group("off") or re.search(r"\b(?:take|leave|leaving|taking)\s+(?:the\s+)?$", text[: m.start])
        )
        left = m.left_out = lead is not None or bool(gone) or (left and joined)
        found.spans.append((lead.start() if lead else m.start, m.end))
    _decide(ms, set(sports), found)
    skip = set()
    for i, (a, b) in enumerate(zip(ms, ms[1:], strict=False)):  # "Arsenal vs Chelsea"
        if (
            a.kind == b.kind == "team"
            and len(a.options) == len(b.options) == 1
            and not a.left_out
            and i not in skip
            and re.fullmatch(_VERSUS, r.gap(a.end, b.start))
        ):
            found.matches.append((a.options[0], b.options[0]))
            found.spans.append((a.end, b.start))
            skip |= {i, i + 1}
    for i, m in enumerate(ms):
        if m.kind == "other" or len(m.options) != 1 or i in skip:
            continue
        to = (
            (found.not_teams if m.left_out else found.teams)
            if m.kind == "team"
            else (found.not_leagues if m.left_out else found.leagues)
        )
        to += [x for x in ([m.options[0]] if m.kind == "team" else m.options[0]) if x not in to]
    _report(r, ms, unknown, found, cat)
    return found


def _nations(r: _Reader, ms: list[Mention], cat: Catalog) -> None:
    """Countries mean national teams in "Spain vs Germany", and beside the Nations League."""

    def as_team(m: Mention) -> str | None:
        return cat.national.get(words(m.country)) if m.country else None

    cup = any(m.kind == "league" and m.options == (("nations",),) for m in ms)
    pair = {
        j
        for i, (a, b) in enumerate(zip(ms, ms[1:], strict=False))
        if as_team(a) and as_team(b) and re.fullmatch(_VERSUS, r.gap(a.end, b.start))
        for j in (i, i + 1)
    }
    for i, m in enumerate(ms):
        if (cup or i in pair) and as_team(m):
            m.kind, m.options, m.usual = "team", (as_team(m),), None


def _decide(ms: list[Mention], sports: set[str], found: Found) -> None:
    """One meaning per name: by the sport named, by a league or country beside it, else the usual one, else ask."""
    leagues = {
        k
        for m in ms
        if m.kind in ("league", "country") and len(m.options) == 1 and not m.left_out
        for k in m.options[0]
    }
    leagues |= {
        split_team(m.options[0])[0] for m in ms if m.kind == "team" and len(m.options) == 1
    }  # "Leeds vs Wolves"
    around = {COUNTRY.get(k, "NBA") for k in leagues}
    for m in ms:
        if m.kind == "team" and len(m.options) > 1:
            keep = tuple(t for t in m.options if sport_of(t) in sports) if len(sports) == 1 else ()
            keep = (
                tuple(t for t in keep or m.options if COUNTRY.get(split_team(t)[0], "NBA") in around)
                or keep
                or m.options
            )
            m.options = keep = tuple(sorted(keep, key=lambda t: sport_of(t) == "NBA"))  # football first
            if len(keep) > 1:
                where = [COUNTRY.get(split_team(t)[0], "NBA") for t in keep]
                eg = (
                    N.plain(split_team(keep[0])[1])
                    if len(set(where)) < len(where) or "NBA" in where
                    else f"{m.text} {where[0]}"
                )
                found.asks.append(
                    f"'{m.text}' can mean {_listed(team_label(t) for t in keep[:6])}. Which one do you mean? Please "
                    f"write the full name, for example '{eg}'."
                )
        elif m.kind == "league" and len(m.options) > 1:
            if m.usual is None:
                found.asks.append(
                    f"Several countries have a '{m.text}': {_listed((league_label(o[0]) for o in m.options), 'and')}. "
                    f"Which one do you mean? Please add the country."
                )
                continue
            rest = [o for o in m.options if o != m.usual]
            m.options = (m.usual,)
            found.notes.append(
                f"Read '{m.text}' as {COUNTRY[m.usual[0]]}'s. For {_listed(COUNTRY[o[0]] + chr(39) + 's' for o in rest)}, "
                "add the country."
            )


def _report(r: _Reader, ms: list[Mention], unknown, found: Found, cat: Catalog) -> None:
    """What was not covered, not known or not used. It stops the request only when no name is left to answer for."""
    said = r.cased or r.s
    other = list(dict.fromkeys(m.text for m in ms if m.kind == "other" and not m.left_out))
    strange = [
        (a, b, " ".join(said[a:b].split()))
        for a, b, as_name in unknown
        if as_name and not re.search(_LEFT_OUT, r.s[:a])
    ]
    loose = [
        (a, b, " ".join(said[a:b].split()))
        for a, b, as_name in unknown
        if (a, b) not in {(x, y) for x, y, _ in strange}
    ]
    stop = not found.any and not found.asks
    if other:
        text = f"The app has no predictions for {_listed(other, 'or')}"
        (found.asks if stop else found.notes).append(
            f"{text}, so nothing was shown in its place. {COVERS} Ask for one of those, for example 'Give me 5 Premier League "
            "legs'."
            if stop
            else f"{text}."
        )
    for a, b, x in strange:
        hint = suggest(x, cat)
        if stop:
            found.asks.append(
                f"I don't know '{x}' as a team or league, so I haven't shown other picks in its place.{hint} "
                "Please check the spelling, or leave it out."
            )
        else:
            found.notes.append(f"I don't know '{x}' as a team or league, so it was not used.{hint}")
        found.spans.append((a, b))
    if loose:
        hints = "".join(suggest(x, cat) for _a, _b, x in loose)
        found.notes.append(f"Not used: {_listed([repr(x) for _a, _b, x in loose], 'and')}.{hints}")
