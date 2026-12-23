"""Teams, competitions and games the way SportyBet writes them, so a pick can be found there. Display only.

The app's football data comes from ESPN, which names many teams differently ("Internazionale", "F.C. København") and
calls a competition "League One" without its country. Everything stored keeps ESPN's names: predictions, saved slips,
leg keys and the checks that compare names. Only what a page shows or a phone message says is translated here.

The names were read by hand on 2026-12-22, from what a web search shows of SportyBet's own pages and of sporty.com,
which lists the same matches under the same match numbers. Where both were seen, SportyBet's form is used. SportyBet's
terms forbid robots on its site, so neither the app nor a script reads its pages. A team that was not seen has no
entry: it keeps ESPN's name without accents, and ``note`` says that SportyBet may write it differently. The national
teams of the Nations League were not looked up.

NBA games are stored as "MIA @ BOS" or "Miami Heat @ Boston Celtics", with scores in that order. SportyBet lists the
home team first ("Boston Celtics vs Miami Heat"), so the app shows them like that, and to have one order everywhere
also the NFL, NHL and college basketball games.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from functools import cache, lru_cache

import pandas as pd

from nba_edge.leagues import LEAGUES
from nba_edge.teams import full_name

# competition -> "Country - League", as SportyBet heads its lists. Seen on sporty.com only (its league name): sweden,
# russia, china, liga_mx, ecuador, peru, paraguay, usl.
COMPETITIONS = {
    "epl": "England - Premier League", "championship": "England - Championship",
    "league_one": "England - League One", "national_league": "England - National League",
    "scot_prem": "Scotland - Premiership", "scot_champ": "Scotland - Championship",
    "laliga": "Spain - LaLiga", "laliga2": "Spain - LaLiga 2",
    "serie_a": "Italy - Serie A", "serie_b": "Italy - Serie B",
    "bundesliga": "Germany - Bundesliga", "bundesliga2": "Germany - 2. Bundesliga",
    "ligue1": "France - Ligue 1", "ligue2": "France - Ligue 2",
    "eredivisie": "Netherlands - Eredivisie", "primeira": "Portugal - Liga Portugal",
    "belgium": "Belgium - Pro League", "super_lig": "Turkiye - Super Lig", "greece": "Greece - Super League",
    "denmark": "Denmark - Superliga", "norway": "Norway - Eliteserien", "sweden": "Sweden - Allsvenskan",
    "russia": "Russia - Premier League", "ghana": "Ghana - Premier League", "psl": "South Africa - Premiership",
    "saudi": "Saudi Arabia - Saudi Pro League", "j1": "Japan - J1 League", "china": "China - Chinese Super League",
    "mls": "USA - MLS", "usl": "USA - USL Championship", "brasileirao": "Brazil - Brasileiro Serie A",
    "argentina": "Argentina - Primera LPF", "liga_mx": "Mexico - Liga MX", "colombia": "Colombia - Liga DIMAYOR",
    "chile": "Chile - Primera Division", "peru": "Peru - Liga 1", "ecuador": "Ecuador - LigaPro Primera A",
    "paraguay": "Paraguay - Division Profesional", "bolivia": "Bolivia - Division Profesional",
    "venezuela": "Venezuela - Primera Division", "ucl": "International Clubs - UEFA Champions League",
    "europa": "International Clubs - UEFA Europa League",
    "conference": "International Clubs - UEFA Conference League", "nations": "International - UEFA Nations League",
}

# competition -> "ESPN's name = SportyBet's name", or one name where both agree (accents and capitals aside)
_TEAMS = {
    "epl":
        "AFC Bournemouth = Bournemouth; Arsenal; Aston Villa; Brentford; Brighton & Hove Albion = Brighton; "
        "Chelsea; Coventry City; Crystal Palace; Everton; Fulham; Hull City; Ipswich Town; Leeds United; "
        "Liverpool; Manchester City = Man City; Manchester United = Man Utd; Newcastle United = Newcastle; "
        "Nottingham Forest; Sunderland = Sunderland AFC; Tottenham Hotspur = Tottenham",
    "championship":
        "Birmingham City; Blackburn Rovers; Bolton Wanderers; Bristol City; Burnley; Cardiff City = Cardiff; "
        "Charlton Athletic; Derby County; Lincoln City; Middlesbrough; Millwall; Norwich City = Norwich; "
        "Portsmouth; Preston North End; Queens Park Rangers = QPR; Sheffield United; Southampton; "
        "Stoke City = Stoke; Swansea City = Swansea; Watford; West Bromwich Albion = West Bromwich; "
        "West Ham United = West Ham; Wolverhampton Wanderers = Wolves; Wrexham = Wrexham AFC",
    "league_one":
        "AFC Wimbledon; Barnsley = Barnsley FC; Blackpool = Blackpool FC; Bradford City; Bromley = Bromley FC; "
        "Burton Albion; Cambridge United; Doncaster Rovers; Huddersfield Town; Leicester City; Leyton Orient; "
        "Luton Town = Luton; Mansfield Town; Milton Keynes Dons; Notts County; Oxford United; "
        "Peterborough United; Plymouth Argyle; Reading = Reading FC; Sheffield Wednesday; "
        "Stevenage = Stevenage FC; Stockport County = Stockport County FC; Wigan Athletic; Wycombe Wanderers",
    "national_league":
        "AFC Fylde; AFC Hornchurch; Aldershot Town = Aldershot Town FC; Altrincham = Altrincham FC; "
        "Barrow = Barrow AFC; Boreham Wood = Boreham Wood FC; Boston United = Boston United FC; Carlisle United; "
        "Eastleigh = Eastleigh FC; FC Halifax Town; Forest Green Rovers; Gateshead = Gateshead FC; "
        "Harrogate Town; Hartlepool United; Kidderminster Harriers = Kidderminster Harriers FC; "
        "Scunthorpe United; Solihull Moors = Solihull Moors FC; Southend United; Sutton United; "
        "Tamworth = Tamworth FC; Wealdstone = Wealdstone FC; Woking = Woking FC; Worthing = Worthing FC; "
        "Yeovil Town",
    "scot_prem":
        "Aberdeen; Celtic; Dundee = Dundee FC; Dundee United; Falkirk = Falkirk FC; "
        "Heart of Midlothian = Heart of Midlothian FC; Hibernian = Hibernian FC; Kilmarnock = Kilmarnock FC; "
        "Motherwell = Motherwell FC; Rangers = Glasgow Rangers; St Johnstone = St. Johnstone FC; St Mirren",
    "scot_champ":
        "Arbroath = Arbroath FC; Ayr United = Ayr United FC; Dunfermline Athletic = Dunfermline Athletic FC; "
        "Greenock Morton = Greenock Morton FC; Inverness Caledonian Thistle = Inverness Caledonian Thistle FC; "
        "Livingston = Livingston FC; Partick Thistle = Partick Thistle FC; Queen's Park = Queens Park FC; "
        "Raith Rovers = Raith Rovers FC; Stenhousemuir = Stenhousemuir FC",
    "laliga":
        "Alaves; Athletic Club = Athletic Bilbao; Atletico Madrid; Barcelona; Celta Vigo; Deportivo; Elche; "
        "Espanyol; Getafe; Levante; Malaga = Malaga CF; Osasuna; Racing Santander; Rayo Vallecano; Real Betis; "
        "Real Madrid; Real Sociedad; Sevilla; Valencia; Villarreal",
    "laliga2":
        "Albacete = Albacete Balompie; Almeria; Burgos = Burgos CF; CD Sabadell = CE Sabadell FC; Cadiz; "
        "Castellon = CD Castellon; Ceuta = AD Ceuta; Cordoba = Cordoba CF; Eibar = SD Eibar; "
        "Eldense = Club Deportivo Eldense; FC Andorra; Girona; Granada; Las Palmas; Leganes = CD Leganes; "
        "Mallorca; RC Celta Fortuna; Real Oviedo; Real Sociedad II = Real Sociedad San Sebastian B; "
        "Real Valladolid; Sporting Gijon; Tenerife = Tenerife CD",
    "serie_a":
        "AC Milan; AS Roma = Roma; Atalanta; Bologna; Cagliari; Como = Como 1907; Fiorentina; Frosinone; Genoa; "
        "Internazionale = Inter; Juventus; Lazio; Lecce; Monza; Napoli; Parma; Sassuolo; Torino; Udinese; "
        "Venezia = Venezia FC",
    "serie_b":
        "Arezzo = SS Arezzo; Ascoli = Ascoli Calcio 1898; Benevento = Benevento Calcio; "
        "Carrarese = Carrarese Calcio; Catanzaro = US Catanzaro; Cesena = Cesena FC; Cremonese = US Cremonese; "
        "Empoli; Hellas Verona = Verona; Juve Stabia; Mantova = Mantova 1911; Modena = Modena FC; "
        "Padova = Calcio Padova; Palermo = Palermo FC; Pisa = SC Pisa; Sampdoria = Sampdoria Genoa; "
        "Sudtirol = FC Sudtirol Bolzano; US Avellino; Vicenza = L.R. Vicenza; Virtus Entella",
    "bundesliga":
        "1. FC Union Berlin = Union Berlin; Bayer Leverkusen; Bayern Munich; Borussia Dortmund; "
        "Borussia Monchengladbach = Borussia M'gladbach; Eintracht Frankfurt; FC Augsburg = Augsburg; "
        "FC Cologne = Cologne; Hamburg SV = Hamburger SV; Mainz; RB Leipzig; SC Freiburg = Freiburg; "
        "SC Paderborn 07 = Paderborn; SV Elversberg = SV 07 Elversberg; Schalke 04 = Schalke; "
        "TSG Hoffenheim = Hoffenheim; VfB Stuttgart = Stuttgart; Werder Bremen",
    "bundesliga2":
        "1. FC Heidenheim 1846 = Heidenheim; 1. FC Magdeburg = Magdeburg; 1. FC Nurnberg = 1 FC Nuremberg; "
        "Arminia Bielefeld; Dynamo Dresden = Dresden; Energie Cottbus = Cottbus; Hannover 96; "
        "Hertha Berlin = Hertha BSC; Holstein Kiel = Kiel; Kaiserslautern = 1 FC Kaiserslautern; Karlsruher SC; "
        "SV Darmstadt 98 = Darmstadt; SpVgg Greuther Furth = Greuther Furth; St. Pauli = FC St. Pauli; "
        "TSV Eintracht Braunschweig = Eintracht Braunschweig; VfL Bochum = Bochum; "
        "VfL Osnabruck = VfL 1899 Osnabruck; VfL Wolfsburg = Wolfsburg",
    "ligue1":
        "AJ Auxerre; AS Monaco = Monaco; Angers; Brest; Le Havre AC = Le Havre; Le Mans = Le Mans FC; Lens; "
        "Lille; Lorient; Lyon; Marseille; Nice; Paris FC; Paris Saint-Germain = PSG; Stade Rennais = Rennes; "
        "Strasbourg = Strasbourg Alsace; Toulouse; Troyes = ESTAC Troyes",
    "ligue2":
        "AS Nancy Lorraine = Nancy-Lorraine; Annecy = FC Annecy; Boulogne = US Boulogne; Clermont Foot; "
        "Dijon FCO = Dijon; Dunkerque = USL Dunkerque; Grenoble = Grenoble Foot; Guingamp = EA Guingamp; Metz; "
        "Montpellier; Nantes; Pau = Pau FC; Red Star FC 93 = Red Star FC; "
        "Rodez Aveyron = Rodez Aveyron Football; Saint-Etienne; Sochaux = Sochaux-Montbeliard; "
        "Stade Laval = Stade Lavallois MFC; Stade de Reims = Reims",
    "eredivisie":
        "ADO Den Haag; AZ Alkmaar = Alkmaar; Ajax Amsterdam = Ajax; Excelsior = Excelsior Rotterdam; "
        "FC Groningen; FC Twente = FC Twente Enschede; FC Utrecht; Feyenoord Rotterdam = Feyenoord; "
        "Fortuna Sittard; Go Ahead Eagles; Heerenveen = SC Heerenveen; NEC Nijmegen; PEC Zwolle; PSV Eindhoven; "
        "SC Cambuur; Sparta Rotterdam; Telstar = SC Telstar; Willem II = Willem II Tilburg",
    "primeira":
        "Academico de Viseu = Academico de Viseu FC; Alverca = Alverca Futebol; Arouca = FC Arouca; Benfica; "
        "Braga = SC Braga; C.D. Nacional = Nacional da Madeira; Casa Pia = Casa Pia Lisbon; "
        "Estoril = Estoril Praia; Estrela = Estrela Amadora; FC Famalicao; FC Porto; "
        "Gil Vicente = Gil Vicente Barcelos; Maritimo = Maritimo Madeira; Moreirense = Moreirense FC; "
        "Rio Ave = Rio Ave FC; Santa Clara = Santa Clara Azores; Sporting CP = Sporting; "
        "Vitoria de Guimaraes = Vitoria SC Guimaraes",
    "belgium":
        "Anderlecht = RSC Anderlecht; Antwerp = Royal Antwerp FC; Cercle Brugge KSV = Cercle Brugge; "
        "Club Brugge; KAA Gent; KV Kortrijk; KV Mechelen = Yellow-Red KV Mechelen; KVC Westerlo; Lommel SK; "
        "OH Leuven = Oud-Heverlee Leuven; RAAL La Louviere; Racing Genk = Genk; Royal Charleroi SC; "
        "Sint-Truidense = Sint-Truidense VV; Standard Liege; Union St.-Gilloise = Union Saint-Gilloise; "
        "Waasland-Beveren = KV Waasland-Beveren; Zulte-Waregem = SV Zulte Waregem",
    "super_lig":
        "Alanyaspor; Amed SFK = Amed Sportif Faaliyetler; Besiktas = Besiktas Istanbul; Caykur Rizespor; "
        "Corum FK = Corum; Erzurum BB = Erzurumspor FK; Eyupspor; Fenerbahce = Fenerbahce Istanbul; "
        "Galatasaray = Galatasaray Istanbul; Gaziantep FK; Genclerbirligi; Goztepe = Goztepe Izmir; "
        "Istanbul Basaksehir; Kasimpasa = Kasimpasa Istanbul; Kocaelispor; Konyaspor; Samsunspor; Trabzonspor",
    "greece":
        "AEK Athens; Aris = Aris Thessaloniki; Asteras Tripoli = Asteras Tripolis; "
        "Atromitos = Atromitos Athinon; Iraklis = POT Iraklis; Kalamata = PAE PS Kalamata; "
        "Kifisia = AE Kifisia FC; Levadiakos = APO Levadiakos FC; OFI Crete; Olympiacos; "
        "PAOK = PAOK Thessaloniki; Panathinaikos = Panathinaikos Athens; Panetolikos = Panaitolikos Agrinio; "
        "Volos NFC = Volos NPS",
    "denmark":
        "AC Horsens; AGF = AGF Aarhus; Brondby IF = Broendby IF; F.C. Kobenhavn = FC Copenhagen; FC Midtjylland; "
        "FC Nordsjaelland; Lyngby Boldklub = Lyngby BK; Odense Boldklub; Randers FC; Silkeborg IF; "
        "Sonderjyske Fodbold = SonderjyskE; Viborg FF",
    "norway":
        "Aalesund = Aalesunds FK; Bodo/Glimt = Bodoe/Glimt; Fredrikstad = Fredrikstad FK; "
        "Hamarkameratene = HamKam; IK Start; KFUM Oslo; Kristiansund BK; Lillestrom = Lillestroem SK; "
        "Molde = Molde FK; Rosenborg = Rosenborg BK; SK Brann; Sandefjord = Sandefjord Fotball; "
        "Sarpsborg FK = Sarpsborg 08; Tromso = Tromsoe IL; Valerenga = Vaalerenga IF; Viking FK",
    "sweden":
        "AIK; BK Hacken; Degerfors IF; Djurgarden = Djurgardens IF; GAIS; Halmstads BK; Hammarby IF; "
        "IF Brommapojkarna; IF Elfsborg; IFK Goteborg; IK Sirius; Kalmar FF; Malmo FF; Mjallby AIF; Orgryte IS; "
        "Vasteras SK = Vasteraas SK",
    "russia":
        "Akhmat Grozny = RFK Akhmat Grozny; Akron Tolyatti = FK Akron Tolyatti; CSKA Moscow; "
        "Dinamo Moscow = FK Dinamo Moscow; Dynamo Makhachkala = Dynamo-Makhachkala; FC Baltika Kaliningrad; "
        "Fakel Voronezh = FC Fakel Voronezh; Gazovik Orenburg = Orenburg; Krasnodar = FK Krasnodar; "
        "Krylia Sovetov = Kryliya Sovetov; Lokomotiv Moscow; Rodina Moscow; Rostov = FK Rostov; Rubin Kazan; "
        "Spartak Moscow = FK Spartak Moscow; Zenit St Petersburg = FK Zenit Saint Petersburg",
    "ghana":
        "Aduana Stars = Aduana FC; Asante Kotoko; Basake Holy Stars; Bechem United; Berekum Chelsea; "
        "Bibiani Gold Stars = Bibiani Gold Stars FC; Dreams F.C. = Dreams FC; "
        "Eleven Wonders = Eleven Wonders FC; Heart of Lions; Hearts of Oak; Hohoe United = Hohoe United FC; "
        "Karela = Karela United FC; Medeama = Medeama SC; Nations = Nations FC; Samartex = FC Samartex; "
        "Swedru All Blacks; Vision FC; Young Apostles = Young Apostles FC",
    "psl":
        "AmaZulu = AmaZulu FC; Chippa United = Chippa United FC; Durban City = Durban City FC; "
        "Golden Arrows = Lamontville Golden Arrows; Kaizer Chiefs; Kruger United; Mamelodi Sundowns; "
        "Marumo Gallants = Marumo Gallants FC; Milford FC; Orlando Pirates = Orlando Pirates FC; "
        "Polokwane City FC = Polokwane City; Richards Bay FC; Sekhukhune United FC = Sekhukhune United; "
        "Siwelele = Siwelele FC; Stellenbosch = Stellenbosch FC; TS Galaxy FC",
    "saudi":
        "Abha = Abha Club; Al Ahli = Al Ahli Saudi FC; Al Diriyah = Diriyah Club; Al Ettifaq = Al-Ettifaq FC; "
        "Al Faisaly = Al-Faisaly FC; Al Fateh = Al-Fateh SC; Al Fayha = Al-Fayha FC; Al Hazem = Al-Hazm; "
        "Al Hilal = Al Hilal SFC; Al Ittihad = Al-Ittihad; Al Khaleej = Al-Khaleej Club; "
        "Al Kholood = Al-Kholood; Al Nassr = Al Nassr Club; Al Qadsiah; Al Riyadh = Al-Riyadh SC; "
        "Al Shabab = Al-Shabab; Al Taawoun = Al-Taawoun FC; Neom SC",
    "j1":
        "Avispa Fukuoka; Cerezo Osaka; Fagiano Okayama = Okayama; JEF United Ichihara-Chiba = JEF United Chiba; "
        "Kashima Antlers; Kashiwa Reysol; Kawasaki Frontale; Kyoto Sanga = Kyoto Sanga FC; Machida Zelvia; "
        "Mito Hollyhock; Nagoya Grampus; Sanfrecce Hiroshima = Hiroshima; Shimizu S-Pulse; "
        "Tokyo Verdy 1969 = Tokyo Verdy; Urawa Red Diamonds; V-Varen Nagasaki; Vissel Kobe = Kobe; "
        "Yokohama F. Marinos = Yokohama F Marinos",
    "china":
        "Beijing Guoan; Chengdu Rongcheng; Dalian Yingbo = Dalian Yingbo FC; Henan; "
        "Qingdao Hainiu = Qingdao Hainiu FC; Qingdao West Coast = Qingdao West Coast FC; "
        "Shandong Taishan = Shandong Taishan FC; Shanghai Port FC; Shanghai Shenhua FC; "
        "Shenzhen Xinpengcheng = Shenzhen Peng City; Tianjin Jinmen Tiger; "
        "Wuhan Three Towns = Wuhan Three Towns FC; Yunnan Yukun; Zhejiang Professional FC = Zhejiang FC",
    "mls":
        "Atlanta United FC; Austin FC; CF Montreal; Charlotte FC; Chicago Fire FC = Chicago Fire; "
        "Colorado Rapids; Columbus Crew; D.C. United = DC United; FC Dallas; Houston Dynamo FC = Houston Dynamo; "
        "Inter Miami CF; LA Galaxy = Los Angeles Galaxy; LAFC = Los Angeles FC; Minnesota United FC; "
        "Nashville SC; New England Revolution; New York City FC; Orlando City SC; Philadelphia Union; "
        "Portland Timbers; Real Salt Lake; Red Bull New York = New York Red Bulls; San Diego FC; "
        "San Jose Earthquakes; Seattle Sounders FC = Seattle Sounders; Sporting Kansas City; "
        "St. Louis CITY SC = Saint Louis City SC; Toronto FC; Vancouver Whitecaps = Vancouver Whitecaps FC",
    "usl":
        "Birmingham Legion FC; Charleston Battery; Detroit City FC; El Paso Locomotive FC; FC Tulsa; "
        "Hartford Athletic; Indy Eleven; Lexington = Lexington SC; Loudoun United FC; Louisville City FC; "
        "New Mexico United; Orange County SC; Phoenix Rising FC; Rhode Island FC; Sacramento Republic FC; "
        "San Antonio FC; Sporting JAX = Sporting Jax; Tampa Bay Rowdies",
    "brasileirao":
        "Athletico-PR = CA Paranaense PR; Atletico-MG = Atletico Mineiro MG; Bahia = EC Bahia BA; "
        "Botafogo = Botafogo FR RJ; Chapecoense = Chapecoense SC; Corinthians = SC Corinthians SP; "
        "Coritiba = Coritiba FC PR; Cruzeiro = Cruzeiro EC MG; Flamengo = CR Flamengo RJ; "
        "Fluminense = Fluminense FC RJ; Gremio = Gremio FB Porto Alegrense RS; "
        "Internacional = SC Internacional RS; Mirassol = Mirassol FC SP; Palmeiras = SE Palmeiras SP; "
        "Red Bull Bragantino = Red Bull Bragantino SP; Remo = Clube do Remo PA; Santos = Santos FC SP; "
        "Sao Paulo = Sao Paulo FC SP; Vasco da Gama = CR Vasco da Gama RJ; Vitoria = EC Vitoria BA",
    "argentina":
        "Aldosivi = CA Aldosivi; Argentinos Juniors; Atletico Tucuman; Barracas Central = CA Barracas Central; "
        "Belgrano (Cordoba) = CA Belgrano de Cordoba; Boca Juniors; "
        "Central Cordoba (Santiago del Estero) = CA Central Cordoba SE; Defensa y Justicia; "
        "Deportivo Riestra = Deportivo Riestra AFBC; Estudiantes de La Plata; "
        "Gimnasia (Mendoza) = Gimnasia y Esgrima Mendoza; Gimnasia La Plata = Gimnasia y Esgrima La Plata; "
        "Huracan = CA Huracan; Independiente = CA Independiente Avellaneda; Independiente Rivadavia; "
        "Instituto (Cordoba) = Instituto AC Cordoba; Lanus = CA Lanus; Newell's Old Boys; "
        "Platense = CA Platense; Racing Club = Racing Club Avellaneda; River Plate = CA River Plate (ARG); "
        "Sarmiento (Junin) = CA Sarmiento Junin; Talleres (Cordoba) = CA Talleres de Cordoba; "
        "Union (Santa Fe) = Union de Santa Fe; Velez Sarsfield",
    "liga_mx":
        "America = Club America; Atlante = Atlante FC; Atlas = Atlas FC; "
        "Atletico de San Luis = Atletico San Luis; Cruz Azul = CF Cruz Azul; FC Juarez; "
        "Guadalajara = CD Guadalajara; Leon = Club Leon; Monterrey = CF Monterrey; Necaxa = Club Necaxa; "
        "Pachuca = CF Pachuca; Puebla = Club Puebla; Pumas UNAM; Queretaro = Queretaro FC; "
        "Santos = Club Santos Laguna; Tigres UANL; Tijuana = Club Tijuana de Caliente; "
        "Toluca = Deportivo Toluca FC",
    "colombia":
        "Aguilas Doradas = Aguilas Doradas Rionegro; America de Cali; Atletico Bucaramanga = CA Bucaramanga; "
        "Atletico Junior = CD Junior FC; Atletico Nacional; Boyaca Chico FC; "
        "Cucuta Deportivo = Cucuta Deportivo FC; Deportes Tolima = CD Tolima; Deportivo Pasto = AD Pasto; "
        "Deportivo Pereira = CS Deportivo Pereira; Fortaleza CEIF = Fortaleza FC; Independiente Medellin; "
        "Independiente Santa Fe; Internacional de Bogota; Jaguares de Cordoba; Llaneros FC; "
        "Millonarios = Millonarios FC; Once Caldas = CD Once Caldas",
    "chile":
        "Audax Italiano; Cobresal; Colo Colo = Colo-Colo; Coquimbo Unido; Deportes Concepcion; Deportes Limache; "
        "Everton CD = Everton; Huachipato; La Serena = Deportes La Serena; Nublense; O'Higgins; Palestino; "
        "Universidad de Chile; Universidad de Concepcion",
    "peru":
        "ADT = Asociacion Deportiva Tarma; Alianza Atletico; Alianza Lima; Atletico Grau; Comerciantes Unidos; "
        "Cusco FC; Deportivo Garcilaso; Deportivo Moquegua = CD Moquegua; FC Cajamarca; "
        "Juan Pablo II = Juan Pablo II College; Los Chankas = Los Chankas CYC; Melgar = FBC Melgar; "
        "Sport Boys = Sport Boys Association; Sport Huancayo; Sporting Cristal; UTC = UTC de Cajamarca; "
        "Universitario = Universitario de Deportes",
    "ecuador":
        "Aucas = SD Aucas; Barcelona SC; Delfin = Delfin SC; Emelec = CS Emelec; Guayaquil City FC; "
        "Independiente del Valle = CSD Independiente del Valle; Leones = Leones Futbol Club; "
        "Libertad (Ecuador) = Libertad Loja; Liga de Quito = LDU Quito; Macara = CSD Macara; "
        "Manta F.C. = Manta FC; Mushuc Runa = Mushuc Runa SC; Orense = Orense SC; "
        "Tecnico Universitario = CD Tecnico Universitario; "
        "Universidad Catolica (Quito) = CD Universidad Catolica del Ecuador",
    "paraguay":
        "2 de Mayo; Cerro Porteno; Club Olimpia = Olimpia; Deportivo Recoleta = Recoleta; Guarani; Libertad; "
        "Nacional Asuncion = Nacional; Rubio Nu; Sportivo Ameliano; Sportivo Luqueno; Sportivo San Lorenzo; "
        "Sportivo Trinidense = Trinidense",
    "bolivia":
        "ABB = Academia del Balompie Boliviano; Always Ready; Aurora = Club Aurora; "
        "Blooming = Blooming Santa Cruz; Bolivar = Club Bolivar; Guabira = Guabira Montero; "
        "Independiente Petrolero; Nacional Potosi = CA Nacional Potosi; Real Oruro = Cdt Real Oruro; "
        "Real Potosi; Real Tomayapo = CD Real Tomayapo; The Strongest; "
        "Universitario de Vinto = FC Universitario de Vinto",
    "venezuela":
        "Academia Puerto Cabello; Anzoategui FC = Academia Anzoategui FC; Carabobo = Carabobo FC; Caracas FC; "
        "Deportivo La Guaira; Deportivo Tachira; Metropolitanos = Metropolitanos FC; Monagas SC; "
        "Portuguesa = Portuguesa FC; Rayo Zuliano = Deportivo Rayo Zuliano; Trujillanos = Trujillanos FC; "
        "Zamora FC",
    "cups":
        "Borac Banja Luka = FK Borac Banja Luka; CSKA Sofia = PFC CSKA Sofia; Dinamo Zagreb = GNK Dinamo Zagreb; "
        "Egnatia = KF Egnatia Rrogozhine; FC Lugano = Lugano; FC Thun; Ferencvaros = Ferencvarosi Budapest; "
        "Hajduk Split = HNK Hajduk Split; Hapoel Be'er = Hapoel Be'er Sheva FC; Iberia 1999 = FC Iberia 1999; "
        "Inter D'Escaldes = Inter Club de Escaldes; Jablonec = FK Jablonec; Jagiellonia Bialystok; "
        "Kairat Almaty = FC Kairat Almaty; Kauno Zalgiris = FK Kauno Zalgiris; LASK Linz; "
        "Lech Poznan = KKS Lech Poznan; Levski Sofia = PFC Levski Sofia; Lincoln Red Imps; NK Celje; "
        "Omonia Nicosia = AC Omonia Nicosia; Pafos = Pafos FC; RB Salzburg = Salzburg; Riga FC; "
        "SK Sturm Graz = Sturm Graz; Sabah FK = Sabah Masazir; Slavia Prague; "
        "Slovan Bratislava = SK Slovan Bratislava; Sparta Prague; Torreense = SCU Torreense; "
        "Universitatea Craiova = CS Universitatea Craiova; Viktoria Plzen",
}
# the UEFA cups: a club of a European league above keeps its name there, "cups" holds the clubs from other leagues
_CUPS = ("ucl", "europa", "conference")
_EUROPE = ("epl", "championship", "league_one", "national_league", "scot_prem", "scot_champ", "laliga", "laliga2",
           "serie_a", "serie_b", "bundesliga", "bundesliga2", "ligue1", "ligue2", "eredivisie", "primeira", "belgium",
           "super_lig", "greece", "denmark", "norway", "sweden", "russia")

_LETTERS = str.maketrans({"ø": "o", "Ø": "O", "æ": "ae", "Æ": "Ae", "ß": "ss", "ı": "i", "ł": "l", "Ł": "L", "đ": "d"})
# columns that name one or both teams of ``match``, and columns that are one team's name
_TEXTS = ("match", "market", "pick", "slip_outcome", "label", "confidence_basis")
_NAMES = ("home_name", "away_name", "home", "away")
_SCORES = ("score", "result")                       # "98-104", in the order of the stored label

_AWAY_HOME = {"NBA", *(v["short"] for v in LEAGUES.values() if not v.get("three_way"))}   # stored as "Away @ Home"
_CLIPPERS = ("Los Angeles Clippers", "LA Clippers")   # the one NBA name that sporty.com writes differently
_CODE = re.compile(r"(?:^|(?<= @ )|(?<= vs ))[A-Z]{3}(?= |$)")       # an NBA team's code in a pick or a game's label


def plain(name: str) -> str:
    """Without accents, as the names are listed here: 'Göteborg' -> 'Goteborg'."""
    s = unicodedata.normalize("NFKD", name.translate(_LETTERS))
    return "".join(c for c in s if not unicodedata.combining(c))


def _key(name: str) -> str:
    return " ".join(plain(name).lower().split())


@cache
def _teams(league: str) -> dict[str, tuple[str, str]]:
    """{name: (ESPN's, SportyBet's)}; a team is found under either of its names."""
    if league in _CUPS:
        return {**{k: v for lg in _EUROPE for k, v in _teams(lg).items()}, **_teams("cups")}
    pairs = [[x.strip() for x in entry.split("=")] for entry in _TEAMS.get(league, "").split(";") if entry.strip()]
    pairs = [(p[0], p[-1]) for p in pairs]
    return {**{_key(b): (a, b) for a, b in pairs}, **{_key(a): (a, b) for a, b in pairs}}


def competition(league: str) -> str:
    """The competition as SportyBet heads it ('Portugal - Liga Portugal'); the app's own label for other sports."""
    return COMPETITIONS.get(league) or LEAGUES.get(league, {}).get("label", league)


def seen(league: str, name: str) -> bool:
    """Whether this team's SportyBet name is known, not only assumed to be the same as ESPN's."""
    return _key(name) in _teams(league)


def nba(s):
    """An NBA team, a pick or a game with codes or names, as SportyBet writes the teams: 'MIA' -> 'Miami Heat',
    'MIA +5.5' -> 'Miami Heat +5.5', 'MIA @ BOS' -> 'Miami Heat @ Boston Celtics'."""
    return _CODE.sub(lambda m: full_name(m[0]), s).replace(*_CLIPPERS) if isinstance(s, str) else s


def nick(s):
    """``nba`` with the short name, for a second line: 'MIA' -> 'Heat', 'MIA +5.5' -> 'Heat +5.5'."""
    return _CODE.sub(lambda m: full_name(m[0]).split()[-1], s) if isinstance(s, str) else s


def home_first(label, sport: str = "NBA"):
    """A game stored as 'Away @ Home' the way SportyBet lists it: 'MIA @ BOS' -> 'Boston Celtics vs Miami Heat'. The
    saved price checks write 'Away at Home'. Codes become names for the NBA only. Another text comes back as it is."""
    teams = re.split(" @ | at " if sport == "NBA" else " @ ", label) if isinstance(label, str) else []
    if len(teams) != 2:
        return label
    away, home = map(nba, teams) if sport == "NBA" else teams
    return f"{home} vs {away}"


def home_score(score):
    """A score stored away-home in the order of ``home_first``: '98-104' -> '104-98'. Another text stays as it is."""
    return re.sub(r"^(\d+)-(\d+)$", r"\2-\1", score) if isinstance(score, str) else score


def team(league: str, name):
    """A team as SportyBet writes it. Not seen there: ESPN's name without accents. Other sports: unchanged."""
    if league == "nba":
        return nba(name)
    if league not in COMPETITIONS or not isinstance(name, str):
        return name
    return _teams(league).get(_key(name), (name, plain(name)))[1]


def _pair(match) -> list[str]:
    """The two teams of 'A vs B' or 'A v B', or nothing when it is not such a label."""
    teams = re.split(r" vs? ", match, maxsplit=1) if isinstance(match, str) else []
    return teams if len(teams) == 2 else []


@lru_cache(maxsize=20_000)
def _swap(league: str, match: str) -> tuple[re.Pattern, dict[str, str]] | None:
    names = {t: team(league, t) for t in _pair(match)}
    if not names:
        return None
    # whole names in one pass, the longer one first: "Dundee" is not taken out of "Dundee United"
    either = "|".join(re.escape(t) for t in sorted(names, key=len, reverse=True))
    return re.compile(rf"(?<!\w)(?:{either})(?!\w)"), names


def text(league: str, match, s):
    """``s`` (a match label, a pick, a market) with the two teams of ``match`` as SportyBet writes them."""
    swap = _swap(league, match) if league in COMPETITIONS and isinstance(match, str) else None
    if swap is None or not isinstance(s, str):
        return s
    pattern, names = swap
    return pattern.sub(lambda m: names[m[0]], s)


def _league(r) -> str:
    return r.get("league") or str(r.get("match_key") or r.get("key") or "").partition(":")[0]


def _away_home_row(r: dict, sport: str) -> dict:
    """``row`` for the sports stored as "Away @ Home". The order changes only in a row that says its sport, because
    ``mixed_slip.build`` reads the two teams back from the label of a row that doesn't."""
    out, label = dict(r), r.get("match")
    if sport == "NBA":
        out |= {c: nba(r[c]) for c in (*_TEXTS, *_NAMES) if c in r}
    if r.get("sport") == sport and (shown := home_first(label, sport)) != label:
        out |= {"match": shown, **{c: home_score(r[c]) for c in _SCORES if c in r}}
    return out


def row(r: dict) -> dict:
    """One prediction, pick or leg (also a saved one) with its football names as SportyBet writes them, or its NBA teams
    in full and the home team first. A copy: the row itself is never changed."""
    lg = _league(r)
    if lg not in COMPETITIONS:
        sport = "NBA" if lg == "nba" else r.get("sport")
        return _away_home_row(r, sport) if sport in _AWAY_HOME else r
    out = {**r, **{c: text(lg, r.get("match"), r[c]) for c in _TEXTS if c in r},
           **{c: team(lg, r[c]) for c in _NAMES if c in r}}
    if "competition" in r:
        out["competition"] = competition(lg)
    return out


def rows(df: pd.DataFrame) -> pd.DataFrame:
    """``row`` for a whole table, as a new table."""
    cols = [c for c in (*_TEXTS, *_NAMES, *_SCORES, "competition") if c in df]
    need = [*cols, *(c for c in ("sport", "league", "match_key", "key") if c in df)]
    new = [row(r) for r in df[need].to_dict(orient="records")]
    return df.assign(**{c: [r[c] for r in new] for c in cols})


@cache
def _uses() -> Counter:
    """How many of the listed teams have each word in one of their two names."""
    listed = {pair for lg in _TEAMS for pair in _teams(lg).values()}
    return Counter(w for pair in listed for w in set(re.findall(r"\w+", " ".join(pair).lower())))


def search(league: str, match: str) -> str:
    """What to type in SportyBet's search to find the match: one telling word of a team's name there. Best is a word
    ESPN uses too (two sources spell it alike), then the rarest, a longer one, and the first in the name. Common words
    such as "United" are never used alone: a match without a telling word gives the whole name of its first team. In
    the NBA it is the longer of the two nicknames, as "Heat" or "Magic" alone can find other things."""
    if league == "nba":
        return max((name.split()[-1] for name in _pair(match)), key=len, default=match)
    words = []
    for name in _pair(match):
        espn, sporty = _teams(league).get(_key(name), (name, plain(name)))
        for i, w in enumerate(re.findall(r"[^\W\d_]{4,}", sporty)):
            if (n := _uses()[w.lower()]) <= 3:
                words.append((not seen(league, name), w.lower() not in _key(espn), n, len(w) < 6, i, w))
    return min(words)[-1] if words else team(league, (_pair(match) or [match])[0])


def note(league: str, match: str) -> str:
    """A warning for teams whose SportyBet name was not seen, or an empty text."""
    unsure = [team(league, t) for t in _pair(match) if league in COMPETITIONS and not seen(league, t)]
    return f"SportyBet may write {' and '.join(unsure)} differently." if unsure else ""


def find(league: str, match: str, *steps: str, words=()) -> str:
    """How to get to a pick on SportyBet: 'On SportyBet: search "Benfica", then 1X2, then Draw.', and ``note``. ``words``
    are search words that are already known, any of which finds the match."""
    path = ", then ".join(["search " + " or ".join(f'"{w}"' for w in words or [search(league, match)]), *steps])
    return f"On SportyBet: {path}. {note(league, match)}".rstrip()


def directions(league: str, home: str, away: str, side: str) -> str:
    """``find`` for a match-winner pick ("home", "draw" or "away") of a football or NBA game. Empty for another sport:
    SportyBet's words for it were not checked."""
    from nba_edge.mixed_slip import sportybet_wording          # that module imports this one
    if league != "nba" and league not in COMPETITIONS:
        return ""
    home, away = team(league, home), team(league, away)
    sport, label = ("NBA", f"{away} @ {home}") if league == "nba" else ("Soccer", f"{home} vs {away}")
    _, market, button = sportybet_wording(sport, side, label)
    return find(league, f"{home} vs {away}", market, button) if market else ""
