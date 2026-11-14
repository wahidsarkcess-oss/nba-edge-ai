"""Column mapping and type normalisation for team game-log CSVs.

Accepted input is the NBA Stats "team game log" layout (one row per team per
game), as produced by ``nba_api`` LeagueGameFinder / TeamGameLog and most
stats.nba.com exports. Header matching is case-insensitive and tolerant of
a handful of common aliases.
"""

from __future__ import annotations

import re

import pandas as pd

from nba_edge.db.schema import STAT_COLUMNS

REQUIRED_COLUMNS: tuple[str, ...] = ("game_id", "team_id", "team_abbreviation", "game_date", "pts")

OPTIONAL_COLUMNS: tuple[str, ...] = ("season_id", "team_name", "matchup", "wl", *[c for c in STAT_COLUMNS if c != "pts"])

# alias (normalised) -> canonical
ALIASES: dict[str, str] = {
    "gameid": "game_id",
    "game_id": "game_id",
    "teamid": "team_id",
    "team_id": "team_id",
    "team": "team_abbreviation",
    "team_abbr": "team_abbreviation",
    "abbreviation": "team_abbreviation",
    "team_abbreviation": "team_abbreviation",
    "teamname": "team_name",
    "date": "game_date",
    "gamedate": "game_date",
    "game_date": "game_date",
    "seasonid": "season_id",
    "season_id": "season_id",
    "w_l": "wl",
    "result": "wl",
    "points": "pts",
    "fg3_made": "fg3m",
    "fg3_attempted": "fg3a",
    "to": "tov",
    "turnovers": "tov",
    "minutes": "min",
    "+/-": "plus_minus",
    "plusminus": "plus_minus",
}

_MATCHUP_RE = re.compile(r"^\s*([A-Z]{2,4})\s+(vs\.?|@)\s+([A-Z]{2,4})\s*$")


def normalise_header(name: str) -> str:
    key = str(name).strip().lower().replace(" ", "_").replace("-", "_")
    return ALIASES.get(key, key)


def map_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Rename columns to canonical names. Returns (df, missing_required)."""
    renamed: dict[str, str] = {}
    seen: set[str] = set()
    for col in df.columns:
        canon = normalise_header(col)
        if canon in seen:  # keep the first occurrence of a duplicated header
            continue
        seen.add(canon)
        renamed[col] = canon
    out = df[list(renamed)].rename(columns=renamed)
    missing = [c for c in REQUIRED_COLUMNS if c not in out.columns]
    return out, missing


def season_label(dates: pd.Series) -> pd.Series:
    """NBA seasons start in autumn: Oct-2023 .. Jun-2024 -> '2023-24'."""
    start = dates.dt.year.where(dates.dt.month >= 8, dates.dt.year - 1)
    label = start.astype("Int64").astype(str) + "-" + ((start + 1) % 100).astype("Int64").astype(str).str.zfill(2)
    return label.where(dates.notna(), None)


def season_from_id(season_id: pd.Series) -> pd.Series:
    """NBA SEASON_ID '22019' (type digit + start year) -> '2019-20'; anything else -> NA."""
    s = season_id.astype("string").str.strip()
    ok = s.str.fullmatch(r"\d{5}").fillna(False)
    start = pd.to_numeric(s.str[1:5].where(ok), errors="coerce").astype("Int64")
    label = start.astype("string") + "-" + ((start + 1) % 100).astype("string").str.zfill(2)
    return label.where(ok, pd.NA)


def normalise_game_id(s: pd.Series) -> pd.Series:
    """Strip whitespace; restore leading zeros lost by spreadsheet tools.

    NBA game ids are 10-digit strings such as '0022300061'. Excel commonly
    turns these into 22300061, which would break duplicate detection.
    """
    s = s.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    numeric = s.str.fullmatch(r"\d{1,10}").fillna(False)
    return s.where(~numeric, s.str.zfill(10))


def parse_matchup(matchup: pd.Series) -> pd.DataFrame:
    """'LAL vs. BOS' -> home game vs BOS; 'LAL @ BOS' -> away at BOS."""
    parts = matchup.astype("string").str.extract(_MATCHUP_RE)
    is_home = parts[1].map(lambda v: pd.NA if pd.isna(v) else (0 if v == "@" else 1)).astype("Int64")
    return pd.DataFrame(
        {"matchup_team": parts[0], "is_home": is_home, "opponent_abbreviation": parts[2]},
        index=matchup.index,
    )


def coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    """Return a new frame with canonical dtypes and derived columns.

    Values that cannot be parsed become NA; the validator reports them.
    """
    out = pd.DataFrame(index=df.index)
    out["game_id"] = normalise_game_id(df["game_id"])
    out["team_id"] = pd.to_numeric(df["team_id"], errors="coerce").astype("Int64")
    out["team_abbreviation"] = df["team_abbreviation"].astype("string").str.strip().str.upper()
    out["team_name"] = df["team_name"].astype("string").str.strip() if "team_name" in df else pd.NA
    out["season_id"] = df["season_id"].astype("string").str.strip() if "season_id" in df else pd.NA

    dates = pd.to_datetime(df["game_date"].astype("string").str.strip(), errors="coerce", format="mixed")
    out["game_date_parsed"] = dates
    out["game_date"] = dates.dt.strftime("%Y-%m-%d")
    # SEASON_ID is authoritative (e.g. the Aug-2020 bubble games belong to 2019-20);
    # the date-based label is only a fallback when it is absent.
    out["season"] = (season_from_id(out["season_id"]).fillna(season_label(dates))
                     if "season_id" in df else season_label(dates))

    if "matchup" in df:
        out["matchup"] = df["matchup"].astype("string").str.strip()
        mp = parse_matchup(out["matchup"])
        out["matchup_team"] = mp["matchup_team"]
        out["is_home"] = mp["is_home"]
        out["opponent_abbreviation"] = mp["opponent_abbreviation"]
        # Neutral-site games (NBA Cup knockouts, international games) list the same
        # "AAA @ BBB" string on both rows. The team after "@" is the designated home team.
        listed_home = ((mp["matchup_team"] != out["team_abbreviation"])
                       & (mp["opponent_abbreviation"] == out["team_abbreviation"])
                       & (mp["is_home"] == 0))
        listed_home = listed_home.fillna(False)
        out.loc[listed_home, "opponent_abbreviation"] = mp.loc[listed_home, "matchup_team"]
        out.loc[listed_home, "is_home"] = 1
    else:
        out["matchup"] = pd.NA
        out["matchup_team"] = pd.NA
        out["is_home"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
        out["opponent_abbreviation"] = pd.NA

    out["wl"] = df["wl"].astype("string").str.strip().str.upper() if "wl" in df else pd.NA

    for col in STAT_COLUMNS:
        if col in df:
            raw = df[col].astype("string").str.strip().str.replace(",", "", regex=False)
            out[col] = pd.to_numeric(raw, errors="coerce").astype("Float64")
        else:
            out[col] = pd.Series(pd.NA, index=df.index, dtype="Float64")
    return out
