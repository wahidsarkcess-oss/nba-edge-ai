"""Row-level and game-level validation for normalised team game logs.

Severity
--------
error    Row is rejected (not inserted).
warning  Row is kept; the issue is recorded for review in the Data Center.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import pandas as pd

PCT_TOLERANCE = 0.0015
# completed NBA games have 240 team minutes (265, 290, ... with overtime); sources round to 238-242
MIN_COMPLETE_TEAM_MINUTES = 235


@dataclass
class ValidationResult:
    valid: pd.DataFrame
    issues: pd.DataFrame
    error_rows: set[int] = field(default_factory=set)

    @property
    def n_errors(self) -> int:
        return int((self.issues["severity"] == "error").sum()) if len(self.issues) else 0

    @property
    def n_warnings(self) -> int:
        return int((self.issues["severity"] == "warning").sum()) if len(self.issues) else 0


ISSUE_COLUMNS = ["row_number", "game_id", "severity", "rule", "message"]


class _Collector:
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.records: list[dict] = []

    def add(self, mask: pd.Series, severity: str, rule: str, message) -> None:
        mask = mask.fillna(False).astype(bool)
        if not mask.any():
            return
        for idx in mask[mask].index:
            row = self.df.loc[idx]
            msg = message(row) if callable(message) else message
            self.records.append(
                {
                    "row_number": int(row["row_number"]),
                    "game_id": None if pd.isna(row["game_id"]) else str(row["game_id"]),
                    "severity": severity,
                    "rule": rule,
                    "message": msg,
                }
            )


def validate(
    df: pd.DataFrame,
    today: date | None = None,
    present_columns: set[str] | None = None,
) -> ValidationResult:
    """Validate a frame produced by ``schema_map.coerce_types``.

    ``df`` must contain a ``row_number`` column (1-based source row).
    ``present_columns`` lists canonical columns that existed in the source
    file; consistency checks only run on columns that were really supplied.
    """
    today = today or date.today()
    c = _Collector(df)

    def _present(_df: pd.DataFrame, *cols: str) -> bool:
        return all(col in _df.columns for col in cols) and (
            present_columns is None or all(col in present_columns for col in cols)
        )

    # ---------------- row-level errors ----------------
    c.add(df["game_id"].isna() | (df["game_id"] == ""), "error", "missing_game_id", "GAME_ID is missing")
    c.add(df["team_id"].isna(), "error", "invalid_team_id", "TEAM_ID is missing or not an integer")
    c.add(df["team_abbreviation"].isna() | (df["team_abbreviation"] == ""), "error",
          "missing_team", "TEAM_ABBREVIATION is missing")
    c.add(df["game_date_parsed"].isna(), "error", "invalid_date", "GAME_DATE is missing or unparseable")
    c.add(df["pts"].isna(), "error", "missing_pts", "PTS is missing or not numeric")

    counting = ["pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb",
                "ast", "stl", "blk", "tov", "pf", "min"]
    for col in counting:
        c.add(df[col] < 0, "error", "negative_stat", lambda r, col=col: f"{col.upper()} is negative ({r[col]})")

    for made, att in (("fgm", "fga"), ("fg3m", "fg3a"), ("ftm", "fta")):
        c.add(df[made] > df[att], "error", "made_gt_attempted",
              lambda r, m=made, a=att: f"{m.upper()} ({r[m]:g}) exceeds {a.upper()} ({r[a]:g})")
    c.add(df["fg3m"] > df["fgm"], "error", "fg3m_gt_fgm",
          lambda r: f"FG3M ({r['fg3m']:g}) exceeds FGM ({r['fgm']:g})")

    if _present(df, "wl"):
        bad_wl = df["wl"].notna() & ~df["wl"].isin(["W", "L"])
        c.add(bad_wl, "error", "invalid_wl", lambda r: f"WL must be W or L, got '{r['wl']}'")
        # guard: a source that reports results but leaves WL empty is describing an unfinished game
        c.add(df["wl"].isna(), "error", "incomplete_game",
              "WL is empty although the file reports results: the game is not finished (in-progress snapshot); "
              "it will be imported once the final result is available")

    if _present(df, "min"):
        # guard: a completed game has at least 240 team minutes (5 x 48; sources round to 238-242)
        c.add(df["min"].notna() & (df["min"] < MIN_COMPLETE_TEAM_MINUTES), "error", "incomplete_game",
              lambda r: f"MIN {r['min']:g} is below {MIN_COMPLETE_TEAM_MINUTES} team minutes: the game is not "
                        "finished (in-progress snapshot); it will be imported once the final result is available")

    # ---------------- row-level warnings ----------------
    c.add(df["game_date_parsed"].dt.date > today, "warning", "future_date",
          lambda r: f"GAME_DATE {r['game_date']} is in the future")

    if _present(df, "fgm", "fg3m", "ftm"):
        expected = 2 * df["fgm"] + df["fg3m"] + df["ftm"]
        c.add(expected.notna() & (expected != df["pts"]), "warning", "pts_mismatch",
              lambda r: f"PTS {r['pts']:g} != 2*FGM+FG3M+FTM ({2*r['fgm']+r['fg3m']+r['ftm']:g})")

    if _present(df, "oreb", "dreb", "reb"):
        c.add((df["oreb"] + df["dreb"]) != df["reb"], "warning", "reb_mismatch",
              lambda r: f"REB {r['reb']:g} != OREB+DREB ({r['oreb'] + r['dreb']:g})")

    for made, att, pct in (("fgm", "fga", "fg_pct"), ("fg3m", "fg3a", "fg3_pct"), ("ftm", "fta", "ft_pct")):
        if _present(df, made, att, pct):
            calc = df[made] / df[att].where(df[att] > 0)
            c.add((calc - df[pct]).abs() > PCT_TOLERANCE, "warning", "pct_mismatch",
                  lambda r, m=made, a=att, p=pct: f"{p.upper()} {r[p]} != {m.upper()}/{a.upper()}")

    if _present(df, "matchup"):
        c.add(df["matchup"].notna() & df["matchup_team"].isna(), "warning", "matchup_format",
              lambda r: f"MATCHUP '{r['matchup']}' not in 'AAA vs. BBB' / 'AAA @ BBB' form")
        # A neutral-site designated home team reads "OPP @ TEAM"; coerce_types already
        # resolved that case by setting opponent_abbreviation = matchup_team.
        def _b(s: pd.Series) -> pd.Series:  # NA-safe plain bool (mixed masked/arrow bools can't be combined)
            return s.astype("boolean").fillna(False).astype(bool)

        team_in_matchup = _b(df["matchup_team"] == df["team_abbreviation"]) | (
            _b(df["is_home"] == 1) & _b(df["opponent_abbreviation"] == df["matchup_team"]))
        c.add(df["matchup_team"].notna() & ~team_in_matchup.fillna(False), "warning",
              "matchup_team_mismatch",
              lambda r: f"MATCHUP team {r['matchup_team']} != TEAM_ABBREVIATION {r['team_abbreviation']}")

    row_errors = {rec["row_number"] for rec in c.records if rec["severity"] == "error"}
    ok = df[~df["row_number"].isin(row_errors)]

    # ---------------- game-level checks (on rows that passed) ----------------
    _game_checks(ok, c)

    issues = pd.DataFrame(c.records, columns=ISSUE_COLUMNS)
    error_rows = set(issues.loc[issues["severity"] == "error", "row_number"].astype(int)) if len(issues) else set()
    valid = df[~df["row_number"].isin(error_rows)].copy()
    return ValidationResult(valid=valid, issues=issues, error_rows=error_rows)


def _game_checks(ok: pd.DataFrame, c: _Collector) -> None:
    if ok.empty:
        return
    dedup = ok.drop_duplicates(subset=["game_id", "team_id"])
    sizes = dedup.groupby("game_id")["team_id"].transform("count")
    c.add(ok["game_id"].map(dedup.groupby("game_id").size()) == 1, "warning", "single_side",
          "Only one team's row for this game is present in the file")
    many = ok["game_id"].map(dedup.groupby("game_id").size()) > 2
    c.add(many, "error", "too_many_teams", "More than two distinct teams share this GAME_ID")

    pairs = dedup[sizes == 2]
    if pairs.empty:
        return
    opp = pairs[["game_id", "team_id", "pts", "wl", "game_date", "plus_minus"]].merge(
        pairs[["game_id", "team_id", "pts", "wl", "game_date"]],
        on="game_id", suffixes=("", "_opp"),
    )
    opp = opp[opp["team_id"] != opp["team_id_opp"]].set_index(["game_id", "team_id"])
    key = pd.MultiIndex.from_frame(ok[["game_id", "team_id"]])
    aligned = opp.reindex(key)
    aligned.index = ok.index

    c.add(aligned["game_date"] != aligned["game_date_opp"], "warning", "date_mismatch",
          "Two sides of this game have different dates")
    c.add(aligned["pts"] == aligned["pts_opp"], "warning", "tied_score", "Final score is tied")
    c.add(aligned["wl"].notna() & (aligned["wl"] == aligned["wl_opp"]), "warning", "wl_conflict",
          "Both teams have the same WL result")
    wrong_winner = ((aligned["wl"] == "W") & (aligned["pts"] < aligned["pts_opp"])) | (
        (aligned["wl"] == "L") & (aligned["pts"] > aligned["pts_opp"])
    )
    c.add(wrong_winner, "warning", "wl_vs_score", "WL result disagrees with the final score")
    pm_bad = aligned["plus_minus"].notna() & ((aligned["pts"] - aligned["pts_opp"] - aligned["plus_minus"]).abs() > 0.5)
    c.add(pm_bad, "warning", "plus_minus_mismatch", "PLUS_MINUS != PTS - opponent PTS")
