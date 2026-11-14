import io
from datetime import date

import pandas as pd

from nba_edge.ingestion.csv_importer import prepare

TODAY = date(2024, 6, 30)


def _validate(df: pd.DataFrame):
    raw = pd.read_csv(io.BytesIO(df.to_csv(index=False).encode()), dtype=str)
    res, missing = prepare(raw, today=TODAY)
    assert not missing
    return res


def _rules(res) -> set[str]:
    return set(res.issues["rule"])


def _load(sample_bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(sample_bytes), dtype=str)


def test_clean_fixture_has_no_issues(sample_bytes):
    res = _validate(_load(sample_bytes))
    assert res.issues.empty
    assert len(res.valid) == 24


def test_negative_stat_is_error(sample_bytes):
    df = _load(sample_bytes)
    df.loc[3, "STL"] = "-1"
    res = _validate(df)
    assert "negative_stat" in _rules(res) and 4 in res.error_rows


def test_fg3m_greater_than_fgm(sample_bytes):
    df = _load(sample_bytes)
    df.loc[0, "FG3M"] = str(int(df.loc[0, "FGM"]) + 1)
    df.loc[0, "FG3A"] = "60"
    assert "fg3m_gt_fgm" in _rules(_validate(df))


def test_invalid_wl(sample_bytes):
    df = _load(sample_bytes)
    df.loc[0, "WL"] = "X"
    assert "invalid_wl" in _rules(_validate(df))


def test_pts_mismatch_is_warning_row_kept(sample_bytes):
    df = _load(sample_bytes)
    df.loc[0, "PTS"] = str(int(df.loc[0, "PTS"]) + 1)
    res = _validate(df)
    sev = res.issues.set_index("rule")["severity"]
    assert sev["pts_mismatch"] == "warning"
    assert len(res.valid) == 24  # warnings do not drop rows


def test_reb_and_pct_mismatch(sample_bytes):
    df = _load(sample_bytes)
    df.loc[0, "REB"] = "1"
    df.loc[1, "FG_PCT"] = "0.999"
    assert {"reb_mismatch", "pct_mismatch"} <= _rules(_validate(df))


def test_future_date_warning(sample_bytes):
    df = _load(sample_bytes)
    df.loc[0, "GAME_DATE"] = "2030-01-01"
    assert "future_date" in _rules(_validate(df))


def test_matchup_checks(sample_bytes):
    df = _load(sample_bytes)
    df.loc[0, "MATCHUP"] = "nonsense"
    df.loc[1, "MATCHUP"] = "ZZZ @ AAA"
    assert {"matchup_format", "matchup_team_mismatch"} <= _rules(_validate(df))


def test_single_side_game(sample_bytes):
    df = _load(sample_bytes).iloc[1:]
    assert "single_side" in _rules(_validate(df))


def test_wl_conflict_and_plus_minus(sample_bytes):
    df = _load(sample_bytes)
    df.loc[1, "WL"] = df.loc[0, "WL"]
    df.loc[2, "PLUS_MINUS"] = "50"
    rules = _rules(_validate(df))
    assert "wl_conflict" in rules and "plus_minus_mismatch" in rules


def test_too_many_teams(sample_bytes):
    df = _load(sample_bytes)
    extra = df.iloc[[2]].copy()
    extra["GAME_ID"] = df.loc[0, "GAME_ID"]
    res = _validate(pd.concat([df, extra], ignore_index=True))
    assert "too_many_teams" in _rules(res)


def test_optional_columns_missing_skips_consistency_checks(sample_bytes):
    df = _load(sample_bytes)[["GAME_ID", "TEAM_ID", "TEAM_ABBREVIATION", "GAME_DATE", "PTS"]]
    res = _validate(df)
    assert res.issues.empty and len(res.valid) == 24
