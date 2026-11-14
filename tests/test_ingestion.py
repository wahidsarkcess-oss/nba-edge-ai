from datetime import date

import pandas as pd

from nba_edge.db import db_summary, read_sql
from nba_edge.ingestion import import_csv_bytes, import_csv_file
from nba_edge.ingestion.schema_map import map_columns, normalise_game_id, parse_matchup, season_label

TODAY = date(2024, 6, 30)


def _df(sample_bytes) -> pd.DataFrame:
    import io
    return pd.read_csv(io.BytesIO(sample_bytes), dtype=str)


def _bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()


# ---------- schema mapping ----------

def test_map_columns_case_insensitive_and_aliases():
    df = pd.DataFrame(columns=["Game_ID", "TEAM_ID", "Team", "Date", "Points"])
    out, missing = map_columns(df)
    assert missing == []
    assert list(out.columns) == ["game_id", "team_id", "team_abbreviation", "game_date", "pts"]


def test_map_columns_reports_missing():
    _, missing = map_columns(pd.DataFrame(columns=["GAME_ID", "PTS"]))
    assert set(missing) == {"team_id", "team_abbreviation", "game_date"}


def test_game_id_leading_zeros_restored():
    s = normalise_game_id(pd.Series(["22300061", "0022300061", " 0022300062 ", "22300063.0"]))
    assert list(s) == ["0022300061", "0022300061", "0022300062", "0022300063"]


def test_parse_matchup():
    mp = parse_matchup(pd.Series(["LAL vs. BOS", "LAL @ BOS", "garbage"]))
    assert list(mp["is_home"].astype(object)) == [1, 0, pd.NA]
    assert list(mp["opponent_abbreviation"].astype(object))[:2] == ["BOS", "BOS"]


def test_season_label():
    s = season_label(pd.to_datetime(pd.Series(["2023-10-24", "2024-04-10", "2024-09-01"])))
    assert list(s) == ["2023-24", "2023-24", "2024-25"]


# ---------- end-to-end import ----------

def test_clean_import(db_path, sample_csv):
    rep = import_csv_file(sample_csv, db_path=db_path)
    assert rep.status == "success", rep.message
    assert rep.rows_total == 24 and rep.rows_inserted == 24
    assert rep.rows_invalid == 0 and rep.warnings == 0
    s = db_summary(db_path)
    assert s["games"] == 12 and s["teams"] == 4 and s["seasons"] == 1


def test_same_file_twice_is_skipped(db_path, sample_bytes):
    import_csv_bytes(sample_bytes, "a.csv", db_path=db_path, today=TODAY)
    rep = import_csv_bytes(sample_bytes, "a.csv", db_path=db_path, today=TODAY)
    assert rep.status == "skipped"
    assert db_summary(db_path)["team_rows"] == 24


def test_force_reimport_detects_db_duplicates(db_path, sample_bytes):
    import_csv_bytes(sample_bytes, "a.csv", db_path=db_path, today=TODAY)
    rep = import_csv_bytes(sample_bytes, "a.csv", db_path=db_path, force=True, today=TODAY)
    assert rep.rows_inserted == 0 and rep.rows_duplicate_db == 24
    assert db_summary(db_path)["team_rows"] == 24


def test_overlapping_file_inserts_only_new_rows(db_path, sample_bytes):
    df = _df(sample_bytes)
    import_csv_bytes(_bytes(df.iloc[:10]), "part1.csv", db_path=db_path, today=TODAY)
    rep = import_csv_bytes(_bytes(df.iloc[6:]), "part2.csv", db_path=db_path, today=TODAY)
    assert rep.rows_duplicate_db == 4 and rep.rows_inserted == 14
    assert db_summary(db_path)["team_rows"] == 24


def test_conflict_with_db_is_not_overwritten(db_path, sample_bytes):
    df = _df(sample_bytes)
    import_csv_bytes(sample_bytes, "a.csv", db_path=db_path, today=TODAY)
    changed = df.copy()
    changed.loc[0, "AST"] = "99"
    rep = import_csv_bytes(_bytes(changed), "b.csv", db_path=db_path, today=TODAY)
    assert rep.rows_conflict == 1 and rep.rows_inserted == 0 and rep.status == "partial"
    stored = read_sql("SELECT ast FROM team_games WHERE game_id=? AND team_id=?",
                      (df.loc[0, "GAME_ID"], int(df.loc[0, "TEAM_ID"])), path=db_path)
    assert stored["ast"].iloc[0] == float(df.loc[0, "AST"])


def test_duplicates_within_file(db_path, sample_bytes):
    df = _df(sample_bytes)
    dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    rep = import_csv_bytes(_bytes(dup), "dup.csv", db_path=db_path, today=TODAY)
    assert rep.rows_duplicate_file == 1 and rep.rows_inserted == 24
    assert "duplicate_in_file" in set(rep.issues["rule"])


def test_invalid_rows_rejected_and_logged(db_path, sample_bytes):
    df = _df(sample_bytes)
    df.loc[0, "FGM"] = "120"          # FGM > FGA -> error
    df.loc[1, "GAME_DATE"] = "not-a-date"
    rep = import_csv_bytes(_bytes(df), "bad.csv", db_path=db_path, today=TODAY)
    assert rep.status == "partial"
    assert rep.rows_invalid == 2 and rep.rows_inserted == 22
    issues = read_sql("SELECT rule, severity FROM validation_issues WHERE import_id=?",
                      (rep.import_id,), path=db_path)
    assert {"made_gt_attempted", "invalid_date"} <= set(issues["rule"])


def test_missing_required_columns_rejected(db_path, sample_bytes):
    df = _df(sample_bytes).drop(columns=["TEAM_ID"])
    rep = import_csv_bytes(_bytes(df), "nocol.csv", db_path=db_path, today=TODAY)
    assert rep.status == "rejected" and "TEAM_ID" in rep.message
    assert db_summary(db_path)["team_rows"] == 0


def test_empty_and_garbage_files(db_path):
    assert import_csv_bytes(b"", "e.csv", db_path=db_path).status == "rejected"
    assert import_csv_bytes(b"GAME_ID,TEAM_ID,TEAM_ABBREVIATION,GAME_DATE,PTS\n", "h.csv",
                            db_path=db_path).status == "rejected"


def test_import_history_recorded(db_path, sample_bytes):
    import_csv_bytes(sample_bytes, "a.csv", db_path=db_path, today=TODAY)
    hist = read_sql("SELECT * FROM imports", path=db_path)
    assert len(hist) == 1 and hist["rows_inserted"].iloc[0] == 24
