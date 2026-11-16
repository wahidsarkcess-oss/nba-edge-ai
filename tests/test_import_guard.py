"""Importer guard against in-progress snapshots and the auditable conflict trail (temporary databases only)."""

import io
from datetime import date

import pandas as pd

from nba_edge.db import get_connection, read_sql
from nba_edge.ingestion import import_csv_bytes

TODAY = date(2024, 6, 30)


def _df(sample_bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(sample_bytes), dtype=str, keep_default_na=False)


def _bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()


def _issues(db, import_id):
    return read_sql("SELECT game_id, severity, rule, message FROM validation_issues WHERE import_id=?",
                    (import_id,), path=db)


def test_in_progress_snapshot_is_rejected(db_path, sample_bytes):
    """The 0022600237 pattern: WL empty, a few team minutes played."""
    df = _df(sample_bytes)
    gid = df.loc[0, "GAME_ID"]
    live = df.copy()
    live.loc[live["GAME_ID"] == gid, ["WL", "MIN"]] = ["", "36"]
    rep = import_csv_bytes(_bytes(live), "live.csv", db_path=db_path, today=TODAY)
    assert rep.rows_invalid == 2 and rep.rows_inserted == len(df) - 2
    iss = _issues(db_path, rep.import_id)
    assert set(iss.loc[iss["game_id"] == gid, "rule"]) >= {"incomplete_game"}
    assert read_sql("SELECT COUNT(*) n FROM team_games WHERE game_id=?", (gid,), path=db_path)["n"].iloc[0] == 0
    # once final, the same game imports normally
    rep2 = import_csv_bytes(sample_bytes, "final.csv", db_path=db_path, today=TODAY)
    assert rep2.rows_inserted == 2 and rep2.rows_conflict == 0


def test_empty_wl_alone_and_low_minutes_alone_are_rejected(db_path, sample_bytes):
    df = _df(sample_bytes)
    a = df.copy()
    a.loc[0, "WL"] = ""             # tied at the end of regulation: 240 minutes but no result yet
    a.loc[2, "MIN"] = "200"         # fourth quarter, WL already filled by a sloppy source
    rep = import_csv_bytes(_bytes(a), "a.csv", db_path=db_path, today=TODAY)
    rules = _issues(db_path, rep.import_id)
    assert (rules["rule"] == "incomplete_game").sum() == 2 and rep.rows_invalid == 2


def test_completed_and_overtime_games_are_accepted(db_path, sample_bytes):
    df = _df(sample_bytes)
    df.loc[df["GAME_ID"] == df.loc[0, "GAME_ID"], "MIN"] = "265"
    df.loc[df["GAME_ID"] == df.loc[2, "GAME_ID"], "MIN"] = "238"
    rep = import_csv_bytes(_bytes(df), "ot.csv", db_path=db_path, today=TODAY)
    assert rep.rows_invalid == 0 and rep.rows_inserted == len(df)


def test_files_without_wl_or_min_columns_are_unaffected(db_path, sample_bytes):
    df = _df(sample_bytes).drop(columns=["WL", "MIN"])
    rep = import_csv_bytes(_bytes(df), "slim.csv", db_path=db_path, today=TODAY)
    assert rep.rows_invalid == 0 and rep.rows_inserted == len(df)


def test_conflict_records_every_difference_and_keeps_stored(db_path, sample_bytes):
    df = _df(sample_bytes)
    import_csv_bytes(sample_bytes, "a.csv", db_path=db_path, today=TODAY)
    changed = df.copy()
    changed.loc[0, ["AST", "STL"]] = ["99", "1"]
    rep = import_csv_bytes(_bytes(changed), "b.csv", db_path=db_path, today=TODAY)
    iss = _issues(db_path, rep.import_id)
    row = iss[iss["rule"] == "conflict_with_db"].iloc[0]
    assert f"ast {float(df.loc[0, 'AST']):g}->99" in row["message"] and "stl " in row["message"]
    assert "stored record kept" in row["message"]
    stored = read_sql("SELECT ast FROM team_games WHERE game_id=? AND team_id=?",
                      (df.loc[0, "GAME_ID"], int(df.loc[0, "TEAM_ID"])), path=db_path)
    assert stored["ast"].iloc[0] == float(df.loc[0, "AST"])


def test_conflict_with_stored_incomplete_snapshot_is_flagged(db_path, sample_bytes):
    """A legacy in-progress row (stored before the guard existed) is highlighted when the final arrives."""
    df = _df(sample_bytes)
    import_csv_bytes(sample_bytes, "a.csv", db_path=db_path, today=TODAY)
    gid, tid = df.loc[0, "GAME_ID"], int(df.loc[0, "TEAM_ID"])
    with get_connection(db_path) as conn:
        conn.execute("UPDATE team_games SET wl=NULL, min=36, pts=7, row_hash='legacy' WHERE game_id=? AND team_id=?",
                     (gid, tid))
    rep = import_csv_bytes(sample_bytes, "final.csv", db_path=db_path, today=TODAY, force=True)
    iss = _issues(db_path, rep.import_id)
    flagged = iss[iss["rule"] == "conflict_stored_incomplete"]
    assert len(flagged) == 1 and "pts 7->" in flagged.iloc[0]["message"] and "min 36->240" in flagged.iloc[0]["message"]
    assert read_sql("SELECT pts FROM team_games WHERE game_id=? AND team_id=?", (gid, tid),
                    path=db_path)["pts"].iloc[0] == 7          # never silently overwritten
