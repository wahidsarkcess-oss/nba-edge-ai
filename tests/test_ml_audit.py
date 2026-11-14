from datetime import date

import pandas as pd

from nba_edge.db import get_connection
from nba_edge.ingestion import import_csv_file
from nba_edge.ingestion.schema_map import season_from_id
from nba_edge.ml.audit import audit_database
from nba_edge.ml.config import TrainingConfig

CFG = TrainingConfig(min_games_per_season=50)


def test_empty_database_blocks_training(db_path):
    a = audit_database(db_path, CFG)
    assert not a.ready and "no games" in a.blocking[0]


def test_single_season_blocks_training(db_path, sample_csv):
    import_csv_file(sample_csv, db_path=db_path)
    a = audit_database(db_path, TrainingConfig(min_games_per_season=1))
    assert not a.ready
    assert any("complete season" in b for b in a.blocking)


def test_multi_season_league_is_ready(league_db):
    a = audit_database(league_db, CFG)
    assert a.ready, a.blocking
    assert a.complete_seasons == ["2016-17", "2017-18", "2018-19", "2019-20"]
    assert a.game_structure["well_formed"] == a.game_structure["games"] == 448
    assert a.features_generated is False  # Phase 1 store not built -> warning, not a block
    assert any("feature store" in w for w in a.warnings)


def test_in_progress_season_not_complete(league_db):
    a = audit_database(league_db, CFG, today=date(2020, 3, 1))
    assert "2019-20" in a.incomplete_seasons and "2019-20" not in a.complete_seasons


def test_malformed_games_detected(league_db):
    with get_connection(league_db) as conn:
        gids = [r[0] for r in conn.execute("SELECT DISTINCT game_id FROM team_games LIMIT 30")]
        conn.executemany("UPDATE team_games SET is_home=1 WHERE game_id=?", [(g,) for g in gids])
    a = audit_database(league_db, CFG)
    assert a.game_structure["home_away_unresolved"] == 30
    assert not a.ready  # 30/448 > 2%


def test_missing_statistics_block(league_db):
    with get_connection(league_db) as conn:
        conn.execute("UPDATE team_games SET tov=NULL WHERE rowid % 5 = 0")
    a = audit_database(league_db, CFG)
    assert not a.ready and any("TOV" in b for b in a.blocking)
    assert int(a.missing_stats.set_index("column").loc["tov", "missing"]) > 0


def test_season_from_id():
    s = season_from_id(pd.Series(["22019", "42023", "2019-20", None]))
    assert list(s.astype(object)) == ["2019-20", "2023-24", pd.NA, pd.NA]


def test_bubble_games_keep_season_id(db_path, sample_bytes):
    """Games played in Aug 2020 with SEASON_ID 22019 belong to 2019-20, not 2020-21."""
    import io
    from nba_edge.db import read_sql
    from nba_edge.ingestion import import_csv_bytes
    df = pd.read_csv(io.BytesIO(sample_bytes), dtype=str)
    df["SEASON_ID"] = "22019"
    df["GAME_DATE"] = "2020-08-05"
    import_csv_bytes(df.to_csv(index=False).encode(), "bubble.csv", db_path=db_path)
    assert set(read_sql("SELECT DISTINCT season FROM team_games", path=db_path)["season"]) == {"2019-20"}


def test_neutral_site_designated_home(db_path, sample_bytes):
    """NBA Cup / neutral games list 'AAA @ BBB' on both rows; BBB is the designated home team."""
    import io
    from nba_edge.db import read_sql
    from nba_edge.ingestion import import_csv_bytes
    df = pd.read_csv(io.BytesIO(sample_bytes), dtype=str)
    home_row = df.index[df["MATCHUP"].str.contains("vs.")][0]
    gid = df.loc[home_row, "GAME_ID"]
    away_row = df.index[(df["GAME_ID"] == gid) & (df.index != home_row)][0]
    df.loc[home_row, "MATCHUP"] = df.loc[away_row, "MATCHUP"]  # both rows now "AWAY @ HOME"
    rep = import_csv_bytes(df.to_csv(index=False).encode(), "neutral.csv", db_path=db_path)
    assert "matchup_team_mismatch" not in set(rep.issues["rule"])
    rows = read_sql("SELECT team_abbreviation, is_home, opponent_abbreviation FROM team_games WHERE game_id=?",
                    (gid,), path=db_path).set_index("team_abbreviation")
    assert sorted(rows["is_home"].tolist()) == [0, 1]
    assert rows.loc[df.loc[home_row, "TEAM_ABBREVIATION"], "opponent_abbreviation"] == \
        df.loc[away_row, "TEAM_ABBREVIATION"]
