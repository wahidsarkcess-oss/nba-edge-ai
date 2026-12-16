"""Cached database reads for the Streamlit pages.

All loaders take the DB path as an argument so the cache is keyed per
database. Any write (import, rebuild, reset) must call ``clear_caches``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from nba_edge.config import get_db_path
from nba_edge.db import db_summary, read_sql
from nba_edge.features import load_features, load_team_games


def db_key() -> str:
    return str(get_db_path())


@st.cache_data(show_spinner=False)
def summary(db: str) -> dict:
    return db_summary(path=_p(db))


@st.cache_data(show_spinner=False)
def team_games(db: str) -> pd.DataFrame:
    return load_team_games(_p(db))


@st.cache_data(show_spinner=False)
def features(db: str) -> pd.DataFrame:
    return load_features(_p(db))


@st.cache_data(show_spinner=False)
def import_history(db: str) -> pd.DataFrame:
    return read_sql("SELECT * FROM imports ORDER BY import_id DESC", path=_p(db))


@st.cache_data(show_spinner=False)
def issues_for(db: str, import_id: int) -> pd.DataFrame:
    return read_sql(
        "SELECT row_number, game_id, severity, rule, message FROM validation_issues "
        "WHERE import_id=? ORDER BY severity, row_number",
        (import_id,), path=_p(db),
    )


def seasons(db: str) -> list[str]:
    tg = team_games(db)
    return sorted(tg["season"].dropna().unique(), reverse=True) if not tg.empty else []


def clear_caches() -> None:
    st.cache_data.clear()


def _p(db: str):
    from pathlib import Path
    return Path(db)


# ---------------------------------------------------------------- Phase 2 (ML) loaders

@st.cache_data(show_spinner="Auditing database…")
def audit(db: str, fingerprint: tuple):
    """fingerprint (row counts) busts the cache whenever the data changes."""
    from nba_edge.ml.audit import audit_database
    return audit_database(_p(db)).to_dict()


@st.cache_data(show_spinner="Building pre-game matchup features…", max_entries=2)
def matchups(db: str, fingerprint: tuple) -> pd.DataFrame:
    from nba_edge.ml.training import load_matchups
    return load_matchups(_p(db))[0]


@st.cache_data(show_spinner=False)
def elo_table(db: str, fingerprint: tuple) -> pd.DataFrame:
    from nba_edge.ml.elo import current_ratings
    return current_ratings(team_games(db))


def fingerprint(db: str) -> tuple:
    s = summary(db)
    return (s["team_rows"], s["games"], s["last_date"], s["imports"])


@st.cache_data(show_spinner=False)
def model_metadata(version: str) -> dict | None:
    from nba_edge.ml.registry import load_metadata
    return load_metadata(version)


@st.cache_data(show_spinner=False)
def test_predictions(version: str) -> pd.DataFrame:
    from nba_edge.ml.registry import load_test_predictions
    return load_test_predictions(version)


# ---------------------------------------------------------------- Phase 3 loaders

@st.cache_data(show_spinner=False, ttl=60)
def fixtures_between(db: str, start: str, end: str) -> pd.DataFrame:
    from nba_edge.fixtures import load_fixtures
    return load_fixtures(_p(db), start, end)


@st.cache_data(show_spinner="Loading player box scores…", max_entries=4)
def player_games(db: str, fingerprint: tuple, season: str) -> pd.DataFrame:
    from nba_edge.players.stats import load_player_games
    return load_player_games(_p(db), season=season)


@st.cache_data(show_spinner=False)
def player_seasons(db: str, fingerprint: tuple) -> list[str]:
    from nba_edge.db import read_sql
    return read_sql("SELECT DISTINCT season FROM player_games ORDER BY season DESC", path=_p(db))["season"].tolist()


def player_fingerprint(db: str) -> tuple:
    from nba_edge.db import read_sql
    r = read_sql("SELECT COUNT(*) n, MAX(game_date) d FROM player_games", path=_p(db)).iloc[0]
    return (int(r["n"]), r["d"])


@st.cache_data(show_spinner="Computing expected rotation…", ttl=300)
def expected_lineup(db: str, fingerprint: tuple, team_id: int, game_date: str) -> pd.DataFrame:
    from nba_edge.ml.lineup import expected_lineup as _el
    return _el(team_id, game_date, _p(db))


def teams(db: str) -> pd.DataFrame:
    tg = team_games(db)
    return (tg.sort_values("game_date").groupby("team_id")[["team_abbreviation", "team_name"]].last()
            .sort_values("team_abbreviation"))


@st.cache_data(show_spinner=False, ttl=600)
def label_rates(db: str) -> dict:
    """Live won/settled counts per confidence label, per model version ({version: {label: {...}}})."""
    from nba_edge.ml.live_calibration import label_hit_rates
    try:
        vers = read_sql("SELECT DISTINCT model_version FROM predictions WHERE settled_at IS NOT NULL",
                        path=Path(db))["model_version"]
    except Exception:
        return {}
    return {v: label_hit_rates(v, Path(db)) for v in vers}


def with_label_rates(rows: pd.DataFrame, db: str) -> pd.DataFrame:
    """Add ``conf_text`` ('lean · 60% live (48)') to prediction rows for the cards."""
    from nba_edge.ml.live_calibration import label_chip_text
    if rows is None or len(rows) == 0 or "uncertainty" not in rows or "model_version" not in rows:
        return rows
    rates = label_rates(db)
    return rows.assign(conf_text=[label_chip_text(str(u or ""), rates.get(v, {})) if u else ""
                                  for u, v in zip(rows["uncertainty"], rows["model_version"])])
