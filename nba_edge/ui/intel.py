"""Shared building blocks for the intelligence pages: cached reads, metrics that always carry their sample size,
filters and the calibration chart. Read-only."""

from __future__ import annotations

from datetime import date

import altair as alt
import pandas as pd
import streamlit as st

from nba_edge import intelligence as I
from nba_edge.active_models import active_champions, short_version
from nba_edge.ui import palette as P
from nba_edge.ui.data import db_key

ACCENT, MUTED = P.GOLD, P.RULE
PERIOD_LABELS = {"daily": "Daily", "weekly": "Weekly", "monthly": "Monthly", "all-time": "All-time"}


@st.cache_data(ttl=600, show_spinner="Loading settled outcomes...")
def records(db: str) -> pd.DataFrame:
    return I.records()


@st.cache_data(ttl=600, show_spinner=False)
def context(db: str, game_ids: tuple) -> pd.DataFrame:
    return I.game_context(game_ids=set(game_ids))


@st.cache_data(ttl=600, show_spinner=False)
def coverage(db: str) -> dict:
    return I.coverage()


@st.cache_data(ttl=300, show_spinner=False)
def champions() -> dict:
    return active_champions()


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Settled records and the pre-game context of their games."""
    rec = records(db_key())
    ctx = context(db_key(), tuple(sorted(rec["game_id"].unique()))) if len(rec) else pd.DataFrame()
    return rec, ctx


def fmt(value, kind: str = "pct") -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "–"
    return {"pct": f"{value:.1%}", "pts": f"{value:.1f}", "signed_pts": f"{value:+.1f}", "num": f"{value:.3f}",
            "units": f"{value:+.2f} u", "signed_pct": f"{value:+.1%}", "int": f"{int(value):,}"}[kind]


def stat(label: str, value, n, kind: str = "pct", help: str | None = None) -> None:
    """A metric whose label carries its sample size; no data shows '–', never 0."""
    st.metric(f"{label} · n={int(n or 0):,}", fmt(value, kind) if n else "–", border=True, help=help)


def stats(items: list[tuple]) -> None:
    with st.container(horizontal=True):
        for it in items:
            stat(*it)


def market_label(market: str) -> str:
    return I.MARKET_LABELS[market]


def version_picker(rec: pd.DataFrame, market: str, key: str, allow_history: bool = True) -> str | None:
    """Model version for one market; defaults to the active champion. Picking an older version only changes
    what is displayed, never the champion."""
    active = champions()[market]["version"]
    versions = I.model_versions(rec, market) if allow_history else []
    options = list(dict.fromkeys([active, *versions]))
    if len(options) == 1:
        st.caption(f"Model: **{short_version(active)}** (active for {market_label(market)})")
        return active
    return st.selectbox("Model version", options, key=key,
                        format_func=lambda v: f"{v} (active)" if v == active else f"{v} (history)")


def date_filters(rec: pd.DataFrame, key: str) -> tuple[date | None, date | None]:
    if rec.empty:
        return None, None
    lo, hi = rec["game_date"].min().date(), rec["game_date"].max().date()
    picked = st.date_input("Game dates", (lo, hi), min_value=lo, max_value=hi, key=key, width=260)
    if isinstance(picked, (tuple, list)) and len(picked) == 2:
        return picked[0], picked[1]
    return lo, hi


def calibration_chart(cal: pd.DataFrame) -> None:
    if cal.empty:
        st.caption("No probabilities with a graded outcome yet.")
        return
    diag = alt.Chart(pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})).mark_line(strokeDash=[4, 4], color=MUTED) \
        .encode(x="x:Q", y="y:Q")
    pts = alt.Chart(cal).mark_circle(color=ACCENT, opacity=0.9).encode(
        x=alt.X("avg_prob:Q", title="Stated probability", scale=alt.Scale(domain=[0.3, 1]),
                axis=alt.Axis(format="%")),
        y=alt.Y("hit_rate:Q", title="Realised hit rate", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        size=alt.Size("n:Q", title="Sample size"), tooltip=["bucket", "n", alt.Tooltip("avg_prob", format=".1%"),
                                                            alt.Tooltip("hit_rate", format=".1%")])
    c1, c2 = st.columns([3, 2])
    c1.altair_chart(diag + pts, width="stretch")
    c2.dataframe(cal, hide_index=True, column_config={
        "bucket": "Confidence", "n": "Sample", "avg_prob": st.column_config.NumberColumn("Stated", format="percent"),
        "hit_rate": st.column_config.NumberColumn("Realised", format="percent"),
        "gap": st.column_config.NumberColumn("Gap", format="%+.3f")})


COLS = {
    "market": "Market", "model_version": "Model", "settled": "Settled", "n": "Games", "graded": "Graded",
    "accuracy": st.column_config.NumberColumn("Accuracy", format="percent"), "accuracy_n": "n (acc.)",
    "brier": st.column_config.NumberColumn("Brier", format="%.3f"),
    "log_loss": st.column_config.NumberColumn("Log loss", format="%.3f"),
    "ece": st.column_config.NumberColumn("ECE", format="%.3f"), "prob_n": "n (prob.)",
    "mae": st.column_config.NumberColumn("MAE", format="%.1f"),
    "rmse": st.column_config.NumberColumn("RMSE", format="%.1f"),
    "bias": st.column_config.NumberColumn("Bias", format="%+.1f"), "error_n": "n (error)",
    "bets": "Bets", "units": st.column_config.NumberColumn("Units", format="%+.2f"),
    "roi": st.column_config.NumberColumn("ROI", format="percent"),
    "clv_mean": st.column_config.NumberColumn("CLV", format="%+.3f"), "clv_n": "n (CLV)",
    "max_drawdown": st.column_config.NumberColumn("Max DD", format="%.1f"),
    "team": "Team", "group": "Group", "split": "Split", "matchup": "Matchup", "rank": "Rank",
    "sample_ok": st.column_config.CheckboxColumn("Rankable", help=f"At least {I.MIN_TEAM_SAMPLE} games"),
}


def table(df: pd.DataFrame, **kw) -> None:
    st.dataframe(df, hide_index=True, width="stretch", column_config={k: v for k, v in COLS.items() if k in df},
                 **kw)


def no_data(msg: str = "No settled outcomes for this selection yet.") -> None:
    st.info(msg, icon=":material/hourglass_empty:")
