"""Shared pieces for the Prediction Terminal pages (part 6): provenance labels, freshness lines, cached reads of the
heavier engines and small tables. Read-only: nothing here writes, places bets or touches saved accumulators."""

from __future__ import annotations

import os
from datetime import UTC, date, datetime, timedelta

import pandas as pd
import streamlit as st

from nba_edge import terminal as T
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.ui.data import db_key

_edge_source_mtime = os.path.getmtime(__file__)   # for ui.fresh: loaded again only when an update changed this file
KIND_BADGE = {"prediction": ("Prediction", "blue", ":material/schedule:"),
              "settled": ("Settled result", "green", ":material/task_alt:"),
              "hypothetical": ("Hypothetical", "orange", ":material/science:")}


def kind(k: str, note: str | None = None) -> None:
    """A coloured label saying what kind of number follows (prediction, settled result or hypothetical)."""
    label, color, icon = KIND_BADGE[k]
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.badge(label, icon=icon, color=color)
        st.caption(note or T.KINDS[k][1])


def legend() -> None:
    with st.expander("What the labels mean", icon=":material/info:"):
        for k in ("prediction", "settled", "hypothetical"):
            label, color, icon = KIND_BADGE[k]
            st.markdown(f":{color}-badge[{icon} {label}] {T.KINDS[k][1]}")
        st.caption("Every figure comes from stored records. Where nothing is stored the page says so and shows a "
                   "dash, never a made-up number.")


def empty(msg: str) -> None:
    st.info(msg, icon=":material/hourglass_empty:")


def as_of(ts, label: str = "Data as of") -> None:
    if ts is None or (isinstance(ts, float) and pd.isna(ts)):
        st.caption(f"{label}: no stored record")
        return
    st.caption(f"{label}: {kickoff_gh(ts)} (Ghana time)")


def pct(v, digits: int = 1) -> str:
    return "–" if v is None or (isinstance(v, float) and pd.isna(v)) else f"{v:.{digits}%}"


def num(v, fmt: str = "{:.3f}") -> str:
    return "–" if v is None or (isinstance(v, float) and pd.isna(v)) else fmt.format(v)


def metric(label: str, value: str, n: int | None = None, help: str | None = None, delta=None,
           delta_color: str = "normal") -> None:
    """A metric whose label carries its sample size when it has one; no data shows a dash."""
    lab = f"{label} · n={int(n):,}" if n is not None else label
    st.metric(lab, value if (n is None or n) else "–", border=True, help=help, delta=delta, delta_color=delta_color)


def day_picker(key: str, today: date) -> date:
    choice = st.segmented_control("Day", ["Yesterday", "Today", "Tomorrow"], default="Today", key=key)
    return today + pd.Timedelta(days={"Yesterday": -1, "Tomorrow": 1}.get(choice or "Today", 0))


# ---------------------------------------------------------------- cached reads (keyed by the database path)

@st.cache_data(ttl=300, show_spinner=False)
def fixtures(db: str, day: date) -> pd.DataFrame:
    return pd.concat([T.nba_fixtures(day), T.football_fixtures(day)], ignore_index=True)


@st.cache_data(ttl=300, show_spinner=False)
def predictions(db: str, start: date, end: date) -> pd.DataFrame:
    return T.predictions(start, end)


@st.cache_data(ttl=1800, show_spinner=False)
def combined_record(db: str) -> dict:
    from nba_edge import combined_chance
    return combined_chance.record()


@st.cache_data(ttl=300, show_spinner=False)
def freshness(db: str) -> pd.DataFrame:
    return T.freshness()


@st.cache_data(ttl=600, show_spinner=False)
def model_health(db: str) -> dict:
    return T.model_health()


@st.cache_data(ttl=600, show_spinner=False)
def settled(db: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    return T.settled_nba(), T.settled_football()


@st.cache_resource(ttl=120, max_entries=1, show_spinner="Replaying settled games against stored prices...")
def _market_history(db: str) -> dict:
    """Every settled game with the prices it could have used: the slow part of the board, the backtest and the
    market scores, so it is built once per page load and shared (all three only read it). Held as a resource,
    not copied, because it is large; kept two minutes only, so a later rebuild still sees newly settled games."""
    from nba_edge.market_intel import engine
    return engine.settled_history()


@st.cache_data(ttl=600, show_spinner="Loading the market board...")
def board(db: str) -> dict:
    from nba_edge.market_intel import board as B
    return B.build(history=_market_history(db))


@st.cache_data(ttl=1800, show_spinner="Replaying stored prices...")
def backtest(db: str) -> dict:
    from nba_edge.market_intel import backtest as BT
    return BT.run(history=_market_history(db))


@st.cache_data(ttl=1800, show_spinner="Scoring every market against the bookmaker...")
def market_eval(db: str) -> pd.DataFrame:
    from nba_edge import market_eval as ME
    out = ME.run(history=_market_history(db))
    return out["table"] if isinstance(out, dict) else out


@st.cache_data(ttl=600, show_spinner=False)
def live_records(db: str) -> pd.DataFrame:
    from nba_edge import live_performance as LP
    return LP.records()


@st.cache_data(ttl=600, show_spinner=False)
def ledger(db: str) -> pd.DataFrame:
    from nba_edge import performance as PF
    return PF.build_ledger()


@st.cache_data(ttl=300, show_spinner=False)
def data_health(db: str) -> dict:
    return {"stale": T.stale_fixtures(), "settlement": T.settlement_status(), "missing": T.missing_information(),
            "failed": T.failed_feeds(), "alerts": T.open_alerts()}


def key() -> str:
    return db_key()


@st.cache_data(ttl=600, show_spinner=False)
def side_by_side(db: str) -> dict:
    from nba_edge import shadow
    try:
        return shadow.side_by_side()
    except Exception:  # noqa: BLE001 - no challenger registered
        return {}


@st.cache_data(ttl=300, show_spinner=False)
def movement(db: str, game_id: str) -> pd.DataFrame:
    from nba_edge.market_intel import movement as M
    return M.book_movement(game_id)


@st.cache_data(ttl=600, show_spinner="Screening football fixtures...")
def goals(db: str) -> pd.DataFrame:
    """Every football fixture with the goals screener's estimates (``leagues.goals.screen``): the slowest part of several
    pages, worked out once for all of them."""
    from nba_edge.leagues.goals import screen
    return screen()


@st.cache_data(ttl=300, show_spinner=False)
def tennis(db: str) -> pd.DataFrame:
    """Every stored tennis pick beside its match as it stands now (``leagues.tennis.picks``)."""
    from nba_edge.leagues.tennis import picks
    return picks()


DAYS = (1, 2, 3, 4, 5, 7, 14, 30)     # how far ahead the accumulator pages can look
POOL_DAYS = DAYS[-1]


def days_label(days: int) -> str:
    """"5 days", "1 week", "2 weeks", "1 month"."""
    n, unit = (1, "month") if days == 30 else (days // 7, "week") if days % 7 == 0 else (days, "day")
    return f"{n} {unit}{'s' if n > 1 else ''}"


@st.cache_data(ttl=600, show_spinner="Collecting selections...")
def _acc_pool(db: str) -> tuple[datetime, pd.DataFrame]:
    from nba_edge import accumulator as A
    now = datetime.now(UTC)
    return now, A.pool(POOL_DAYS, now=now, goals=lambda: goals(db))


def acc_pool(db: str, days: int) -> pd.DataFrame:
    """The shared pool of selections (``accumulator.pool``) for the next ``days`` days, at most ``POOL_DAYS``. It is
    collected once for the longest window; a shorter one is a part of it."""
    now, p = _acc_pool(db)
    return p if days >= POOL_DAYS else p[p["t"] <= now + timedelta(days=days)].reset_index(drop=True)


def with_picked(db: str, pool: pd.DataFrame, keys) -> pd.DataFrame:
    """The shared pool with the picked ones of the other football markets (``football_markets``) at its end, for the pages that show the
    picked legs. Nobody has picked one: the same table, and nothing is read."""
    from nba_edge import football_markets as F
    asked = tuple(k for k in keys if isinstance(k, str) and F.known(k.rpartition(":")[2]))
    return F.with_picked(pool, asked) if asked else pool


@st.cache_data(ttl=60, show_spinner=False)
def saved_accumulators(db: str) -> tuple[dict | None, str | None]:
    """Record of the saved accumulators (read-only). Locally the shared storage is usually not configured."""
    from nba_edge import acc_eval as E
    try:
        _, summary = E.saved_accumulators()
        return summary, None
    except Exception as exc:  # noqa: BLE001 - storage not configured or unreachable
        return None, f"{type(exc).__name__}"
