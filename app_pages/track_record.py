"""One track record for everything: NBA, every other league, the soccer goals screener and the market check."""

from datetime import UTC, datetime, timedelta

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from nba_edge.db import read_sql
from nba_edge.leagues import LEAGUES
from nba_edge.ui import terminal_view as V

st.caption("Settled picks only, graded from final scores. **Stated** is the average probability the model gave its "
           "picks; a well-calibrated model's hit rate sits close to it. ROI is a flat 1 unit at the price saved with "
           "each pick (only picks that had a price). Informational only.")

days = st.segmented_control("Period", [30, 90, 365, 0], default=90, key="tr_period",
                            format_func=lambda d: "All time" if d == 0 else f"Last {d} days") or 90
since = None if days == 0 else pd.Timestamp(datetime.now(UTC) - timedelta(days=days))


def _period(df: pd.DataFrame, col: str) -> pd.DataFrame:
    if df.empty or since is None:
        return df
    return df[pd.to_datetime(df[col], utc=True, errors="coerce") >= since]


@st.cache_data(ttl=600, show_spinner="Loading records...")
def _load():
    nba = read_sql("SELECT game_date, tipoff_utc, home_win_prob, correct FROM predictions WHERE correct IS NOT NULL")
    from nba_edge.leagues.performance import bets
    lg = pd.concat([bets(k) for k in LEAGUES], ignore_index=True)
    from nba_edge.leagues.goals import value_record
    return nba, lg, V.goals(V.key()), value_record()


nba, lg, goals_df, vr = _load()

# ---------------------------------------------------------------- per competition (match winners / 1X2)
rows = []
n = _period(nba, "tipoff_utc")
if len(n):
    conf = n["home_win_prob"].where(n["home_win_prob"] >= 0.5, 1 - n["home_win_prob"])
    rows.append({"Competition": "NBA", "Picks": len(n), "Hit rate": n["correct"].mean(), "Stated": conf.mean(),
                 "ROI": np.nan, "Beat close": np.nan})
s = _period(lg[lg["correct"].notna()], "tipoff_utc") if len(lg) else lg
for key, g in (s.groupby("league") if len(s) else []):
    priced = g.dropna(subset=["profit"])
    clv = g.dropna(subset=["clv_pct"])
    rows.append({"Competition": LEAGUES[key]["label"], "Picks": len(g), "Hit rate": g["correct"].mean(),
                 "Stated": g["pick_prob"].mean(), "ROI": priced["profit"].mean() if len(priced) else np.nan,
                 "Beat close": (clv["clv_pct"] > 0).mean() if len(clv) else np.nan})
st.subheader(":material/emoji_events: Match picks by competition", divider="orange")
if rows:
    t = pd.DataFrame(rows).sort_values("Picks", ascending=False)
    t["Gap"] = (t["Hit rate"] - t["Stated"]) * 100
    st.dataframe(t, hide_index=True, width="stretch", column_config={
        "Hit rate": st.column_config.NumberColumn(format="percent"),
        "Stated": st.column_config.NumberColumn(format="percent"),
        "Gap": st.column_config.NumberColumn("Hit - stated (pp)", format="%+.1f",
                                             help="Negative = the model was overconfident."),
        "ROI": st.column_config.NumberColumn(format="percent"),
        "Beat close": st.column_config.NumberColumn(format="percent",
                                                    help="Share of picks whose price beat the closing price.")})
    st.caption("Soccer picks are three-way (home / draw / away), so their hit rates are naturally lower.")
else:
    st.info("No settled picks in this period.", icon=":material/info:")

# ---------------------------------------------------------------- soccer goals
st.subheader(":material/sports_soccer: Soccer goals screener", divider="orange")
if goals_df.empty:
    st.caption("No soccer data yet.")
else:
    from nba_edge.leagues.goals import top_record, track_record
    rec = track_record(goals_df, None if since is None else since.date())
    top = top_record(goals_df, None if since is None else since.date())
    c1, c2 = st.columns(2)
    with c1:
        st.caption("Best statistical selection, by market")
        st.dataframe(rec, hide_index=True, width="stretch", column_config={
            "hit_rate": st.column_config.NumberColumn("Hit rate", format="percent"),
            "avg_estimate": st.column_config.NumberColumn("Estimate", format="percent")})
    with c2:
        if len(top):
            k, h = int(top["selections"].sum()), int(top["hits"].sum())
            est = float((top["avg_estimate"] * top["selections"]).sum() / k)
            st.metric("Daily Top 10", f"{h}/{k} ({h / k:.0%})", f"estimate {est:.0%}", delta_color="off", border=True)
        v = _period(vr.dropna(subset=["won"]), "tipoff_utc") if len(vr) else vr
        st.metric("Market disagreements (settled)",
                  f"{int(v['won'].sum())}-{int(len(v) - v['won'].sum())}" if len(v) else "-",
                  f"{v['profit'].sum():+.2f}u flat" if len(v) else None, delta_color="off", border=True)

# ---------------------------------------------------------------- weekly trend
st.subheader(":material/show_chart: Weekly trend (all match picks)", divider="orange")
parts = []
if len(nba):
    parts.append(pd.DataFrame({"t": nba["tipoff_utc"], "hit": nba["correct"],
                               "stated": nba["home_win_prob"].where(nba["home_win_prob"] >= 0.5,
                                                                    1 - nba["home_win_prob"])}))
if len(lg):
    x = lg[lg["correct"].notna()]
    parts.append(pd.DataFrame({"t": x["tipoff_utc"], "hit": x["correct"], "stated": x["pick_prob"]}))
if parts:
    w = pd.concat(parts, ignore_index=True)
    w["t"] = pd.to_datetime(w["t"], utc=True, errors="coerce")
    w = _period(w.dropna(subset=["t"]), "t")
    if len(w):
        wk = w.set_index("t").resample("W-MON")[["hit", "stated"]].mean().reset_index()
        wk["picks"] = w.set_index("t").resample("W-MON")["hit"].size().values
        long = wk.melt(id_vars=["t", "picks"], value_vars=["hit", "stated"], var_name="series", value_name="rate")
        long["series"] = long["series"].map({"hit": "Hit rate", "stated": "Stated probability"})
        st.altair_chart(alt.Chart(long).mark_line(point=True).encode(
            x=alt.X("t:T", title="Week"), y=alt.Y("rate:Q", title=None, axis=alt.Axis(format="%"),
                                                  scale=alt.Scale(zero=False)),
            color=alt.Color("series:N", title=None, legend=alt.Legend(orient="bottom")),
            tooltip=[alt.Tooltip("t:T", title="Week"), "series:N", alt.Tooltip("rate:Q", format=".1%"), "picks:Q"]),
            width="stretch")
else:
    st.caption("No settled picks yet.")
