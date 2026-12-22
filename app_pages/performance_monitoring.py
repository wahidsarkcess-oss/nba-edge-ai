import altair as alt
import pandas as pd
import streamlit as st

from nba_edge import monitoring as M
from nba_edge import sportybet_names as N
from nba_edge.ui import palette as P

st.caption("Performance of genuinely out-of-sample predictions. **Live** = predictions saved before tipoff and "
           "settled afterwards. **Historical** = research-model held-out test seasons and backtest folds. "
           "The two are shown separately and never mixed.")

live = M.live_records()
hist = M.historical_records()
options = []
if not live.empty:
    options.append("Live (tracker)")
if not hist.empty:
    options.append("Historical out-of-sample")
if not options:
    st.info("Nothing to monitor yet: settle tracked predictions or train a research model / run a backtest.",
            icon=":material/monitoring:")
    st.stop()
if live.empty:
    st.info("No settled live predictions yet - live monitoring starts once tracked games finish and are settled. "
            "Showing historical out-of-sample records.", icon=":material/schedule:")

source = st.segmented_control("Source", options, default=options[0], key="pm_source")
df = live if source == "Live (tracker)" else hist
models = sorted(df["model"].unique())
model = st.selectbox("Model / record", models, index=len(models) - 1, key="pm_model", width=420)
d = df[df["model"] == model].sort_values("game_date")

m = M.summary_metrics(d)
e = M.vs_elo(d)
with st.container(horizontal=True):
    st.metric("Games", f"{len(d):,}", border=True)
    st.metric("Accuracy", f"{m['accuracy']:.1%}", border=True,
              delta=f"{(m['accuracy'] - e['elo']['accuracy']) * 100:+.1f} pts vs Elo" if e else None)
    st.metric("Log loss", f"{m['log_loss']:.4f}", border=True,
              delta=f"{m['log_loss'] - e['elo']['log_loss']:+.4f} vs Elo" if e else None, delta_color="inverse")
    st.metric("Brier", f"{m['brier']:.4f}", border=True,
              delta=f"{m['brier'] - e['elo']['brier']:+.4f} vs Elo" if e else None, delta_color="inverse")
    st.metric("Total-points MAE", f"{m.get('total_mae', float('nan')):.1f}", border=True)

c1, c2 = st.columns(2, gap="medium")
with c1:
    with st.container(border=True):
        st.markdown("**Rolling accuracy** (30 / 100 games)")
        r = M.rolling_accuracy(d)
        long = r.melt(id_vars=["n"], value_vars=["rolling_30", "rolling_100", "cumulative"]).dropna()
        st.altair_chart(alt.Chart(long).mark_line().encode(
            x=alt.X("n:Q", title="Prediction #"), y=alt.Y("value:Q", title="Accuracy", scale=alt.Scale(zero=False)),
            color=alt.Color("variable:N", legend=alt.Legend(orient="bottom", title=None))),
            height=300, alt="Rolling accuracy")
with c2:
    with st.container(border=True):
        st.markdown("**Calibration**")
        cal = M.calibration(d)
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color=P.RULE) \
            .encode(x="x:Q", y="y:Q")
        st.altair_chart(diag + alt.Chart(cal).mark_line(point=True, color=P.GOLD).encode(
            x=alt.X("mean_predicted:Q", title="Predicted P(home win)", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("observed:Q", title="Observed", scale=alt.Scale(domain=[0, 1])),
            tooltip=["count", alt.Tooltip("mean_predicted:Q", format=".2f"), alt.Tooltip("observed:Q", format=".2f")]),
            height=300, alt="Calibration")

st.subheader("By confidence group", divider="orange")
st.dataframe(M.by_confidence(d), hide_index=True, width="stretch", alt="Accuracy by confidence group",
             column_config={"mean_confidence": st.column_config.NumberColumn(format="percent"),
                            "accuracy": st.column_config.NumberColumn(format="percent"),
                            "gap": st.column_config.NumberColumn("Accuracy − confidence", format="%+.3f")})

c1, c2 = st.columns(2, gap="medium")
with c1:
    st.subheader("By season", divider="orange")
    st.dataframe(M.by_group(d, "season"), hide_index=True, width="stretch", alt="Performance by season",
                 column_config={"accuracy": st.column_config.NumberColumn(format="percent")})
with c2:
    st.subheader("Versus Elo and other records", divider="orange")
    rows = []
    for name, g in df.groupby("model"):
        mm, ee = M.summary_metrics(g), M.vs_elo(g)
        rows.append({"record": name, "games": len(g), "accuracy": mm["accuracy"], "log_loss": mm["log_loss"],
                     "elo_accuracy": ee["elo"]["accuracy"] if ee else None,
                     "elo_log_loss": ee["elo"]["log_loss"] if ee else None})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", alt="Comparison across records",
                 column_config={"accuracy": st.column_config.NumberColumn(format="percent"),
                                "elo_accuracy": st.column_config.NumberColumn(format="percent")})
    st.caption("Different records can cover different seasons; compare log loss with the Elo column on the same "
               "row, not across rows.")

st.subheader("By team (home side / away side)", divider="orange")
teams = M.by_team(d)
st.dataframe(teams.assign(team=teams["team"].map(N.nba)), hide_index=True, width="stretch", height=360,
             alt="Accuracy by team",
             column_config={"home_accuracy": st.column_config.NumberColumn(format="percent"),
                            "away_accuracy": st.column_config.NumberColumn(format="percent")})
