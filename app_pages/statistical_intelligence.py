import altair as alt
import pandas as pd
import streamlit as st

from nba_edge.ml.matchups import describe_matchup_feature, model_feature_columns
from nba_edge.ui import data as D
from nba_edge.ui import palette as P

DB = D.db_key()
FP = D.fingerprint(DB)

st.caption("Audit of the data actually stored in SQLite, plus descriptive statistics computed from it. "
           "Nothing on this page is a prediction.")

a = D.audit(DB, FP)

# ---------------------------------------------------------------- audit
st.subheader("Historical data audit", divider="orange")
if a["ready"]:
    st.success(f"{len(a['complete_seasons'])} complete seasons available: "
               f"{a['complete_seasons'][0]} → {a['complete_seasons'][-1]}.", title="Ready for model training",
               icon=":material/verified:")
else:
    st.error("  \n".join(a["blocking"]), title="Training is blocked", icon=":material/block:")
for w in a["warnings"]:
    st.warning(w, icon=":material/warning:")

if a["summary"]["team_rows"] == 0:
    st.page_link("app_pages/data_center.py", label="Import data in the Data Center", icon=":material/arrow_forward:")
    st.stop()

gs = a["game_structure"]
with st.container(horizontal=True):
    st.metric("Games", f"{gs['games']:,}", border=True)
    st.metric("Exactly 2 team records", f"{gs['well_formed']:,}", border=True)
    st.metric("Single record", gs["single_record"], border=True)
    st.metric(">2 records", gs["more_than_two_records"], border=True)
    st.metric("Home/away unresolved", gs["home_away_unresolved"], border=True)
    st.metric("Phase 1 features", "built" if a["features_generated"] and not a["features_stale"]
              else ("stale" if a["features_generated"] else "missing"), border=True)

c1, c2 = st.columns([3, 2], gap="medium")
with c1:
    st.markdown("**Seasons**")
    st.dataframe(pd.DataFrame(a["seasons"]), hide_index=True, width="stretch", alt="Season audit table",
                 column_config={"complete": st.column_config.CheckboxColumn("Complete")})
with c2:
    st.markdown("**Missing statistics**")
    st.dataframe(pd.DataFrame(a["missing_stats"]), hide_index=True, width="stretch", height=420,
                 alt="Missing values per column",
                 column_config={"missing_pct": st.column_config.NumberColumn("Missing %", format="percent"),
                                "required_for_models": st.column_config.CheckboxColumn("Used by models")})

m = D.matchups(DB, FP)
played = m[m["home_win"].notna()]

# ---------------------------------------------------------------- league history
st.subheader("League history", divider="orange")
by_season = played.groupby("season").agg(
    games=("game_id", "size"), home_win_rate=("home_win", "mean"),
    avg_total=("home_pts", lambda s: (s + played.loc[s.index, "away_pts"]).mean()),
    avg_home_margin=("home_pts", lambda s: (s - played.loc[s.index, "away_pts"]).mean()),
).reset_index()
c1, c2 = st.columns(2, gap="medium")
with c1:
    with st.container(border=True):
        st.markdown("**Home-court advantage by season** — home win rate")
        st.altair_chart(
            alt.Chart(by_season).mark_bar().encode(
                x=alt.X("season:N", title=None), y=alt.Y("home_win_rate:Q", title="Home win rate",
                                                         scale=alt.Scale(domain=[0.4, 0.65])),
                tooltip=["season", alt.Tooltip("home_win_rate:Q", format=".1%"), "games"]),
            height=260, alt="Home win rate by season")
with c2:
    with st.container(border=True):
        st.markdown("**Scoring by season** — average combined points per game")
        st.altair_chart(
            alt.Chart(by_season).mark_line(point=True).encode(
                x=alt.X("season:N", title=None), y=alt.Y("avg_total:Q", title="Total points",
                                                         scale=alt.Scale(zero=False)),
                tooltip=["season", alt.Tooltip("avg_total:Q", format=".1f")]),
            height=260, alt="Average total points by season")

# ---------------------------------------------------------------- elo
st.subheader("Current Elo ratings", divider="orange")
st.caption("Sequential Elo with fixed parameters (K=20, home advantage 100, 25% regression between seasons). "
           "Ratings reflect every stored game, including the season in progress.")
elo = D.elo_table(DB, FP)
st.altair_chart(
    alt.Chart(elo).mark_bar().encode(
        x=alt.X("elo:Q", title="Elo", scale=alt.Scale(zero=False)),
        y=alt.Y("team_abbreviation:N", sort="-x", title=None),
        tooltip=["team_name", alt.Tooltip("elo:Q", format=".0f")]),
    height=620, alt="Current Elo rating by team")

# ---------------------------------------------------------------- feature relationships
st.subheader("Pre-game feature relationships", divider="orange")
st.caption("Correlation between each pre-game matchup feature and the home team winning, across completed "
           "games. Descriptive only; correlation is not predictive skill.")
cols = model_feature_columns()
corr = played[cols].corrwith(played["home_win"]).dropna()
top = (corr.abs().sort_values(ascending=False).head(20).index)
corr_df = pd.DataFrame({"feature": top, "correlation": corr[top].values,
                        "description": [describe_matchup_feature(c) for c in top]})
st.altair_chart(
    alt.Chart(corr_df).mark_bar().encode(
        x=alt.X("correlation:Q", title="Correlation with home win"),
        y=alt.Y("feature:N", sort="-x", title=None),
        color=alt.condition("datum.correlation > 0", alt.value(P.POSITIVE), alt.value(P.NEGATIVE)),
        tooltip=["feature", "description", alt.Tooltip("correlation:Q", format=".3f")]),
    height=520, alt="Top pre-game features by correlation with home win")

with st.expander("Feature catalogue", icon=":material/menu_book:"):
    st.dataframe(pd.DataFrame({"feature": cols, "description": [describe_matchup_feature(c) for c in cols],
                               "missing %": played[cols].isna().mean().values}),
                 hide_index=True, width="stretch", alt="Model feature catalogue",
                 column_config={"missing %": st.column_config.NumberColumn(format="percent")})
