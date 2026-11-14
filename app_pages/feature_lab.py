import pandas as pd
import streamlit as st

from nba_edge.analytics import feature_outcome_correlation
from nba_edge.features import feature_descriptions
from nba_edge.ui import data as D

DB = D.db_key()
feats = D.features(DB)

st.caption("Every `pre_*` feature uses only games played before that game by the same team in the same "
           "season, so it can be used for modelling without leaking the result.")

if feats.empty:
    st.info("No features yet. Import data in the Data Center — features are built automatically.",
            title="Feature store is empty", icon=":material/science:")
    st.page_link("app_pages/data_center.py", label="Open Data Center", icon=":material/arrow_forward:")
    st.stop()

with st.container(horizontal=True, vertical_alignment="bottom"):
    seasons = sorted(feats["season"].unique(), reverse=True)
    season = st.selectbox("Season", ["All seasons", *seasons], key="fl_season", width=200)
    view = feats if season == "All seasons" else feats[feats["season"] == season]
    team = st.selectbox("Team", ["All teams", *sorted(view["team_abbreviation"].unique())], key="fl_team",
                        width=200)
    if team != "All teams":
        view = view[view["team_abbreviation"] == team]

st.subheader("Relationship with winning", divider="orange")
st.caption("Pearson correlation between each pre-game feature and the game result (1 = win) across the "
           "selected games. Descriptive only — not a prediction.")
corr = feature_outcome_correlation(view)
if corr.empty:
    st.caption("Not enough games in this selection to compute correlations.")
else:
    top = corr.head(15).copy()
    st.bar_chart(top.set_index("feature")[["correlation"]], horizontal=True, sort="-correlation",
                 height=420, alt="Correlation of top pre-game features with winning")

st.subheader("Feature table", divider="orange")
cols = ["game_date", "game_id", "team_abbreviation", "opponent_abbreviation", "is_home", "pts", "opp_pts",
        "win"] + sorted(c for c in view.columns if c.startswith("pre_"))
table = view[cols].sort_values(["game_date", "game_id"], ascending=False)
st.dataframe(table, hide_index=True, width="stretch", height=380, alt="Engineered features per team game")
st.download_button("Download features CSV", table.to_csv(index=False),
                   f"features_{season}_{team}.csv".replace(" ", "_"), "text/csv",
                   icon=":material/download:", key="dl_features")

st.subheader("Feature definitions", divider="gray")
defs = pd.DataFrame(sorted(feature_descriptions().items()), columns=["feature", "definition"])
st.dataframe(defs, hide_index=True, width="stretch", alt="Feature definitions")
