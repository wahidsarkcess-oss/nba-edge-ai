"""Research Log (Research Centre): every model experiment with its hypothesis, baseline, unseen-game score and
verdict. Read-only: experiments never change the live models."""

import streamlit as st

from nba_edge.ui.research_log_view import research_log

st.title("Research Log")
research_log(summary=True)
