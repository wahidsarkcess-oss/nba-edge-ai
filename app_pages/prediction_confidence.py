"""Prediction Confidence: evidence-based confidence classes for stored projections (read-only)."""

import streamlit as st

from nba_edge.config import get_db_path
from nba_edge.totals import model_market as MM
from nba_edge.ui import confidence_panel

try:
    threshold = MM.alignment_points()
except ValueError as exc:
    st.error(str(exc), icon=":material/error:")
    st.stop()

confidence_panel.render(str(get_db_path()), threshold)
