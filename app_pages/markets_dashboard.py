from datetime import date

import pandas as pd
import streamlit as st

from nba_edge import sportybet_names as N
from nba_edge.markets.ingest import RateLimited, import_csv, load_quotes, open_issues, refresh_provider, refresh_status
from nba_edge.markets.markets import label
from nba_edge.markets.providers import PROVIDERS
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.ui import data as D
from nba_edge.ui import ghana

st.caption("Read-only betting-market data. NBA EDGE AI never places bets and has no betting-account access. "
           "Odds are stored as immutable, timestamped (UTC) snapshots traceable to their source.")
st.session_state.setdefault("mk_msg", None)


def _refresh():
    try:
        r = refresh_provider(st.session_state.mk_provider)
        st.session_state.mk_msg = (("success" if r["status"] == "success" else "error"),
                                   f"{r['provider']}: {r['status']} · events {r['events_received']} · mapped "
                                   f"{r['events_mapped']} · unmapped {r['events_unmapped']} · new snapshots "
                                   f"{r['snapshots_inserted']} · duplicates skipped {r['duplicates_skipped']} · "
                                   f"quotes rejected {r['quotes_rejected']}" + (f" · {r['error']}" if r["error"] else ""))
    except RateLimited as exc:
        st.session_state.mk_msg = ("error", str(exc))
    D.clear_caches()


with st.container(horizontal=True, vertical_alignment="bottom"):
    st.selectbox("Provider", list(PROVIDERS), key="mk_provider", width=200,
                 format_func=lambda k: PROVIDERS[k].info.description)
    st.button("Refresh odds", icon=":material/sync:", type="primary", on_click=_refresh, key="btn_odds_refresh")
if st.session_state.mk_msg:
    kind, text = st.session_state.mk_msg
    (st.success if kind == "success" else st.error)(text)

with st.expander("Manual CSV import", icon=":material/upload_file:"):
    st.caption("Use docs/odds_import_template.csv. One row per selection; timestamps must be UTC "
               "(e.g. 2026-11-15T00:30:00Z). Rows with invalid odds are rejected and reported.")
    up = st.file_uploader("Odds CSV", type=["csv"], key="mk_csv")
    if st.button("Import CSV", icon=":material/upload:", key="btn_odds_csv", disabled=up is None):
        r = import_csv(up.getvalue(), up.name)
        (st.success if r["status"] == "success" else st.error)(
            f"{r['status']}: {r['snapshots_inserted']} snapshots, {r['quotes_inserted']} quotes, "
            f"{r['events_unmapped']} unmapped event(s), {r['duplicates_skipped']} duplicates skipped"
            + (f" · {r['error']}" if r["error"] else ""))
        for e in r["row_errors"]:
            st.warning(e)
        D.clear_caches()

# ---------------------------------------------------------------- freshness / reliability
stt = refresh_status()
info = PROVIDERS[st.session_state.mk_provider].info
with st.container(horizontal=True):
    ls = stt["last_success"]
    st.metric("Provider status", "FAILED" if stt["latest_failed"] else ("OK" if ls else "never refreshed"), border=True,
              help=f"{info.description}. Verified markets: {', '.join(info.supported_markets)}. "
                   f"Credentials required: {info.requires_credentials}.")
    st.metric("Last successful refresh (Ghana)", kickoff_gh(ls["finished_at_utc"]) if ls else "—", border=True)
    lf = stt["last_failure"]
    st.metric("Last failed refresh (Ghana)", kickoff_gh(lf["finished_at_utc"]) if lf else "—", border=True)
    st.metric("Latest odds capture (Ghana)",
              kickoff_gh(stt["last_capture_utc"]) if stt["last_capture_utc"] else "—", border=True)
    st.metric("Unmatched events", len(open_issues()["external_event_id"].unique()) if len(open_issues()) else 0,
              border=True)
if stt["latest_failed"]:
    st.error(f"The latest refresh failed: {stt['latest']['error']}. Previous snapshots are kept but are not live.",
             icon=":material/error:")
if stt["stale"]:
    st.warning(f"Odds are stale: latest capture is "
               + (f"{stt['capture_age_minutes']:.0f} min old" if stt["capture_age_minutes"] is not None else "missing")
               + f" (threshold {stt['stale_threshold_minutes']} min, NBA_EDGE_ODDS_STALE_MINUTES). "
               "Do not treat these prices as current.", icon=":material/schedule:")
if ls:
    st.caption(f"Last successful refresh: {ls['events_received']} events received · {ls['events_mapped']} mapped · "
               f"{ls['events_unmapped']} unmapped · {ls['snapshots_inserted']} new snapshots · "
               f"{ls['duplicates_skipped']} duplicates skipped · {ls['quotes_rejected']} quotes rejected.")

# ---------------------------------------------------------------- today's mapped fixtures
st.subheader("Fixtures with odds", divider="orange")
day = st.date_input("US date", value=date.today(), key="mk_date", width=200)
st.caption(f"Games from {ghana.hours(day)}.")
fx = D.fixtures_between(D.db_key(), str(day), str(day))
if fx.empty:
    st.info("No fixtures stored for this date.", icon=":material/event_busy:")
    st.stop()
q = load_quotes()
q = q[q["effective_game_id"].isin(fx["game_id"])]
rows = []
for f in fx.itertuples():
    g = q[q["effective_game_id"] == f.game_id]
    rows.append({"game": N.home_first(f"{f.away_team} @ {f.home_team}"), "tipoff": kickoff_gh(f.tipoff_utc),
                 "status": f.status,
                 "bookmakers": g["bookmaker"].nunique(),
                 "markets": ", ".join(sorted(label(m) for m in g["market_key"].unique())) or "—",
                 "latest_capture": kickoff_gh(g["captured_at_utc"].max()) if len(g) else None,
                 "pre_tipoff_quotes": int((g["pre_tipoff"] == 1).sum()), "post_tipoff_quotes": int((g["pre_tipoff"] == 0).sum())})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", alt="Fixtures with odds",
             column_config={"tipoff": "Tip-off (Ghana)", "latest_capture": "Latest capture (Ghana)"})
st.caption("Post-tipoff quotes (captured after the game started) are stored for the audit trail but never used for "
           "model comparison.")
