import streamlit as st

from nba_edge.config import RAW_DIR, get_db_path, view_only
from nba_edge.db import reset_db
from nba_edge.features import build_feature_store
from nba_edge.ingestion import import_csv_bytes, import_directory
from nba_edge.ingestion.nba_api_fetcher import SEASON_TYPES, available_seasons, fetch_and_import
from nba_edge.ingestion.schema_map import REQUIRED_COLUMNS
from nba_edge.ui import data as D

DB = D.db_key()
STATUS_ICON = {"success": ":material/check_circle:", "partial": ":material/warning:",
               "rejected": ":material/cancel:", "skipped": ":material/skip_next:"}

st.session_state.setdefault("dc_results", [])
st.session_state.setdefault("dc_uploader_nonce", 0)


# ---------------------------------------------------------------- actions
def _after_write(reports, label: str) -> None:
    inserted = sum(r.rows_inserted for r in reports)
    msgs = [r.as_dict() for r in reports]
    if inserted:
        n = build_feature_store()
        msgs.append({"kind": "info", "text": f"Feature store rebuilt: {n:,} team-game rows."})
    st.session_state.dc_results = [{"kind": "header", "text": label}, *msgs]
    D.clear_caches()


def do_upload_import() -> None:
    files = st.session_state.get(f"uploader_{st.session_state.dc_uploader_nonce}") or []
    if not files:
        st.session_state.dc_results = [{"kind": "error", "text": "Choose at least one CSV file first."}]
        return
    force = st.session_state.get("force_reimport", False)
    reports = [import_csv_bytes(f.getvalue(), f.name, force=force) for f in files]
    st.session_state.dc_uploader_nonce += 1  # clears the uploader
    _after_write(reports, "Upload import")


def do_folder_import() -> None:
    reports = import_directory(RAW_DIR, force=st.session_state.get("force_reimport", False))
    if not reports:
        st.session_state.dc_results = [{"kind": "error", "text": f"No .csv files found in {RAW_DIR}."}]
        return
    _after_write(reports, "Folder import")


def do_api_import() -> None:
    season, stype = st.session_state.api_season, st.session_state.api_type or "Regular Season"
    try:
        path, report = fetch_and_import(season, stype)
    except RuntimeError as exc:
        st.session_state.dc_results = [{"kind": "error", "text": str(exc)}]
        return
    _after_write([report], f"NBA Stats download · {season} {stype} → {path.name}")


def do_rebuild() -> None:
    n = build_feature_store()
    st.session_state.dc_results = [{"kind": "info", "text": f"Feature store rebuilt: {n:,} team-game rows."}]
    D.clear_caches()


def do_reset() -> None:
    reset_db()
    st.session_state.dc_results = [{"kind": "info", "text": "Database reset. All imported data was removed "
                                                           "(CSV files in data/raw were not touched)."}]
    st.session_state.reset_confirm = ""
    D.clear_caches()


# ---------------------------------------------------------------- layout
s = D.summary(DB)
with st.container(horizontal=True):
    st.metric("Team-game rows", f"{s['team_rows']:,}", border=True)
    st.metric("Games", f"{s['games']:,}", border=True)
    st.metric("Seasons", s["seasons"], border=True)
    st.metric("Feature rows", f"{s['feature_rows']:,}", border=True)
    st.metric("Imports", s["imports"], border=True)
st.caption(f"Database: `{get_db_path()}`")

# results of the last action
for item in st.session_state.dc_results:
    kind = item.get("kind")
    if kind == "header":
        st.markdown(f"**Last action:** {item['text']}")
    elif kind == "error":
        st.error(item["text"], icon=":material/error:")
    elif kind == "info":
        st.info(item["text"], icon=":material/info:")
    else:
        body = (f"{item['message']}  \nRows: {item['rows_total']:,} · inserted {item['rows_inserted']:,} · "
                f"invalid {item['rows_invalid']:,} · duplicate in file {item['rows_duplicate_file']:,} · "
                f"already stored {item['rows_duplicate_db']:,} · conflicts {item['rows_conflict']:,} · "
                f"warnings {item['warnings']:,}")
        fn = {"success": st.success, "partial": st.warning, "rejected": st.error, "skipped": st.info}[item["status"]]
        fn(body, title=f"{item['source_name']} — {item['status']}", icon=STATUS_ICON[item["status"]])

left, right = st.columns(2, gap="medium")

with left:
    with st.container(border=True, height="stretch"):
        st.subheader("Import CSV files", divider="orange")
        st.caption("Team game-log format (one row per team per game), e.g. NBA Stats / nba_api exports. "
                   f"Required columns: {', '.join(c.upper() for c in REQUIRED_COLUMNS)}.")
        st.file_uploader("CSV files", type=["csv"], accept_multiple_files=True,
                         key=f"uploader_{st.session_state.dc_uploader_nonce}", disabled=view_only())
        st.toggle("Force re-import of files already imported", key="force_reimport",
                  help="Row-level duplicate detection still applies; stored rows are never overwritten.")
        with st.container(horizontal=True):
            st.button("Import uploaded files", icon=":material/upload:", type="primary",
                      on_click=do_upload_import, key="btn_upload", disabled=view_only())
            n_raw = len(list(RAW_DIR.glob("*.csv")))
            st.button(f"Import data/raw folder ({n_raw})", icon=":material/folder_open:",
                      on_click=do_folder_import, key="btn_folder", disabled=view_only() or (n_raw == 0))

with right:
    with st.container(border=True, height="stretch"):
        st.subheader("Download from NBA Stats", divider="orange")
        st.caption("Fetches real team game logs from stats.nba.com via nba_api, saves the raw CSV to data/raw, "
                   "then validates and imports it. Requires internet access.")
        st.selectbox("Season", available_seasons(), key="api_season")
        st.segmented_control("Season type", SEASON_TYPES, default="Regular Season", key="api_type")
        st.button("Download and import", icon=":material/cloud_download:", type="primary",
                  on_click=do_api_import, key="btn_api", disabled=view_only())

st.subheader("Import history", divider="gray")
hist = D.import_history(DB)
if hist.empty:
    st.caption("No imports yet.")
else:
    sel = st.dataframe(
        hist[["import_id", "imported_at", "source_name", "status", "rows_total", "rows_inserted", "rows_invalid",
              "rows_duplicate_file", "rows_duplicate_db", "rows_conflict", "warnings", "message"]],
        hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", key="hist_table",
        alt="Import history",
        column_config={
            "import_id": st.column_config.NumberColumn("#", width="small"),
            "imported_at": st.column_config.TextColumn("Imported (UTC)"),
            "source_name": "Source", "status": "Status", "rows_total": "Rows", "rows_inserted": "Inserted",
            "rows_invalid": "Invalid", "rows_duplicate_file": "Dup (file)", "rows_duplicate_db": "Dup (DB)",
            "rows_conflict": "Conflicts", "warnings": "Warnings", "message": "Message",
        },
    )
    rows = sel.selection.rows if sel else []
    chosen = int(hist.iloc[rows[0]]["import_id"]) if rows else int(hist.iloc[0]["import_id"])
    issues = D.issues_for(DB, chosen)
    st.markdown(f"**Validation issues for import #{chosen}** "
                f"({len(issues):,}) — select a row above to inspect another import.")
    if issues.empty:
        st.caption("No issues recorded for this import.")
    else:
        with st.container(horizontal=True):
            for sev in ("error", "warning"):
                st.badge(f"{(issues['severity'] == sev).sum():,} {sev}s",
                         color="red" if sev == "error" else "orange")
        st.dataframe(issues, hide_index=True, width="stretch", height=260, alt="Validation issues")
        st.download_button("Download issues CSV", issues.to_csv(index=False), f"import_{chosen}_issues.csv",
                           "text/csv", icon=":material/download:", key="dl_issues")

st.subheader("Browse stored games", divider="gray")
tg = D.team_games(DB)
if tg.empty:
    st.caption("The database is empty. Import a CSV or download a season above.")
else:
    with st.container(horizontal=True, vertical_alignment="bottom"):
        season = st.selectbox("Season", D.seasons(DB), key="browse_season")
        teams = sorted(tg.loc[tg["season"] == season, "team_abbreviation"].unique())
        team = st.selectbox("Team", ["All teams", *teams], key="browse_team")
    view = tg[tg["season"] == season]
    if team != "All teams":
        view = view[view["team_abbreviation"] == team]
    view = view.drop(columns=["row_hash"]).sort_values(["game_date", "game_id"], ascending=False)
    st.dataframe(view, hide_index=True, width="stretch", height=320, alt="Stored team game logs")
    st.download_button("Download this view as CSV", view.to_csv(index=False),
                       f"team_games_{season}_{team.replace(' ', '_')}.csv", "text/csv",
                       icon=":material/download:", key="dl_view")

st.subheader("Maintenance", divider="gray")
m1, m2 = st.columns(2, gap="medium")
with m1:
    with st.container(border=True, height="stretch"):
        st.markdown("**Rebuild feature store**")
        st.caption("Recomputes every pre-game feature from stored games. Runs automatically after imports.")
        st.button("Rebuild features", icon=":material/autorenew:", on_click=do_rebuild, key="btn_rebuild",
                  disabled=view_only() or (s["team_rows"] == 0))
with m2:
    with st.container(border=True, height="stretch"):
        st.markdown("**Reset database**")
        st.caption("Deletes all imported games, players, fixtures, features and import history. The prediction "
                   "tracker is kept. Type RESET to enable.")
        with st.container(horizontal=True, vertical_alignment="bottom"):
            confirm = st.text_input("Confirmation", key="reset_confirm", placeholder="RESET")
            st.button("Reset database", icon=":material/delete_forever:", on_click=do_reset, key="btn_reset",
                      disabled=view_only() or (confirm != "RESET"))
