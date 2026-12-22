"""Market Evidence Dashboard - read-only evaluation of prediction evidence against bookmaker markets.

No writes: alignment is computed in memory (persist=False). No API calls. Not a betting tool.
"""

import altair as alt
import pandas as pd
import streamlit as st

from nba_edge import evidence_monitor as M
from nba_edge import sportybet_names as N
from nba_edge.db import read_sql
from nba_edge.markets import evidence as E
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.ui import ghana
from nba_edge.ui import palette as PAL

GREEN, BLUE, AMBER, RED = PAL.GREEN, PAL.BLUE, PAL.AMBER, PAL.RED
MODEL_C, BOOK_C = PAL.MODEL, PAL.BOOK
STATUS_ORDER = [E.STATUS_ELIGIBLE, E.STATUS_PENDING, E.STATUS_EXCLUDED, E.STATUS_WARNING]
STATUS_SCALE = alt.Scale(domain=STATUS_ORDER, range=[GREEN, BLUE, AMBER, RED])
STATE_STYLE = {E.VERIFIED: ("Verified", GREEN), E.PENDING: ("Pending", BLUE), E.MISSING: ("Missing", AMBER),
               E.ERROR: ("Error", RED)}

st.html("""<style>
[data-testid="stMetric"] {padding: 0.55rem 0.8rem;}
[data-testid="stMetricValue"] {font-size: 1.55rem; font-variant-numeric: tabular-nums;}
[data-testid="stMetricLabel"] p {font-size: 0.78rem; letter-spacing: .02em; color: #9AA0AA;}
</style>""")


def _db_token() -> tuple:
    """Changes whenever predictions, settlements, odds observations or pipeline runs change."""
    r = read_sql("""SELECT (SELECT COUNT(*) FROM predictions) a, (SELECT COUNT(settled_at) FROM predictions) b,
                           (SELECT COALESCE(MAX(observation_id), 0) FROM odds_observations) c,
                           (SELECT COALESCE(MAX(run_id), 0) FROM pipeline_runs) d,
                           (SELECT COALESCE(MAX(updated_at), '') FROM fixtures) e,
                           (SELECT COALESCE(MAX(last_seen_utc), '') FROM evidence_alerts) f,
                           (SELECT COALESCE(MAX(audit_id), 0) FROM evidence_audit) g""")
    return tuple(r.iloc[0].tolist())


@st.cache_data(ttl=300, show_spinner="Reading evidence from the database...")
def load(token: tuple) -> dict:
    ev = E.build_evidence()
    sched, _ = M.scheduler_health(task_info=M.query_tasks())
    return {"ev": ev, "summary": E.summary(ev), "fresh": E.feed_freshness(), "health": M.health_summary(),
            "alerts": M.alert_history(), "sched": sched}


head, btn = st.columns([5, 1], vertical_alignment="bottom")
with head:
    st.caption("Quality, completeness and performance of NBA EDGE AI predictions against bookmaker markets, built only "
               "from stored records. Evidence and evaluation only - not betting advice, and expected value is never "
               "guaranteed profit.")
with btn:
    if st.button("Refresh", icon=":material/refresh:", key="me_refresh", width="stretch",
                 help="Re-read the database (no API calls). Data also refreshes automatically when records change."):
        st.cache_data.clear()

data = load(_db_token())
ev, s, fr = data["ev"], data["summary"], data["fresh"]
P, T = ev["predictions"], ev["table"]

# ---------------------------------------------------------------- evidence state strip
with st.container(horizontal=True, gap="small"):
    st.badge(f"Fresh feeds: {fr['fresh_feeds']}", icon=":material/check_circle:", color="green",
             help=f"Upcoming fixture x bookmaker prices confirmed within {fr['stale_minutes']} min.")
    st.badge(f"Stale feeds: {fr['stale_feeds']}", icon=":material/error:",
             color="red" if fr["stale_feeds"] else "gray")
    st.badge(f"Missing evidence: {s['excluded_missing_decision_odds'] + s['excluded_incomplete_prices'] + s['excluded_missing_closing_odds']}",
             icon=":material/warning:", color="orange")
    st.badge(f"Pending outcomes: {s['awaiting_results'] + s['awaiting_closing']}", icon=":material/schedule:",
             color="blue")
    st.badge(f"Verified outcomes: {s['settled']}", icon=":material/verified:", color="green")
    if s["data_warnings"]:
        st.badge(f"Data warnings: {s['data_warnings']}", icon=":material/report:", color="red")
confirmed = fr["latest_confirmation_utc"]
st.caption(f"Computed {kickoff_gh(s['computed_at_utc'])} (Ghana time) from the database. Latest price confirmation: "
           f"{kickoff_gh(confirmed) if confirmed else 'none'}. Upcoming fixtures (48 h): {fr['upcoming_fixtures']}, "
           f"of which {fr['fixtures_without_odds']} without odds yet.")

# ---------------------------------------------------------------- headline metrics
with st.container(horizontal=True, gap="small"):
    st.metric("Total predictions", s["total_predictions"], border=True, help="All saved predictions (append-only).")
    st.metric("Decision-time odds", s["with_decision_odds"], border=True,
              help="Predictions with a price confirmed at or before the prediction time, within the decision window. "
                   "Prices first seen after the prediction never count.")
    st.metric("Closing odds", s["with_closing_odds"], border=True,
              help="Predictions with a price confirmed before tipoff within the closing gap (known after tipoff).")
    st.metric("Complete two-sided", s["with_complete_two_sided"], border=True,
              help="Predictions whose decision-time moneyline has both home and away prices (no-vig defined).")
    st.metric("Verified settled comparisons", s["verified_settled_comparisons"], border=True,
              help="Settled from a verified final score AND complete decision-time moneyline.")
    st.metric("Eligible comparisons", s["eligible_comparisons"], border=True,
              help="Settled + complete decision-time AND closing moneyline from the same bookmaker; one per game.")
    st.metric("Remaining to target", s["remaining"], border=True,
              help=f"Eligible comparisons still needed to reach {s['target']}.")

# ---------------------------------------------------------------- progress tracker
st.subheader("Evidence progress", divider="gray")
from nba_edge.ui import cards as _cards  # noqa: E402

st.markdown(_cards.evidence_hero(s, E.performance(ev)), unsafe_allow_html=True)
with st.container(horizontal=True, gap="small"):
    st.metric("Collected", s["eligible_comparisons"], border=True)
    st.metric("Target", s["target"], border=True)
    st.metric("Awaiting results", s["awaiting_results"], border=True,
              help="Decision-time and closing evidence complete; waiting for a verified final score.")
    st.metric("Awaiting closing", s["awaiting_closing"], border=True,
              help="Decision-time evidence complete; game not started so the closing price is not known yet.")
    st.metric("Excl. no decision odds", s["excluded_missing_decision_odds"], border=True)
    st.metric("Excl. incomplete prices", s["excluded_incomplete_prices"], border=True)
    st.metric("Excl. no closing odds", s["excluded_missing_closing_odds"], border=True)
st.caption("The target counts eligible, settled, properly time-aligned observations - not raw odds snapshots or "
           "predictions. No claim about model versus market is made before it is reached.")

tab_health, tab_table, tab_life, tab_perf, tab_cov = st.tabs(
    [":material/health_and_safety: Evidence health", ":material/table_rows: Evidence table",
     ":material/timeline: Lifecycle", ":material/monitoring: Performance", ":material/bar_chart: Coverage & quality"])

# ---------------------------------------------------------------- evidence health (Phase 5)
with tab_health:
    hs, AL, SC = data["health"], data["alerts"], data["sched"]
    LEVEL = {"healthy": ("Healthy", "green", ":material/check_circle:"),
             "attention": ("Attention required", "orange", ":material/warning:"),
             "critical": ("Critical", "red", ":material/error:"),
             "unknown": ("Not checked yet", "gray", ":material/help:")}
    lab, col, ico = LEVEL[hs["level"]]
    with st.container(horizontal=True, gap="small", vertical_alignment="center"):
        st.badge(f"Evidence health: {lab}", icon=ico, color=col)
        st.caption(f"Last quality check: {hs['last_check_utc'] or 'never'} UTC. The check runs with the hourly Health "
                   "status task, the daily run and postgame jobs, or `python -m nba_edge.ml.cli daily quality`. "
                   "This page only reads its results.")
    with st.container(horizontal=True, gap="small"):
        st.metric("Open critical", hs["open_critical"], border=True,
                  help="Integrity errors, conflicting results, corrupted or duplicated evidence. Resolved "
                       "automatically when no longer detected; never repaired silently.")
        st.metric("Open warnings", hs["open_warning"], border=True,
                  help="Conditions that can still be fixed: stale feeds, missing results, scheduler faults.")
        st.metric("Recorded warnings (24 h)", hs["recorded_warnings_24h"], border=True,
                  help="Permanent evidence gaps recorded once (e.g. a prediction made without decision-time odds).")
        st.metric("Informational (24 h)", hs["info_24h"], border=True,
                  help="New eligible comparisons, settlements, completed collection runs.")
    st.markdown("**Scheduled jobs**")
    if SC.empty:
        st.caption("No scheduler information available.")
    else:
        HCOL = {"healthy": GREEN, "attention": AMBER, "not configured": PAL.MUTED}
        st.dataframe(
            SC.drop(columns=["job"]).style.map(lambda v: f"color: {HCOL.get(v, '')}; font-weight: 600"
                                               if v in HCOL else "", subset=["health"]),
            hide_index=True, width="stretch", alt="Scheduler job health",
            column_config={"task": "Task", "expected_every_min": st.column_config.NumberColumn("Every (min)"),
                           "last_start_utc": "Last start (UTC)", "last_exit_code": "Last exit (log)",
                           "task_scheduler_last_result": "Task Scheduler result",
                           "task_scheduler_status": "Task state", "runs_logged_72h": "Runs (72 h)",
                           "lock_conflicts_24h": st.column_config.NumberColumn(
                               "Lock conflicts (24 h)", help="Exit 6: refused because another job held the lock"),
                           "health": "Health", "problems": st.column_config.TextColumn("Problems", width="large")})
        st.caption("From the scheduler logs (logs/scheduler) and Windows Task Scheduler. Exit 0 = ok, 6 = skipped "
                   "because another job was running, other codes = failure. Schedules are never changed here.")
    st.markdown("**Alert history**")
    if AL.empty:
        st.info("No alerts recorded yet. They appear after the first quality check.", icon=":material/info:")
    else:
        with st.container(horizontal=True, gap="small", vertical_alignment="bottom"):
            sev = st.multiselect("Severity", ["critical", "warning", "info"], key="me_al_sev", width=240)
            stt = st.multiselect("Status", ["open", "recorded", "resolved"], key="me_al_status", width=240)
            cats = st.multiselect("Category", sorted(AL["category"].unique()), key="me_al_cat", width=260)
            aq = st.text_input("Search", placeholder="Game ID, team, job", key="me_al_q", width=220)
        f = AL.copy()
        if sev:
            f = f[f["severity"].isin(sev)]
        if stt:
            f = f[f["status"].isin(stt)]
        if cats:
            f = f[f["category"].isin(cats)]
        if aq:
            f = f[(f["message"] + " " + f["subject"].fillna("")).str.contains(aq, case=False, regex=False)]
        SEVC = {"critical": RED, "warning": AMBER, "info": PAL.MUTED}
        st.caption(f"{len(f)} of {len(AL)} alert(s). Open = can still change; recorded = permanent fact or event, "
                   "written once; resolved = no longer detected.")
        st.dataframe(
            f[["severity", "status", "category", "message", "first_seen_utc", "last_seen_utc", "occurrences",
               "resolved_at_utc"]].style.map(lambda v: f"color: {SEVC.get(v, '')}; font-weight: 600"
                                             if v in SEVC else "", subset=["severity"]),
            hide_index=True, width="stretch", height=380, alt="Alert history",
            column_config={"severity": "Severity", "status": "Status", "category": "Category",
                           "message": st.column_config.TextColumn("Alert", width="large"),
                           "first_seen_utc": "First seen (UTC)", "last_seen_utc": "Last seen (UTC)",
                           "occurrences": st.column_config.NumberColumn("Seen", help="Times detected while open"),
                           "resolved_at_utc": "Resolved (UTC)"})
        with st.expander("What each alert means", icon=":material/menu_book:"):
            for c in sorted(set(AL["category"])):
                st.markdown(f"**{c}** - {M.EXPLAIN.get(c, '')}")

# ---------------------------------------------------------------- evidence table
with tab_table:
    if T.empty:
        st.info("No saved predictions yet.", icon=":material/info:")
    else:
        with st.container(horizontal=True, gap="small", vertical_alignment="bottom"):
            q = st.text_input("Search", placeholder="Team, game ID or bookmaker", key="me_q", width=220)
            seasons = st.multiselect("Season", sorted(T["season"].dropna().unique()), key="me_season", width=180)
            books = st.multiselect("Bookmaker", sorted(T["bookmaker"].dropna().unique()), key="me_book", width=240)
            versions = st.multiselect("Model version", sorted(T["model_version"].unique()), key="me_ver", width=240)
            statuses = st.multiselect("Evidence status", STATUS_ORDER, key="me_status", width=220)
            dmin, dmax = pd.to_datetime(T["game_date"]).min().date(), pd.to_datetime(T["game_date"]).max().date()
            dr = st.date_input("Game dates", (dmin, dmax), min_value=dmin, max_value=dmax, key="me_dates", width=220)
        f = T.assign(codes=T["matchup"], matchup=T["matchup"].map(N.home_first),
                     predicted_winner=T["predicted_winner"].map(N.nba), actual_result=T["actual_result"].map(N.nba),
                     prediction_time_utc=ghana.times(T["prediction_time_utc"]))
        if q:
            ql = q.lower()
            f = f[f[["matchup", "codes", "game_id", "bookmaker"]].astype(str).apply(
                lambda r: r.str.lower().str.contains(ql, regex=False)).any(axis=1)]
        if seasons:
            f = f[f["season"].isin(seasons)]
        if books:
            f = f[f["bookmaker"].isin(books)]
        if versions:
            f = f[f["model_version"].isin(versions)]
        if statuses:
            f = f[f["evidence_status"].isin(statuses)]
        if isinstance(dr, tuple) and len(dr) == 2:
            gd = pd.to_datetime(f["game_date"]).dt.date
            f = f[(gd >= dr[0]) & (gd <= dr[1])]
        st.caption(f"{len(f)} row(s): one per prediction x bookmaker. Odds and probabilities are for the model's "
                   "predicted winner. Empty cells mean the evidence does not exist - nothing is estimated.")

        def _color(v):
            c = {E.STATUS_ELIGIBLE: GREEN, E.STATUS_PENDING: BLUE, E.STATUS_EXCLUDED: AMBER,
                 E.STATUS_WARNING: RED}.get(v)
            return f"color: {c}; font-weight: 600" if c else ""
        cols = ["game_date", "matchup", "game_id", "prediction_time_utc", "model_version", "model_win_prob",
                "predicted_winner", "bookmaker", "decision_odds", "decision_implied_prob", "decision_no_vig_prob",
                "closing_odds", "closing_implied_prob", "actual_result", "settlement_status", "evidence_status",
                "exclusion_reason"]
        st.dataframe(
            f[cols].style.map(_color, subset=["evidence_status"]), hide_index=True, width="stretch", height=460,
            alt="Market evidence table",
            column_config={
                "game_date": st.column_config.TextColumn("Game date", help="US Eastern game date"),
                "matchup": "Matchup", "game_id": "Game ID",
                "prediction_time_utc": st.column_config.TextColumn("Predicted (Ghana)"),
                "model_version": "Model",
                "model_win_prob": st.column_config.NumberColumn("Model win prob", format="percent",
                                                                help="Saved model probability for the predicted winner"),
                "predicted_winner": "Pick", "bookmaker": "Bookmaker",
                "decision_odds": st.column_config.NumberColumn("Decision odds", format="%.2f",
                                                               help="Decimal price confirmed at/before prediction"),
                "decision_implied_prob": st.column_config.NumberColumn("Decision implied", format="percent",
                                                                       help="1 / decimal odds (includes margin)"),
                "decision_no_vig_prob": st.column_config.NumberColumn("No-vig", format="percent",
                                                                      help="Margin removed; requires both sides"),
                "closing_odds": st.column_config.NumberColumn("Closing odds", format="%.2f"),
                "closing_implied_prob": st.column_config.NumberColumn("Closing implied", format="percent"),
                "actual_result": "Result", "settlement_status": "Settlement",
                "evidence_status": "Evidence", "exclusion_reason": st.column_config.TextColumn("Reason", width="large"),
            })

# ---------------------------------------------------------------- lifecycle
with tab_life:
    if P.empty:
        st.info("No saved predictions yet.", icon=":material/info:")
    else:
        st.caption("Eight stages per prediction. Missing stages carry an explicit reason. Closing odds are never used "
                   "in place of decision-time odds.")
        stage_cols = [f"stage_{k}" for k, _ in E.STAGES]
        mat = P[["prediction_id", "game_date", "matchup"] + stage_cols].copy()
        mat["matchup"] = mat["matchup"].map(N.home_first)
        mat[stage_cols] = mat[stage_cols].apply(lambda c: c.map(lambda v: STATE_STYLE[v][0]))
        lab = {v: c for v, c in STATE_STYLE.values()}

        def _st(v):
            return f"color: {lab.get(v, '')}; font-weight: 600" if v in lab else ""
        st.dataframe(mat.style.map(_st, subset=stage_cols), hide_index=True, width="stretch", height=320,
                     alt="Prediction evidence lifecycle",
                     column_config={"prediction_id": "Prediction", "game_date": "Game date", "matchup": "Matchup",
                                    **{f"stage_{k}": label for k, label in E.STAGES}})
        opts = P["prediction_id"].tolist()
        pid = st.selectbox("Inspect a prediction", opts, key="me_life_pid", width=420,
                           format_func=lambda i: (lambda r: f"#{i}  {N.home_first(r['matchup'])}  {r['game_date']}  "
                                                            f"({r['evidence_status']})")(P.set_index("prediction_id").loc[i]))
        r = P.set_index("prediction_id").loc[pid]
        icon = {E.VERIFIED: ":material/check_circle:", E.PENDING: ":material/schedule:",
                E.MISSING: ":material/warning:", E.ERROR: ":material/error:"}
        color = {E.VERIFIED: "green", E.PENDING: "blue", E.MISSING: "orange", E.ERROR: "red"}
        with st.container(border=True):
            for i, (k, label) in enumerate(E.STAGES, 1):
                stt = r[f"stage_{k}"]
                c1, c2 = st.columns([2, 5], vertical_alignment="center")
                c1.badge(f"{i}. {label}", icon=icon[stt], color=color[stt])
                c2.markdown(f"<span style='color:#9AA0AA'>{STATE_STYLE[stt][0]}</span> - {r[f'stage_{k}_detail']}",
                            unsafe_allow_html=True)

# ---------------------------------------------------------------- performance
with tab_perf:
    vers = sorted(P.loc[P["eligible"], "model_version"].unique()) if len(P) else []
    allv = sorted(P["model_version"].unique()) if len(P) else []
    default = max(vers, key=lambda v: int((P["eligible"] & (P["model_version"] == v)).sum())) if vers else \
        (allv[-1] if allv else None)
    mv = st.selectbox("Model version", allv or ["-"], index=(allv.index(default) if default in allv else 0),
                      key="me_perf_ver", width=300,
                      help="Performance is computed per model version so each game appears once.")
    perf = E.performance(ev, None if mv == "-" else mv)
    n = perf["n"]
    if n == 0:
        st.info(f"No eligible settled comparisons yet for {mv}. Metrics appear once predictions have complete "
                "decision-time and closing odds and a verified result. Nothing is estimated in the meantime.",
                icon=":material/hourglass_empty:")
    else:
        if not perf["sufficient"]:
            st.warning(f"Sample of {n} is below the research minimum of {perf['min_sample']}. Differences shown are "
                       "not evidence of model superiority.", icon=":material/warning:")
        m, b = perf["model"], perf["bookmaker"]
        tbl = pd.DataFrame([
            {"Metric": "Accuracy (higher is better)", "Model": m["accuracy"], "Bookmaker": b["accuracy"], "n": n},
            {"Metric": "Log loss (lower is better)", "Model": m["log_loss"], "Bookmaker": b["log_loss"], "n": n},
            {"Metric": "Brier score (lower is better)", "Model": m["brier"], "Bookmaker": b["brier"], "n": n},
            {"Metric": "Calibration error, ECE (lower is better)", "Model": m["ece"], "Bookmaker": b["ece"], "n": n},
        ])
        st.dataframe(tbl, hide_index=True, width="stretch", alt="Model versus bookmaker metrics",
                     column_config={"Model": st.column_config.NumberColumn(format="%.4f"),
                                    "Bookmaker": st.column_config.NumberColumn(
                                        "Bookmaker (decision-time no-vig)", format="%.4f"),
                                    "n": st.column_config.NumberColumn("Sample (games)")})
        st.caption("Both columns are scored on the identical games and outcomes. Bookmaker probability = median "
                   "decision-time no-vig home probability across eligible bookmakers.")
        c1, c2 = st.columns(2)
        with c1:
            cal = perf["calibration"]
            base = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
                strokeDash=[4, 4], color=PAL.RULE, strokeWidth=1).encode(x="x", y="y")
            pts = alt.Chart(cal).mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=2).encode(
                x=alt.X("mean_predicted:Q", title="Mean predicted home-win probability", scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("observed:Q", title="Observed home-win rate", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("source:N", title=None, scale=alt.Scale(
                    domain=["Model", "Bookmaker (decision-time no-vig)"], range=[MODEL_C, BOOK_C]),
                    legend=alt.Legend(orient="bottom")),
                tooltip=[alt.Tooltip("source:N", title="Source"),
                         alt.Tooltip("mean_predicted:Q", title="Mean predicted", format=".3f"),
                         alt.Tooltip("observed:Q", title="Observed", format=".3f"),
                         alt.Tooltip("count:Q", title="Games in bin")])
            st.markdown(f"**Calibration** (n = {n})")
            st.altair_chart(base + pts, width="stretch")
        with c2:
            ot = perf["over_time"].melt(id_vars=["game_date", "cumulative_n"], value_vars=["br_model", "br_book"],
                                        var_name="series", value_name="brier")
            ot["series"] = ot["series"].map({"br_model": "Model", "br_book": "Bookmaker"})
            st.markdown(f"**Cumulative Brier score by game date** (n = {n})")
            st.altair_chart(alt.Chart(ot).mark_line(point=alt.OverlayMarkDef(size=60), strokeWidth=2).encode(
                x=alt.X("game_date:T", title="Game date"), y=alt.Y("brier:Q", title="Cumulative Brier (lower better)"),
                color=alt.Color("series:N", title=None, scale=alt.Scale(domain=["Model", "Bookmaker"],
                                                                       range=[MODEL_C, BOOK_C]),
                                legend=alt.Legend(orient="bottom")),
                tooltip=[alt.Tooltip("game_date:T", title="Through"), "series:N",
                         alt.Tooltip("brier:Q", format=".4f"), alt.Tooltip("cumulative_n:Q", title="Games")]),
                width="stretch")
        cl = perf.get("closing_line")
        if cl:
            st.markdown("**Closing-line movement** (same bookmaker, decision-time vs closing no-vig home probability)")
            with st.container(horizontal=True, gap="small"):
                st.metric("Pairs", cl["pairs"], border=True)
                st.metric("Mean move", f"{cl['mean_move_pp']:+.2f} pp", border=True)
                st.metric("Mean absolute move", f"{cl['mean_abs_move_pp']:.2f} pp", border=True)
                st.metric("Moved toward model", "-" if cl["share_toward_model"] is None else
                          f"{cl['share_toward_model']:.0%}", border=True,
                          help=f"Share of the {cl['moved_pairs']} pairs whose price moved at all.")
        if isinstance(perf.get("by_bookmaker"), pd.DataFrame) and len(perf["by_bookmaker"]):
            st.markdown("**By bookmaker** (each row: model vs that bookmaker on identical games)")
            st.dataframe(perf["by_bookmaker"], hide_index=True, width="stretch", alt="Per-bookmaker comparison",
                         column_config={c: st.column_config.NumberColumn(format="%.4f") for c in
                                        perf["by_bookmaker"].columns if c not in ("bookmaker", "n")})

# ---------------------------------------------------------------- coverage & quality
with tab_cov:
    cov = E.coverage_over_time(ev)
    if cov.empty:
        st.info("No saved predictions yet.", icon=":material/info:")
    else:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Decision-time odds coverage by game date**")
            st.altair_chart(alt.Chart(cov).mark_bar(color=GREEN, cornerRadiusTopLeft=4, cornerRadiusTopRight=4,
                                                    size=22).encode(
                x=alt.X("game_date:N", title="US game date"),
                y=alt.Y("decision_pct:Q", title="% of predictions", scale=alt.Scale(domain=[0, 100])),
                tooltip=[alt.Tooltip("game_date:N", title="Date"), alt.Tooltip("predictions:Q", title="Predictions"),
                         alt.Tooltip("with_decision:Q", title="With decision odds"),
                         alt.Tooltip("decision_pct:Q", title="Coverage %", format=".1f")]), width="stretch")
        with c2:
            st.markdown("**Closing odds coverage by game date** (started games only)")
            cc = cov[cov["started"] > 0]
            if cc.empty:
                st.caption("No game has started yet, so no closing price can exist.")
            else:
                st.altair_chart(alt.Chart(cc).mark_bar(color=GREEN, cornerRadiusTopLeft=4, cornerRadiusTopRight=4,
                                                       size=22).encode(
                    x=alt.X("game_date:N", title="US game date"),
                    y=alt.Y("closing_pct:Q", title="% of started games", scale=alt.Scale(domain=[0, 100])),
                    tooltip=[alt.Tooltip("game_date:N", title="Date"), alt.Tooltip("started:Q", title="Started games"),
                             alt.Tooltip("with_closing:Q", title="With closing odds"),
                             alt.Tooltip("closing_pct:Q", title="Coverage %", format=".1f")]), width="stretch")
        c3, c4 = st.columns(2)
        with c3:
            st.markdown("**Evidence eligibility by bookmaker** (prediction x bookmaker rows)")
            be = E.bookmaker_eligibility(ev)
            if be.empty:
                st.caption("No bookmaker has prices for any predicted game yet.")
            else:
                st.altair_chart(alt.Chart(be).mark_bar(cornerRadiusEnd=4, size=18, stroke=PAL.SURFACE,
                                                       strokeWidth=2).encode(
                    y=alt.Y("bookmaker:N", title=None, sort="-x"), x=alt.X("rows:Q", title="Rows"),
                    color=alt.Color("evidence_status:N", title="Evidence", scale=STATUS_SCALE,
                                    legend=alt.Legend(orient="bottom")),
                    order=alt.Order("evidence_status:N"),
                    tooltip=["bookmaker:N", alt.Tooltip("evidence_status:N", title="Evidence"),
                             alt.Tooltip("rows:Q", title="Rows")]), width="stretch")
        with c4:
            st.markdown("**Exclusions and pending items by reason** (predictions)")
            ex = E.exclusion_reasons(ev)
            if ex.empty:
                st.caption("Every prediction is eligible.")
            else:
                ex["kind"] = ex["category"].map(lambda c: E.STATUS_WARNING if c == "data_warning" else
                                                E.STATUS_PENDING if c.startswith("awaiting") else E.STATUS_EXCLUDED)
                st.altair_chart(alt.Chart(ex).mark_bar(cornerRadiusEnd=4, size=18).encode(
                    y=alt.Y("label:N", title=None, sort="-x", axis=alt.Axis(labelLimit=320)),
                    x=alt.X("predictions:Q", title="Predictions"),
                    color=alt.Color("kind:N", title=None, scale=STATUS_SCALE, legend=alt.Legend(orient="bottom")),
                    tooltip=[alt.Tooltip("label:N", title="Reason"), alt.Tooltip("predictions:Q", title="Predictions")]),
                    width="stretch")
        with st.expander("Coverage data (table view)", icon=":material/table_view:"):
            st.dataframe(cov, hide_index=True, width="stretch", alt="Coverage by date")
