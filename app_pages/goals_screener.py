"""Soccer goals screener: pre-match goals markets for every fixture, one consistent screening system."""

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from nba_edge import sportybet_names as N
from nba_edge.leagues import LEAGUES, SOCCER
from nba_edge.leagues.goals import (EXTRA, INDICATORS, MARKETS, TOP_MIN_PASSES, VALUE_MIN_EDGE_PP, market_calibration,
                                    reason, top_picks, top_record, track_record, value_label, value_record)
from nba_edge.mixed_slip import kickoff_gh, sportybet_wording
from nba_edge.ui import ghana, slip
from nba_edge.ui import terminal_view as V

ET = ZoneInfo("America/New_York")   # the day of the lists and of the Top 10 record; times are shown in Ghana time

st.caption("Every fixture is screened the same way from data available before kick-off: six indicators over each "
           "team's last 10 matches, and an **estimated probability = the competition's rate over the last year + "
           "a small adjustment for the screens passed**. On 33,000 past matches this was more accurate than per-match "
           "model probabilities; matches passing 6/6 screens went over about 2-3 points more often than their "
           "league. Screens are filters, not guarantees. **Informational only - not betting advice.**")


df = V.goals(V.key())
if df.empty:
    st.info("No soccer data yet. The pipeline loads two seasons per competition on its first runs.",
            icon=":material/info:")
    st.stop()

now = datetime.now(UTC)
tab_top, tab_league, tab_cup, tab_market, tab_record = st.tabs([
    ":material/star: Top 10", ":material/stadium: Leagues", ":material/emoji_events: Cups & international",
    ":material/price_check: Market check", ":material/fact_check: Track record"])


room = []         # where the reports' Add buttons go, drawn last (see ui.slip.add_buttons)


def fixtures_view(kind: str, key: str) -> None:
    comps = [k for k in SOCCER if LEAGUES[k].get("kind", "league") == kind]
    with st.container(horizontal=True, vertical_alignment="bottom"):
        window = st.segmented_control("When", ["Today", "Tomorrow", "Next 3 days"], default="Today",
                                      key=f"{key}_when") or "Today"
        chosen = st.multiselect("Competitions", comps, format_func=N.competition,
                                placeholder="All competitions", key=f"{key}_comps", width=360)
        min_pass = st.select_slider("Screens passed (min)", options=list(range(0, 7)), value=0, key=f"{key}_min")
    today = now.astimezone(ET).date()
    start, end = {"Today": (today, today), "Tomorrow": (today + timedelta(days=1),) * 2,
                  "Next 3 days": (today, today + timedelta(days=2))}[window]
    st.caption(f"Matches from {ghana.hours(start, end)}.")
    v = df[df["league"].isin(chosen or comps) & (df["status"] == "scheduled") & (df["t"] > now)].copy()
    v["day"] = v["t"].dt.tz_convert(ET).dt.date
    v = v[(v["day"] >= start) & (v["day"] <= end)]
    if min_pass:
        v = v[v["passes"].fillna(-1) >= min_pass]
    v = v.sort_values(["best_prob", "passes"], ascending=False)
    with st.container(horizontal=True):
        st.metric("Fixtures", len(v), border=True)
        st.metric("Passing 6/6 screens", int((v["passes"] == 6).sum()), border=True)
        st.metric("Passing 5+ screens", int((v["passes"] >= 5).sum()), border=True)
    if v.empty:
        st.info("No fixtures for this selection.", icon=":material/info:")
        return
    show = st.session_state.get(f"{key}_n", 20)
    for i, r in enumerate(v.head(show).to_dict(orient="records")):
        report_card(r, f"{key}_{i}")
    if len(v) > show:
        st.button(f"Show more ({len(v) - show} left)", key=f"{key}_more",
                  on_click=lambda: st.session_state.update({f"{key}_n": show + 20}))


def report_card(r: dict, place: str) -> None:
    match = f"{r['home_name']} vs {r['away_name']}"
    with st.container(border=True):
        st.markdown(f"**{N.text(r['league'], match, match)}**  \n"
                    f":gray[{N.competition(r['league'])} · {kickoff_gh(r['t'])} (Ghana time)]")
        left, right = st.columns([1, 1])
        with left:
            st.dataframe(pd.DataFrame({"Market": list(MARKETS.values()),
                                       "Estimated probability": [r[f"p_{m}"] for m in MARKETS]}),
                         hide_index=True, width="stretch", column_config={
                             "Estimated probability": st.column_config.ProgressColumn(format="percent", min_value=0,
                                                                                      max_value=1)})
        with right:
            passes = "-" if pd.isna(r["passes"]) else f"{int(r['passes'])}/6"
            st.markdown(f"**Best statistical selection:** {MARKETS[r['best']]}  \n"
                        f"**Risk assessment:** {r['risk']}  \n"
                        f"**Screens passed:** {passes}")
            _, market, button = sportybet_wording("Soccer", r["best"], match)
            st.caption(N.find(r["league"], match, market, button))
            room.append(([(f"{r['league']}:{r['game_id']}:{r['best']}", r["best"])], f"{place}_add",
                         st.container(horizontal=True)))
            st.caption(f"Reason: {reason(r)}")
            if value_label(r):
                ln = r["total_line"]
                st.caption(f"Market (DraftKings, no-vig): Over {ln:g} **{r['mkt_over']:.0%}** · Under {ln:g} "
                           f"**{r['mkt_under']:.0%}** vs estimate {r['est_over']:.0%} / {r['est_under']:.0%}. The market "
                           f"also prices team strength, so it is the better estimate for this line.")
        with st.expander("Other markets: Over 0.5, Under 4.5 / 5.5, double chance"):
            st.dataframe(pd.DataFrame({"Market": list(EXTRA.values()),
                                       "Estimated probability": [r[f"p_{m}"] for m in EXTRA]}),
                         hide_index=True, width="stretch", column_config={
                             "Estimated probability": st.column_config.ProgressColumn(format="percent", min_value=0,
                                                                                      max_value=1)})
            src = ("the soccer model's home / draw / away probabilities" if r.get("dc_source") == "model"
                   else "the competition's rate (no model prediction for this match yet)")
            st.caption(f"Double chance from {src}; goals markets from the competition's rate over the last year. "
                       "Very likely outcomes usually pay very little - a high probability is not value.")
        with st.expander("Screening indicators"):
            rows = []
            for col, label, thr, kind in INDICATORS:
                val = r.get(col)
                ok = None if pd.isna(val) else val >= thr
                fmt = (lambda x: f"{x:.2f}") if kind == "goals" else (lambda x: f"{x:.0%}")
                rows.append({"Indicator": label, "Value": "-" if pd.isna(val) else fmt(val),
                             "Threshold": f"{thr:g}+" if kind == "goals" else f"{thr:.0%}+",
                             "Passed": "-" if ok is None else ("✅" if ok else "❌")})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption(f"Sample: last {int(r['form_games']) if pd.notna(r['form_games']) else 0} matches per team "
                       f"(10 wanted, 6 minimum). Competition average {r['league_goals']:.2f} goals per game.")


with tab_top:
    st.caption(f"The ten strongest fixtures across all {len(SOCCER)} competitions (leagues and cups): at least "
               f"{TOP_MIN_PASSES} of 6 screens passed, ranked by the estimated probability of the best market.")
    when = st.segmented_control("Day", ["Today", "Tomorrow", "Next 3 days"], default="Today",
                                key="gs_top_when") or "Today"
    today = now.astimezone(ET).date()
    days = {"Today": [today], "Tomorrow": [today + timedelta(days=1)],
            "Next 3 days": [today + timedelta(days=i) for i in range(3)]}[when]
    st.caption(f"Matches from {ghana.hours(days[0], days[-1])}.")
    top = top_picks(df, days, now=now)
    rec = top_record(df, since=(now - timedelta(days=90)).date())
    if len(rec):
        n, hits = int(rec["selections"].sum()), int(rec["hits"].sum())
        est = float((rec["avg_estimate"] * rec["selections"]).sum() / n)
        st.caption(f"Past 90 days, each day's top 10 as it looked before kick-off: **{hits}/{n} hit ({hits / n:.0%})** "
                   f"vs {est:.0%} estimated. The top of any ranked list runs a little optimistic, because ranking "
                   f"favours the estimates that happen to be too high.")
    if top.empty:
        st.info("No upcoming fixture passes enough screens for this day yet.", icon=":material/info:")
    else:
        shown = N.rows(top)          # team and league names as on SportyBet
        # the first three columns are as wide as a phone, so the pick and its chance need no swiping
        st.dataframe(pd.DataFrame({
            "Match": shown["home_name"] + " vs " + shown["away_name"], "Best selection": top["best"].map(MARKETS),
            "Estimate": top["best_prob"], "Kick-off (Ghana)": top["t"].map(kickoff_gh),
            "Competition": top["league"].map(N.competition),
            "Screens": top["passes"].astype(int).astype(str) + "/6", "Risk": top["risk"],
            "#": range(1, len(top) + 1)}),
            hide_index=True, width="stretch", height="content", row_height=66, column_config={    # over 64 px: text wraps
                "Match": st.column_config.TextColumn(width=165), "Best selection": st.column_config.TextColumn(width=105),
                "Estimate": st.column_config.NumberColumn(format="percent", width=75)})
        st.caption("Full reports:")
        for i, r in enumerate(top.to_dict(orient="records")):
            report_card(r, f"gs_top_{i}")

with tab_league:
    fixtures_view("league", "gs_league")
with tab_cup:
    st.caption("Cups and international competitions are screened separately: rotation, two-legged ties and mixed "
               "levels change scoring patterns, and teams play fewer matches in them.")
    fixtures_view("cup", "gs_cup")
with tab_market:
    st.caption(f"Our estimate vs DraftKings' over/under price at the posted line (2.5 or 3.5 goals; other markets are "
               f"not priced in the data). **These are disagreements, not value:** the first comparison found gaps of "
               f"{VALUE_MIN_EDGE_PP:g}+ points on more than half of all fixtures - far too often to be real edges - because "
               f"the estimate is mostly the competition's average while the market also prices team strength. Each "
               f"fixture's first {VALUE_MIN_EDGE_PP:g}+ point disagreement is recorded with its price, so the table below "
               f"shows over time whether disagreeing with the market ever pays.")
    up = df[df["value"] & (df["status"] == "scheduled") & (df["t"] > now)].sort_values("value_edge_pp", ascending=False)
    if up.empty:
        st.info("No upcoming fixture with a priced line disagrees by enough.", icon=":material/info:")
    else:
        shown = N.rows(up)
        st.dataframe(pd.DataFrame({
            "Match": shown["home_name"] + " vs " + shown["away_name"],
            "Competition": up["league"].map(N.competition),
            "Kick-off (Ghana)": up["t"].map(kickoff_gh),
            "Side": [value_label(r) for r in up.to_dict(orient="records")],
            "Price": up["value_price"],
            "Market": [o if s == "over" else u for s, o, u in zip(up["value_side"], up["mkt_over"], up["mkt_under"])],
            "Estimate": [o if s == "over" else u for s, o, u in zip(up["value_side"], up["est_over"], up["est_under"])],
            "Gap (pp)": up["value_edge_pp"]}).head(40), hide_index=True, width="stretch", column_config={
                "Price": st.column_config.NumberColumn(format="%.2f"),
                "Market": st.column_config.NumberColumn(format="percent"),
                "Estimate": st.column_config.NumberColumn(format="percent"),
                "Gap (pp)": st.column_config.NumberColumn(format="%+.1f")})
    vr = value_record()
    graded = vr.dropna(subset=["won"]) if len(vr) else vr
    with st.container(horizontal=True):
        st.metric("Disagreements tracked", len(vr), border=True)
        st.metric("Settled record", f"{int(graded['won'].sum())}-{int(len(graded) - graded['won'].sum())}"
                  if len(graded) else "-", border=True)
        st.metric("Flat-stake profit", f"{graded['profit'].sum():+.2f}u" if len(graded) else "-", border=True,
                  help="1 unit at the price recorded when the disagreement was first seen.")
        clv = vr.dropna(subset=["clv_pct"]) if len(vr) else vr
        st.metric("Beat the closing price", f"{(clv['clv_pct'] > 0).mean():.0%}" if len(clv) else "-", border=True,
                  help="Share of tracked prices better than the last pregame price at the same line.")
    if len(graded):
        from nba_edge import record_ranges as R
        st.caption(R.roi_line(graded["profit"]) + " Each range would hold the true long-run figure 19 times in 20.")

with tab_record:
    days = st.segmented_control("Period", [30, 90, 365], default=90, format_func=lambda d: f"Last {d} days",
                                key="gs_period") or 90
    since = (now - timedelta(days=days)).date()
    rec = track_record(df, since)
    st.caption("Settled fixtures in the period, graded as if the best statistical selection had been taken. Computed "
               "the same way as live screens (only data before each kick-off). First-half grading needs the "
               "half-time score, which is collected for recent games.")
    if rec.empty:
        st.info("No settled fixtures in this period yet.", icon=":material/info:")
    else:
        st.dataframe(rec, hide_index=True, column_config={
            "hit_rate": st.column_config.NumberColumn("Hit rate", format="percent"),
            "avg_estimate": st.column_config.NumberColumn("Avg. estimate", format="percent")})
        s = df[df["best_hit"].notna() & (df["t"] >= pd.Timestamp(since, tz="UTC"))]
        by = s.groupby("passes").agg(fixtures=("best_hit", "size"), hit_rate=("best_hit", "mean"),
                                     avg_estimate=("best_prob", "mean")).reset_index()
        cal = market_calibration(df, since)
        st.caption("Every settled fixture, every market (including the other markets): how often it happened vs the "
                   "average estimate.")
        st.dataframe(cal, hide_index=True, column_config={
            "happened": st.column_config.NumberColumn("Happened", format="percent"),
            "avg_estimate": st.column_config.NumberColumn("Avg. estimate", format="percent")})
        st.caption("By screens passed:")
        st.dataframe(by, hide_index=True, column_config={
            "passes": "Screens passed", "hit_rate": st.column_config.NumberColumn("Hit rate", format="percent"),
            "avg_estimate": st.column_config.NumberColumn("Avg. estimate", format="percent")})

slip.add_buttons(room, lambda: V.acc_pool(V.key(), V.POOL_DAYS))
