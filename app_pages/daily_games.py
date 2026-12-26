import html
from datetime import date

import pandas as pd
import streamlit as st

from nba_edge import sportybet_names as N
from nba_edge.daily import predict_fixture, results_staleness
from nba_edge.fixtures import (
    current_season_label,
    is_predictable,
    refresh_live,
    refresh_schedule,
)
from nba_edge.active_models import active_champions, active_total, champion_banner, short_version
from nba_edge.ml import registry
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.ml.live_calibration import label_chip_text
from nba_edge.players.availability import fetch_espn_injuries, injury_freshness
from nba_edge.tracker import load_predictions
from nba_edge.ui import data as D
from nba_edge.ui import ghana, slip
from nba_edge.ui import terminal_view as V

DB = D.db_key()
st.session_state.setdefault("dg_msg", [])

st.caption("Official NBA fixtures (NBA Stats schedule + live scoreboard). Predictions are only made for games that "
           "are scheduled and have not tipped off; live, completed, postponed and cancelled games are never "
           "predicted. Each fixture is predicted once per model version. Probabilities are estimates, not "
           "guarantees.")


def _msg(kind, text):
    st.session_state.dg_msg.append((kind, text))


def _refresh_schedule():
    st.session_state.dg_msg = []
    try:
        r = refresh_schedule(current_season_label())
        _msg("success", f"Schedule {r['season']}: {r['games']} games ({r['inserted']} new, {r['updated']} updated).")
    except RuntimeError as exc:
        _msg("error", f"{exc} Use Predictions → manual matchup as a fallback.")
    D.clear_caches()


def _refresh_live():
    st.session_state.dg_msg = []
    try:
        r = refresh_live()
        _msg("success", f"Live scoreboard {r['scoreboard_date']}: {r['games']} games updated.")
    except RuntimeError as exc:
        _msg("error", str(exc))
    D.clear_caches()


def _refresh_injuries():
    st.session_state.dg_msg = []
    try:
        r = fetch_espn_injuries()
        _msg("success", f"Injury report: {r['matched']} statuses recorded, {len(r['unmatched'])} unmatched, "
                        f"{r['delisted']} no longer listed (now unknown).")
    except RuntimeError as exc:
        _msg("error", f"{exc} Record statuses manually in Player Intelligence.")
    D.clear_caches()


with st.container(horizontal=True, vertical_alignment="bottom"):
    day = st.date_input("US date", value=date.today(), key="dg_date", width=180)
    st.button("Refresh schedule", icon=":material/sync:", on_click=_refresh_schedule, key="btn_refresh_schedule")
    st.button("Refresh live scores", icon=":material/live_tv:", on_click=_refresh_live, key="btn_refresh_live")
    st.button("Refresh injury report", icon=":material/healing:", on_click=_refresh_injuries, key="btn_refresh_injuries")

st.caption(f"Games from {ghana.hours(day)}.")

for kind, text in st.session_state.dg_msg:
    {"success": st.success, "warning": st.warning}.get(kind, st.error)(text)

# ---------------------------------------------------------------- data freshness
stale = results_staleness()
fresh = injury_freshness()
for w in stale["warnings"]:
    st.warning(w + " Run `python -m nba_edge.ml.cli refresh` (or Data Center → download the current season).",
               icon=":material/update:")
if fresh["stale"]:
    st.warning(fresh["message"], icon=":material/healing:")
else:
    st.caption(fresh["message"])

fx = D.fixtures_between(DB, str(day), str(day))
if fx.empty:
    st.info("No fixtures stored for this date. Refresh the schedule, or pick another date.", icon=":material/event_busy:")
    st.page_link("app_pages/ensemble_predictions.py", label="Manual matchup prediction", icon=":material/arrow_forward:")
    st.stop()

counts = fx["status"].value_counts()
with st.container(horizontal=True):
    for s in ("scheduled", "live", "final", "postponed", "cancelled"):
        if s in ("scheduled", "live", "final") or counts.get(s, 0):
            st.metric(s.capitalize(), int(counts.get(s, 0)), border=True)

version, kind = registry.deployment_version()
champions = active_champions(legacy_version=version)
if version:
    st.caption(f"Predicting with **{version}** ({kind} model). Active model per market: "
               f"**{champion_banner(champions)}**.")
else:
    st.warning("No trained model yet - train one in the Model Training Center.", icon=":material/model_training:")

tracked = load_predictions()
tracked = tracked[tracked["game_id"].isin(fx["game_id"])] if not tracked.empty else tracked
done_ids = set(tracked.loc[tracked["model_version"] == version, "game_id"]) if version and not tracked.empty else set()
todo = [r for r in fx.to_dict(orient="records") if is_predictable(r)[0] and r["game_id"] not in done_ids]
# games still missing a prediction from the active totals champion (when that is a market model)
mk_todo = ([r for r in fx.to_dict(orient="records") if is_predictable(r)[0]
            and active_total(r["game_id"])["source"] != "market_predictions"]
           if champions["total"]["engine"] == "market" else [])


def _predict_all():
    st.session_state.dg_msg = []
    n_ok, errors = 0, []
    for r in todo:
        out = predict_fixture(r)
        if "error" in out:
            errors.append(f"{N.nba(r['home_team'])} vs {N.nba(r['away_team'])}: {out['error']}")
        else:
            n_ok += 1
    _msg("success", f"Predicted and recorded {n_ok} game(s) in the Prediction Tracker.")
    if mk_todo:   # market champions (e.g. totals) predict their markets too
        from nba_edge.daily_orchestrator import predict_markets_batch
        from nba_edge.features import load_team_games
        try:
            ids = [r["game_id"] for r in mk_todo]
            mk = predict_markets_batch(ids, fx.set_index("game_id"), load_team_games())
            errs = [f"{x['game_id']}: {x['error']}" for x in mk.get("fixtures", []) if x.get("error")]
            _msg("success" if not errs else "warning",
                 f"Market champions ({champion_banner(champions)}): {len(ids) - len(errs)} game(s) recorded"
                 + (f"; skipped {'; '.join(errs)}" if errs else "."))
        except Exception as exc:
            _msg("warning", f"Market champion predictions failed: {exc}")
    for e in errors:
        _msg("error", e)
    D.clear_caches()


st.button(f"Predict {len(todo)} scheduled game(s) and save to tracker"
          + (f" (+{len(mk_todo)} for TOTALS: {short_version(champions['total']['version'])})" if mk_todo else ""),
          type="primary", icon=":material/online_prediction:", on_click=_predict_all, key="btn_predict_day",
          disabled=not version or not (todo or mk_todo))
if done_ids:
    st.caption(f"{len(done_ids)} fixture(s) on this date already have a prediction from {version}; they are not "
               "predicted again.")

latest = (tracked.sort_values("prediction_id").groupby("game_id").tail(1).set_index("game_id")
          if not tracked.empty else pd.DataFrame())
from nba_edge.markets.lines import lines_vs_model, market_picks  # noqa: E402
from nba_edge.pregame import lineup_changes, load_updates  # noqa: E402

try:
    _lv = lines_vs_model()
    PICKS = market_picks(_lv) if not _lv.empty else {}
except Exception:  # noqa: BLE001 - lines are optional context
    PICKS = {}


def _market_row(pid, ver=None) -> str:
    """Spread and total picks of a saved prediction (the side the model favours vs the market), shown as tracked."""
    picks = PICKS.get(int(pid)) or {}
    items = []
    for market, label in (("spread", "Spread"), ("total", "Total")):
        m = picks.get(market)
        if not m:
            continue
        # tracked, not rated: spread/total probabilities were overconfident in the first live weeks
        items.append(f'<div class="edge-stat"><div class="k">{label} · tracking · '
                     f'{html.escape(short_version(m.get("model_version") or ver))}'
                     f'</div><div class="v">'
                     f'{html.escape(N.nba(m["label"]))}</div><div class="r">@ {m["odds"]:.2f}</div></div>')
    return f'<div class="edge-stats edge-stats-2">{"".join(items)}</div>' if items else ""

_pg = load_updates()
pregame = _pg.drop_duplicates("game_id", keep="last").set_index("game_id") if len(_pg) else pd.DataFrame()


def _pregame_line(gid: str) -> str:
    """The re-check made shortly before tipoff with fresh injuries (the saved pick above stays the record)."""
    if gid not in pregame.index:
        return ""
    e = html.escape
    u = pregame.loc[gid]
    home_pick = u["orig_home_win_prob"] >= 0.5
    team = u["home_team"] if home_pick else u["away_team"]
    before = u["orig_home_win_prob"] if home_pick else 1 - u["orig_home_win_prob"]
    after = u["home_win_prob"] if home_pick else 1 - u["home_win_prob"]
    lineup = ('<span class="edge-chip green">Lineup complete</span>' if u["lineup_complete"]
              else '<span class="edge-chip orange">Lineup incomplete</span>')
    ch = lineup_changes(u)
    names, back = ([f"{e(n)} ({e(N.nick(u[f'{s}_team']))})" for s in ("home", "away") for n in ch[k][s]]
                   for k in ("out", "back"))
    extra = (f" · now out: {', '.join(names)}" if names else "") + (f" · back: {', '.join(back)}" if back else "")
    flip = f' <span class="edge-chip red">Pick flips</span>' if after < 0.5 else ""
    return (f'<div class="edge-pregame"><span class="edge-pregame-k">Pregame check · {kickoff_gh(u["created_at"])} '
            f'(Ghana time)</span>'
            f'<span>{e(N.nba(team))} {before:.0%} → <b>{after:.0%}</b> ({(after - before) * 100:+.0f} pp){extra}'
            f'</span>'
            f'<span class="edge-foot">{lineup}{flip}</span></div>')
STATUS_COLOR = {"scheduled": "blue", "live": "red", "final": "gray", "postponed": "orange", "cancelled": "orange"}
CONF_COLOR = {"strong": "green", "moderate": "blue", "lean": "gray", "toss-up": "orange"}


def _card(r: dict) -> str:
    e = html.escape
    status, home, away = r["status"], e(N.nba(r["home_team"])), e(N.nba(r["away_team"]))     # as on SportyBet
    tip = pd.to_datetime(r["tipoff_utc"], utc=True, errors="coerce")
    when = f"{kickoff_gh(tip)} (Ghana time)" if pd.notna(tip) else "Tip-off time unknown"
    tip_passed = status == "scheduled" and pd.notna(tip) and tip <= pd.Timestamp.now(tz="UTC")
    chip = ('<span class="edge-chip orange">Tipoff passed</span>' if tip_passed else
            f'<span class="edge-chip {STATUS_COLOR.get(status, "gray")}">{e(status)}</span>')
    out = [(f'<div class="edge-game"><div class="edge-game-head"><div>'
            f'<div class="edge-teams">{home}<span class="at">vs</span>{away}</div>'
            f'<div class="edge-meta">{when} · {e(r.get("arena") or "")}</div></div>'
            f'{chip}</div>')]
    if status in ("live", "final") and pd.notna(r["home_score"]):
        out.append(f'<div class="edge-score">{home} {int(r["home_score"])} – {int(r["away_score"])} {away} '
                   f'<span class="edge-meta">{e(r["status_text"] or "")}</span></div>')
    if r["game_id"] in latest.index:
        p = latest.loc[r["game_id"]]
        hp, ap = float(p["home_win_prob"]), float(p["away_win_prob"])
        home_fav = hp >= 0.5
        out.append(
            '<div><div class="edge-bar-labels">'
            f'<span class="{"fav" if home_fav else ""}">{home} {hp:.0%}</span>'
            f'<span class="{"" if home_fav else "fav"}">{away} {ap:.0%}</span></div>'
            f'<div class="edge-bar"><span class="h {"fav" if home_fav else ""}" style="width:{hp * 100:.1f}%"></span>'
            f'<span class="a {"" if home_fav else "fav"}" style="width:{ap * 100:.1f}%"></span></div></div>')

        lv = e(short_version(p["model_version"]))
        tot = active_total(r["game_id"], legacy=p.to_dict())   # the active TOTALS model's number, labelled
        tot_rng = (f"{tot['lo']:.0f}–{tot['hi']:.0f}" if tot["lo"] is not None and pd.notna(tot["lo"]) else "")

        def stat(k, v, rng):
            return f'<div class="edge-stat"><div class="k">{k}</div><div class="v">{v}</div><div class="r">{rng}</div></div>'
        out.append('<div class="edge-stats">'
                   + stat(f"Score · {lv}", f"{p['pred_home_pts']:.0f}–{p['pred_away_pts']:.0f}",
                          f"{e(N.nick(p['home_team']))}–{e(N.nick(p['away_team']))}")
                   + stat(f"Total · {e(tot['label'])}", f"{tot['value']:.0f}", tot_rng)
                   + stat(f"Margin · {lv}", f"{p['pred_margin']:+.1f}", f"{p['margin_lo']:+.0f} to {p['margin_hi']:+.0f}")
                   + '</div>')
        if tot["note"]:
            out.append(f'<div class="edge-meta">Total: {e(tot["note"])}.</div>')
        conf = str(p["uncertainty"] or "")
        lineup = ('<span class="edge-chip green">Lineup complete</span>' if p["lineup_complete"]
                  else '<span class="edge-chip orange">Lineup incomplete</span>')
        result = ""
        if pd.notna(p["actual_home_pts"]):
            result = (f'<span class="edge-chip {"green" if p["correct"] else "red"}">'
                      f'{"Correct" if p["correct"] else "Wrong"} · {e(N.nick(str(p["actual_winner"])))} won</span>')
        conf_txt = label_chip_text(conf, D.label_rates(DB).get(p["model_version"], {})) if conf else conf
        out.append(f'<div class="edge-foot"><span class="edge-chip {CONF_COLOR.get(conf, "gray")}">{e(conf_txt)}</span>'
                   f'{lineup}{result}<span>#{int(p["prediction_id"])} · {e(str(p["model_version"]))} · 80% ranges'
                   '</span></div>')
        out.append(_market_row(p["prediction_id"], p["model_version"]))
        out.append(_pregame_line(r["game_id"]))
    out.append("</div>")
    return "".join(out)


room = []
for r in fx.to_dict(orient="records"):
    with st.container(border=True):
        st.markdown(_card(r), unsafe_allow_html=True)
        tip = pd.to_datetime(r["tipoff_utc"], utc=True, errors="coerce")
        if r["status"] == "scheduled" and tip > pd.Timestamp.now(tz="UTC") and r["game_id"] in latest.index:
            room.append(slip.spot(slip.nba(r["game_id"], latest.loc[r["game_id"], "home_win_prob"]), f"dg_add_{r['game_id']}"))
        if r["status"] == "scheduled" and pd.notna(tip) and tip <= pd.Timestamp.now(tz="UTC"):
            st.caption("Stored status not refreshed since tipoff - use Refresh live scores.")
        if r["game_id"] not in latest.index:
            if r["status"] != "scheduled":
                st.caption(f"Not predictable ({r['status']}).")
            else:
                ok, why = is_predictable(r)
                st.caption("Not yet predicted." if ok else why)

slip.add_buttons(room, lambda: V.acc_pool(DB, V.POOL_DAYS))
