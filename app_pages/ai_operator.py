"""AI System Operator (phase 1, read-only): ask in plain words for predictions the NBA Edge engines already made.

The operator reads the request with a rules-based parser (no AI service, no network), retrieves the Accumulator
Builder's own pool in its own order, traces every selection to its stored prediction record, applies the filters and
checks the result with the existing combination maths, leg checks and mixed-slip rules. Questions about the app
(results, accuracy, data freshness, models, pages) are answered from stored records (``knowledge``). It never creates
or changes a prediction, never saves a slip and never places a bet. All logic lives in ``nba_edge.system_operator``.

Saved requests (``nba_edge.saved_requests``) are the user's favourite request texts kept as one-tap buttons; a tap
runs the request again on the current predictions. Only the text is kept, never a result.
"""

import importlib

import pandas as pd
import streamlit as st

from nba_edge import access, saved_requests
from nba_edge import accumulator as A
from nba_edge import sportybet_names as N
from nba_edge.system_operator import freshness
from nba_edge.ui import cards, fresh, slip
from nba_edge.ui import terminal_view as V

# after an update Streamlit may still hold the previous operator modules: reload them once if they are stale
if freshness.outdated():
    freshness = importlib.reload(freshness)
E, P = freshness.current_modules()
SR = fresh.reloaded(saved_requests)       # Streamlit Cloud keeps old modules after an update
PAGE = P.C.MAX_LEGS                       # picks listed at once: all of them when a number was asked for

access.require("internal_pages")

st.caption("Ask for predictions the system has already made (how many, which sports, teams or leagues, which days, odds "
           "limits, a combined odds target), or ask about the app: your results, accuracy, data freshness, models and pages. "
           "The operator retrieves, filters and answers from stored records; it is not another prediction engine. "
           "**Informational only - not betting advice.**")
st.info(E.READ_ONLY, icon=":material/lock:")


def _pool(days: int) -> pd.DataFrame:
    return V.acc_pool(V.key(), days)     # the Accumulator Builder's own pool and cache (shared by every page)


@st.cache_data(ttl=300, show_spinner=False)
def _load_saved() -> list[dict]:
    return SR.load()


def _more(asked: str, shown: int) -> None:
    st.session_state["op_more"] = (asked, shown + 2 * PAGE)


def _use(text: str) -> None:              # a saved request's button: fill the box and run it
    st.session_state["op_text"] = text
    st.session_state["op_last"] = text


try:
    saved_list, saved_error = _load_saved(), None
except Exception as exc:  # noqa: BLE001 - the operator works without its saved requests
    saved_list, saved_error = [], f"{type(exc).__name__}: {exc}"
if saved_list:
    st.markdown("**Saved requests**")
    with st.container(horizontal=True, key="op_saved_requests"):
        for item in saved_list:
            label = item["text"] if len(item["text"]) <= 60 else item["text"][:57] + "..."
            st.button(label, key=f"op_sr_{item['id']}", on_click=_use, args=(item["text"],), help=item["text"],
                      icon=":material/bolt:")
elif SR.can_save() and saved_error is None:
    st.caption("Run a request and tap **Save request** to keep it here as a one-tap button.")
if saved_error:
    st.warning(f"Saved requests could not be read ({saved_error}). The operator works as usual.")

with st.form("op_form", border=True):
    text = st.text_area("Your request", key="op_text", height=90,
                        placeholder=P.EXAMPLES[0])
    st.caption("Examples: " + " · ".join(f"*{e}*" for e in P.EXAMPLES))
    st.caption(f"Odds: a number of picks starts at **{P.C.START_ODDS[0]:.2f}**, as in the Accumulator Builder. Say "
               "*any odds* to see every pick.")
    st.caption("Questions: " + " · ".join(f"*{e}*" for e in E.K.EXAMPLES) + " · *help*")
    submitted = st.form_submit_button("Run request", type="primary", icon=":material/play_arrow:")

if submitted:
    st.session_state["op_last"] = text
request = st.session_state.get("op_last")
if not request:
    st.stop()

res = E.run(request, pool_fn=_pool)

if SR.can_save() and saved_error is None:
    kept = next((x for x in saved_list if " ".join(x["text"].split()).casefold()
                 == " ".join(request.split()).casefold()), None)
    with st.container(horizontal=True, key="op_saved_actions"):
        if kept is None:
            if st.button("Save request", key="op_save_request", icon=":material/bookmark_add:",
                         help="Keep this request as a one-tap button above (only the text is kept)."):
                try:
                    SR.save(request)
                    _load_saved.clear()
                    st.rerun()
                except Exception as exc:  # noqa: BLE001 - ValueError explains a refusal; storage errors are shown
                    st.warning(str(exc) if isinstance(exc, ValueError) else
                               f"The request could not be saved ({type(exc).__name__}: {exc}).")
        elif st.button("Remove from saved requests", key="op_remove_request", icon=":material/bookmark_remove:"):
            try:
                SR.remove(kept["id"])
                _load_saved.clear()
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.warning(f"The request could not be removed ({type(exc).__name__}: {exc}).")

if res.kind == "answer":
    a = res.answer
    with st.container(border=True):
        st.markdown(f"**{a.title}**")
        if a.lines:
            # a line indented by two spaces belongs to the line above it (e.g. the briefing's strongest selections)
            st.markdown("\n".join(f"    - {x.strip()}" if x.startswith("  ") else f"- {x}" for x in a.lines))
    if a.table is not None and len(a.table):
        st.dataframe(a.table, hide_index=True, width="stretch", column_config={
            "Won": st.column_config.NumberColumn(format="percent"),
            "Average stated chance": st.column_config.NumberColumn(format="percent"),
            "Stated chance": st.column_config.NumberColumn(format="percent"),
            "Price": st.column_config.NumberColumn(format="%.2f")})
    if a.source:
        st.caption(f"Source: {a.source} Read-only; nothing was changed.")
    st.stop()

if res.interpretation:
    with st.container(border=True):
        st.markdown("**How I read your request**")
        st.markdown("\n".join(f"- {x}" for x in res.interpretation))
for n in res.notes:
    st.caption(n)

if res.kind == "clarification":
    st.warning(res.clarification, icon=":material/help:")
    st.stop()

pct = st.column_config.NumberColumn(format="percent")
PICK = st.column_config.TextColumn("Pick", width=100)


def _picks_table(df: pd.DataFrame) -> None:
    """Every detail of some picks. The first three columns are as wide as a phone, so match, pick and chance need no
    swiping, and long names wrap."""
    st.dataframe(df, hide_index=True, width="stretch", placeholder="-", row_height=66,        # over 64 px: text wraps
                 height="content" if len(df) <= PAGE else 430, column_config={
        "Fixture": st.column_config.TextColumn("Match", width=160), "Market / system selection": PICK, "Market": PICK,
        "System probability": st.column_config.NumberColumn("Chance", format="percent", width=68,
                                                            help="The system's own probability"),
        "Reference odds": st.column_config.NumberColumn(format="%.2f", help="A stored bookmaker price, not SportyBet's"),
        "NBA raw probability": pct, "Prediction ID": st.column_config.NumberColumn(format="%d"),
        "Pool rank": st.column_config.NumberColumn(format="%d")})


def _slips_table(items: list[tuple[str, dict]], with_kind: bool = False) -> None:
    cols = {"Type": [k for k, _s in items]} if with_kind else {}
    cols.update({
        "Saved (UTC)": [str(s.get("created_at", ""))[:16].replace("T", " ") for _k, s in items],
        "Name / code": [s.get("name") or s.get("booking_code") or s.get("id") for _k, s in items],
        "ID": [s.get("id") for _k, s in items],
        "Legs": [len(s.get("legs", [])) for _k, s in items],
        "Legs won": [s.get("legs_won") for _k, s in items],
        "Status (provisional)": [s.get("status") for _k, s in items],
        "Stored price": [s.get("price", s.get("reference_price")) for _k, s in items]})
    st.dataframe(pd.DataFrame(cols), hide_index=True, width="stretch",
                 column_config={"Stored price": st.column_config.NumberColumn(format="%.2f")})


if res.kind in ("saved", "walkthrough"):
    saved = res.saved or {}
    for what, err in saved.get("errors", {}).items():
        st.warning(f"Saved {'mixed slips' if what == 'mixed' else 'accumulators'} could not be read ({err}). "
                   "Nothing was changed.", icon=":material/cloud_off:")
    if res.saved_filter:
        st.info(f"**Looking for:** {res.saved_filter}", icon=":material/manage_search:")
    if res.kind == "walkthrough":
        if res.saved_status in ("none", "ambiguous") or (res.saved_filter and res.saved_status == "empty"):
            st.warning(res.walkthrough_title, icon=":material/help:")
        else:
            st.subheader(res.walkthrough_title or "Walkthrough")
        for line in res.walkthrough or []:
            st.markdown(f"- {line}")
        if res.saved_matches and res.saved_status in ("none", "ambiguous"):
            st.markdown("**Matching saved slips**" if res.saved_status == "ambiguous" else
                        "**Closest saved slips (same date or same number of legs)**")
            _slips_table(res.saved_matches, with_kind=True)
        if res.walkthrough:
            st.caption("Read back as saved, with football teams named as on SportyBet. Results are the app's "
                       "provisional grading from stored scores.")
        st.stop()
    accs, mixed = saved.get("accumulators", []), saved.get("mixed", [])
    if not accs and not mixed and not saved.get("errors"):
        if res.saved_filter:
            st.warning(f"No saved slip matches your request ({res.saved_filter}). Please check the date, time or "
                       "number of legs.", icon=":material/help:")
            if res.saved_matches:
                st.markdown("**Closest saved slips (same date or same number of legs)**")
                _slips_table(res.saved_matches, with_kind=True)
        else:
            st.info("No saved accumulators or mixed slips yet.", icon=":material/inbox:")
    for title, kind, items in (("Saved accumulators", "accumulator", accs), ("Saved mixed slips", "mixed slip", mixed)):
        if not items:
            continue
        st.subheader(f"{title} · {len(items)}")
        _slips_table([(kind, x) for x in items])
    st.caption("Read-only view. Save, remove or record returns on the Accumulator Builder and My Slips "
               "pages.")
    st.stop()

p = res.proposal
STATUS_ICON = {"verified": ":material/verified:", "verified_with_disclosures": ":material/info:",
               "failed": ":material/error:", "empty": ":material/search_off:"}
box = {"verified": st.success, "verified_with_disclosures": st.info, "failed": st.error,
       "empty": st.warning}[p.status]
box(f"**{E.STATUS_TEXT[p.status]}.** {E.headline(p)}", icon=STATUS_ICON[p.status])

for u in p.unmet:
    st.warning(u, icon=":material/report:")

if len(p.selected) and p.constraints.intent == "proposal":   # a prediction search is not an accumulator
    with st.container(horizontal=True):
        st.metric("Selections", f"{len(p.selected)}" + (f" / {p.constraints.count}" if p.constraints.count else ""),
                  border=True)
        price = p.combined.get("independent_price")
        st.metric("Combined reference odds", f"{price:.2f}" if price else "-", border=True,
                  help="Product of the selected stored decimal prices, checked against accumulator.combine. "
                       "Reference prices, not SportyBet odds.")
        prob = p.combined.get("prob")
        st.metric("Combined system probability", f"{prob:.1%}" if prob is not None else "-", border=True,
                  help="Product of the selections' system probabilities (different matches, treated as independent, "
                       "as the Accumulator Builder does). Past accumulators won less often than this.")
        target = p.combined.get("target")
        if target:
            st.metric("Combined odds target", {"met": "Met", "not_met": "Not met", "unknown": "Unknown"}[target],
                      border=True)
if len(p.selected):
    st.subheader("Proposed selections" if p.constraints.intent == "proposal" else "Retrieved predictions")
    asked, show = st.session_state.get("op_more", (None, PAGE))
    show = show if asked == request else PAGE
    with st.container(border=True, key="op_picks"):          # pick, chance, odds and match at a glance on a phone
        st.html(cards.operator_picks(N.rows(p.selected.head(show)).to_dict("records")))      # names as on SportyBet
        if len(p.selected) > show:
            st.button(f"Show more ({len(p.selected) - show:,} left)", key="op_show_more", on_click=_more,
                      args=(request, show), icon=":material/expand_more:")
    strong = A.strong(p.selected).any()
    st.caption(("Strong football favourites to win come first, then the most likely." if strong else
                "In the system's own order, most likely first.") + " Start times are Ghana time."
               + (" The number after @ is a stored bookmaker price, not SportyBet's."
                  if p.selected["price"].notna().any() else ""))
    if len(p.selected) > slip.MAX_LEGS:
        st.caption(f"To put picks in the Accumulator Builder with one tap, ask for a number of them, up to {slip.MAX_LEGS}.")
    elif p.status != "failed":              # what failed a check is not for use
        slip.put_all(p.selected, lambda: _pool(V.POOL_DAYS), "op")
    with st.expander("All details as a table", expanded=len(p.selected) > PAGE, icon=":material/table_rows:"):
        _picks_table(E.selected_table(p))
        st.caption("Pool rank is each selection's place in the Accumulator Builder's own order ("
                   + ("strong football favourites to win, then the highest system probability" if strong else
                      "highest system probability first") + "). Nothing is re-ranked or re-scored.")

with st.expander("Validation", expanded=p.status == "failed", icon=":material/fact_check:"):
    if p.checks:
        st.dataframe(pd.DataFrame(p.checks).rename(columns={"check": "Check", "status": "Result", "note": "Detail"}),
                     hide_index=True, width="stretch")
    for d in p.disclosures:
        st.caption(d)

summary = E.exclusion_summary(p)
with st.expander(f"Excluded ({len(p.excluded):,} of {p.pool_rows:,} pool selections)",
                 icon=":material/filter_alt_off:"):
    if not summary:
        st.caption("Nothing was excluded.")
    for s in summary:
        st.markdown(f"**{s['reason']}** - {s['count']:,}" + (f" (e.g. {'; '.join(s['examples'])})"
                                                              if s["examples"] else ""))
    if len(p.excluded):
        ex = N.rows(p.excluded.head(500))      # team names as on SportyBet
        _picks_table(pd.DataFrame({"Fixture": ex["match"], "Market": ex["market"], "System probability": ex["prob"],
                                   "Reference odds": ex["price"], "Why excluded": ex["reason"],
                                   "Sport": ex["sport"].replace({"Soccer": "Football"}), "Pool rank": ex["rank"]}))

st.caption(f"Data window: {p.window.label}. Retrieved {p.now:%Y-%m-%d %H:%M} UTC from the stored predictions "
           "(refreshed by the scheduled pipeline). Nothing on this page is saved.")
