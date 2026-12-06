"""App-wide visual polish: typography, cards and a phone layout (compact spacing, 2-up stat grid, bottom tab bar).

``apply()`` is called once per run from ``streamlit_app.py`` (after the password gate). Pure CSS on top of the
theme in ``.streamlit/config.toml``; no page logic depends on it. Phone rules apply at <= 640 px wide.
"""

from __future__ import annotations

import streamlit as st

# bottom tab bar on phones: (page file, label, icon)
MOBILE_TABS = (
    ("app_pages/dashboard.py", "Home", ":material/space_dashboard:"),
    ("app_pages/daily_games.py", "Games", ":material/event:"),
    ("app_pages/prediction_tracker.py", "Tracker", ":material/receipt_long:"),
    ("app_pages/roi_clv.py", "ROI", ":material/savings:"),
    ("app_pages/market_evidence.py", "Markets", ":material/verified:"),
)
PRO_TABS = (
    ("app_pages/match_centre.py", "Games", ":material/stadium:"),
    ("app_pages/performance_record.py", "Record", ":material/workspace_premium:"),
    ("app_pages/team_intelligence.py", "Teams", ":material/groups_2:"),
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
  --edge-accent: #C2410C;
  --edge-accent-2: #9A3412;
  --edge-surface: #FFFFFF;
  --edge-surface-2: #FFFFFF;
  --edge-line: #E3E7ED;
  --edge-muted: #6B7280;
  --edge-text: #111827;
}

html, body, [class*="st-"]:not([translate="no"]), .stMarkdown, button, input, textarea, select {
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif !important;
}

/* page title: tighter, heavier, accent icon */
h1 { font-weight: 700 !important; letter-spacing: -0.02em; }
h1 [data-testid="stIconMaterial"] { color: var(--edge-accent); }
h2, h3 { font-weight: 700 !important; letter-spacing: -0.015em; }

/* stat cards */
[data-testid="stMetric"] {
  background: var(--edge-surface);
  border-color: var(--edge-line) !important;
  box-shadow: 0 1px 2px rgba(16,24,40,0.05);
}
[data-testid="stMetricValue"] { font-weight: 700; font-variant-numeric: tabular-nums; letter-spacing: -0.02em; }
[data-testid="stMetricLabel"] p { color: var(--edge-muted) !important; font-weight: 500; }

/* bordered containers (game cards, panels): one card style everywhere */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {
  background: var(--edge-surface); border-radius: 14px; box-shadow: 0 1px 2px rgba(16,24,40,0.04);
}
[data-testid="stExpander"] details { border-radius: 12px; background: var(--edge-surface); }
[data-testid="stDataFrame"], [data-testid="stTable"] { border-radius: 10px; }
[data-testid="stCaptionContainer"] { color: var(--edge-muted); }

/* no sideways scrolling: wide content (tables, card rails) scrolls inside itself */
[data-testid="stMainBlockContainer"] { max-width: 100%; overflow-x: clip; }

/* ---- sidebar: navigation first, quiet everything else ---- */
[data-testid="stSidebarHeader"] { padding-bottom: 0.25rem; }
[data-testid="stSidebarNav"] { padding-top: 0.25rem; }
[data-testid="stNavSectionHeader"] { margin-top: 0.85rem; padding: 0.25rem 0.5rem; border-radius: 8px; }
[data-testid="stNavSectionHeader"] p, [data-testid="stNavSectionHeader"] span {
  color: var(--edge-muted) !important; font-size: 0.7rem !important; font-weight: 700 !important;
  letter-spacing: 0.08em; text-transform: uppercase; }
[data-testid="stNavSectionHeader"]:hover { background: #F3F4F6; }
[data-testid="stSidebarNavLink"] { border-radius: 8px; min-height: 2.15rem; margin: 1px 0; }
[data-testid="stSidebarNavLink"] span { color: #374151; font-weight: 500; }
[data-testid="stSidebarNavLink"] [data-testid="stIconMaterial"] { color: #9CA3AF; }
[data-testid="stSidebarNavLink"]:hover { background: #F3F4F6; }
[data-testid="stSidebarNavLink"][aria-current="page"] {
  background: rgba(194,65,12,0.08) !important; box-shadow: inset 3px 0 0 var(--edge-accent); }
[data-testid="stSidebarNavLink"][aria-current="page"] span,
[data-testid="stSidebarNavLink"][aria-current="page"] [data-testid="stIconMaterial"] {
  color: var(--edge-accent-2) !important; font-weight: 600; }
[data-testid="stSidebarUserContent"] { padding-top: 0.5rem; }
.st-key-edge_preview { background: #F8F9FB; border-radius: 12px !important; }
.st-key-edge_preview label p { font-weight: 600; font-size: 0.85rem; }

/* primary buttons: subtle accent gradient */
button[kind="primary"]:not(:disabled), [data-testid="stBaseButton-primary"]:not(:disabled) {
  background: var(--edge-accent) !important;
  border: none !important; font-weight: 600 !important;
  box-shadow: 0 1px 2px rgba(16,24,40,0.08);
}

/* tables: tabular digits */
[data-testid="stDataFrame"] { font-variant-numeric: tabular-nums; }

/* game cards (daily_games) */
.edge-game { display: flex; flex-direction: column; gap: 0.7rem; padding-bottom: 0.3rem; }
.edge-game-head { display: flex; align-items: center; justify-content: space-between; gap: 0.5rem; }
.edge-teams { font-size: 1.15rem; font-weight: 800; letter-spacing: -0.01em; }
.edge-teams .at { color: var(--edge-muted); font-weight: 500; margin: 0 0.3rem; }
.edge-meta { color: var(--edge-muted); font-size: 0.8rem; }
.edge-chip { display: inline-block; padding: 0.15rem 0.55rem; border-radius: 999px; font-size: 0.7rem;
  font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase; white-space: nowrap; }
.edge-chip.blue { background: rgba(37,99,235,0.08); color: #1D4ED8; }
.edge-chip.red { background: rgba(220,38,38,0.08); color: #B91C1C; }
.edge-chip.gray { background: rgba(107,114,128,0.10); color: #374151; }
.edge-chip.orange { background: rgba(217,88,13,0.09); color: var(--edge-accent-2); }
.edge-chip.green { background: rgba(5,150,105,0.09); color: #047857; }
.edge-bar-labels { display: flex; justify-content: space-between; font-size: 0.82rem; font-weight: 600;
  font-variant-numeric: tabular-nums; margin-bottom: 0.3rem; }
.edge-bar-labels .fav { color: var(--edge-accent-2); }
.edge-bar { display: flex; height: 8px; border-radius: 999px; overflow: hidden; background: #EEF1F5; }
.edge-bar span { display: block; height: 100%; }
.edge-bar .a { background: #CBD2DC; }
.edge-bar .h { background: #CBD2DC; }
.edge-bar .fav { background: linear-gradient(90deg, var(--edge-accent) 0%, var(--edge-accent-2) 100%); }
.edge-stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.5rem; }
.edge-stat { background: #F8F9FB; border: 1px solid var(--edge-line); border-radius: 10px;
  padding: 0.45rem 0.6rem; }
.edge-stat .k { color: var(--edge-muted); font-size: 0.68rem; font-weight: 600; text-transform: uppercase;
  letter-spacing: 0.05em; }
.edge-stat .v { font-size: 1rem; font-weight: 700; font-variant-numeric: tabular-nums; }
.edge-stat .r { color: var(--edge-muted); font-size: 0.7rem; font-variant-numeric: tabular-nums; }
.edge-stats-2 { grid-template-columns: repeat(2, 1fr); }
.edge-foot { display: flex; flex-wrap: wrap; gap: 0.35rem; align-items: center; color: var(--edge-muted);
  font-size: 0.75rem; }
.edge-pregame { display: flex; flex-direction: column; gap: 0.35rem; padding: 0.6rem 0.7rem; border-radius: 12px;
  border: 1px solid rgba(37,99,235,0.22); background: rgba(37,99,235,0.04); font-size: 0.82rem;
  font-variant-numeric: tabular-nums; }
.edge-pregame-k { color: #1D4ED8; font-size: 0.68rem; font-weight: 700; text-transform: uppercase; letter-spacing: .06em; }
.edge-score { font-size: 1.05rem; font-weight: 700; font-variant-numeric: tabular-nums; }

/* Home "Tonight" spotlight */
@property --edge-fill { syntax: '\\3C number\\3E'; inherits: false; initial-value: 0; }  /* CSS-escaped angle brackets: the HTML sanitizer drops style blocks that contain tag-like text */
@keyframes edge-fill { from { --edge-fill: 0; } to { --edge-fill: var(--p); } }
@keyframes edge-glow { 0%, 100% { opacity: .55; } 50% { opacity: .9; } }
.edge-hero { position: relative; overflow: hidden; border-radius: 22px; padding: 1.1rem 1.1rem 1rem;
  border: 1px solid var(--edge-line); margin-bottom: 0.4rem;
  background: radial-gradient(120% 90% at 100% 0%, rgba(217,88,13,0.06) 0%, rgba(217,88,13,0) 55%), #FFFFFF;
  box-shadow: 0 1px 3px rgba(16,24,40,0.06); }
.edge-hero::after { content: ""; position: absolute; inset: auto -40% -60% auto; width: 70%; height: 90%;
  background: none; animation: none;
  pointer-events: none; }
.edge-hero-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 0.75rem; }
.edge-kicker { color: var(--edge-accent-2); font-size: 0.72rem; font-weight: 700; letter-spacing: 0.12em;
  text-transform: uppercase; }
.edge-hero-title { font-size: 1.55rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1.15;
  color: var(--edge-text); }
.edge-rec { text-align: right; }
.edge-rec-v { font-size: 1.35rem; font-weight: 800; font-variant-numeric: tabular-nums; letter-spacing: -0.02em; }
.edge-rec-k { color: var(--edge-muted); font-size: 0.7rem; font-weight: 600; text-transform: uppercase; letter-spacing: .06em; }
.edge-form { display: flex; align-items: center; gap: 0.3rem; margin: 0.6rem 0 0.9rem; color: var(--edge-muted);
  font-size: 0.7rem; font-weight: 600; text-transform: uppercase; letter-spacing: .06em; }
.edge-form span { margin-right: 0.3rem; }
.edge-form i { width: 0.62rem; height: 0.62rem; border-radius: 50%; display: inline-block; }
.edge-form i.w { background: #059669; }
.edge-form i.l { background: #CBD2DC; }
.edge-spot { position: relative; z-index: 1; border-radius: 18px; padding: 0.9rem; border: 1px solid rgba(217,88,13,0.22);
  background: linear-gradient(160deg, rgba(217,88,13,0.05) 0%, #FFFFFF 60%); }
.edge-spot-tag { display: inline-block; font-size: 0.66rem; font-weight: 800; letter-spacing: 0.1em; text-transform: uppercase;
  color: #FFFFFF; background: var(--edge-accent); border-radius: 999px;
  padding: 0.18rem 0.6rem; margin-bottom: 0.7rem; }
.edge-spot-body { display: flex; align-items: center; gap: 1rem; }
.edge-spot-text { display: flex; flex-direction: column; gap: 0.3rem; min-width: 0; }
.edge-spot-pick { font-size: 1.7rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1; }
.edge-spot-vs { color: var(--edge-muted); font-weight: 600; font-size: 0.9rem; }
.edge-ring { --s: 112px; width: var(--s); height: var(--s); flex: 0 0 var(--s); border-radius: 50%; position: relative;
  background: conic-gradient(var(--edge-accent) 0%, var(--edge-accent-2) calc(var(--edge-fill) * 1%), #E5E8EE 0);
  animation: edge-fill 1.4s cubic-bezier(.2,.8,.2,1) forwards; --edge-fill: var(--p);
  box-shadow: none; }
.edge-ring-in { position: absolute; inset: 9%; border-radius: 50%; background: #FFFFFF; display: flex;
  flex-direction: column; align-items: center; justify-content: center; }
.edge-ring-in b { font-size: calc(var(--s) * 0.24); font-weight: 800; font-variant-numeric: tabular-nums; letter-spacing: -0.03em;
  line-height: 1; }
.edge-ring-in span { font-size: calc(var(--s) * 0.085); color: var(--edge-muted); font-weight: 600; text-transform: uppercase;
  letter-spacing: .05em; margin-top: 0.15rem; }
.edge-rail-k { color: var(--edge-muted); font-size: 0.7rem; font-weight: 600; text-transform: uppercase; letter-spacing: .06em;
  margin: 0.9rem 0 0.45rem; }
.edge-rail { display: flex; gap: 0.6rem; overflow-x: auto; scroll-snap-type: x mandatory; padding-bottom: 0.3rem;
  -webkit-overflow-scrolling: touch; scrollbar-width: none; }
.edge-rail::-webkit-scrollbar { display: none; }
.edge-mini { flex: 0 0 auto; min-width: 11.5rem; scroll-snap-align: start; display: flex; align-items: center; gap: 0.6rem;
  border-radius: 14px; padding: 0.55rem 0.7rem 0.55rem 0.55rem; border: 1px solid var(--edge-line);
  background: #FFFFFF; }
.edge-mini .edge-ring-in span { display: none; }
.edge-mini-pick { font-weight: 800; font-size: 1.05rem; letter-spacing: -0.02em; }
.edge-mini .edge-chip { margin-top: 0.25rem; }
.edge-empty { color: var(--edge-muted); font-size: 0.85rem; position: relative; z-index: 1; }
@media (prefers-reduced-motion: reduce) { .edge-ring { animation: none; } .edge-hero::after { animation: none; } }

/* card lists (Tracker, ROI & CLV) and the Market Evidence hero */
.edge-cards { display: flex; flex-direction: column; gap: 0.6rem; }
@media (min-width: 900px) { .edge-cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(330px, 1fr)); } }
.edge-card { display: flex; flex-direction: column; gap: 0.6rem; padding: 0.85rem 0.9rem; border-radius: 16px;
  border: 1px solid var(--edge-line); background: var(--edge-surface);
  box-shadow: 0 1px 2px rgba(16,24,40,0.05); }
.edge-card-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 0.5rem; }
.edge-card-foot { display: flex; justify-content: space-between; align-items: center; gap: 0.5rem; flex-wrap: wrap;
  font-size: 0.82rem; font-variant-numeric: tabular-nums; }
.edge-odds { color: var(--edge-muted); font-weight: 600; font-size: 0.9rem; }
.edge-hero-compact { padding: 1rem; }
.edge-of { color: var(--edge-muted); font-size: 1rem; font-weight: 600; }
.edge-vs-wrap { position: relative; z-index: 1; margin-top: 0.9rem; display: flex; flex-direction: column; gap: 0.3rem; }
.edge-vs { display: grid; grid-template-columns: 1.3fr 1fr 1fr; gap: 0.5rem; font-variant-numeric: tabular-nums;
  font-weight: 700; font-size: 0.92rem; }
.edge-vs .k { color: var(--edge-muted); font-weight: 600; font-size: 0.78rem; }
.edge-vs-h span { color: var(--edge-muted); font-size: 0.7rem; text-transform: uppercase; letter-spacing: .06em; }
.edge-vs .win { color: #047857; }

/* bottom tab bar: hidden on wide screens */
.st-key-edge_mobile_nav { display: none !important; }

@media (max-width: 640px) {
  /* navigation drawer: slides over part of the page, not all of it; roomy touch targets */
  section[data-testid="stSidebar"] { width: min(19rem, 86vw) !important; min-width: 0 !important;
    max-width: 86vw !important; box-shadow: 0 0 32px rgba(16,24,40,0.18); }
  [data-testid="stSidebarNavLink"] { min-height: 2.65rem; }
  [data-testid="stNavSectionHeader"] { min-height: 2.4rem; }

  [data-testid="stMainBlockContainer"], .block-container {
    padding: 3.4rem 0.9rem 10.5rem !important;
  }
  h1 { font-size: 1.65rem !important; padding-top: 0.2rem !important; }
  h2 { font-size: 1.25rem !important; }
  h3 { font-size: 1.08rem !important; }
  [data-testid="stCaptionContainer"], .stCaption { font-size: 0.8rem !important; }
  [data-testid="stMarkdownContainer"] p { line-height: 1.5; }

  /* stat cards: even 2-up grid, compact */
  [data-testid="stHorizontalBlock"]:has(> [data-testid="stElementContainer"] [data-testid="stMetric"]),
  [data-testid="stHorizontalBlock"]:has(> div > [data-testid="stMetric"]) {
    display: grid !important; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.55rem !important;
  }
  [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) { align-items: stretch !important; }
  [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > * { width: auto !important; min-width: 0 !important; }
  [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stElementContainer"] > div,
  [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) [data-testid="stMetric"] { height: 100% !important; }
  [data-testid="stMetric"] { padding: 0 !important; border-radius: 14px !important; }
  [data-testid="stMetric"] > div { padding: 0.7rem 0.8rem !important; }
  [data-testid="stMetricValue"] { font-size: 1.35rem !important; }
  [data-testid="stMetric"] .stMarkdownEllipsis, [data-testid="stMetric"] .stMarkdownEllipsis p {
    white-space: normal !important; overflow: visible !important; text-overflow: clip !important; }
  [data-testid="stMetricLabel"] { min-height: 0 !important; height: auto !important; }
  [data-testid="stMetricLabel"] p { font-size: 0.72rem !important; line-height: 1.3 !important; }

  /* cards */
  [data-testid="stVerticalBlockBorderWrapper"] { border-radius: 16px !important; }
  .edge-teams { font-size: 1.05rem; }

  /* buttons: comfortable touch targets */
  [data-testid="stButton"] button, [data-testid="stDownloadButton"] button { min-height: 2.75rem; }

  /* floating tab bar: raised above the bottom-right buttons Streamlit Community Cloud draws over the page
     ("Manage app" for the owner, the creator badge for everyone), which the app cannot move or hide */
  .st-key-edge_mobile_nav {
    display: flex !important; position: fixed !important; left: 0.6rem; right: 0.6rem;
    width: auto !important; max-width: none !important; box-sizing: border-box;
    bottom: calc(4.4rem + env(safe-area-inset-bottom)); z-index: 999990;
    flex-direction: row !important; justify-content: space-around; align-items: stretch; gap: 0 !important;
    padding: 0.3rem 0.25rem !important; border-radius: 20px;
    background: rgba(255,255,255,0.97); backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
    border: 1px solid var(--edge-line); box-shadow: 0 8px 24px rgba(16,24,40,0.12);
  }
  .st-key-edge_mobile_nav > div { flex: 1 1 0 !important; width: auto !important; min-width: 0 !important; }
  .st-key-edge_mobile_nav [class*="st-key-edge_tab_"] { flex: 1 1 0 !important; width: auto !important;
    min-width: 0 !important; align-items: stretch !important; gap: 0 !important; }
  .st-key-edge_mobile_nav [class*="st-key-edge_tab_"] [data-testid="stElementContainer"],
  .st-key-edge_mobile_nav [data-testid="stPageLink"] { width: 100% !important; }
  .st-key-edge_mobile_nav a {
    width: 100% !important; box-sizing: border-box;
    display: flex !important; flex-direction: column !important; align-items: center !important; gap: 0.1rem;
    padding: 0.3rem 0 !important; border-radius: 12px; background: transparent !important;
  }
  .st-key-edge_mobile_nav a p { font-size: 0.66rem !important; font-weight: 600 !important; color: var(--edge-muted); margin: 0; }
  .st-key-edge_mobile_nav a [data-testid="stIconMaterial"] { font-size: 1.35rem !important; color: var(--edge-muted); }
  .st-key-edge_tab_active a p,
  .st-key-edge_tab_active a [data-testid="stIconMaterial"] { color: var(--edge-accent) !important; }
  .st-key-edge_tab_active a { background: rgba(217,88,13,0.09) !important; }
}
</style>
"""


def apply(current_page=None, tabs=MOBILE_TABS) -> None:
    """Inject the app styles and the phone tab bar (call once per run, before ``page.run()``).
    ``current_page`` (the ``st.navigation`` result) highlights its tab; ``tabs`` are the role's tab pages."""
    st.html(CSS)
    current = getattr(current_page, "url_path", None)
    with st.container(key="edge_mobile_nav", horizontal=True):
        for i, (path, label, icon) in enumerate(tabs):
            slug = path.rsplit("/", 1)[-1].removesuffix(".py")
            active = current == slug or (current == "" and i == 0)
            with st.container(key="edge_tab_active" if active else f"edge_tab_{i}"):
                st.page_link(path, label=label, icon=icon, help="")  # no page tooltip on tap
