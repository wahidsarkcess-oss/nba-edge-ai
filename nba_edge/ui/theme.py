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

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
  --edge-accent: #FF7A1A;
  --edge-accent-2: #FFB066;
  --edge-surface: #121923;
  --edge-surface-2: #0F151E;
  --edge-line: #1F2937;
  --edge-muted: #8B97A8;
}

html, body, [class*="st-"]:not([translate="no"]), .stMarkdown, button, input, textarea, select {
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif !important;
}

/* page title: tighter, heavier, accent icon */
h1 { font-weight: 800 !important; letter-spacing: -0.025em; }
h1 [data-testid="stIconMaterial"] { color: var(--edge-accent); }
h2, h3 { font-weight: 700 !important; letter-spacing: -0.015em; }

/* stat cards */
[data-testid="stMetric"] {
  background: linear-gradient(160deg, var(--edge-surface) 0%, var(--edge-surface-2) 100%);
  border-color: var(--edge-line) !important;
  box-shadow: 0 1px 0 rgba(255,255,255,0.03) inset, 0 6px 18px rgba(0,0,0,0.25);
}
[data-testid="stMetricValue"] { font-weight: 700; font-variant-numeric: tabular-nums; letter-spacing: -0.02em; }
[data-testid="stMetricLabel"] p { color: var(--edge-muted) !important; font-weight: 500; }

/* bordered containers (game cards, panels) */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {
  background: linear-gradient(160deg, var(--edge-surface) 0%, var(--edge-surface-2) 100%);
}

/* primary buttons: subtle accent gradient */
button[kind="primary"]:not(:disabled), [data-testid="stBaseButton-primary"]:not(:disabled) {
  background: linear-gradient(135deg, var(--edge-accent) 0%, #FF9440 100%) !important;
  border: none !important; font-weight: 600 !important;
  box-shadow: 0 6px 16px rgba(255,122,26,0.25);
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
.edge-chip.blue { background: rgba(59,163,255,0.14); color: #7CC0FF; }
.edge-chip.red { background: rgba(255,92,122,0.16); color: #FF8DA2; }
.edge-chip.gray { background: rgba(200,206,216,0.10); color: #C8CED8; }
.edge-chip.orange { background: rgba(255,122,26,0.15); color: var(--edge-accent-2); }
.edge-chip.green { background: rgba(46,211,160,0.14); color: #6FE3BF; }
.edge-bar-labels { display: flex; justify-content: space-between; font-size: 0.82rem; font-weight: 600;
  font-variant-numeric: tabular-nums; margin-bottom: 0.3rem; }
.edge-bar-labels .fav { color: var(--edge-accent-2); }
.edge-bar { display: flex; height: 8px; border-radius: 999px; overflow: hidden; background: #1A2330; }
.edge-bar span { display: block; height: 100%; }
.edge-bar .a { background: #3A4658; }
.edge-bar .h { background: #3A4658; }
.edge-bar .fav { background: linear-gradient(90deg, var(--edge-accent) 0%, var(--edge-accent-2) 100%); }
.edge-stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.5rem; }
.edge-stat { background: rgba(255,255,255,0.025); border: 1px solid var(--edge-line); border-radius: 10px;
  padding: 0.45rem 0.6rem; }
.edge-stat .k { color: var(--edge-muted); font-size: 0.68rem; font-weight: 600; text-transform: uppercase;
  letter-spacing: 0.05em; }
.edge-stat .v { font-size: 1rem; font-weight: 700; font-variant-numeric: tabular-nums; }
.edge-stat .r { color: var(--edge-muted); font-size: 0.7rem; font-variant-numeric: tabular-nums; }
.edge-stats-2 { grid-template-columns: repeat(2, 1fr); }
.edge-foot { display: flex; flex-wrap: wrap; gap: 0.35rem; align-items: center; color: var(--edge-muted);
  font-size: 0.75rem; }
.edge-pregame { display: flex; flex-direction: column; gap: 0.35rem; padding: 0.6rem 0.7rem; border-radius: 12px;
  border: 1px solid rgba(59,163,255,0.28); background: rgba(59,163,255,0.07); font-size: 0.82rem;
  font-variant-numeric: tabular-nums; }
.edge-pregame-k { color: #7CC0FF; font-size: 0.68rem; font-weight: 700; text-transform: uppercase; letter-spacing: .06em; }
.edge-score { font-size: 1.05rem; font-weight: 700; font-variant-numeric: tabular-nums; }

/* Home "Tonight" spotlight */
@property --edge-fill { syntax: '\\3C number\\3E'; inherits: false; initial-value: 0; }  /* CSS-escaped angle brackets: the HTML sanitizer drops style blocks that contain tag-like text */
@keyframes edge-fill { from { --edge-fill: 0; } to { --edge-fill: var(--p); } }
@keyframes edge-glow { 0%, 100% { opacity: .55; } 50% { opacity: .9; } }
.edge-hero { position: relative; overflow: hidden; border-radius: 22px; padding: 1.1rem 1.1rem 1rem;
  border: 1px solid #2A3444; margin-bottom: 0.4rem;
  background: radial-gradient(120% 90% at 100% 0%, rgba(255,122,26,0.22) 0%, rgba(255,122,26,0) 55%),
              radial-gradient(90% 80% at 0% 100%, rgba(59,163,255,0.14) 0%, rgba(59,163,255,0) 60%),
              linear-gradient(160deg, #141C28 0%, #0C1118 100%);
  box-shadow: 0 20px 50px rgba(0,0,0,0.45), inset 0 1px 0 rgba(255,255,255,0.05); }
.edge-hero::after { content: ""; position: absolute; inset: auto -40% -60% auto; width: 70%; height: 90%;
  background: radial-gradient(closest-side, rgba(255,122,26,0.18), transparent); animation: edge-glow 6s ease-in-out infinite;
  pointer-events: none; }
.edge-hero-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 0.75rem; }
.edge-kicker { color: var(--edge-accent-2); font-size: 0.72rem; font-weight: 700; letter-spacing: 0.12em;
  text-transform: uppercase; }
.edge-hero-title { font-size: 1.55rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1.15;
  background: linear-gradient(90deg, #FFFFFF 0%, #FFD2AE 100%); -webkit-background-clip: text; background-clip: text;
  color: transparent; }
.edge-rec { text-align: right; }
.edge-rec-v { font-size: 1.35rem; font-weight: 800; font-variant-numeric: tabular-nums; letter-spacing: -0.02em; }
.edge-rec-k { color: var(--edge-muted); font-size: 0.7rem; font-weight: 600; text-transform: uppercase; letter-spacing: .06em; }
.edge-form { display: flex; align-items: center; gap: 0.3rem; margin: 0.6rem 0 0.9rem; color: var(--edge-muted);
  font-size: 0.7rem; font-weight: 600; text-transform: uppercase; letter-spacing: .06em; }
.edge-form span { margin-right: 0.3rem; }
.edge-form i { width: 0.62rem; height: 0.62rem; border-radius: 50%; display: inline-block; }
.edge-form i.w { background: #2ED3A0; box-shadow: 0 0 8px rgba(46,211,160,0.55); }
.edge-form i.l { background: #3A4658; }
.edge-spot { position: relative; z-index: 1; border-radius: 18px; padding: 0.9rem; border: 1px solid rgba(255,122,26,0.28);
  background: linear-gradient(160deg, rgba(255,122,26,0.10) 0%, rgba(18,25,35,0.6) 60%); }
.edge-spot-tag { display: inline-block; font-size: 0.66rem; font-weight: 800; letter-spacing: 0.1em; text-transform: uppercase;
  color: #0A0E14; background: linear-gradient(90deg, var(--edge-accent), var(--edge-accent-2)); border-radius: 999px;
  padding: 0.18rem 0.6rem; margin-bottom: 0.7rem; }
.edge-spot-body { display: flex; align-items: center; gap: 1rem; }
.edge-spot-text { display: flex; flex-direction: column; gap: 0.3rem; min-width: 0; }
.edge-spot-pick { font-size: 1.7rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1; }
.edge-spot-vs { color: var(--edge-muted); font-weight: 600; font-size: 0.9rem; }
.edge-ring { --s: 112px; width: var(--s); height: var(--s); flex: 0 0 var(--s); border-radius: 50%; position: relative;
  background: conic-gradient(var(--edge-accent) 0%, var(--edge-accent-2) calc(var(--edge-fill) * 1%), #222C3A 0);
  animation: edge-fill 1.4s cubic-bezier(.2,.8,.2,1) forwards; --edge-fill: var(--p);
  box-shadow: 0 0 24px rgba(255,122,26,0.25); }
.edge-ring-in { position: absolute; inset: 9%; border-radius: 50%; background: #0E141C; display: flex;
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
  background: rgba(255,255,255,0.03); }
.edge-mini .edge-ring-in span { display: none; }
.edge-mini-pick { font-weight: 800; font-size: 1.05rem; letter-spacing: -0.02em; }
.edge-mini .edge-chip { margin-top: 0.25rem; }
.edge-empty { color: var(--edge-muted); font-size: 0.85rem; position: relative; z-index: 1; }
@media (prefers-reduced-motion: reduce) { .edge-ring { animation: none; } .edge-hero::after { animation: none; } }

/* card lists (Tracker, ROI & CLV) and the Market Evidence hero */
.edge-cards { display: flex; flex-direction: column; gap: 0.6rem; }
@media (min-width: 900px) { .edge-cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(330px, 1fr)); } }
.edge-card { display: flex; flex-direction: column; gap: 0.6rem; padding: 0.85rem 0.9rem; border-radius: 16px;
  border: 1px solid var(--edge-line); background: linear-gradient(160deg, var(--edge-surface) 0%, var(--edge-surface-2) 100%);
  box-shadow: 0 6px 18px rgba(0,0,0,0.25); }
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
.edge-vs .win { color: #6FE3BF; }

/* bottom tab bar: hidden on wide screens */
.st-key-edge_mobile_nav { display: none !important; }

@media (max-width: 640px) {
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
    background: rgba(14,20,28,0.97); backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
    border: 1px solid var(--edge-line); box-shadow: 0 10px 30px rgba(0,0,0,0.5);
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
  .st-key-edge_tab_active a { background: rgba(255,122,26,0.12) !important; }
}
</style>
"""


def apply(current_page=None) -> None:
    """Inject the app styles and the phone tab bar (call once per run, before ``page.run()``).
    ``current_page`` (the ``st.navigation`` result) highlights its tab."""
    st.html(CSS)
    current = getattr(current_page, "url_path", None)
    with st.container(key="edge_mobile_nav", horizontal=True):
        for i, (path, label, icon) in enumerate(MOBILE_TABS):
            slug = path.rsplit("/", 1)[-1].removesuffix(".py")
            active = current == slug or (current == "" and i == 0)
            with st.container(key="edge_tab_active" if active else f"edge_tab_{i}"):
                st.page_link(path, label=label, icon=icon, help="")  # no page tooltip on tap
