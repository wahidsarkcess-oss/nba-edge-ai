"""App-wide look ("Midnight & Ember"): page header, stat cards, midnight hero cards and a phone layout (compact
spacing, 2-up stat grid, bottom tab bar).

``apply()`` is called once per run from ``streamlit_app.py`` (after the password gate). Pure CSS on top of the
theme (colours, fonts) in ``.streamlit/config.toml``; no page logic depends on it. Phone rules apply at <= 640 px wide.
"""

from __future__ import annotations

import streamlit as st

# bottom tab bar on phones: (page file, label, icon)
MOBILE_TABS = (
    ("app_pages/terminal_overview.py", "Home", ":material/space_dashboard:"),
    ("app_pages/terminal_predictions.py", "Picks", ":material/online_prediction:"),
    ("app_pages/terminal_markets.py", "Markets", ":material/candlestick_chart:"),
    ("app_pages/terminal_accumulators.py", "Accas", ":material/stacks:"),
    ("app_pages/terminal_performance.py", "Results", ":material/query_stats:"),
)
PRO_TABS = (
    ("app_pages/match_centre.py", "Games", ":material/stadium:"),
    ("app_pages/performance_record.py", "Record", ":material/workspace_premium:"),
    ("app_pages/team_intelligence.py", "Teams", ":material/groups_2:"),
)

CSS = """
<style>
/* NBA EDGE AI - "Midnight & Ember" look. Fonts (Inter, Plus Jakarta Sans) and base colours come from
   .streamlit/config.toml; this sheet adds depth, the midnight hero cards and the phone layout. */
:root {
  --edge-accent: #C2410C;
  --edge-accent-2: #9A3412;
  --edge-ember: #F97316;
  --edge-grad: linear-gradient(135deg, #FB923C 0%, #EA580C 42%, #C2410C 100%);
  --edge-grad-btn: linear-gradient(135deg, #EA580C 0%, #C2410C 100%);
  --edge-ink: #0B1120;
  --edge-ink-2: #131C31;
  --edge-surface: #FFFFFF;
  --edge-surface-2: #F8FAFC;
  --edge-line: #E4E7EE;
  --edge-muted: #64748B;
  --edge-text: #0F172A;
  --edge-on-ink: #E2E8F0;
  --edge-on-ink-muted: #94A3B8;
  --edge-shadow-sm: 0 1px 2px rgba(15,23,42,0.04), 0 1px 3px rgba(15,23,42,0.06);
  --edge-shadow-md: 0 1px 2px rgba(15,23,42,0.04), 0 10px 28px -8px rgba(15,23,42,0.14);
  --edge-shadow-ink: 0 24px 48px -24px rgba(2,6,23,0.6);
  --edge-heading: 'Plus Jakarta Sans', 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
}

/* ---- canvas: a faint ember wash behind the page, glass header ---- */
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(900px 360px at 85% -140px, rgba(249,115,22,0.08) 0%, rgba(249,115,22,0) 70%),
    radial-gradient(700px 300px at 10% -160px, rgba(59,130,246,0.05) 0%, rgba(59,130,246,0) 70%),
    #F5F6FA;
}
[data-testid="stHeader"] {
  background: rgba(245,246,250,0.72) !important;
  backdrop-filter: saturate(180%) blur(14px); -webkit-backdrop-filter: saturate(180%) blur(14px);
  border-bottom: 1px solid rgba(228,231,238,0.7);
}
[data-testid="stMainBlockContainer"] { max-width: 1440px; overflow-x: clip; }  /* no sideways page scroll */

/* ---- page header: section kicker, big title, ember icon tile ---- */
.edge-page-kicker { display: inline-flex; align-items: center; gap: 0.5rem; color: var(--edge-accent);
  font-size: 0.7rem; font-weight: 700; letter-spacing: 0.16em; text-transform: uppercase; }
.edge-page-kicker::before { content: ""; width: 6px; height: 6px; border-radius: 50%; background: var(--edge-ember);
  box-shadow: 0 0 0 3px rgba(249,115,22,0.18); }
[data-testid="stElementContainer"]:has(.edge-page-kicker) { margin-bottom: -0.7rem; }
h1 { font-weight: 800 !important; letter-spacing: -0.035em; line-height: 1.12 !important; }
h1 [data-testid="stHeadingIconWrapper"], [data-testid="stHeading"]:has(h1) [data-testid="stHeadingIconWrapper"] {
  display: inline-flex !important; align-items: center; justify-content: center; vertical-align: middle;
  font-size: 0.6em; width: 1.75em; height: 1.75em; margin-right: 0.55em; border-radius: 0.5em;
  background: var(--edge-grad); color: #FFFFFF;
  box-shadow: 0 8px 18px -8px rgba(234,88,12,0.7), inset 0 1px 0 rgba(255,255,255,0.28);
}
[data-testid="stHeading"]:has(h1) [data-testid="stHeadingIconWrapper"] [data-testid="stIconMaterial"],
[data-testid="stHeading"]:has(h1) [data-testid="stHeadingIcon"] { color: #FFFFFF !important; }
h2, h3 { font-weight: 700 !important; letter-spacing: -0.02em; }
[data-testid="stCaptionContainer"] { color: var(--edge-muted); }

/* ---- stat cards: white, soft depth, ember top edge ---- */
[data-testid="stMetric"] {
  position: relative; overflow: hidden;
  background: var(--edge-surface); border: 1px solid var(--edge-line) !important; border-radius: 16px !important;
  box-shadow: var(--edge-shadow-sm); transition: box-shadow .2s ease, transform .2s ease;
}
[data-testid="stMetric"]::before { content: ""; position: absolute; left: 0; right: 0; top: 0; height: 3px;
  background: var(--edge-grad); opacity: 0.85; }
[data-testid="stMetricValue"] { font-weight: 800; font-variant-numeric: tabular-nums; letter-spacing: -0.03em; }
[data-testid="stMetricLabel"] p { color: var(--edge-muted) !important; font-weight: 600; font-size: 0.74rem !important;
  letter-spacing: 0.05em; text-transform: uppercase; }
@media (hover: hover) {
  [data-testid="stMetric"]:hover { box-shadow: var(--edge-shadow-md); transform: translateY(-1px); }
}

/* ---- panels ---- */
[data-testid="stExpander"] details { border-radius: 14px; background: var(--edge-surface);
  border-color: var(--edge-line) !important; box-shadow: var(--edge-shadow-sm); }
[data-testid="stExpander"] summary p { font-weight: 600; }
[data-testid="stExpander"] summary:hover p { color: var(--edge-accent); }
[data-testid="stDataFrame"], [data-testid="stTable"] { border-radius: 12px; font-variant-numeric: tabular-nums; }
[data-testid="stAlertContainer"] { border-radius: 14px; }
[data-testid="stForm"] { background: var(--edge-surface); border-radius: 18px; box-shadow: var(--edge-shadow-md); }
[data-testid="stTab"] p { font-weight: 600; }
[data-testid="stTab"][aria-selected="true"] p { color: var(--edge-text); }
hr { border-color: var(--edge-line) !important; }

/* ---- buttons ---- */
button[kind="primary"]:not(:disabled), [data-testid="stBaseButton-primary"]:not(:disabled),
[data-testid="stBaseButton-primaryFormSubmit"]:not(:disabled) {
  background: var(--edge-grad-btn) !important; border: none !important; color: #FFFFFF !important;
  font-weight: 600 !important; letter-spacing: 0.01em;
  box-shadow: 0 8px 18px -10px rgba(234,88,12,0.9), inset 0 1px 0 rgba(255,255,255,0.2);
  transition: transform .15s ease, box-shadow .15s ease, filter .15s ease;
}
button[kind="primary"]:not(:disabled):hover, [data-testid="stBaseButton-primary"]:not(:disabled):hover {
  filter: brightness(1.06); transform: translateY(-1px);
  box-shadow: 0 12px 22px -10px rgba(234,88,12,0.95), inset 0 1px 0 rgba(255,255,255,0.2); }
button[kind="secondary"]:not(:disabled), [data-testid="stBaseButton-secondary"]:not(:disabled) {
  background: var(--edge-surface) !important; font-weight: 600 !important; box-shadow: var(--edge-shadow-sm);
  transition: border-color .15s ease, color .15s ease; }
button[kind="secondary"]:not(:disabled):hover, [data-testid="stBaseButton-secondary"]:not(:disabled):hover {
  border-color: rgba(194,65,12,0.45) !important; color: var(--edge-accent) !important; }

/* ---- sidebar: midnight navigation (colours from [theme.sidebar] in config.toml) ---- */
[data-testid="stSidebarHeader"] { padding-bottom: 0.25rem; }
[data-testid="stSidebarNav"] { padding-top: 0.25rem; }
[data-testid="stNavSectionHeader"] { margin-top: 0.9rem; padding: 0.25rem 0.5rem; border-radius: 8px; }
[data-testid="stNavSectionHeader"] p, [data-testid="stNavSectionHeader"] span {
  color: #6B7A93 !important; font-size: 0.68rem !important; font-weight: 700 !important;
  letter-spacing: 0.12em; text-transform: uppercase; }
[data-testid="stNavSectionHeader"]:hover { background: rgba(255,255,255,0.04); }
[data-testid="stSidebarNavLink"] { border-radius: 10px; min-height: 2.15rem; margin: 1px 0;
  transition: background .15s ease; }
[data-testid="stSidebarNavLink"] span { color: #CBD5E1; font-weight: 500; }
[data-testid="stSidebarNavLink"] [data-testid="stIconMaterial"] { color: #64748B; }
[data-testid="stSidebarNavLink"]:hover { background: rgba(255,255,255,0.06); }
[data-testid="stSidebarNavLink"]:hover span { color: #FFFFFF; }
[data-testid="stSidebarNavLink"][aria-current="page"] {
  background: linear-gradient(90deg, rgba(249,115,22,0.22) 0%, rgba(249,115,22,0.05) 100%) !important;
  box-shadow: inset 3px 0 0 var(--edge-ember); }
[data-testid="stSidebarNavLink"][aria-current="page"] span { color: #FFFFFF !important; font-weight: 600; }
[data-testid="stSidebarNavLink"][aria-current="page"] [data-testid="stIconMaterial"] { color: #FB923C !important; }
[data-testid="stSidebarUserContent"] { padding-top: 0.5rem; }
[data-testid="stSidebarUserContent"] [data-testid="stCaptionContainer"] { color: #6B7A93; }
.st-key-edge_preview { background: rgba(255,255,255,0.04); border-color: rgba(255,255,255,0.09) !important;
  border-radius: 12px !important; }
.st-key-edge_preview label p { font-weight: 600; font-size: 0.85rem; }

/* ---- game cards (Daily Games) and card lists (Tracker, ROI & CLV, leagues) ---- */
.edge-game { display: flex; flex-direction: column; gap: 0.7rem; padding-bottom: 0.3rem; }
.edge-game-head { display: flex; align-items: center; justify-content: space-between; gap: 0.5rem; }
.edge-teams { font-family: var(--edge-heading); font-size: 1.15rem; font-weight: 800; letter-spacing: -0.02em; }
.edge-teams .at { color: var(--edge-muted); font-weight: 500; margin: 0 0.3rem; }
.edge-meta { color: var(--edge-muted); font-size: 0.8rem; }
.edge-chip { display: inline-block; padding: 0.17rem 0.6rem; border-radius: 999px; font-size: 0.68rem;
  font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase; white-space: nowrap;
  box-shadow: inset 0 0 0 1px rgba(15,23,42,0.04); }
.edge-chip.blue { background: rgba(37,99,235,0.09); color: #1D4ED8; }
.edge-chip.red { background: rgba(220,38,38,0.09); color: #B91C1C; }
.edge-chip.gray { background: rgba(100,116,139,0.11); color: #334155; }
.edge-chip.orange { background: rgba(234,88,12,0.10); color: var(--edge-accent-2); }
.edge-chip.green { background: rgba(5,150,105,0.10); color: #047857; }
.edge-bar-labels { display: flex; justify-content: space-between; font-size: 0.82rem; font-weight: 600;
  font-variant-numeric: tabular-nums; margin-bottom: 0.35rem; }
.edge-bar-labels .fav { color: var(--edge-accent-2); }
.edge-bar { display: flex; gap: 2px; height: 8px; border-radius: 999px; overflow: hidden; background: #EEF1F5; }
.edge-bar span { display: block; height: 100%; }
.edge-bar .a, .edge-bar .h { background: #CBD5E1; }
.edge-bar .fav { background: var(--edge-grad); }
.edge-stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.5rem; }
.edge-stat { background: var(--edge-surface-2); border: 1px solid var(--edge-line); border-radius: 12px;
  padding: 0.5rem 0.65rem; }
.edge-stat .k { color: var(--edge-muted); font-size: 0.66rem; font-weight: 700; text-transform: uppercase;
  letter-spacing: 0.06em; }
.edge-stat .v { font-size: 1.02rem; font-weight: 800; font-variant-numeric: tabular-nums; letter-spacing: -0.01em; }
.edge-stat .r { color: var(--edge-muted); font-size: 0.7rem; font-variant-numeric: tabular-nums; }
.edge-stats-2 { grid-template-columns: repeat(2, 1fr); }
.edge-foot { display: flex; flex-wrap: wrap; gap: 0.35rem; align-items: center; color: var(--edge-muted);
  font-size: 0.75rem; }
.edge-pregame { display: flex; flex-direction: column; gap: 0.35rem; padding: 0.65rem 0.75rem; border-radius: 12px;
  border: 1px solid rgba(37,99,235,0.2); background: linear-gradient(160deg, rgba(37,99,235,0.06), rgba(37,99,235,0.02));
  font-size: 0.82rem; font-variant-numeric: tabular-nums; }
.edge-pregame-k { color: #1D4ED8; font-size: 0.68rem; font-weight: 700; text-transform: uppercase; letter-spacing: .06em; }
.edge-score { font-size: 1.05rem; font-weight: 800; font-variant-numeric: tabular-nums; }

.edge-cards { display: flex; flex-direction: column; gap: 0.7rem; }
@media (min-width: 900px) { .edge-cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(330px, 1fr)); } }
.edge-card { display: flex; flex-direction: column; gap: 0.65rem; padding: 0.95rem 1rem; border-radius: 18px;
  border: 1px solid var(--edge-line); background: var(--edge-surface); box-shadow: var(--edge-shadow-sm);
  transition: box-shadow .2s ease, transform .2s ease; }
@media (hover: hover) { .edge-card:hover { box-shadow: var(--edge-shadow-md); transform: translateY(-1px); } }
.edge-card-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 0.5rem; }
.edge-card-foot { display: flex; justify-content: space-between; align-items: center; gap: 0.5rem; flex-wrap: wrap;
  font-size: 0.82rem; font-variant-numeric: tabular-nums; padding-top: 0.55rem; border-top: 1px dashed var(--edge-line); }
.edge-odds { color: var(--edge-muted); font-weight: 600; font-size: 0.9rem; }

/* ---- probability ring ---- */
@property --edge-fill { syntax: '\\3C number\\3E'; inherits: false; initial-value: 0; }  /* CSS-escaped angle brackets: the HTML sanitizer drops style blocks that contain tag-like text */
@keyframes edge-fill { from { --edge-fill: 0; } to { --edge-fill: var(--p); } }
.edge-ring { --s: 112px; width: var(--s); height: var(--s); flex: 0 0 var(--s); border-radius: 50%; position: relative;
  background: conic-gradient(#FB923C 0%, var(--edge-accent) calc(var(--edge-fill) * 1%), #E5E8EE 0);
  animation: edge-fill 1.4s cubic-bezier(.2,.8,.2,1) forwards; --edge-fill: var(--p); }
.edge-ring-in { position: absolute; inset: 9%; border-radius: 50%; background: #FFFFFF; display: flex;
  flex-direction: column; align-items: center; justify-content: center; }
.edge-ring-in b { font-size: calc(var(--s) * 0.24); font-weight: 800; font-variant-numeric: tabular-nums; letter-spacing: -0.03em;
  line-height: 1; }
.edge-ring-in span { font-size: calc(var(--s) * 0.085); color: var(--edge-muted); font-weight: 600; text-transform: uppercase;
  letter-spacing: .05em; margin-top: 0.15rem; }

/* ---- midnight hero (Home "Tonight" spotlight, Market Evidence headline) ---- */
.edge-hero { position: relative; overflow: hidden; border-radius: 24px; padding: 1.2rem 1.2rem 1.05rem;
  margin-bottom: 0.4rem; color: var(--edge-on-ink); border: 1px solid rgba(255,255,255,0.06);
  background:
    radial-gradient(120% 120% at 100% 0%, rgba(249,115,22,0.30) 0%, rgba(249,115,22,0) 46%),
    radial-gradient(90% 90% at 0% 100%, rgba(59,130,246,0.16) 0%, rgba(59,130,246,0) 55%),
    linear-gradient(160deg, var(--edge-ink-2) 0%, var(--edge-ink) 100%);
  box-shadow: var(--edge-shadow-ink); }
.edge-hero::after { content: ""; position: absolute; inset: 0; pointer-events: none; border-radius: inherit;
  background: linear-gradient(180deg, rgba(255,255,255,0.05) 0%, rgba(255,255,255,0) 30%); }
.edge-hero > * { position: relative; z-index: 1; }
.edge-hero-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 0.75rem; }
.edge-kicker { color: var(--edge-accent-2); font-size: 0.72rem; font-weight: 700; letter-spacing: 0.14em;
  text-transform: uppercase; }
.edge-hero .edge-kicker { color: #FDBA74; }
.edge-hero-title { font-family: var(--edge-heading); font-size: 1.65rem; font-weight: 800; letter-spacing: -0.035em;
  line-height: 1.15; color: #FFFFFF; }
.edge-rec { text-align: right; }
.edge-rec-v { font-family: var(--edge-heading); font-size: 1.45rem; font-weight: 800; font-variant-numeric: tabular-nums;
  letter-spacing: -0.02em; color: #FFFFFF; }
.edge-rec-k { color: var(--edge-on-ink-muted); font-size: 0.7rem; font-weight: 600; text-transform: uppercase; letter-spacing: .06em; }
.edge-form { display: flex; align-items: center; gap: 0.32rem; margin: 0.65rem 0 0.95rem; color: var(--edge-on-ink-muted);
  font-size: 0.7rem; font-weight: 600; text-transform: uppercase; letter-spacing: .06em; }
.edge-form span { margin-right: 0.3rem; }
.edge-form i { width: 0.62rem; height: 0.62rem; border-radius: 50%; display: inline-block; }
.edge-form i.w { background: #10B981; box-shadow: 0 0 8px rgba(16,185,129,0.55); }
.edge-form i.l { background: #334155; }
.edge-spot { border-radius: 18px; padding: 0.95rem; border: 1px solid rgba(255,255,255,0.10);
  background: linear-gradient(160deg, rgba(255,255,255,0.08) 0%, rgba(255,255,255,0.02) 100%); }
.edge-spot-tag { display: inline-block; font-size: 0.66rem; font-weight: 800; letter-spacing: 0.1em; text-transform: uppercase;
  color: #FFFFFF; background: var(--edge-grad-btn); border-radius: 999px; padding: 0.2rem 0.65rem; margin-bottom: 0.75rem;
  box-shadow: 0 6px 14px -6px rgba(234,88,12,0.8); }
.edge-spot-body { display: flex; align-items: center; gap: 1rem; }
.edge-spot-text { display: flex; flex-direction: column; gap: 0.3rem; min-width: 0; }
.edge-spot-pick { font-family: var(--edge-heading); font-size: 1.8rem; font-weight: 800; letter-spacing: -0.035em; line-height: 1; }
.edge-hero .edge-spot-pick, .edge-hero .edge-mini-pick { color: #FFFFFF; }
.edge-spot-vs { color: var(--edge-on-ink-muted); font-weight: 600; font-size: 0.9rem; }
.edge-hero .edge-meta, .edge-hero .edge-foot, .edge-hero .edge-empty { color: var(--edge-on-ink-muted); }
.edge-hero .edge-ring { background: conic-gradient(#FDBA74 0%, var(--edge-ember) calc(var(--edge-fill) * 1%),
  rgba(255,255,255,0.10) 0); filter: drop-shadow(0 0 14px rgba(249,115,22,0.35)); }
.edge-hero .edge-ring-in { background: #0F172A; }
.edge-hero .edge-ring-in b { color: #FFFFFF; }
.edge-hero .edge-ring-in span { color: var(--edge-on-ink-muted); }
.edge-hero .edge-chip { box-shadow: none; }
.edge-hero .edge-chip.green { background: rgba(16,185,129,0.16); color: #6EE7B7; }
.edge-hero .edge-chip.blue { background: rgba(59,130,246,0.18); color: #93C5FD; }
.edge-hero .edge-chip.gray { background: rgba(148,163,184,0.16); color: #CBD5E1; }
.edge-hero .edge-chip.orange { background: rgba(249,115,22,0.18); color: #FDBA74; }
.edge-hero .edge-chip.red { background: rgba(239,68,68,0.18); color: #FCA5A5; }
.edge-rail-k { color: var(--edge-on-ink-muted); font-size: 0.7rem; font-weight: 600; text-transform: uppercase; letter-spacing: .06em;
  margin: 0.95rem 0 0.5rem; }
.edge-rail { display: flex; gap: 0.6rem; overflow-x: auto; scroll-snap-type: x mandatory; padding-bottom: 0.3rem;
  -webkit-overflow-scrolling: touch; scrollbar-width: none; }
.edge-rail::-webkit-scrollbar { display: none; }
.edge-mini { flex: 0 0 auto; min-width: 11.5rem; scroll-snap-align: start; display: flex; align-items: center; gap: 0.6rem;
  border-radius: 16px; padding: 0.55rem 0.75rem 0.55rem 0.55rem; border: 1px solid rgba(255,255,255,0.09);
  background: rgba(255,255,255,0.05); }
.edge-mini .edge-ring-in span { display: none; }
.edge-mini-pick { font-family: var(--edge-heading); font-weight: 800; font-size: 1.05rem; letter-spacing: -0.02em; }
.edge-mini .edge-chip { margin-top: 0.25rem; }
.edge-empty { color: var(--edge-muted); font-size: 0.85rem; }
.edge-hero-compact { padding: 1.05rem; }
.edge-of { color: var(--edge-on-ink-muted); font-size: 1rem; font-weight: 600; }
.edge-vs-wrap { margin-top: 0.95rem; padding-top: 0.8rem; border-top: 1px solid rgba(255,255,255,0.08);
  display: flex; flex-direction: column; gap: 0.35rem; }
.edge-vs { display: grid; grid-template-columns: 1.3fr 1fr 1fr; gap: 0.5rem; font-variant-numeric: tabular-nums;
  font-weight: 700; font-size: 0.92rem; }
.edge-vs .k { color: var(--edge-on-ink-muted); font-weight: 600; font-size: 0.78rem; }
.edge-vs-h span { color: var(--edge-on-ink-muted); font-size: 0.7rem; text-transform: uppercase; letter-spacing: .06em; }
.edge-vs .win { color: #34D399; }
@media (prefers-reduced-motion: reduce) {
  .edge-ring { animation: none; }
  [data-testid="stMetric"], .edge-card, button { transition: none !important; }
}

/* bottom tab bar: hidden on wide screens */
.st-key-edge_mobile_nav { display: none !important; }

@media (max-width: 640px) {
  /* navigation drawer: slides over part of the page, not all of it; roomy touch targets */
  section[data-testid="stSidebar"] { width: min(19rem, 86vw) !important; min-width: 0 !important;
    max-width: 86vw !important; box-shadow: 0 0 40px rgba(2,6,23,0.45); }
  [data-testid="stSidebarNavLink"] { min-height: 2.65rem; }
  [data-testid="stNavSectionHeader"] { min-height: 2.4rem; }

  [data-testid="stMainBlockContainer"], .block-container {
    padding: 3.4rem 0.9rem 10.5rem !important;
  }
  h1 { font-size: 1.6rem !important; padding-top: 0.2rem !important; }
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
  [data-testid="stMetric"] > div { padding: 0.75rem 0.8rem 0.7rem !important; }
  [data-testid="stMetricValue"] { font-size: 1.35rem !important; }
  [data-testid="stMetric"] .stMarkdownEllipsis, [data-testid="stMetric"] .stMarkdownEllipsis p {
    white-space: normal !important; overflow: visible !important; text-overflow: clip !important; }
  [data-testid="stMetricLabel"] { min-height: 0 !important; height: auto !important; }
  [data-testid="stMetricLabel"] p { font-size: 0.66rem !important; line-height: 1.3 !important; }

  /* cards */
  .edge-teams { font-size: 1.05rem; }
  .edge-hero { border-radius: 20px; padding: 1rem 0.95rem 0.9rem; }
  .edge-spot-pick { font-size: 1.55rem; }

  /* buttons: comfortable touch targets */
  [data-testid="stButton"] button, [data-testid="stDownloadButton"] button { min-height: 2.75rem; }

  /* floating midnight tab bar: raised above the bottom-right buttons Streamlit Community Cloud draws over the
     page ("Manage app" for the owner, the creator badge for everyone), which the app cannot move or hide */
  .st-key-edge_mobile_nav {
    display: flex !important; position: fixed !important; left: 0.6rem; right: 0.6rem;
    width: auto !important; max-width: none !important; box-sizing: border-box;
    bottom: calc(4.4rem + env(safe-area-inset-bottom)); z-index: 999990;
    flex-direction: row !important; justify-content: space-around; align-items: stretch; gap: 0 !important;
    padding: 0.35rem 0.3rem !important; border-radius: 22px;
    background: rgba(11,17,32,0.9); backdrop-filter: saturate(160%) blur(16px); -webkit-backdrop-filter: saturate(160%) blur(16px);
    border: 1px solid rgba(255,255,255,0.08); box-shadow: 0 16px 36px -10px rgba(2,6,23,0.55);
  }
  .st-key-edge_mobile_nav > div { flex: 1 1 0 !important; width: auto !important; min-width: 0 !important; }
  .st-key-edge_mobile_nav [class*="st-key-edge_tab_"] { flex: 1 1 0 !important; width: auto !important;
    min-width: 0 !important; align-items: stretch !important; gap: 0 !important; }
  .st-key-edge_mobile_nav [class*="st-key-edge_tab_"] [data-testid="stElementContainer"],
  .st-key-edge_mobile_nav [data-testid="stPageLink"] { width: 100% !important; }
  .st-key-edge_mobile_nav a {
    width: 100% !important; box-sizing: border-box;
    display: flex !important; flex-direction: column !important; align-items: center !important; gap: 0.1rem;
    padding: 0.32rem 0 !important; border-radius: 15px; background: transparent !important;
  }
  .st-key-edge_mobile_nav a p { font-size: 0.66rem !important; font-weight: 600 !important; color: #94A3B8; margin: 0; }
  .st-key-edge_mobile_nav a [data-testid="stIconMaterial"] { font-size: 1.35rem !important; color: #94A3B8; }
  .st-key-edge_tab_active a p,
  .st-key-edge_tab_active a [data-testid="stIconMaterial"] { color: #FDBA74 !important; }
  .st-key-edge_tab_active a { background: rgba(249,115,22,0.18) !important; }
}
</style>
"""


# Dark version of the look: the same ember accent and midnight rail, with dark surfaces. Added after CSS when the
# viewer picked the dark theme (Settings > Theme, or their device's setting). Colours here mirror [theme.dark] in
# .streamlit/config.toml.
DARK_CSS = """
<style>
:root {
  --edge-accent: #FB923C;
  --edge-accent-2: #FDBA74;
  --edge-surface: #131C2F;
  --edge-surface-2: #182339;
  --edge-line: #24314A;
  --edge-muted: #94A3B8;
  --edge-text: #E2E8F0;
  --edge-shadow-sm: 0 1px 2px rgba(0,0,0,0.30), 0 1px 3px rgba(0,0,0,0.25);
  --edge-shadow-md: 0 1px 2px rgba(0,0,0,0.30), 0 12px 28px -8px rgba(0,0,0,0.55);
}
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(900px 360px at 85% -140px, rgba(249,115,22,0.10) 0%, rgba(249,115,22,0) 70%),
    radial-gradient(700px 300px at 10% -160px, rgba(59,130,246,0.07) 0%, rgba(59,130,246,0) 70%),
    #0E1526;
}
[data-testid="stHeader"] { background: rgba(14,21,38,0.72) !important; border-bottom: 1px solid rgba(36,49,74,0.7); }
.edge-chip { box-shadow: inset 0 0 0 1px rgba(255,255,255,0.05); }
.edge-chip.blue { background: rgba(59,130,246,0.18); color: #93C5FD; }
.edge-chip.red { background: rgba(239,68,68,0.18); color: #FCA5A5; }
.edge-chip.gray { background: rgba(148,163,184,0.16); color: #CBD5E1; }
.edge-chip.orange { background: rgba(249,115,22,0.18); color: #FDBA74; }
.edge-chip.green { background: rgba(16,185,129,0.16); color: #6EE7B7; }
.edge-bar { background: #1E293B; }
.edge-bar .a, .edge-bar .h { background: #475569; }
.edge-pregame { border-color: rgba(96,165,250,0.28); background: linear-gradient(160deg, rgba(59,130,246,0.12),
  rgba(59,130,246,0.04)); }
.edge-pregame-k { color: #93C5FD; }
.edge-ring { background: conic-gradient(#FB923C 0%, var(--edge-accent) calc(var(--edge-fill) * 1%), #24314A 0); }
.edge-ring-in { background: #131C2F; }
button[kind="secondary"]:not(:disabled):hover, [data-testid="stBaseButton-secondary"]:not(:disabled):hover {
  border-color: rgba(251,146,60,0.55) !important; }
</style>
"""


def theme_type() -> str | None:
    """"dark" or "light" as Streamlit reports the viewer's theme, None when it doesn't know yet (first load)."""
    try:
        return getattr(st.context.theme, "type", None)
    except Exception:  # noqa: BLE001 - older Streamlit or no browser session (tests)
        return None


def dark_css(kind: str | None) -> str:
    """The dark overrides for a theme type: always for "dark", none for "light", and for an unknown type (the very
    first load) only if the device is set to dark, which is what the app's default "use device setting" follows."""
    if kind == "dark":
        return DARK_CSS
    if kind is None:
        inner = DARK_CSS.replace("<style>", "").replace("</style>", "")
        return "<style>@media (prefers-color-scheme: dark) {" + inner + "}</style>"
    return ""


def apply(current_page=None, tabs=MOBILE_TABS) -> None:
    """Inject the app styles and the phone tab bar (call once per run, before ``page.run()``).
    ``current_page`` (the ``st.navigation`` result) highlights its tab; ``tabs`` are the role's tab pages."""
    st.html(CSS)
    extra = dark_css(theme_type())
    if extra:
        st.html(extra)
    current = getattr(current_page, "url_path", None)
    with st.container(key="edge_mobile_nav", horizontal=True):
        for i, (path, label, icon) in enumerate(tabs):
            slug = path.rsplit("/", 1)[-1].removesuffix(".py")
            active = current == slug or (current == "" and i == 0)
            with st.container(key="edge_tab_active" if active else f"edge_tab_{i}"):
                st.page_link(path, label=label, icon=icon, help="")  # no page tooltip on tap


def page_kicker(text: str) -> None:
    """Small ember label above the page title naming the page's section (for example "NBA Centre")."""
    import html
    if text:
        st.html(f'<div class="edge-page-kicker">{html.escape(text)}</div>')
