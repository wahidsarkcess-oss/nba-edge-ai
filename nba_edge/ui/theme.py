"""App-wide look ("Graphite & Gold"): page header, stat cards, hero cards, terminal tables and a phone layout
(compact spacing, 2-up stat grid, bottom tab bar). One dark look on every device.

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
/* NBA EDGE AI - "Graphite & Gold": a sports analytics terminal. Fonts (Inter, Space Grotesk, JetBrains Mono) and
   base colours come from .streamlit/config.toml; this sheet adds depth, gold detailing, the hero cards, terminal
   tables and the phone layout. One dark look everywhere. */
:root {
  --edge-gold: #D4AF37;
  --edge-gold-hi: #E6C364;
  --edge-gold-lo: #A8841F;
  --edge-accent: #D4AF37;
  --edge-accent-2: #E6C364;
  --edge-ember: #D4AF37;
  --edge-teal: #2DD4BF;
  --edge-teal-hi: #5EEAD4;
  --edge-red: #F06262;
  --edge-grad: linear-gradient(135deg, #F3DA8B 0%, #D4AF37 42%, #A8841F 100%);
  --edge-grad-btn: linear-gradient(180deg, #E2C15A 0%, #C9A12E 100%);
  --edge-on-gold: #17130A;
  --edge-bg: #0E0F12;
  --edge-ink: #0A0B0D;
  --edge-ink-2: #15171C;
  --edge-surface: #15171C;
  --edge-surface-2: #1B1E24;
  --edge-line: #262A31;
  --edge-line-soft: rgba(255,255,255,0.06);
  --edge-muted: #9AA0AA;
  --edge-text: #E9E6DF;
  --edge-on-ink: #E9E6DF;
  --edge-on-ink-muted: #9AA0AA;
  --edge-shadow-sm: 0 1px 2px rgba(0,0,0,0.35), 0 1px 3px rgba(0,0,0,0.25);
  --edge-shadow-md: 0 1px 2px rgba(0,0,0,0.35), 0 14px 32px -12px rgba(0,0,0,0.7);
  --edge-shadow-ink: 0 28px 56px -28px rgba(0,0,0,0.85);
  --edge-glow: 0 0 0 1px rgba(212,175,55,0.35), 0 10px 30px -12px rgba(212,175,55,0.35);
  --edge-heading: 'Space Grotesk', 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
  --edge-mono: 'JetBrains Mono', ui-monospace, 'SF Mono', Menlo, monospace;
}

/* ---- canvas: charcoal with a faint gold light from the top, glass header ---- */
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(1100px 420px at 80% -220px, rgba(212,175,55,0.09) 0%, rgba(212,175,55,0) 70%),
    radial-gradient(800px 340px at 0% -200px, rgba(45,212,191,0.05) 0%, rgba(45,212,191,0) 70%),
    var(--edge-bg);
}
[data-testid="stHeader"] {
  background: rgba(14,15,18,0.72) !important;
  backdrop-filter: saturate(160%) blur(14px); -webkit-backdrop-filter: saturate(160%) blur(14px);
  border-bottom: 1px solid var(--edge-line-soft);
}
[data-testid="stMainBlockContainer"] { max-width: 1440px; overflow-x: clip; }  /* no sideways page scroll */
::selection { background: rgba(212,175,55,0.35); color: #FFFFFF; }

/* ---- page header: gold section kicker, big title, metallic icon tile ---- */
.edge-page-kicker { display: inline-flex; align-items: center; gap: 0.55rem; color: var(--edge-gold-hi);
  font-family: var(--edge-mono); font-size: 0.68rem; font-weight: 600; letter-spacing: 0.18em;
    text-transform: uppercase; }
.edge-page-kicker::before { content: ""; width: 18px; height: 1px; background: var(--edge-grad); }
[data-testid="stElementContainer"]:has(.edge-page-kicker) { margin-bottom: -0.7rem; }
h1 { font-weight: 700 !important; letter-spacing: -0.03em; line-height: 1.12 !important; }
h1 [data-testid="stHeadingIconWrapper"], [data-testid="stHeading"]:has(h1) [data-testid="stHeadingIconWrapper"] {
  display: inline-flex !important; align-items: center; justify-content: center; vertical-align: middle;
  font-size: 0.58em; width: 1.75em; height: 1.75em; margin-right: 0.55em; border-radius: 0.5em;
  background: var(--edge-grad); color: var(--edge-on-gold);
  box-shadow: 0 8px 20px -10px rgba(212,175,55,0.8), inset 0 1px 0 rgba(255,255,255,0.45);
}
[data-testid="stHeading"]:has(h1) [data-testid="stHeadingIconWrapper"] [data-testid="stIconMaterial"],
[data-testid="stHeading"]:has(h1) [data-testid="stHeadingIcon"] { color: var(--edge-on-gold) !important; }
h2, h3 { font-weight: 600 !important; letter-spacing: -0.02em; }
h2 { padding-bottom: 0.15rem; }
[data-testid="stCaptionContainer"] { color: var(--edge-muted); }

/* ---- stat cards: graphite tiles, hairline gold edge, tabular figures ---- */
[data-testid="stMetric"] {
  position: relative; overflow: hidden;
  background: linear-gradient(180deg, var(--edge-surface-2) 0%, var(--edge-surface) 100%);
  border: 1px solid var(--edge-line) !important; border-radius: 14px !important;
  box-shadow: var(--edge-shadow-sm); transition: box-shadow .2s ease, transform .2s ease, border-color .2s ease;
}
[data-testid="stMetric"]::before { content: ""; position: absolute; left: 0; right: 0; top: 0; height: 1px;
  background: linear-gradient(90deg, rgba(212,175,55,0) 0%, rgba(230,195,100,0.9) 50%, rgba(212,175,55,0) 100%); }
[data-testid="stMetricValue"] { font-family: var(--edge-heading); font-weight: 700; font-variant-numeric: tabular-nums;
  letter-spacing: -0.02em; color: #F4F1EA; }
[data-testid="stMetricLabel"] p { color: var(--edge-muted) !important; font-weight: 600; font-size: 0.7rem !important;
  letter-spacing: 0.08em; text-transform: uppercase; }
[data-testid="stMetricDelta"] { font-variant-numeric: tabular-nums; font-weight: 600; }
@media (hover: hover) {
  [data-testid="stMetric"]:hover { box-shadow: var(--edge-shadow-md); transform: translateY(-1px);
    border-color: rgba(212,175,55,0.35) !important; }
}

/* ---- panels, tables, alerts ---- */
[data-testid="stExpander"] details { border-radius: 14px; background: var(--edge-surface);
  border-color: var(--edge-line) !important; box-shadow: var(--edge-shadow-sm); }
[data-testid="stExpander"] summary p { font-weight: 600; }
[data-testid="stExpander"] summary:hover p { color: var(--edge-gold-hi); }
[data-testid="stDataFrame"], [data-testid="stTable"] { border-radius: 12px; font-variant-numeric: tabular-nums;
  box-shadow: var(--edge-shadow-sm); }
[data-testid="stTable"] th { text-transform: uppercase; font-size: 0.7rem; letter-spacing: 0.06em;
  color: var(--edge-muted); }
[data-testid="stAlertContainer"] { border-radius: 12px; border: 1px solid var(--edge-line-soft); }
[data-testid="stForm"] { background: var(--edge-surface); border-radius: 16px; box-shadow: var(--edge-shadow-md); }
[data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"][height]
  { border-radius: 14px; }
hr { border-color: var(--edge-line) !important; }
code { font-family: var(--edge-mono); }

/* ---- tabs: gold underline; segmented controls and pills ---- */
[data-testid="stTab"] p { font-weight: 600; color: var(--edge-muted); }
[data-testid="stTab"]:hover p { color: var(--edge-text); }
[data-testid="stTab"][aria-selected="true"] p { color: var(--edge-gold-hi); }
[data-testid="stBaseButton-segmented_controlActive"], [data-testid="stBaseButton-pillsActive"] {
  background: rgba(212,175,55,0.14) !important; border-color: rgba(212,175,55,0.55) !important;
  color: var(--edge-gold-hi) !important; }
[data-testid="stBaseButton-segmented_control"], [data-testid="stBaseButton-pills"] { color: var(--edge-muted); }

/* ---- inputs ---- */
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"] {
  background-color: var(--edge-surface) !important; }
[data-baseweb="input"]:focus-within, [data-baseweb="select"] > div:focus-within,
  [data-baseweb="textarea"]:focus-within {
  border-color: rgba(212,175,55,0.7) !important; box-shadow: 0 0 0 3px rgba(212,175,55,0.15); }

/* ---- buttons: metallic gold primary, graphite secondary ---- */
button[kind="primary"]:not(:disabled), [data-testid="stBaseButton-primary"]:not(:disabled),
[data-testid="stBaseButton-primaryFormSubmit"]:not(:disabled) {
  background: var(--edge-grad-btn) !important; border: none !important; color: var(--edge-on-gold) !important;
  font-weight: 700 !important; letter-spacing: 0.01em;
  box-shadow: 0 8px 20px -12px rgba(212,175,55,0.9), inset 0 1px 0 rgba(255,255,255,0.4);
  transition: transform .15s ease, box-shadow .15s ease, filter .15s ease;
}
button[kind="primary"]:not(:disabled) p,
  [data-testid="stBaseButton-primary"]:not(:disabled) p { color: var(--edge-on-gold) !important; }
button[kind="primary"]:not(:disabled):hover, [data-testid="stBaseButton-primary"]:not(:disabled):hover {
  filter: brightness(1.07); transform: translateY(-1px);
  box-shadow: 0 12px 24px -12px rgba(212,175,55,0.95), inset 0 1px 0 rgba(255,255,255,0.4); }
button[kind="secondary"]:not(:disabled), [data-testid="stBaseButton-secondary"]:not(:disabled) {
  background: var(--edge-surface-2) !important; font-weight: 600 !important; box-shadow: var(--edge-shadow-sm);
  transition: border-color .15s ease, color .15s ease; }
button[kind="secondary"]:not(:disabled):hover, [data-testid="stBaseButton-secondary"]:not(:disabled):hover {
  border-color: rgba(212,175,55,0.55) !important; color: var(--edge-gold-hi) !important; }

/* ---- sidebar: terminal navigation (colours from [theme.sidebar] in config.toml) ---- */
section[data-testid="stSidebar"] { border-right: 1px solid var(--edge-line-soft); }
[data-testid="stSidebarHeader"] { padding-bottom: 0.25rem; }
[data-testid="stSidebarNav"] { padding-top: 0.25rem; }
[data-testid="stNavSectionHeader"] { margin-top: 0.9rem; padding: 0.25rem 0.5rem; border-radius: 8px; }
[data-testid="stNavSectionHeader"] p, [data-testid="stNavSectionHeader"] span {
  color: #6E7480 !important; font-family: var(--edge-mono); font-size: 0.64rem !important; font-weight: 600 !important;
  letter-spacing: 0.16em; text-transform: uppercase; }
[data-testid="stNavSectionHeader"]:hover { background: rgba(255,255,255,0.03); }
[data-testid="stSidebarNavLink"] { border-radius: 10px; min-height: 2.15rem; margin: 1px 0;
  transition: background .15s ease; }
[data-testid="stSidebarNavLink"] span { color: #C9CDD4; font-weight: 500; }
[data-testid="stSidebarNavLink"] [data-testid="stIconMaterial"] { color: #6E7480; }
[data-testid="stSidebarNavLink"]:hover { background: rgba(255,255,255,0.05); }
[data-testid="stSidebarNavLink"]:hover span { color: #FFFFFF; }
[data-testid="stSidebarNavLink"][aria-current="page"] {
  background: linear-gradient(90deg, rgba(212,175,55,0.18) 0%, rgba(212,175,55,0.03) 100%) !important;
  box-shadow: inset 2px 0 0 var(--edge-gold); }
[data-testid="stSidebarNavLink"][aria-current="page"] span { color: #FFFFFF !important; font-weight: 600; }
[data-testid="stSidebarNavLink"][aria-current="page"] [data-testid="stIconMaterial"]
  { color: var(--edge-gold) !important; }
[data-testid="stSidebarUserContent"] { padding-top: 0.5rem; }
[data-testid="stSidebarUserContent"] [data-testid="stCaptionContainer"] { color: #6E7480; }
.st-key-edge_preview { background: rgba(255,255,255,0.03); border-color: rgba(255,255,255,0.08) !important;
  border-radius: 12px !important; }
.st-key-edge_preview label p { font-weight: 600; font-size: 0.85rem; }

/* ---- game cards (Daily Games) and card lists (Tracker, ROI & CLV, leagues) ---- */
.edge-game { display: flex; flex-direction: column; gap: 0.7rem; padding-bottom: 0.3rem; }
.edge-game-head { display: flex; align-items: center; justify-content: space-between; gap: 0.5rem; }
.edge-teams { font-family: var(--edge-heading); font-size: 1.15rem; font-weight: 700; letter-spacing: -0.02em; }
.edge-teams .at { color: var(--edge-muted); font-weight: 500; margin: 0 0.3rem; }
.edge-meta { color: var(--edge-muted); font-size: 0.8rem; }
.edge-chip { display: inline-block; padding: 0.17rem 0.6rem; border-radius: 999px; font-size: 0.66rem;
  font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; white-space: nowrap;
  box-shadow: inset 0 0 0 1px rgba(255,255,255,0.06); }
.edge-chip.blue { background: rgba(91,156,240,0.16); color: #9CC3F7; }
.edge-chip.red { background: rgba(240,98,98,0.16); color: #F8A3A3; }
.edge-chip.gray { background: rgba(154,160,170,0.14); color: #C9CDD4; }
.edge-chip.orange { background: rgba(212,175,55,0.16); color: var(--edge-gold-hi); }
.edge-chip.green { background: rgba(45,212,191,0.14); color: var(--edge-teal-hi); }
.edge-bar-labels { display: flex; justify-content: space-between; font-size: 0.82rem; font-weight: 600;
  font-variant-numeric: tabular-nums; margin-bottom: 0.35rem; }
.edge-bar-labels .fav { color: var(--edge-gold-hi); }
.edge-bar { display: flex; gap: 2px; height: 6px; border-radius: 999px; overflow: hidden; background: #22252B; }
.edge-bar span { display: block; height: 100%; }
.edge-bar .a, .edge-bar .h { background: #3A3F48; }
.edge-bar .fav { background: var(--edge-grad); }
.edge-stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.5rem; }
.edge-stat { background: var(--edge-surface-2); border: 1px solid var(--edge-line); border-radius: 12px;
  padding: 0.5rem 0.65rem; }
.edge-stat .k { color: var(--edge-muted); font-size: 0.64rem; font-weight: 700; text-transform: uppercase;
  letter-spacing: 0.08em; }
.edge-stat .v { font-family: var(--edge-heading); font-size: 1.02rem; font-weight: 700;
  font-variant-numeric: tabular-nums;
  letter-spacing: -0.01em; }
.edge-stat .r { color: var(--edge-muted); font-size: 0.7rem; font-variant-numeric: tabular-nums; }
.edge-stats-2 { grid-template-columns: repeat(2, 1fr); }
.edge-foot { display: flex; flex-wrap: wrap; gap: 0.35rem; align-items: center; color: var(--edge-muted);
  font-size: 0.75rem; }
.edge-pregame { display: flex; flex-direction: column; gap: 0.35rem; padding: 0.65rem 0.75rem; border-radius: 12px;
  border: 1px solid rgba(91,156,240,0.28); background: linear-gradient(160deg, rgba(91,156,240,0.10),
    rgba(91,156,240,0.03));
  font-size: 0.82rem; font-variant-numeric: tabular-nums; }
.edge-pregame-k { color: #9CC3F7; font-size: 0.66rem; font-weight: 700; text-transform: uppercase;
  letter-spacing: .08em; }
.edge-score { font-family: var(--edge-heading); font-size: 1.05rem; font-weight: 700;
  font-variant-numeric: tabular-nums; }

.edge-cards { display: flex; flex-direction: column; gap: 0.7rem; }
@media (min-width: 900px) { .edge-cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(330px, 1fr));
  } }
.edge-card { display: flex; flex-direction: column; gap: 0.65rem; padding: 0.95rem 1rem; border-radius: 16px;
  border: 1px solid var(--edge-line); background: linear-gradient(180deg, var(--edge-surface-2) 0%,
    var(--edge-surface) 100%);
  box-shadow: var(--edge-shadow-sm); transition: box-shadow .2s ease, transform .2s ease, border-color .2s ease; }
@media (hover: hover) { .edge-card:hover { box-shadow: var(--edge-shadow-md); transform: translateY(-1px);
  border-color: rgba(212,175,55,0.35); } }
.edge-card-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 0.5rem; }
.edge-card-foot { display: flex; justify-content: space-between; align-items: center; gap: 0.5rem; flex-wrap: wrap;
  font-size: 0.82rem; font-variant-numeric: tabular-nums; padding-top: 0.55rem;
    border-top: 1px dashed var(--edge-line); }
.edge-odds { color: var(--edge-muted); font-weight: 600; font-size: 0.9rem; font-family: var(--edge-mono); }

/* ---- probability ring: gold arc on graphite ---- */
/* CSS-escaped angle brackets: the HTML sanitizer drops style blocks that contain tag-like text */
@property --edge-fill { syntax: '\\3C number\\3E'; inherits: false; initial-value: 0; }
@keyframes edge-fill { from { --edge-fill: 0; } to { --edge-fill: var(--p); } }
.edge-ring { --s: 112px; width: var(--s); height: var(--s); flex: 0 0 var(--s); border-radius: 50%; position: relative;
  background: conic-gradient(#F3DA8B 0%, var(--edge-gold) calc(var(--edge-fill) * 1%), #262A31 0);
  animation: edge-fill 1.4s cubic-bezier(.2,.8,.2,1) forwards; --edge-fill: var(--p); }
.edge-ring-in { position: absolute; inset: 8%; border-radius: 50%; background: var(--edge-surface); display: flex;
  flex-direction: column; align-items: center; justify-content: center; }
.edge-ring-in b { font-family: var(--edge-heading); font-size: calc(var(--s) * 0.24); font-weight: 700;
  font-variant-numeric: tabular-nums; letter-spacing: -0.03em; line-height: 1; }
.edge-ring-in span { font-size: calc(var(--s) * 0.085); color: var(--edge-muted); font-weight: 600;
  text-transform: uppercase;
  letter-spacing: .06em; margin-top: 0.15rem; }

/* ---- hero (Home "Tonight" spotlight, Market Evidence headline): graphite with a gold light ---- */
.edge-hero { position: relative; overflow: hidden; border-radius: 22px; padding: 1.2rem 1.2rem 1.05rem;
  margin-bottom: 0.4rem; color: var(--edge-on-ink); border: 1px solid rgba(212,175,55,0.18);
  background:
    radial-gradient(120% 120% at 100% 0%, rgba(212,175,55,0.20) 0%, rgba(212,175,55,0) 46%),
    radial-gradient(90% 90% at 0% 100%, rgba(45,212,191,0.08) 0%, rgba(45,212,191,0) 55%),
    linear-gradient(160deg, #1A1C21 0%, var(--edge-ink) 100%);
  box-shadow: var(--edge-shadow-ink); }
.edge-hero::after { content: ""; position: absolute; inset: 0; pointer-events: none; border-radius: inherit;
  background: linear-gradient(180deg, rgba(255,255,255,0.04) 0%, rgba(255,255,255,0) 30%); }
.edge-hero > * { position: relative; z-index: 1; }
.edge-hero-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 0.75rem; }
.edge-kicker { color: var(--edge-gold-hi); font-family: var(--edge-mono); font-size: 0.68rem; font-weight: 600;
  letter-spacing: 0.16em; text-transform: uppercase; }
.edge-hero .edge-kicker { color: var(--edge-gold-hi); }
.edge-hero-title { font-family: var(--edge-heading); font-size: 1.65rem; font-weight: 700; letter-spacing: -0.03em;
  line-height: 1.15; color: #FFFFFF; }
.edge-rec { text-align: right; }
.edge-rec-v { font-family: var(--edge-heading); font-size: 1.45rem; font-weight: 700;
  font-variant-numeric: tabular-nums;
  letter-spacing: -0.02em; color: #FFFFFF; }
.edge-rec-k { color: var(--edge-on-ink-muted); font-size: 0.68rem; font-weight: 600; text-transform: uppercase;
  letter-spacing: .08em; }
.edge-form { display: flex; align-items: center; gap: 0.32rem; margin: 0.65rem 0 0.95rem;
  color: var(--edge-on-ink-muted);
  font-size: 0.68rem; font-weight: 600; text-transform: uppercase; letter-spacing: .08em; }
.edge-form span { margin-right: 0.3rem; }
.edge-form i { width: 0.62rem; height: 0.62rem; border-radius: 50%; display: inline-block; }
.edge-form i.w { background: var(--edge-teal); box-shadow: 0 0 8px rgba(45,212,191,0.55); }
.edge-form i.l { background: #3A3F48; }
.edge-spot { border-radius: 16px; padding: 0.95rem; border: 1px solid rgba(255,255,255,0.08);
  background: linear-gradient(160deg, rgba(255,255,255,0.06) 0%, rgba(255,255,255,0.015) 100%); }
.edge-spot-tag { display: inline-block; font-size: 0.64rem; font-weight: 800; letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--edge-on-gold); background: var(--edge-grad); border-radius: 999px; padding: 0.2rem 0.65rem;
    margin-bottom: 0.75rem;
  box-shadow: 0 6px 16px -8px rgba(212,175,55,0.8); }
.edge-spot-body { display: flex; align-items: center; gap: 1rem; }
.edge-spot-text { display: flex; flex-direction: column; gap: 0.3rem; min-width: 0; }
.edge-spot-pick { font-family: var(--edge-heading); font-size: 1.8rem; font-weight: 700; letter-spacing: -0.03em;
  line-height: 1; }
.edge-hero .edge-spot-pick, .edge-hero .edge-mini-pick { color: #FFFFFF; }
.edge-spot-vs { color: var(--edge-on-ink-muted); font-weight: 600; font-size: 0.9rem; }
.edge-hero .edge-meta, .edge-hero .edge-foot, .edge-hero .edge-empty { color: var(--edge-on-ink-muted); }
.edge-hero .edge-ring { background: conic-gradient(#F3DA8B 0%, var(--edge-gold) calc(var(--edge-fill) * 1%),
  rgba(255,255,255,0.08) 0); filter: drop-shadow(0 0 14px rgba(212,175,55,0.3)); }
.edge-hero .edge-ring-in { background: #121418; }
.edge-hero .edge-ring-in b { color: #FFFFFF; }
.edge-hero .edge-ring-in span { color: var(--edge-on-ink-muted); }
.edge-hero .edge-chip { box-shadow: none; }
.edge-rail-k { color: var(--edge-on-ink-muted); font-size: 0.68rem; font-weight: 600; text-transform: uppercase;
  letter-spacing: .08em;
  margin: 0.95rem 0 0.5rem; }
.edge-rail { display: flex; gap: 0.6rem; overflow-x: auto; scroll-snap-type: x mandatory; padding-bottom: 0.3rem;
  -webkit-overflow-scrolling: touch; scrollbar-width: none; }
.edge-rail::-webkit-scrollbar { display: none; }
.edge-mini { flex: 0 0 auto; min-width: 11.5rem; scroll-snap-align: start; display: flex; align-items: center;
  gap: 0.6rem;
  border-radius: 14px; padding: 0.55rem 0.75rem 0.55rem 0.55rem; border: 1px solid rgba(255,255,255,0.08);
  background: rgba(255,255,255,0.04); }
.edge-mini .edge-ring-in span { display: none; }
.edge-mini-pick { font-family: var(--edge-heading); font-weight: 700; font-size: 1.05rem; letter-spacing: -0.02em; }
.edge-mini .edge-chip { margin-top: 0.25rem; }
.edge-empty { color: var(--edge-muted); font-size: 0.85rem; }
.edge-hero-compact { padding: 1.05rem; }
.edge-of { color: var(--edge-on-ink-muted); font-size: 1rem; font-weight: 600; }
.edge-vs-wrap { margin-top: 0.95rem; padding-top: 0.8rem; border-top: 1px solid rgba(255,255,255,0.08);
  display: flex; flex-direction: column; gap: 0.35rem; }
.edge-vs { display: grid; grid-template-columns: 1.3fr 1fr 1fr; gap: 0.5rem; font-variant-numeric: tabular-nums;
  font-weight: 700; font-size: 0.92rem; }
.edge-vs .k { color: var(--edge-on-ink-muted); font-weight: 600; font-size: 0.78rem; }
.edge-vs-h span { color: var(--edge-on-ink-muted); font-size: 0.68rem; text-transform: uppercase;
  letter-spacing: .08em; }
.edge-vs .win { color: var(--edge-teal-hi); }

/* ---- guided tour (first visit) ---- */
.edge-tour-step { color: var(--edge-gold-hi); font-family: var(--edge-mono); font-size: 0.68rem; font-weight: 600;
  letter-spacing: 0.16em; text-transform: uppercase; }
.edge-tour-dots { display: flex; gap: 0.35rem; margin: 0.2rem 0 0.4rem; }
.edge-tour-dots i { width: 1.4rem; height: 3px; border-radius: 3px; background: #2E323A; display: inline-block; }
.edge-tour-dots i.on { background: var(--edge-grad); }

@media (prefers-reduced-motion: reduce) {
  .edge-ring { animation: none; }
  [data-testid="stMetric"], .edge-card, button { transition: none !important; }
}

/* bottom tab bar: hidden on wide screens */
.st-key-edge_mobile_nav { display: none !important; }

@media (max-width: 640px) {
  /* navigation drawer: slides over part of the page, not all of it; roomy touch targets */
  section[data-testid="stSidebar"] { width: min(19rem, 86vw) !important; min-width: 0 !important;
    max-width: 86vw !important; box-shadow: 0 0 40px rgba(0,0,0,0.6); }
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
  [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > * { width: auto !important;
    min-width: 0 !important; }
  [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stElementContainer"] > div,
  [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) [data-testid="stMetric"] { height: 100% !important; }
  [data-testid="stMetric"] { padding: 0 !important; border-radius: 12px !important; }
  [data-testid="stMetric"] > div { padding: 0.75rem 0.8rem 0.7rem !important; }
  [data-testid="stMetricValue"] { font-size: 1.35rem !important; }
  [data-testid="stMetric"] .stMarkdownEllipsis, [data-testid="stMetric"] .stMarkdownEllipsis p {
    white-space: normal !important; overflow: visible !important; text-overflow: clip !important; }
  [data-testid="stMetricLabel"] { min-height: 0 !important; height: auto !important; }
  [data-testid="stMetricLabel"] p { font-size: 0.64rem !important; line-height: 1.3 !important; }

  /* cards */
  .edge-teams { font-size: 1.05rem; }
  .edge-hero { border-radius: 18px; padding: 1rem 0.95rem 0.9rem; }
  .edge-spot-pick { font-size: 1.55rem; }

  /* buttons: comfortable touch targets */
  [data-testid="stButton"] button, [data-testid="stDownloadButton"] button { min-height: 2.75rem; }

  /* floating graphite tab bar: raised above the bottom-right buttons Streamlit Community Cloud draws over the
     page ("Manage app" for the owner, the creator badge for everyone), which the app cannot move or hide */
  .st-key-edge_mobile_nav {
    display: flex !important; position: fixed !important; left: 0.6rem; right: 0.6rem;
    width: auto !important; max-width: none !important; box-sizing: border-box;
    bottom: calc(4.4rem + env(safe-area-inset-bottom)); z-index: 999990;
    flex-direction: row !important; justify-content: space-around; align-items: stretch; gap: 0 !important;
    padding: 0.35rem 0.3rem !important; border-radius: 20px;
    background: rgba(14,15,18,0.97); backdrop-filter: saturate(160%) blur(18px);
      -webkit-backdrop-filter: saturate(160%) blur(18px);
    border: 1px solid rgba(212,175,55,0.16); box-shadow: 0 18px 40px -12px rgba(0,0,0,0.8);
  }
  .st-key-edge_mobile_nav > div { flex: 1 1 0 !important; width: auto !important; min-width: 0 !important; }
  .st-key-edge_mobile_nav [class*="st-key-edge_tab_"] { flex: 1 1 0 !important; width: auto !important;
    min-width: 0 !important; align-items: stretch !important; gap: 0 !important; }
  .st-key-edge_mobile_nav [class*="st-key-edge_tab_"] [data-testid="stElementContainer"],
  .st-key-edge_mobile_nav [data-testid="stPageLink"] { width: 100% !important; }
  .st-key-edge_mobile_nav a {
    width: 100% !important; box-sizing: border-box;
    display: flex !important; flex-direction: column !important; align-items: center !important; gap: 0.1rem;
    padding: 0.32rem 0 !important; border-radius: 14px; background: transparent !important;
  }
  .st-key-edge_mobile_nav a p { font-size: 0.64rem !important; font-weight: 600 !important; color: #8A909A; margin: 0; }
  .st-key-edge_mobile_nav a [data-testid="stIconMaterial"] { font-size: 1.35rem !important; color: #8A909A; }
  .st-key-edge_tab_active a p,
  .st-key-edge_tab_active a [data-testid="stIconMaterial"] { color: var(--edge-gold-hi) !important; }
  .st-key-edge_tab_active a { background: rgba(212,175,55,0.14) !important; }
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


def page_kicker(text: str) -> None:
    """Small gold label above the page title naming the page's section (for example "NBA Centre")."""
    import html
    if text:
        st.html(f'<div class="edge-page-kicker">{html.escape(text)}</div>')
