"""NBA EDGE AI - Streamlit entry point.

    streamlit run streamlit_app.py
"""

import streamlit as st

from nba_edge.after_update import renew

if renew() and len(st.session_state):   # before every other import: after an update they must find the new files, no reboot
    st.rerun()                          # somebody had the app open: from the top, with this file as it is now

from nba_edge.db import init_db

st.set_page_config(page_title="NBA EDGE AI", page_icon=":material/sports_basketball:", layout="wide")

# Public deployment: nothing below runs until a password is entered. NBA_EDGE_APP_PASSWORD opens the personal
# workspace, NBA_EDGE_PRO_PASSWORD (optional) opens NBA EDGE Pro (nba_edge/access.py).
from nba_edge import access
from nba_edge.ui.password_gate import LINK, require_password

require_password()

def _go_search():
    """The sidebar search box: remember what was typed, clear the box, and open the Search page (below)."""
    st.session_state["edge_search_go"] = (st.session_state.get("edge_search") or "").strip()
    st.session_state["edge_search"] = ""


# the owner can preview the Pro experience (session only; never the other way round). The sidebar holds only
# navigation (drawn first by Streamlit), the search box, this control and a short note; system details live on
# System Status.
if access.signed_in_role() == access.PERSONAL:
    with st.sidebar.container(border=True, key="edge_preview"):
        st.toggle("Preview as Pro", key=access.PREVIEW_KEY,
                  help="Show the app exactly as an NBA EDGE Pro viewer sees it (this session only).")
ROLE = access.current_role()
if ROLE == access.PERSONAL:   # not while previewing Pro: the Search page is in the personal menu only
    # app-wide search: pages, NBA teams and stored predictions (app_pages/search.py); moved above the menu by CSS
    with st.sidebar.container(key="edge_search_box"):
        st.text_input("Search", key="edge_search", type="search", icon=":material/search:", on_change=_go_search,
                      placeholder="Search pages and teams", label_visibility="collapsed")

from pathlib import Path

_ASSETS = Path(__file__).parent / "nba_edge" / "ui" / "assets"
st.logo(str(_ASSETS / ("logo.svg" if ROLE == access.PERSONAL else "logo_pro.svg")), size="large",
        icon_image=str(_ASSETS / "icon.svg"))

# Streamlit Community Cloud: load the database/models the scheduled pipeline stores on the data-store release
import importlib

from nba_edge.cloud import app_sync

if not hasattr(app_sync, "sidebar_alert"):   # Cloud process kept the pre-update module: load the new file once
    app_sync = importlib.reload(app_sync)
if app_sync.enabled():
    _cloud_state = app_sync.sync()
    if ROLE == access.PERSONAL:
        app_sync.sidebar_alert(_cloud_state)   # one line, only when the refresh failed

init_db()


def P(path, title, icon, help, **kw):
    return access.tag_page(st.Page(path, title=title, icon=icon, help=help, **kw), path)


PRO_NAV = [
    P("app_pages/match_centre.py", "Match Centre", ":material/stadium:",
      "Today's games: moneyline, spread and total predictions with prices.", default=True),
    P("app_pages/performance_record.py", "Performance Record", ":material/workspace_premium:",
      "The public track record of every market."),
    P("app_pages/team_intelligence.py", "Team Insights", ":material/groups_2:",
      "How the predictions have fared in each team's games."),
]


# "Main" is what the menu shows; every other page is under "View more" (MAIN_PAGES below) and in the search box.
# The rest keeps the prediction terminal and the 12 APEX centres; each page sits in one place only.
PERSONAL_NAV = {
    "Main": [
        P("app_pages/terminal_overview.py", "Home", ":material/space_dashboard:",
          "Today's NBA and football fixtures, predictions available, uncertainty warnings, data freshness and "
          "model health.", default=True),
        P("app_pages/today.py", "Today (all sports)", ":material/today:",
          "Everything for today on one phone-friendly page: NBA picks, NFL / NHL / college basketball and tennis picks and "
          "the soccer goals Top 10."),
        P("app_pages/terminal_predictions.py", "Picks", ":material/online_prediction:",
          "Every stored prediction: win / draw / away chances, score and totals, confidence, model agreement and "
          "lineup status."),
        P("app_pages/best_markets.py", "Best Markets", ":material/verified_user:",
          "Only the likeliest Over/Under lines: football goals (Over 0.5 to Under 5.5) and NBA total points, at the "
          "lowest chance you choose, with the break-even odds and how the same rule did on past games."),
        P("app_pages/price_check.py", "Price Check", ":material/price_check:",
          "Is this price good? Pick a football or NBA game and line, type SportyBet's odds and see good price, fair "
          "or skip, with the lowest odds worth taking."),
        P("app_pages/accumulator.py", "Accumulator Builder", ":material/playlist_add_check:",
          "Combine selections from any sport, football goals up to a month ahead, at the smallest odds you choose: "
          "combined probability, fair price, combined bookmaker price and a history check."),
        P("app_pages/mixed_slip.py", "My Slips", ":material/receipt:",
          "Mixed SportyBet slip: your Accumulator Builder legs as one basketball + football slip to recreate on SportyBet "
          "Ghana, with saved slips and booking codes: a copy-ready checklist in SportyBet's own words, SportyBet odds you enter, "
          "checks for each leg, your stake, a weekly betting limit, and buttons to open a booking code on SportyBet or send it by "
          "WhatsApp. Not verified with SportyBet; no bets placed."),
        P("app_pages/live_slips.py", "Live Slips", ":material/scoreboard:",
          "Follow your saved slips live: the score of every leg right now and whether it is won, winning, not there yet or "
          "lost, refreshed every 30 seconds while games are on. Free live scores; provisional, read-only."),
        P("app_pages/terminal_performance.py", "Results", ":material/query_stats:",
          "Performance centre: daily, weekly and monthly results, NBA vs football, by market and model, return "
          "simulations and drawdown."),
    ],
    # upgrade part 6: the seven-section prediction terminal, built only from stored records
    "Prediction Terminal": [
        P("app_pages/terminal_models.py", "Model Intelligence", ":material/psychology:",
          "Champion vs challenger, historical accuracy, Brier score, log loss, calibration, score errors and drift."),
        P("app_pages/terminal_markets.py", "Market Intelligence", ":material/candlestick_chart:",
          "Stored prices, implied chances, model vs market, estimated value, closing-line movement and timestamps."),
        P("app_pages/terminal_accumulators.py", "Mixed Accumulators", ":material/stacks:",
          "NBA and football legs together with quality checks, combined chance and linked-leg warnings. Saving "
          "stays manual in the builder."),
        P("app_pages/terminal_data_health.py", "Data Health", ":material/health_metrics:",
          "Source status, last successful updates, failed feeds, missing information, stale fixtures and "
          "settlement."),
    ],
    "Overview": [
        P("app_pages/dashboard.py", "League Overview", ":material/leaderboard:",
          "League standings, team form and season trends from your imported games, plus model status."),
        P("app_pages/edge_today.py", "Today's Edge", ":material/bolt:",
          "The one page for game day: is there an edge yet, today's bets (often none), the lowest price worth "
          "taking, a check for your bookmaker's price and the record against Pinnacle's closing line."),
        P("app_pages/search.py", "Search", ":material/search:",
          "Find any page by name or what it does, an NBA team by name, nickname or code, and the stored "
          "predictions for a team's recent and upcoming games."),
    ],
    "NBA Centre": [
        P("app_pages/daily_games.py", "Daily Games", ":material/event:",
          "Official NBA fixtures by date with tipoff times and live status; predict scheduled games and save "
          "them to the tracker."),
        P("app_pages/match_centre.py", "Match Centre", ":material/stadium:",
          "Each game's stored moneyline, spread and total predictions with verified prices and limitations."),
        P("app_pages/team_intelligence.py", "Team Intelligence", ":material/groups_2:",
          "Team-level prediction accuracy and error: home/away, back-to-backs, opponent strength, matchups."),
        P("app_pages/team_analytics.py", "Team Analytics", ":material/groups:",
          "One team in depth: form, efficiency, Elo history, home/away splits and lineup availability."),
        P("app_pages/players.py", "Player Intelligence", ":material/person_search:",
          "Player statistics, recent form, usage, expected rotations and player availability tracking."),
    ],
    "Football Centre": [
        P("app_pages/risky_picks.py", "Risky Picks", ":material/local_fire_department:",
          "Up to ten risky football selections a day: home wins, draws and away wins at longer odds (2.50, 4.00 or "
          "6.00 and up), one per match, underdogs and long shots included, and how the same rule did on past days."),
        P("app_pages/goals_screener.py", "Goals Screener", ":material/sports_soccer:",
          "Soccer goals markets (Over 1.5 / 2.5, Under 3.5, BTTS, first-half Over 0.5) for every fixture in "
          "28 competitions: screening indicators, estimates and track record."),
        P("app_pages/leagues.py", "More Leagues", ":material/sports:",
          "College basketball, NHL, NFL and soccer: daily predictions from the team-rating models, saved with "
          "the market price (tracking mode)."),
    ],
    "Tennis Centre": [
        P("app_pages/tennis.py", "Tennis", ":material/sports_tennis:",
          "The likelier player of every men's (ATP) and women's (WTA) singles match from the app's own ratings, with the "
          "fair odds, Add buttons for the Accumulator Builder, the last results and the record."),
    ],
    "AI Predictions": [
        P("app_pages/ensemble_predictions.py", "Predictions", ":material/online_prediction:",
          "Win probabilities, projected scores with intervals and lineup information for any matchup, plus the "
          "out-of-sample record."),
        P("app_pages/prediction_tracker.py", "Prediction Tracker", ":material/receipt_long:",
          "Permanent history of every prediction with outcomes once games finish."),
        P("app_pages/model_vs_market.py", "Model vs Market", ":material/compare_arrows:",
          "Saved model home-win probabilities beside bookmaker moneyline probabilities. Informational only."),
    ],
    "Value Scanner": [
        P("app_pages/value_board.py", "Market Value Board", ":material/price_check:",
          "Model against market for every upcoming NBA and football selection with a free price: raw and fair "
          "probability, edge, settlement-correct expected value, price time and source, quality checks and the "
          "backtest on stored odds. Research labels only; places no bets."),
        P("app_pages/market_intelligence.py", "Market Intelligence", ":material/insights:",
          "Time-aligned odds availability, model-market disagreements and today's games with prices."),
        P("app_pages/ev_explorer.py", "Expected Value Explorer", ":material/calculate:",
          "Expected value arithmetic for one saved prediction, bookmaker and timestamp. Illustrative only."),
        P("app_pages/totals_spreads.py", "Totals & Spreads", ":material/stacked_line_chart:",
          "Saved predictions against game totals (over/under) and point spreads: model projection, probability, "
          "no-vig and EV per bookmaker. Informational only."),
        P("app_pages/odds_explorer.py", "Odds Explorer", ":material/table_chart:",
          "Odds by game, bookmaker and market with implied and no-vig probabilities and snapshot history."),
        P("app_pages/market_movement.py", "Market Movement", ":material/show_chart:",
          "Per-bookmaker price movement: earliest captured, decision-time, latest pregame and closing prices."),
        P("app_pages/markets_dashboard.py", "Market Dashboard", ":material/storefront:",
          "Read-only odds: provider status, freshness, refresh / CSV import and today's fixtures with odds."),
    ],
    "Accumulator Lab": [
        P("app_pages/ai_operator.py", "AI System Operator", ":material/smart_toy:",
          "Ask in plain words for predictions the system already made: counts, sports, days, odds limits and a "
          "combined odds target. Retrieves, filters and checks; read-only, saves nothing."),
        P("app_pages/booking_codes.py", "Booking Codes", ":material/confirmation_number:",
          "Owner only, with a password of its own: one booking code for picks of the Accumulator Builder, checked at the "
          "bookmaker first. Opens the code on SportyBet, saves it in My Slips or sends it by WhatsApp. Costs provider credits "
          "and asks before it spends them; places no bets."),
        P("app_pages/slip_check.py", "Check a Slip", ":material/fact_check:",
          "Paste a slip from SportGPT, WhatsApp or anywhere and see the app's own chance for every pick, which ones are weak and a "
          "safer version. Also: one long slip or several short ones, and what your saved slips lost on. Read-only."),
    ],
    "Live Centre": [
        P("app_pages/live.py", "Live Matches", ":material/live_tv:",
          "NBA and football games in progress: win chances from the live score, the clock and the team ratings, "
          "refreshed every 30 seconds. Free live scores only; informational."),
    ],
    "Research Centre": [
        P("app_pages/research_log.py", "Research Log", ":material/science:",
          "Every model experiment: hypothesis, baseline, score on unseen games and verdict. Recording only."),
        P("app_pages/market_evidence.py", "Market Evidence", ":material/verified:",
          "Evidence lifecycle, eligibility, progress to 200 comparisons and model-vs-bookmaker scoring on "
          "identical games. Read-only; not betting advice."),
        P("app_pages/statistical_intelligence.py", "Statistical Intelligence", ":material/query_stats:",
          "Data-quality audit, league history, Elo ratings and pre-game feature relationships."),
        P("app_pages/feature_lab.py", "Feature Lab", ":material/science:",
          "Phase 1 pre-game features, their definitions and how each relates to winning."),
        P("app_pages/market_backtesting.py", "Market Backtesting", ":material/history_edu:",
          "Model versus market on time-aligned historical predictions with verified results."),
    ],
    "Model Lab": [
        P("app_pages/model_training.py", "Model Training Center", ":material/model_training:",
          "Tune hyper-parameters, train research or production models and manage / roll back versions."),
        P("app_pages/model_comparison.py", "Model Comparison", ":material/leaderboard:",
          "Out-of-sample metrics for every model, the ensemble and baselines, and version-to-version "
          "comparison."),
        P("app_pages/backtesting_lab.py", "Backtesting Lab", ":material/history:",
          "Rolling-origin backtests across several historical seasons."),
        P("app_pages/performance_monitoring.py", "Performance Monitoring", ":material/monitoring:",
          "Accuracy, log loss, calibration and score error of live and historical out-of-sample predictions "
          "versus Elo and earlier versions."),
    ],
    "Performance Lab": [
        P("app_pages/performance_record.py", "Performance Record", ":material/workspace_premium:",
          "The public track record of the active model in each market."),
        P("app_pages/track_record.py", "Track Record (all)", ":material/fact_check:",
          "One record for everything: NBA, every other league, the soccer goals screener and the market check, "
          "with calibration and a weekly trend."),
        P("app_pages/performance_ledger.py", "Performance Ledger", ":material/receipt_long:",
          "Records, units, ROI and closing-line value per market, daily / weekly / monthly / all-time, from "
          "one ledger of settled selections at decision-time prices."),
        P("app_pages/intelligence.py", "Performance Intelligence", ":material/insights:",
          "Settled performance by market and model version with filters, sample sizes, calibration, forecast error "
          "and version history."),
        P("app_pages/live_performance.py", "Live Performance", ":material/monitoring:",
          "Settled outcomes per market and model version: accuracy, Brier, log loss, calibration buckets, "
          "forecast error, and units / ROI / CLV at verified prices only."),
        P("app_pages/roi_clv.py", "ROI & CLV", ":material/savings:",
          "Closing-line value of saved predictions and a simulated moneyline record (flat or fractional Kelly "
          "stakes): profit, ROI, drawdown and bankroll curve. Simulation only."),
    ],
    "Data Centre": [
        P("app_pages/data_center.py", "Data Center", ":material/database:",
          "Import CSVs or download seasons, review validation issues, rebuild features and manage the database."),
        P("app_pages/data_collection.py", "Data Collection Monitor", ":material/fact_check:",
          "Evidence coverage: decision-time and closing odds per prediction, readiness, source health and runs."),
        P("app_pages/mapping_review.py", "Mapping Review", ":material/rule:",
          "Unmatched or ambiguous provider events and user-confirmed manual mappings."),
    ],
    "Admin": [
        P("app_pages/workspace.py", "System Status", ":material/settings:",
          "App version, cloud data sync, system health and private research notes."),
    ],
}

MAIN_PAGES = len(PERSONAL_NAV["Main"])

# server side: a role's navigation holds only the pages it may open (Streamlit serves nothing else), and
# require_page below re-checks the chosen page before it runs
page = st.navigation(PERSONAL_NAV if ROLE == access.PERSONAL else PRO_NAV, position="sidebar",
                     expanded=MAIN_PAGES if ROLE == access.PERSONAL else True)
access.require_page(page)
if _link := st.session_state.pop(LINK, ""):   # opened with a link to a page, then signed in: go there if the menu has it
    _menu = [p for pages in PERSONAL_NAV.values() for p in pages] if ROLE == access.PERSONAL else PRO_NAV
    if _named := next((p for p in _menu if p.url_path == _link != page.url_path), None):
        st.switch_page(_named)
if _go := st.session_state.pop("edge_search_go", ""):   # typed in the sidebar search box
    st.session_state["search_q"] = _go
    st.session_state["edge_search_close"] = True   # on a phone the Search page closes the menu drawer
    st.switch_page("app_pages/search.py", query_params={"q": _go})

if page.url_path != "mixed_slip":
    st.session_state.pop("mix_on_top", None)   # My Slips shows a new slip first only until the user leaves the page

with st.sidebar:
    st.caption("Probabilities are estimates, not guarantees. Informational only - not betting advice.")

from nba_edge import acc_quality, accumulator, mixed_slip, slip_live, sportybet_names
from nba_edge.leagues import playable
from nba_edge.ui import cards, fresh, ghana, glass, palette, spotlight, theme, tour
from nba_edge.ui import slip as picked
from nba_edge.ui import terminal_view as view

# Streamlit Cloud pulls new commits without restarting the Python process, so modules that were already
# imported keep their old code. Reload the presentation modules whenever their file changed on disk.
theme = fresh.reloaded(theme)
fresh.reloaded(spotlight)
fresh.reloaded(cards)
fresh.reloaded(ghana)
fresh.reloaded(glass)
fresh.reloaded(palette)   # chart colours: pages read them by name, so a kept old copy would miss new ones
fresh.reloaded(sportybet_names)
for _rules in (playable, accumulator, mixed_slip, slip_live, acc_quality, picked, view):   # each after the ones it imports
    fresh.reloaded(_rules)
if access.signed_in_role() == access.PERSONAL:   # also while previewing Pro, so that the legs are still there afterwards
    picked.keep()
theme.apply(page, theme.MOBILE_TABS if ROLE == access.PERSONAL else theme.PRO_TABS,
            {picked.BUILDER: len(picked.waiting())})
if ROLE == access.PERSONAL:
    picked.booking_bar(page)   # "3 picks · Get a booking code", as soon as something is picked
tour = fresh.reloaded(tour)
tour.offer(ROLE == access.PERSONAL)   # first-visit walkthrough of the main pages, and "Take the tour" in the menu
if ROLE == access.PERSONAL:   # small section label above the title ("NBA Centre", "Value Scanner", ...)
    SECTION = next((sec for sec, pages in PERSONAL_NAV.items() for p in pages if p.url_path == page.url_path), "")
else:
    SECTION = "NBA EDGE Pro"
theme.page_kicker(SECTION if SECTION not in (page.title, "Main") else "")
st.title(page.title, icon=page.icon)
page.run()
