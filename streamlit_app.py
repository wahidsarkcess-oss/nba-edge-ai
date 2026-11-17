"""NBA EDGE AI - Streamlit entry point.

    streamlit run streamlit_app.py
"""

import streamlit as st

from nba_edge import __version__
from nba_edge.config import view_only
from nba_edge.db import schema_status

st.set_page_config(page_title="NBA EDGE AI", page_icon=":material/sports_basketball:", layout="wide")

# The app never creates or migrates the database at start-up (writers - the pipeline, imports, the tracker - apply
# the schema themselves; first-time setup is `python -m nba_edge.db init`). This check is read-only.
_db = schema_status()
if not _db["initialised"]:
    st.error(f"The database at `{_db['path']}` is not set up yet. Run `python -m nba_edge.db init` once (or run the "
             "daily pipeline), then reload this page.", icon=":material/database:")
    st.stop()
if not _db["current"]:
    st.warning(f"The database schema (version {_db['schema_version']}) is older than this app expects "
               f"({_db['expected_version']}). Run `python -m nba_edge.db init` to apply the update.",
               icon=":material/update:")
if view_only():
    st.info("View-only mode: the database is opened read-only and every action is disabled.",
            icon=":material/visibility:")


def P(path, title, icon, help, **kw):
    return st.Page(path, title=title, icon=icon, help=help, **kw)


page = st.navigation(
    {
        "Today": [
            P("app_pages/dashboard.py", "Overview", ":material/space_dashboard:",
              "League standings, team form and season trends from your imported games, plus model status.",
              default=True),
            P("app_pages/daily_games.py", "Daily Games", ":material/event:",
              "Official NBA fixtures by date with tipoff times and live status; predict scheduled games and save "
              "them to the tracker."),
            P("app_pages/data_collection.py", "Data Collection Monitor", ":material/fact_check:",
              "Evidence coverage: decision-time and closing odds per prediction, readiness, source health and runs."),
            P("app_pages/ensemble_predictions.py", "Predictions", ":material/online_prediction:",
              "Win probabilities, projected scores with intervals and lineup information for any matchup, plus the "
              "out-of-sample record."),
        ],
        "Analytics": [
            P("app_pages/statistical_intelligence.py", "Statistical Intelligence", ":material/query_stats:",
              "Data-quality audit, league history, Elo ratings and pre-game feature relationships."),
            P("app_pages/players.py", "Player Intelligence", ":material/person_search:",
              "Player statistics, recent form, usage, expected rotations and player availability tracking."),
            P("app_pages/team_analytics.py", "Team Analytics", ":material/groups:",
              "One team in depth: form, efficiency, Elo history, home/away splits and lineup availability."),
            P("app_pages/feature_lab.py", "Feature Lab", ":material/science:",
              "Phase 1 pre-game features, their definitions and how each relates to winning."),
        ],
        "Markets": [
            P("app_pages/market_evidence.py", "Market Evidence", ":material/verified:",
              "Evidence lifecycle, eligibility, progress to 200 comparisons and model-vs-bookmaker scoring on "
              "identical games. Read-only; not betting advice."),
            P("app_pages/markets_dashboard.py", "Market Dashboard", ":material/storefront:",
              "Read-only odds: provider status, freshness, refresh / CSV import and today's fixtures with odds."),
            P("app_pages/odds_explorer.py", "Odds Explorer", ":material/table_chart:",
              "Odds by game, bookmaker and market with implied and no-vig probabilities and snapshot history."),
            P("app_pages/totals_explorer.py", "NBA Totals Explorer", ":material/scoreboard:",
              "Stored Over/Under (total points) markets by game, bookmaker and exact line, with best prices per "
              "line, movement and freshness. Read-only; not betting advice."),
            P("app_pages/model_vs_market.py", "Model vs Market", ":material/compare_arrows:",
              "Saved model home-win probabilities beside bookmaker moneyline probabilities. Informational only."),
            P("app_pages/model_vs_market_totals.py", "Model vs Market Totals", ":material/difference:",
              "Stored projected game totals against decision-time bookmaker totals lines, by bookmaker and exact "
              "line, with historical accuracy. Analytical only; not betting advice."),
            P("app_pages/prediction_confidence.py", "Prediction Confidence", ":material/fact_check:",
              "How much measured evidence supports each stored projection: exact-version evaluation, data "
              "freshness, prospective record and stored market evidence. Not a probability or betting advice."),
            P("app_pages/market_intelligence.py", "Market Intelligence", ":material/insights:",
              "Time-aligned odds availability, model-market disagreements and today's games with prices."),
            P("app_pages/ev_explorer.py", "Expected Value Explorer", ":material/calculate:",
              "Expected value arithmetic for one saved prediction, bookmaker and timestamp. Illustrative only."),
            P("app_pages/market_movement.py", "Market Movement", ":material/show_chart:",
              "Per-bookmaker price movement: earliest captured, decision-time, latest pregame and closing prices."),
            P("app_pages/market_backtesting.py", "Market Backtesting", ":material/history_edu:",
              "Model versus market on time-aligned historical predictions with verified results."),
            P("app_pages/mapping_review.py", "Mapping Review", ":material/rule:",
              "Unmatched or ambiguous provider events and user-confirmed manual mappings."),
        ],
        "Models": [
            P("app_pages/model_training.py", "Model Training Center", ":material/model_training:",
              "Tune hyper-parameters, train research or production models and manage / roll back versions."),
            P("app_pages/model_comparison.py", "Model Comparison", ":material/leaderboard:",
              "Out-of-sample metrics for every model, the ensemble and baselines, and version-to-version "
              "comparison."),
            P("app_pages/backtesting_lab.py", "Backtesting Lab", ":material/history:",
              "Rolling-origin backtests across several historical seasons."),
            P("app_pages/prediction_tracker.py", "Prediction Tracker", ":material/receipt_long:",
              "Permanent history of every prediction with outcomes once games finish."),
            P("app_pages/performance_monitoring.py", "Performance Monitoring", ":material/monitoring:",
              "Accuracy, log loss, calibration and score error of live and historical out-of-sample predictions "
              "versus Elo and earlier versions."),
            P("app_pages/data_center.py", "Data Center", ":material/database:",
              "Import CSVs or download seasons, review validation issues, rebuild features and manage the database."),
        ],
    },
    position="top",
)

with st.sidebar:
    st.markdown("### :material/sports_basketball: NBA EDGE AI")
    st.caption(f"Phase 3 · v{__version__}")
    st.caption("All statistics come from data you import. Model probabilities are estimates evaluated on held-out "
               "seasons, not guarantees.")

st.title(page.title, icon=page.icon)
page.run()
