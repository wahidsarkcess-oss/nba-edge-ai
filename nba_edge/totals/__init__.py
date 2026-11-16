"""Total Points module - separate from the game-winner engine.

Predicts the combined game total and the home margin directly, and derives home / away points
consistently from them (home = (T + M) / 2, away = (T - M) / 2). It only READS the application database
(read-only SQLite connection) and writes research outputs to ``artifacts/totals_models/`` with its own
registry. The winner models, their registry, saved predictions and market assessments are never touched.

Submodules
    config      paths and settings
    data        read-only loading and exclusion of incomplete / inconsistent games
    features    leak-free totals-specific features (league scoring environment, pace x ratings, shot mix, OT)
    baselines   non-fitted reference predictions
    model       total + margin regression model
    evaluation  error metrics
    training    chronological train / validation / test protocol
    registry    versioned research outputs
    cli         ``python -m nba_edge.totals.cli``
"""
