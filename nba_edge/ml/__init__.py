"""NBA EDGE AI - Statistical Intelligence & Machine Learning engine (Phase 2).

Pipeline
--------
audit      -> is the database fit for training?
elo        -> sequential pre-game Elo ratings (baseline + feature)
pregame    -> leak-free team pre-game features (rolling 3/5/10/15, season-to-date)
matchups   -> one row per game: home features, away features, diffs, targets
splits     -> chronological train / validation / test and rolling-origin folds
models     -> LR / RF / ExtraTrees / XGBoost classifiers and regressors
ensemble   -> validation-weighted probability ensemble
evaluation -> metrics, calibration and baselines
training   -> end-to-end training run
registry   -> versioned model artifacts in artifacts/models/
backtest   -> rolling-origin backtesting
predict    -> ensemble prediction for a requested matchup
"""
