"""NBA EDGE AI - core package.

Subpackages:
    db          SQLite schema and connection management
    ingestion   Historical CSV import and NBA Stats API download
    validation  Row/game-level data validation and duplicate detection
    features    Leak-free feature engineering on team game logs
    ml          Statistical intelligence & machine-learning engine (Phase 2)
    models      Reserved
    utils       Shared helpers (logging)
"""

__version__ = "0.3.0"
