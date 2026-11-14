"""Module 5 - chronological splits (never random)."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class SeasonSplit:
    train_seasons: tuple[str, ...]
    validation_season: str
    test_season: str

    def masks(self, m: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
        return (m["season"].isin(self.train_seasons), m["season"] == self.validation_season,
                m["season"] == self.test_season)

    def to_dict(self) -> dict:
        return {"train_seasons": list(self.train_seasons), "validation_season": self.validation_season,
                "test_season": self.test_season}


def chronological_split(all_seasons: list[str], complete_seasons: list[str],
                        test_season: str | None = None, validation_season: str | None = None) -> SeasonSplit:
    """Train = every season before validation; validation and test are complete seasons.

    Default: test = most recent complete season, validation = the complete season before it.
    """
    complete = sorted(complete_seasons)
    if len(complete) < 2:
        raise ValueError("Need at least two complete seasons for validation and test.")
    test = test_season or complete[-1]
    if test not in complete:
        raise ValueError(f"Test season {test} is not a complete season.")
    if validation_season is None:
        earlier = [s for s in complete if s < test]
        if not earlier:
            raise ValueError(f"No complete season before test season {test}.")
        validation_season = earlier[-1]
    if validation_season not in complete or validation_season >= test:
        raise ValueError("Validation season must be a complete season earlier than the test season.")
    train = tuple(s for s in sorted(all_seasons) if s < validation_season)
    if not train:
        raise ValueError(f"No seasons available for training before {validation_season}.")
    return SeasonSplit(train, validation_season, test)


def rolling_origin_folds(all_seasons: list[str], complete_seasons: list[str], min_train_seasons: int = 2,
                         max_folds: int | None = None) -> list[SeasonSplit]:
    """Expanding-window folds: for each test season T, validate on the season before T, train on all
    earlier seasons. Most recent folds are kept when ``max_folds`` is set."""
    complete = sorted(complete_seasons)
    folds = []
    for i, test in enumerate(complete):
        if i == 0:
            continue
        val = complete[i - 1]
        train = tuple(s for s in sorted(all_seasons) if s < val)
        if len(train) >= min_train_seasons:
            folds.append(SeasonSplit(train, val, test))
    return folds[-max_folds:] if max_folds else folds


def assert_chronological(m: pd.DataFrame, split: SeasonSplit) -> None:
    """Raise if any training game is not strictly before validation, or validation before test."""
    tr, va, te = split.masks(m)
    if tr.any() and va.any() and m.loc[tr, "game_date"].max() >= m.loc[va, "game_date"].min():
        raise AssertionError("Training data overlaps validation period")
    if va.any() and te.any() and m.loc[va, "game_date"].max() >= m.loc[te, "game_date"].min():
        raise AssertionError("Validation data overlaps test period")
