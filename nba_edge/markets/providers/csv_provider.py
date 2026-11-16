"""Manual CSV odds import (template: docs/odds_import_template.csv).

One row per quoted selection. Columns:

    bookmaker          required  bookmaker name as you want it stored (e.g. "Example Book")
    market             required  moneyline | spread | total | h1_moneyline | h1_spread | h1_total
    selection          required  home | away (moneyline/spread) or over | under (totals)
    decimal_odds       required  decimal price (> 1)
    line               optional  handicap for the selection (spread: home -4.5 / away 4.5) or total points
    home_team          required  NBA tricode (BOS), full name (Boston Celtics) or NBA team id
    away_team          required  same formats
    game_id            optional  official 10-digit NBA game id; if given it must match the teams
    commence_time_utc  required unless game_id is given; ISO 8601 UTC, e.g. 2026-11-15T00:30:00Z
    captured_at_utc    required  when the odds were observed, ISO 8601 UTC
    event_id           optional  your own event reference (defaults to game_id or teams+time)
    source             optional  where the odds came from (stored in the raw payload)

Rows are grouped into one event per (event, bookmaker, captured_at_utc). Nothing is inferred:
missing selections stay missing and invalid odds are rejected and reported.
"""

from __future__ import annotations

import io

import pandas as pd

from nba_edge.markets.markets import MARKETS
from nba_edge.markets.providers.base import OddsProvider, ProviderError, ProviderEvent, ProviderInfo, RawQuote

REQUIRED = ("bookmaker", "market", "selection", "decimal_odds", "home_team", "away_team", "captured_at_utc")
TEMPLATE_COLUMNS = ("event_id", "game_id", "commence_time_utc", "home_team", "away_team", "bookmaker", "market",
                    "selection", "line", "decimal_odds", "captured_at_utc", "source")


def to_utc_iso(value) -> str | None:
    """Parse a timestamp and return ISO-8601 UTC ('...Z'). Naive timestamps are rejected (ambiguous)."""
    if value is None or (isinstance(value, float) and pd.isna(value)) or str(value).strip() == "":
        return None
    ts = pd.Timestamp(str(value).strip())
    if ts.tzinfo is None:
        raise ValueError(f"timestamp {value!r} has no timezone; use UTC, e.g. 2026-11-15T00:30:00Z")
    return ts.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


class CsvOddsProvider(OddsProvider):
    def __init__(self, data: bytes, source_name: str = "upload.csv", extra_columns: tuple[str, ...] = ()):
        """``extra_columns``: additional provenance columns (e.g. source_url) kept verbatim in each stored row.
        Empty by default, so existing imports produce exactly the same payloads as before."""
        self.data = data
        self.source_name = source_name
        self.extra_columns = tuple(c.strip().lower() for c in extra_columns)
        self.row_errors: list[str] = []
        self.info = ProviderInfo(
            name="manual_csv", description=f"Manual CSV import ({source_name})", requires_credentials=False,
            supported_markets=tuple(MARKETS), documentation="docs/odds_import_template.csv")

    def fetch(self) -> list[ProviderEvent]:
        try:
            df = pd.read_csv(io.BytesIO(self.data), dtype=str, keep_default_na=False)
        except Exception as exc:
            raise ProviderError(f"Could not read CSV: {exc}") from exc
        df.columns = [c.strip().lower() for c in df.columns]
        missing = [c for c in REQUIRED if c not in df.columns]
        if missing:
            raise ProviderError("CSV is missing required column(s): " + ", ".join(missing))
        for c in TEMPLATE_COLUMNS + self.extra_columns:
            if c not in df.columns:
                df[c] = ""
        events: dict[tuple, ProviderEvent] = {}
        for i, r in df.iterrows():
            rown = i + 2  # header is line 1
            market, sel = r["market"].strip().lower(), r["selection"].strip().lower()
            if market not in MARKETS:
                self.row_errors.append(f"line {rown}: unknown market '{r['market']}'")
                continue
            if sel not in MARKETS[market]["selections"]:
                self.row_errors.append(f"line {rown}: selection '{r['selection']}' not valid for {market}")
                continue
            try:
                captured = to_utc_iso(r["captured_at_utc"])
                commence = to_utc_iso(r["commence_time_utc"])
            except ValueError as exc:
                self.row_errors.append(f"line {rown}: {exc}")
                continue
            if not captured:
                self.row_errors.append(f"line {rown}: captured_at_utc is required")
                continue
            gid = r["game_id"].strip() or None
            if gid and gid.isdigit():
                gid = gid.zfill(10)
            if not gid and not commence:
                self.row_errors.append(f"line {rown}: commence_time_utc is required when game_id is empty")
                continue
            line = r["line"].strip()
            try:
                line_val = float(line) if line else None
            except ValueError:
                self.row_errors.append(f"line {rown}: line '{line}' is not a number")
                continue
            ext = r["event_id"].strip() or gid or f"{r['away_team'].strip()}@{r['home_team'].strip()}@{commence}"
            key = (ext, r["bookmaker"].strip(), captured)
            ev = events.get(key)
            if ev is None:
                ev = ProviderEvent(provider=self.info.name, external_event_id=ext, bookmaker=r["bookmaker"].strip(),
                                   captured_at_utc=captured, game_id=gid, home_team=r["home_team"].strip(),
                                   away_team=r["away_team"].strip(), commence_time_utc=commence,
                                   raw_payload={"source_file": self.source_name, "source": r["source"], "rows": []})
                events[key] = ev
            ev.raw_payload["rows"].append({k: r[k] for k in TEMPLATE_COLUMNS + self.extra_columns})
            ev.quotes.append(RawQuote(market_key=market, market_name=r["market"].strip(), selection=sel,
                                      provider_selection=r["selection"].strip(), decimal_odds=r["decimal_odds"],
                                      line=line_val))
        return list(events.values())
