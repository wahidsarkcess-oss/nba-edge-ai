"""Odds providers. Register new sources in PROVIDERS once their response has been verified."""

from nba_edge.markets.providers.base import OddsProvider, ProviderError, ProviderEvent, ProviderInfo, RawQuote
from nba_edge.markets.providers.csv_provider import CsvOddsProvider
from nba_edge.markets.providers.nba_cdn import NbaCdnOddsProvider

PROVIDERS = {"nba_cdn": NbaCdnOddsProvider}

__all__ = ["PROVIDERS", "CsvOddsProvider", "NbaCdnOddsProvider", "OddsProvider", "ProviderError", "ProviderEvent",
           "ProviderInfo", "RawQuote"]
