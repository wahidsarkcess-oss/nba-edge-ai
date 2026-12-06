"""Odds providers. Register new sources in PROVIDERS once their response has been verified."""

from nba_edge.markets.providers.base import OddsProvider, ProviderError, ProviderEvent, ProviderInfo, RawQuote
from nba_edge.markets.providers.csv_provider import CsvOddsProvider
from nba_edge.markets.providers.espn import EspnOddsProvider
from nba_edge.markets.providers.nba_cdn import NbaCdnOddsProvider

PROVIDERS = {"nba_cdn": NbaCdnOddsProvider, "espn": EspnOddsProvider}
# refreshed together by the daily pipeline: NBA CDN (many bookmakers, moneyline + spread) and ESPN (game totals)
AUTO_PROVIDERS = ("nba_cdn", "espn")

__all__ = ["AUTO_PROVIDERS", "PROVIDERS", "CsvOddsProvider", "EspnOddsProvider", "NbaCdnOddsProvider", "OddsProvider", "ProviderError", "ProviderEvent",
           "ProviderInfo", "RawQuote"]
