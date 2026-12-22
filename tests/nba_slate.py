"""An invented evening for tests of the pages: an NBA game to come and one that is over, with odds, model numbers,
spreads, totals, an injury report and a pre-game update, and an ice hockey game. Only the teams are real."""

import json
from datetime import UTC, datetime, time, timedelta
from zoneinfo import ZoneInfo

from nba_edge.db import get_connection
from nba_edge.markets.ingest import ingest
from nba_edge.markets.providers.base import ProviderEvent, RawQuote
from tests.test_market_evidence import BOS, LAL, MIA, NYK, Book, _final, _fixture, _iso

ET = ZoneInfo("America/New_York")
NEXT, OVER = "0022600901", "0022600902"


class Prices(Book):
    """Winner, spread and total of one game at one bookmaker."""

    def fetch(self):
        rows = [("moneyline", "home", self.home, None), ("moneyline", "away", self.away, None),
                ("spread", "home", "1.91", -5.5), ("spread", "away", "1.91", 5.5),
                ("total", "over", "1.91", 221.5), ("total", "under", "1.91", 221.5)]
        return [ProviderEvent(provider="fixed", external_event_id=f"{self.gid}-{self.book}", bookmaker=self.book,
                              captured_at_utc=_iso(self.cap), raw_payload={"h": self.home, "a": self.away},
                              game_id=self.gid, home_team_id=self.h, away_team_id=self.a,
                              quotes=[RawQuote(m, "2way", side, side, odds, line) for m, side, odds, line in rows])]


def _insert(conn, table, **row):
    return conn.execute(f"INSERT INTO {table}({','.join(row)}) VALUES ({','.join('?' * len(row))})",
                        tuple(row.values())).lastrowid


def fill(db) -> dict:
    """Los Angeles Lakers at Boston tonight, Miami's 101-95 win in New York yesterday, and Toronto at Boston (NHL)."""
    now = datetime.now(ET)
    midnight = datetime.combine(now.date() + timedelta(days=1), time(0), ET)
    tip, before = (now + (midnight - now) / 2).astimezone(UTC), (now - timedelta(hours=1)).astimezone(UTC)
    last = datetime.combine(now.date() - timedelta(days=1), time(20), ET).astimezone(UTC)
    for gid, home, away, start, p, pts in ((NEXT, BOS, LAL, tip, .62, (113.4, 108.2)),
                                           (OVER, NYK, MIA, last, .40, (104.1, 107.3))):
        _fixture(db, gid, home, away, tip=start)
        seen = min(before, start - timedelta(hours=2))
        for book, h, a in (("A", "1.90", "1.90"), ("B", "1.91", "1.91"), ("C", "1.92", "1.92"), ("D", "1.75", "2.15")):
            ingest(Prices(gid, home, away, seen - timedelta(minutes=20), h, a, book), db)
        names = {BOS: "BOS", LAL: "LAL", NYK: "NYK", MIA: "MIA"}
        base = {"game_id": gid, "created_at": _iso(seen), "tipoff_utc": _iso(start),
                "game_date": start.astimezone(ET).date().isoformat(), "home_team_id": home, "away_team_id": away,
                "home_team": names[home], "away_team": names[away], "model_version": "v_test"}
        with get_connection(db) as c:
            pid = _insert(c, "predictions", **base, model_kind="production", home_win_prob=p, away_win_prob=1 - p,
                          pred_home_pts=pts[0], pred_away_pts=pts[1], pred_total=sum(pts), pred_margin=pts[0] - pts[1],
                          total_lo=200, total_hi=242, margin_lo=-9, margin_hi=19, interval_level=.8,
                          elo_home_prob=p - .02, uncertainty="lean", lineup_complete=1, details_json=json.dumps({
                              "lineup": {"out": {"home": [], "away": ["Old Absence"]}}}))
            _insert(c, "market_predictions", **base, method_version="mp-1.0", market="spread", pred_value=5.2, sigma=12,
                    selection="away", line=-5.5, model_prob=.56, push_prob=0, bookmaker="A", decimal_odds=1.91,
                    other_odds=1.91, tier="HIGH")
            _insert(c, "market_predictions", **base, method_version="mp-1.0", market="total", pred_value=218, sigma=18,
                    selection="under", line=221.5, model_prob=.57, push_prob=0, bookmaker="A", decimal_odds=1.91,
                    other_odds=1.91, tier="MODERATE")
            if gid == NEXT:
                _insert(c, "pregame_updates", prediction_id=pid, game_id=gid, created_at=_iso(before),
                        model_version="v_test", tipoff_utc=_iso(start), home_win_prob=.47, pred_home_pts=108,
                        pred_away_pts=109, pred_total=217, pred_margin=-1, lineup_complete=1,
                        out_json=json.dumps({"home": ["New Absence"], "away": []}))
                for book, h, a in (("pinnacle", 1.92, 1.98), ("sportybet", 1.80, 2.20)):
                    _insert(c, "sharp_quotes", game_id=gid, bookmaker=book, market="moneyline", line_key="",
                            first_odds=h, second_odds=a, quoted_at_utc=_iso(before), tipoff_utc=_iso(start),
                            fetched_at_utc=_iso(before))
                for team in ("BOS", "LAL"):
                    _insert(c, "injury_report_entries", report_ts_et=f"{before.astimezone(ET):%Y-%m-%dT%H:%M}",
                            game_date=base["game_date"], matchup="LAL@BOS", team=team, status="out",
                            player_name=f"Player, {'Home' if team == 'BOS' else 'Away'}")
    _final(db, OVER, NYK, MIA, 95, 101, tip=last)
    hockey = {"league": "nhl", "game_id": "n1", "game_date": now.date().isoformat(), "tipoff_utc": _iso(tip),
              "home_id": "1", "home_name": "Boston Bruins", "home_abbr": "BOS", "away_id": "2",
              "away_name": "Toronto Maple Leafs", "away_abbr": "TOR", "ml_home": 1.8, "ml_away": 2.05, "total_line": 6.5}
    with get_connection(db) as c:
        _insert(c, "league_games", **hockey, season=2027, status="scheduled", updated_at=_iso(before))
        _insert(c, "league_predictions", **hockey, created_at=_iso(before), model_version="nhl_v1", home_win_prob=.58,
                pred_home_pts=3.4, pred_away_pts=2.7)
    made = min(before, tip - timedelta(hours=2))                          # when the coming game was predicted and priced
    return {"tip": tip, "last": last, "day": now.date(), "made": made, "priced": made - timedelta(minutes=20)}
