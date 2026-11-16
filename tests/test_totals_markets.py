"""Phase E1: provider-independent totals market reader. Temporary databases and SYNTHETIC payloads only: the
bookmakers are fictional ("Test Book A/B") and are allowlisted for these tests only."""

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from nba_edge.db import get_connection
from nba_edge.totals import market_config as mc
from nba_edge.totals import markets as M

def K(name):
    """Bookmaker identity key of a synthetic snapshot stored by this module's helpers."""
    return f"synthetic:-:{name}"


TIP = datetime(2031, 3, 1, 0, 30, tzinfo=UTC)
GAME = "0099900001"
_REFRESH = {"n": 0}


def _iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


@pytest.fixture(autouse=True)
def synthetic_allowlist(monkeypatch):
    books = {"Test Book A": ("test book a",), "Test Book B": ("test book b",)}
    monkeypatch.setattr(mc, "BOOKMAKERS", books)
    monkeypatch.setattr(mc, "_ALIAS", {a: c for c, al in books.items() for a in (c.lower(), *al)})
    monkeypatch.setattr(mc, "REFERENCE_ORDER", ("Test Book B", "Test Book A"))


@pytest.fixture
def mdb(db_path):
    with get_connection(db_path) as conn:
        conn.execute("""INSERT INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id, away_team_id,
                        home_team, away_team, status, updated_at) VALUES (?, '2030-31', '2031-02-28', ?, 1, 2,
                        'HHH', 'AAA', 'scheduled', ?)""", (GAME, _iso(TIP), _iso(TIP)))
    return db_path


def _snap(db, captured, quotes, book="Test Book A", observed=(), pre_tipoff=None, game=GAME, captured_raw=None):
    """Insert one synthetic snapshot: quotes = [(selection, line, decimal_odds), ...]."""
    cap = captured_raw or _iso(captured)
    pre = pre_tipoff if pre_tipoff is not None else (int(captured < TIP) if captured else None)
    with get_connection(db) as conn:
        _REFRESH["n"] += 1
        rid = conn.execute("INSERT INTO odds_refresh_log(provider, started_at_utc, status) VALUES "
                           "('synthetic', ?, 'success')", (cap,)).lastrowid
        sid = conn.execute("""INSERT INTO odds_snapshots(refresh_id, provider, bookmaker, external_event_id, game_id,
                              captured_at_utc, commence_time_utc, pre_tipoff, raw_payload, payload_hash, import_status,
                              created_at_utc) VALUES (?, 'synthetic', ?, ?, ?, ?, ?, ?, '{}', ?, 'mapped', ?)""",
                           (rid, book, game, game, cap, _iso(TIP), pre, f"h{_REFRESH['n']}", cap)).lastrowid
        for sel, line, odds in quotes:
            conn.execute("""INSERT INTO market_quotes(snapshot_id, game_id, bookmaker, market_key, market_name,
                            selection, line, decimal_odds, implied_probability, captured_at_utc, source_event_id)
                            VALUES (?,?,?, 'total','totals',?,?,?,?,?,?)""",
                         (sid, game, book, sel, line, odds, 1 / odds, cap, game))
        conn.execute("INSERT INTO odds_observations(snapshot_id, refresh_id, observed_at_utc, kind) "
                     "VALUES (?,?,?, 'first_capture')", (sid, rid, cap))
        for t in observed:
            r2 = conn.execute("INSERT INTO odds_refresh_log(provider, started_at_utc, status) VALUES "
                              "('synthetic', ?, 'success')", (_iso(t),)).lastrowid
            conn.execute("INSERT INTO odds_observations(snapshot_id, refresh_id, observed_at_utc, kind) "
                         "VALUES (?,?,?, 'reconfirmed')", (sid, r2, _iso(t)))
    return sid


def _pair(line=221.5, over=1.91, under=1.91):
    return [("over", line, over), ("under", line, under)]


def _rejected(db, now=None):
    r = M.load_total_snapshots(GAME, db, now=now or TIP - timedelta(hours=1))
    return {x["snapshot_id"]: x["reason"] for x in r["rejected"]}, r


# ---------------------------------------------------------------- validation

def test_valid_pair_and_no_vig(mdb):
    sid = _snap(mdb, TIP - timedelta(hours=3), _pair(221.5, 1.95, 1.87))
    rej, r = _rejected(mdb)
    assert not rej
    s = r["valid"][K("Test Book A")][0]
    assert s["snapshot_id"] == sid and s["line"] == 221.5 and s["provider"] == "synthetic"
    io, iu = 1 / 1.95, 1 / 1.87
    assert s["overround"] == pytest.approx(io + iu)
    assert s["no_vig_over"] == pytest.approx(io / (io + iu)) and s["no_vig_over"] + s["no_vig_under"] == pytest.approx(1)
    nv = M.no_vig_total(1.95, 1.87, 221.5)
    assert nv["no_vig_under"] == pytest.approx(iu / (io + iu))


@pytest.mark.parametrize("quotes,reason", [
    ([("over", 221.5, 1.91)], "incomplete over/under pair"),
    ([("under", 221.5, 1.91)], "incomplete over/under pair"),
    ([("over", 221.5, 1.91), ("under", 222.5, 1.91)], "mismatched lines"),
    ([("over", None, 1.91), ("under", None, 1.91)], "line missing"),
    (_pair(321.5), "implausible line"),
    (_pair(221.3), "implausible line"),
    (_pair(221.5, 25.0, 1.02), "invalid price"),
    (_pair(221.5, 2.6, 2.6), "implausible overround"),          # implied sum 0.77 < 1: not a genuine margin
    (_pair(221.5, 1.5, 1.5), "implausible overround"),          # implied sum 1.33: far beyond a real margin
    ([("over", 220.5, 1.9), ("under", 220.5, 1.9), ("over", 221.5, 2.0), ("under", 221.5, 1.8)],
     "ambiguous: multiple total lines"),
])
def test_invalid_markets_are_rejected(mdb, quotes, reason):
    sid = _snap(mdb, TIP - timedelta(hours=3), quotes)
    rej, r = _rejected(mdb)
    assert rej == {sid: reason} and not r["valid"]


def test_unknown_bookmaker_is_rejected(mdb):
    sid = _snap(mdb, TIP - timedelta(hours=3), _pair(), book="Unlisted Book")
    assert _rejected(mdb)[0] == {sid: "unverified bookmaker"}


def test_country_suffix_and_aliases_resolve():
    assert mc.canonical_bookmaker("Test Book A (US)") == "Test Book A"
    assert mc.canonical_bookmaker("TEST BOOK B") == "Test Book B"
    assert mc.canonical_bookmaker("Test Book C") is None and mc.canonical_bookmaker(None) is None


def test_odds_captured_after_tipoff_are_rejected(mdb):
    late = _snap(mdb, TIP + timedelta(minutes=5), _pair())
    flag_wrong = _snap(mdb, TIP + timedelta(minutes=10), _pair(), pre_tipoff=1)   # stored flag disagrees: recomputed
    flag_zero = _snap(mdb, TIP - timedelta(hours=1), _pair(), pre_tipoff=0)
    rej, _ = _rejected(mdb, now=TIP + timedelta(hours=3))
    assert rej == {late: "captured at or after tipoff", flag_wrong: "captured at or after tipoff",
                   flag_zero: "captured at or after tipoff"}


def test_timestamp_validation(mdb):
    with pytest.raises(M.TimestampError, match="no timezone"):
        M.parse_utc("2031-03-01T00:00:00")
    with pytest.raises(M.TimestampError):
        M.parse_utc("not a time")
    assert M.parse_utc("2031-03-01T02:30:00+02:00") == pd.Timestamp("2031-03-01T00:30:00Z")
    naive = _snap(mdb, None, _pair(), captured_raw="2031-02-28T20:00:00", pre_tipoff=1)
    future = _snap(mdb, TIP - timedelta(minutes=30), _pair())
    rej, _ = _rejected(mdb, now=TIP - timedelta(hours=2))            # 'now' is before that capture -> future stamp
    assert rej[naive].startswith("invalid timestamp") and rej[future] == "timestamp in the future"
    with pytest.raises(M.TimestampError):
        M.select_total_lines(GAME, "2031-02-28T20:00:00", mdb)        # naive prediction time refused


def test_observation_earlier_than_capture_is_rejected(mdb):
    sid = _snap(mdb, TIP - timedelta(hours=2), _pair(), observed=[TIP - timedelta(hours=3)])
    assert _rejected(mdb)[0] == {sid: "observation precedes capture"}


def test_duplicate_observations_do_not_duplicate_candidates(mdb):
    t = TIP - timedelta(hours=2)
    sid = _snap(mdb, TIP - timedelta(hours=3), _pair(), observed=[t, t, t])
    _, r = _rejected(mdb)
    snaps = r["valid"][K("Test Book A")]
    assert len(snaps) == 1 and snaps[0]["observed"] == sorted({_iso(TIP - timedelta(hours=3)), _iso(t)})
    sel = M.select_total_lines(GAME, TIP - timedelta(hours=1, minutes=50), mdb, now=TIP - timedelta(hours=1))
    assert sel["bookmakers"][K("Test Book A")]["decision"]["snapshot_id"] == sid


def test_unknown_tipoff_rejects_everything(mdb):
    with get_connection(mdb) as conn:
        conn.execute("UPDATE fixtures SET tipoff_utc=NULL WHERE game_id=?", (GAME,))
    sid = _snap(mdb, TIP - timedelta(hours=3), _pair())
    assert _rejected(mdb)[0] == {sid: "tipoff unknown"}


# ---------------------------------------------------------------- decision-time and closing selection

def test_decision_and_closing_are_selected_separately(mdb):
    s1 = _snap(mdb, TIP - timedelta(hours=5), _pair(219.5))
    s2 = _snap(mdb, TIP - timedelta(hours=2), _pair(220.5), observed=[TIP - timedelta(minutes=70)])
    s3 = _snap(mdb, TIP - timedelta(minutes=30), _pair(222.5))                     # after the prediction
    created = TIP - timedelta(minutes=60)
    before_tip = M.select_total_lines(GAME, created, mdb, now=TIP - timedelta(minutes=10))
    a = before_tip["bookmakers"][K("Test Book A")]
    assert a["decision"]["snapshot_id"] == s2 and a["decision"]["line"] == 220.5
    assert a["decision"]["observed_at_utc"] == _iso(TIP - timedelta(minutes=70))    # re-confirmation counts
    assert not a["closing"]["available"] and "not started" in a["closing"]["reason"]
    after_tip = M.select_total_lines(GAME, created, mdb, now=TIP + timedelta(hours=3))
    a = after_tip["bookmakers"][K("Test Book A")]
    assert a["decision"]["snapshot_id"] == s2                                        # unchanged by later odds
    assert a["closing"]["snapshot_id"] == s3 and a["closing"]["line"] == 222.5
    assert s1 not in (a["decision"]["snapshot_id"], a["closing"]["snapshot_id"])


def test_odds_after_prediction_time_are_never_decision_odds(mdb):
    _snap(mdb, TIP - timedelta(minutes=30), _pair())
    sel = M.select_total_lines(GAME, TIP - timedelta(hours=1), mdb, now=TIP + timedelta(hours=3))
    d = sel["bookmakers"][K("Test Book A")]["decision"]
    assert not d["available"] and d["reason"] == "Decision-time odds unavailable."


def test_stale_snapshot_is_not_decision_odds_and_late_close_is_not_closing(mdb):
    _snap(mdb, TIP - timedelta(hours=4), _pair())
    sel = M.select_total_lines(GAME, TIP - timedelta(hours=1), mdb, now=TIP + timedelta(hours=3))
    a = sel["bookmakers"][K("Test Book A")]
    assert not a["decision"]["available"] and "stale" in a["decision"]["reason"]
    assert not a["closing"]["available"] and "Closing odds unavailable" in a["closing"]["reason"]


def test_prediction_at_or_after_tipoff_has_no_decision_odds(mdb):
    _snap(mdb, TIP - timedelta(minutes=20), _pair())
    sel = M.select_total_lines(GAME, TIP, mdb, now=TIP + timedelta(hours=1))
    assert sel["bookmakers"][K("Test Book A")]["decision"]["reason"] == "prediction made at or after tipoff"


def test_bookmakers_are_independent_and_reference_order_is_a_tie_break(mdb):
    a = _snap(mdb, TIP - timedelta(minutes=90), _pair(221.5), book="Test Book A")
    b = _snap(mdb, TIP - timedelta(minutes=80), _pair(222.0, 1.95, 1.87), book="Test Book B")
    _snap(mdb, TIP - timedelta(minutes=85), _pair(), book="Unlisted Book")
    sel = M.select_total_lines(GAME, TIP - timedelta(minutes=60), mdb, now=TIP - timedelta(minutes=30))
    assert set(sel["bookmakers"]) == {K("Test Book A"), K("Test Book B")} and len(sel["rejected"]) == 1
    assert sel["bookmakers"][K("Test Book A")]["decision"]["snapshot_id"] == a
    ref = M.reference_line(sel)
    assert ref["bookmaker"] == K("Test Book B") and ref["snapshot_id"] == b and ref["line"] == 222.0
    assert M.reference_line(sel, "closing") is None


def test_reader_never_writes(mdb):
    _snap(mdb, TIP - timedelta(hours=2), _pair())
    before = mdb.read_bytes()
    M.select_total_lines(GAME, TIP - timedelta(hours=1), mdb, now=TIP + timedelta(hours=1))
    M.load_total_snapshots(GAME, mdb, now=TIP)
    assert mdb.read_bytes() == before


def test_other_markets_and_games_are_ignored(mdb):
    with get_connection(mdb) as conn:
        conn.execute("""INSERT INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id, away_team_id,
                        home_team, away_team, status, updated_at) VALUES ('0099900002','2030-31','2031-02-28',?,3,4,
                        'CCC','DDD','scheduled',?)""", (_iso(TIP), _iso(TIP)))
    _snap(mdb, TIP - timedelta(hours=2), _pair(), game="0099900002")
    with get_connection(mdb) as conn:   # a spread quote on our game is not a total
        rid = conn.execute("INSERT INTO odds_refresh_log(provider, started_at_utc, status) VALUES "
                           "('synthetic', ?, 'success')", (_iso(TIP),)).lastrowid
        sid = conn.execute("""INSERT INTO odds_snapshots(refresh_id, provider, bookmaker, external_event_id, game_id,
                              captured_at_utc, pre_tipoff, raw_payload, payload_hash, import_status, created_at_utc)
                              VALUES (?, 'synthetic','Test Book A',?,?,?,1,'{}','spr','mapped',?)""",
                           (rid, GAME, GAME, _iso(TIP - timedelta(hours=2)), _iso(TIP))).lastrowid
        conn.execute("""INSERT INTO market_quotes(snapshot_id, game_id, bookmaker, market_key, market_name, selection,
                        line, decimal_odds, implied_probability, captured_at_utc, source_event_id)
                        VALUES (?,?, 'Test Book A','spread','spread','home',-4.5,1.91,0.5236,?,?)""",
                     (sid, GAME, _iso(TIP - timedelta(hours=2)), GAME))
    r = M.load_total_snapshots(GAME, mdb, now=TIP)
    assert r["valid"] == {} and r["rejected"] == []
