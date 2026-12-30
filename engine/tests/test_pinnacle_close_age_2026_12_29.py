"""Pinnacle closes used for closing-line value must be within 6 hours of the start (2026-12-29). No network, 0 credits."""
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _db(path: Path, odds_rows=(), ref_rows=()):
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE ref (ts TEXT, sport TEXT, home TEXT, away TEXT, start TEXT, book TEXT, spread_home REAL, "
                "spread_odds TEXT, spread_other_odds TEXT, total REAL, over_odds TEXT, under_odds TEXT, ml_home TEXT, "
                "ml_away TEXT, PRIMARY KEY (ts, sport, home, away, book))")
    con.execute("CREATE TABLE odds_api (ts TEXT, sport TEXT, event_id TEXT, start TEXT, home TEXT, away TEXT, book TEXT, "
                "spread_home REAL, spread_odds TEXT, spread_other_odds TEXT, total REAL, over_odds TEXT, under_odds TEXT, "
                "ml_home TEXT, ml_away TEXT, PRIMARY KEY (ts, sport, event_id, book))")
    for r in odds_rows:
        con.execute("INSERT INTO odds_api VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", r)
    for r in ref_rows:
        con.execute("INSERT INTO ref VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", r)
    con.commit()
    con.close()


def _ref(ts, home, away, start, spread=-4.0):
    return (ts, "ncaab", home, away, start, "Pinnacle", spread, "-110", "-110", 145.0, "-110", "-110", "-160", "+140")


def _oa(ts, start="2026-12-30T03:00:00Z"):
    return (ts, "nba", "e1", start, "Home Team", "Away Team", "Pinnacle", -3.0, "-110", "-110", 220.5, "-110", "-110", "-150", "+130")


def test_close_window_matches_pinnacle_anchor():
    from betting_model import odds_api_tracking as oat, pinnacle_anchor as pa
    assert oat.PINNACLE_CLOSE_MAX_HOURS == pa.CLOSE_MAX_HOURS == 6.0


def test_morning_free_feed_quote_is_not_a_close(tmp_path):
    from betting_model import odds_api_tracking as oat
    db = tmp_path / "s.sqlite"
    # Dec 15 style: only quote is a morning price about 13 hours before tip -> not a close
    # A second game quoted 2 hours before tip -> kept
    _db(db, [], [
        _ref("2026-12-15T10:47:19Z", "Duquesne Dukes", "Delaware Blue Hens", "2026-12-16T00:00:00Z"),
        _ref("2026-12-20T19:00:00Z", "Late Home", "Late Away", "2026-12-20T21:00:00Z"),
    ])
    got = {g["home"]: g for g in oat.games(db)}
    assert "Duquesne Dukes" not in got
    assert got["Late Home"]["pinnacle_close"]["source"] == "free_pinnacle_feed"
    assert got["Late Home"]["pinnacle_close"]["minutes_before_start"] == 120


def test_six_hour_boundary_and_stale_odds_api_close(tmp_path):
    from betting_model import odds_api_tracking as oat
    db = tmp_path / "s.sqlite"
    # exactly 6 hours before: kept; 6 hours 1 minute before: dropped
    _db(db, [], [
        _ref("2026-12-20T15:00:00Z", "Edge Home", "Edge Away", "2026-12-20T21:00:00Z"),
        _ref("2026-12-20T14:59:00Z", "Over Home", "Over Away", "2026-12-20T21:00:00Z"),
    ])
    got = {g["home"] for g in oat.games(db)}
    assert "Edge Home" in got and "Over Home" not in got

    db2 = tmp_path / "s2.sqlite"
    # Odds API quote 8 hours before start, no free-feed backup -> not a close
    _db(db2, [_oa("2026-12-29T19:00:00Z")], [])
    assert [g for g in oat.games(db2) if "pinnacle_close" in g] == []

    db3 = tmp_path / "s3.sqlite"
    # Odds API quote 8 hours before, free-feed quote 20 minutes before -> free-feed close kept
    _db(db3, [_oa("2026-12-29T19:00:00Z")],
        [("2026-12-30T02:40:00Z", "nba", "Home Team", "Away Team", "2026-12-30T03:00:00Z", "Pinnacle", -4.0,
          "-110", "-110", 221.0, "-110", "-110", "-160", "+140")])
    g = [x for x in oat.games(db3) if x.get("pinnacle_close")]
    assert len(g) == 1 and g[0]["pinnacle_close"]["source"] == "free_pinnacle_feed"
