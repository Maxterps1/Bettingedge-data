"""Pinnacle primary/backup closes and the temporary Dec 30-31 2026 Odds API boost (2026-12-29). No network, 0 credits."""
import datetime as dt
import json
import sqlite3
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ci"))
PT = ZoneInfo("America/Los_Angeles")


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


def _oa(ts, spread=-3.0, start="2026-12-30T03:00:00Z"):
    return (ts, "nba", "e1", start, "Home Team", "Away Team", "Pinnacle", spread, "-110", "-110", 220.5, "-110", "-110", "-150", "+130")


def _ref(ts, spread=-4.0, start="2026-12-29T19:00-08:00", home="Home Team", away="Away Team"):
    return (ts, "nba", home, away, start, "Pinnacle", spread, "-110", "-110", 221.0, "-110", "-110", "-160", "+140")


def test_fresh_odds_api_close_stays_primary(tmp_path):
    from betting_model import odds_api_tracking as oat
    db = tmp_path / "s.sqlite"
    # Odds API close 30 min before start; free feed 10 min before: Odds API is close enough, stays primary
    _db(db, [_oa("2026-12-30T02:30:00Z")], [_ref("2026-12-30T02:50:00Z")])
    g = [x for x in oat.games(db) if x["sport"] == "nba"]
    assert len(g) == 1
    assert g[0]["pinnacle_close"]["source"] == "odds_api"
    assert g[0]["pinnacle_close"]["spread_home"] == -3.0


def test_stale_odds_api_close_uses_later_free_feed(tmp_path):
    from betting_model import odds_api_tracking as oat
    db = tmp_path / "s.sqlite"
    _db(db, [_oa("2026-12-29T18:00:00Z")], [_ref("2026-12-30T02:50:00Z")])
    g = [x for x in oat.games(db) if x["sport"] == "nba"][0]
    assert g["pinnacle_close"]["source"] == "free_pinnacle_feed"
    assert g["pinnacle_close"]["spread_home"] == -4.0
    assert g["odds_api_close_replaced"]["minutes_before_start"] > oat.CLOSE_FRESH_MIN


def test_free_feed_fills_missing_and_drops_post_start_and_unknown_start(tmp_path):
    from betting_model import odds_api_tracking as oat
    db = tmp_path / "s.sqlite"
    rows = [
        _ref("2026-12-30T02:40:00Z", spread=-5.0, home="Other Home", away="Other Away"),
        _ref("2026-12-30T03:20:00Z", spread=-9.0, home="Other Home", away="Other Away"),   # after start: ignored
        ("2026-12-28T02:00:00Z", "nba", "No Start", "Nobody", "", "Pinnacle", -1.0, "-110", "-110", 200.0, "-110", "-110", "-120", "+100"),
    ]
    _db(db, [], rows)
    gs = oat.games(db)
    got = {g["home"]: g for g in gs}
    assert got["Other Home"]["pinnacle_close"]["spread_home"] == -5.0
    assert got["Other Home"]["pinnacle_close"]["source"] == "free_pinnacle_feed"
    assert "No Start" not in got


def test_reversed_home_away_is_flipped(tmp_path):
    from betting_model import odds_api_tracking as oat
    db = tmp_path / "s.sqlite"
    # free feed lists the teams the other way round (neutral site) with spread +4 for its home
    _db(db, [_oa("2026-12-29T18:00:00Z")], [_ref("2026-12-30T02:50:00Z", spread=4.0, home="Away Team", away="Home Team")])
    g = [x for x in oat.games(db) if x["sport"] == "nba"][0]
    assert g["home"] == "Home Team"
    assert g["pinnacle_close"]["source"] == "free_pinnacle_feed"
    assert g["pinnacle_close"]["spread_home"] == -4.0
    assert g["pinnacle_close"]["ml_home"] == "+140"


def test_boost_only_on_dec_30_31_and_slots_once(tmp_path, monkeypatch):
    import odds_api_boost as b
    monkeypatch.setattr(b, "LEDGER", tmp_path / "ledger.json")
    assert b.active_day(dt.datetime(2026, 12, 30, 8, 15, tzinfo=PT)) == "2026-12-30"
    assert b.active_day(dt.datetime(2026, 12, 31, 23, 50, tzinfo=PT)) == "2026-12-31"
    assert b.active_day(dt.datetime(2027, 1, 1, 0, 5, tzinfo=PT)) is None
    assert b.active_day(dt.datetime(2026, 12, 29, 20, 0, tzinfo=PT)) is None
    led = {"boost": {"2026-12-30": {"slots_done": [8 * 60 + 10]}}}
    assert b.due_slot(dt.datetime(2026, 12, 30, 8, 20, tzinfo=PT), led) is None
    assert b.due_slot(dt.datetime(2026, 12, 30, 10, 45, tzinfo=PT), led) == 10 * 60 + 40
    assert b.due_slot(dt.datetime(2026, 12, 30, 9, 30, tzinfo=PT), led) is None
    r = b.run(tmp_path, now=dt.datetime(2027, 1, 1, 9, 0, tzinfo=PT))
    assert r["ran"] is False


def test_boost_respects_floor_and_does_not_use_normal_allowance(tmp_path, monkeypatch):
    import odds_api_boost as b
    from betting_model import odds_api
    monkeypatch.setattr(b, "LEDGER", tmp_path / "ledger.json")
    monkeypatch.setattr(b, "sports_starting_soon", lambda now: ["nba"])
    monkeypatch.setattr(odds_api, "configured", lambda: True)
    monkeypatch.setattr(odds_api, "api_key", lambda: "x")
    calls = []

    class R:
        status_code = 200
        headers = {"x-requests-remaining": "41"}

    def getter(*a, **k):
        calls.append(a)
        return R()

    r = b.run(tmp_path, now=dt.datetime(2026, 12, 30, 16, 20, tzinfo=PT), getter=getter)
    assert r["ran"] is False  # 2026-12-29 audit: floor is checked on the free credit check before any paid call
    assert "reserve floor" in r["note"]
    assert len(calls) == 1  # only the free quota check
    assert odds_api.DAILY_CREDIT_CAP == 15
    assert odds_api.RESERVE_FLOOR == 40


def test_normal_budget_unchanged_outside_boost():
    from betting_model import odds_api
    assert odds_api.DAILY_CREDIT_CAP == 15
    assert odds_api.WINDOWS == {"morning": (8 * 60, 11 * 60 + 30), "pre_tip": (15 * 60, 17 * 60 + 30)}
    assert "ncaaf" not in odds_api.SPORTS


def test_slot_stays_due_until_next_slot(monkeypatch):
    import odds_api_boost as b
    # 9:30 PT is 80 min after the 8:10 slot: still due under the until-next-slot rule
    assert b.due_slot(dt.datetime(2026, 12, 30, 9, 30, tzinfo=PT), {}) == 8 * 60 + 10
    assert b.due_slot(dt.datetime(2026, 12, 30, 8, 0, tzinfo=PT), {}) is None
    # Dec 31 evening slots were moved before the 4 PM PT monthly reset
    assert max(b.SLOTS["2026-12-31"]) < 16 * 60


def test_boost_stops_without_free_credit_check_and_after_reset(tmp_path, monkeypatch):
    import odds_api_boost as b
    from betting_model import odds_api
    monkeypatch.setattr(b, "LEDGER", tmp_path / "ledger.json")
    monkeypatch.setattr(b, "sports_starting_soon", lambda now: ["nba"])
    monkeypatch.setattr(odds_api, "configured", lambda: True)
    monkeypatch.setattr(odds_api, "api_key", lambda: "x")
    paid = []
    monkeypatch.setattr(odds_api, "fetch_sport", lambda *a, **k: paid.append(a) or {"source": "live"})

    def boom(*a, **k):
        raise OSError("offline")

    r = b.run(tmp_path, now=dt.datetime(2026, 12, 30, 16, 20, tzinfo=PT), getter=boom)
    assert r["ran"] is False and "nothing spent" in r["note"]
    assert paid == []

    class R:
        status_code = 200
        headers = {"x-requests-remaining": "500"}

    (tmp_path / "ledger.json").write_text(json.dumps({"remaining": 300}))
    r = b.run(tmp_path, now=dt.datetime(2026, 12, 31, 15, 45, tzinfo=PT), getter=lambda *a, **k: R())
    assert r["ran"] is False and "reset" in r["note"]
    assert paid == []
    r = b.run(tmp_path, now=dt.datetime(2026, 12, 31, 15, 50, tzinfo=PT), getter=lambda *a, **k: R())
    assert r["ran"] is False and paid == []
