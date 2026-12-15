"""Spotlight Under trial (2026-12-15): live only when marked, logged always, rolled back vs the control."""
import datetime as dt
import json
import sqlite3

from betting_model import spotlight_leans as sl
from betting_model import props_under as pu

NOW = dt.datetime(2026, 12, 15, 18, 0, tzinfo=dt.timezone.utc)
GAMES = {"games": [
    {"sport": "NBA", "game": "Boston Celtics at Los Angeles Lakers", "tip_time": "2026-12-16T03:30:00Z",
     "market_total": "228.5", "locksai_total": "226.0"},
    {"sport": "NBA", "game": "Utah Jazz at Charlotte Hornets", "tip_time": "2026-12-16T00:00:00Z",
     "market_total": "220.5", "locksai_total": "219.0"},
    {"sport": "NBA", "game": "New York Knicks at Golden State Warriors", "tip_time": "2026-12-16T03:00:00Z",
     "market_total": "225.5", "locksai_total": "229.0"}]}
BC = {("nba", "boston celtics at los angeles lakers"): ["ESPN"]}


def test_build_picks_only_spotlight_games_model_not_over(tmp_path, monkeypatch):
    rules = {"sports": {"nba": {"trial_live": True, "tracking_min_score": 2}}}
    monkeypatch.setattr(sl, "STATE_FILE", tmp_path / "state.json")
    rows = sl.build(GAMES, None, NOW, {}, BC, rules)
    assert [r["game"] for r in rows] == ["Boston Celtics at Los Angeles Lakers"]   # Jazz/Hornets not spotlight; Knicks model over
    r = rows[0]
    assert r["side"] == "Under" and r["confidence"] == "low" and r["status"].startswith("trial")
    assert r["_meta"]["live"] is True and r["_meta"]["national"] == 1
    assert sl.log(rows, tmp_path / "log.json", NOW) == 1 and sl.log(rows, tmp_path / "log.json", NOW) == 0


def test_not_live_unless_marked(tmp_path, monkeypatch):
    monkeypatch.setattr(sl, "STATE_FILE", tmp_path / "state.json")
    rows = sl.build(GAMES, None, NOW, {}, BC, {"sports": {"nba": {"trial_live": False}}})
    assert rows and rows[0]["_meta"]["live"] is False


def test_rollback_when_trial_trails_control(tmp_path, monkeypatch):
    db = tmp_path / "t.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE tracked (source TEXT, sport TEXT, date TEXT, price REAL, result TEXT)")
    for i in range(40):
        con.execute("INSERT INTO tracked VALUES (?,?,?,?,?)", ("totals_spotlight_lean", "nba", "2026-12-20", -110, "W" if i < 14 else "L"))
        con.execute("INSERT INTO tracked VALUES (?,?,?,?,?)", ("totals_lean", "nba", "2026-12-20", -110, "W" if i < 21 else "L"))
        con.execute("INSERT INTO tracked VALUES (?,?,?,?,?)", ("totals_spotlight_lean", "nhl", "2026-12-20", -110, "W" if i < 21 else "L"))
    con.commit(); con.close()
    st = sl.check_rollback(db, tmp_path / "state.json", dt.date(2026, 12, 21))
    assert st["nba"]["status"] == "rolled back" and st["nhl"]["status"] == "trial"
    monkeypatch.setattr(sl, "STATE_FILE", tmp_path / "state.json")
    assert sl.sport_live("nba", {"sports": {"nba": {"trial_live": True}}}) is False
    assert sl.sport_live("nhl", {"sports": {"nhl": {"trial_live": True}}}) is True


def test_props_spotlight_tags_star_in_national_game():
    rows = [{"date": "2026-12-15", "sport": "nba", "game": "Boston Celtics at Los Angeles Lakers", "player": f"P{i}",
             "stat": "points", "line": float(10 + i)} for i in range(10)]
    pu.tag_spotlight(rows, broadcasts={("nba", "boston celtics at los angeles lakers"): ["ESPN"]})
    hits = [r["player"] for r in rows if r["spotlight"]["hit"]]
    assert hits == ["P8", "P9"]
