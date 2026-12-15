"""Player-props Under check (props_under.py), multi-sport totals leans and per-sport lean learning (2026-12-15)."""
import datetime as dt
import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from betting_model import learn, props_under as pu, tracking  # noqa: E402

PT = pu.PT
NOW = dt.datetime(2026, 12, 15, 9, 0, tzinfo=PT)


def _docs():
    games = {"games": [{"sport": "NBA", "game": "Atlanta Hawks at Phoenix Suns", "tip_time": "2026-12-15T18:00-08:00"},
                       {"sport": "NBA", "game": "Old Game at Done", "tip_time": "2026-12-15T08:00-08:00"}]}
    props = {"props": [
        {"sport": "NBA", "game": "Atlanta Hawks at Phoenix Suns", "player": "Devin Booker", "stat": "Points", "line": 24.5,
         "side": "Over", "price": "-112", "model_projection": 24.6},
        {"sport": "NBA", "game": "Atlanta Hawks at Phoenix Suns", "player": "Trae Young", "stat": "Assists", "line": 10.5,
         "side": "Under", "price": "-120", "model_projection": 9.0},
        {"sport": "NBA", "game": "Atlanta Hawks at Phoenix Suns", "player": "No Line", "stat": "Points", "line": None},
        {"sport": "NBA", "game": "Old Game at Done", "player": "Started", "stat": "Points", "line": 10.5, "model_projection": 9}]}
    return props, games


def test_under_rows_prices_gaps_and_started_games():
    props, games = _docs()
    rows = pu.under_rows(props, games, NOW)
    assert [r["player"] for r in rows] == ["Devin Booker", "Trae Young"]
    b, t = rows
    assert b["price"] == -110.0 and b["price_assumed"] and b["model_gap"] == -0.1      # feed side was Over
    assert t["price"] == -120.0 and not t["price_assumed"] and t["model_gap"] == 1.5
    assert b["date"] == "2026-12-15" and b["stat"] == "points"


def test_log_once_and_import_and_grade(tmp_path, monkeypatch):
    props, games = _docs()
    log = tmp_path / "pu.json"
    assert pu.log_unders(pu.under_rows(props, games, NOW), log, NOW) == 2
    assert pu.log_unders(pu.under_rows(props, games, NOW), log, NOW) == 0
    monkeypatch.setattr(tracking, "DB", tmp_path / "t.sqlite", raising=False)
    monkeypatch.setattr(tracking, "connect", lambda: _con(tmp_path / "t.sqlite"))
    assert pu.import_rows(log) == 2 and pu.import_rows(log) == 0
    box = {"devin booker": {"pts": 30.0, "minutes": 35, "dnp": 0}}
    monkeypatch.setattr(pu, "_box_for", lambda sport, game, day, fetch, cache: ("g1", True, box))
    assert pu.settle(dt.date(2026, 12, 16), fetch=False) == 2
    df = pd.read_sql("SELECT side_text, result, units, note FROM tracked ORDER BY side_text", _con(tmp_path / "t.sqlite"))
    got = dict(zip(df.side_text.str.split().str[0], zip(df.result, df.units, df.note)))
    assert got["Devin"][0] == "L" and got["Devin"][1] == -1.0
    assert got["Trae"][0] == "P" and got["Trae"][2] == "void: did not play"          # not in the box score


def _con(p):
    con = sqlite3.connect(p)
    con.execute("CREATE TABLE IF NOT EXISTS tracked (key TEXT PRIMARY KEY, source TEXT, date TEXT, sport TEXT, an_id INTEGER, "
                "game TEXT, market TEXT, toward TEXT, side_text TEXT, line REAL, price REAL, detected_at TEXT, tags TEXT, "
                "close_line REAL, close_price REAL, close_p REAL, clv REAL, clv_text TEXT, result TEXT, units REAL, "
                "settled_at TEXT, note TEXT, origin TEXT)")
    return con


def test_grade_rules():
    assert pu.grade(24.5, 20, False) == "W" and pu.grade(24.5, 30, False) == "L"
    assert pu.grade(24.0, 24, False) == "P" and pu.grade(24.5, None, True) == "V"


def test_lean_learning_runs_per_source_and_sport(tmp_path):
    con = _con(tmp_path / "t.sqlite")
    i = 0
    for d in range(8):
        date = (dt.date(2026, 12, 1) + dt.timedelta(days=d)).isoformat()
        for j in range(10):   # small gaps lose, big gaps win
            gap = 0.5 if j < 5 else 3.0
            res = "L" if gap < 1 else ("W" if j % 5 else "L")
            con.execute("INSERT INTO tracked (key, source, date, sport, market, toward, line, price, result, units, tags) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?,?)", (f"k{i}", "props_under_lean", date, "nba", "prop", "under", 10.5, -110,
                                                          res, 0.909 if res == "W" else -1.0, json.dumps({"gap": gap})))
            i += 1
    con.commit()
    res = learn.run(dt.date(2026, 12, 9), tracking=tmp_path / "t.sqlite", bets=tmp_path / "none.sqlite",
                    rules_path=tmp_path / "r.json", log_path=tmp_path / "l.jsonl", apply=True)
    r = next(s for s in res["results"] if s["rule"] == "lean_min_gap:props_under_lean@nba")
    assert r["adopt"] and r["params"]["min_gap"] >= 0.5
    doc = json.loads((tmp_path / "r.json").read_text())
    assert learn.lean_allowed("props_under_lean", "nba", 0.5, doc)[0] is False
    assert learn.lean_allowed("props_under_lean", "nba", 3.0, doc)[0] is True
    assert learn.lean_allowed("props_under_lean", "nhl", 0.5, doc)[0] is True       # other sports learn on their own
    assert learn.base_name("lean_min_gap:props_under_lean@nba") == ("lean_min_gap", "nba")


def test_tracking_settle_skips_props_rows(tmp_path, monkeypatch):
    con = _con(tmp_path / "t.sqlite")
    con.execute("INSERT INTO tracked (key, source, date, sport, game, market, toward, line, price) VALUES "
                "('p1','props_under_lean','2026-12-10','nba','A at B','prop','under',10.5,-110)")
    con.commit()
    monkeypatch.setattr(tracking, "connect", lambda: _con(tmp_path / "t.sqlite"))
    called = []
    monkeypatch.setattr(tracking, "day_snapshots", lambda *a, **k: called.append(a) or [])
    assert tracking.settle(dt.date(2026, 12, 15)) == 0 and called == []
