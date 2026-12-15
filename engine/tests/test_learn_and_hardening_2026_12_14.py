"""Self-learning (betting_model/learn.py), the pick_gates 'learned' gate, the gate.py stale-only safety-net cron and the
watchdog Actions failure streaks (2026-12-14)."""
import datetime as dt
import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ci"))

from betting_model import learn, pick_gates  # noqa: E402


def _db(tmp_path, rows):
    p = tmp_path / "tracking.sqlite"
    con = sqlite3.connect(p)
    con.execute("CREATE TABLE tracked (key TEXT PRIMARY KEY, source TEXT, date TEXT, sport TEXT, an_id INTEGER, game TEXT, "
                "market TEXT, toward TEXT, side_text TEXT, line REAL, price REAL, detected_at TEXT, tags TEXT, close_line REAL, "
                "close_price REAL, close_p REAL, clv REAL, clv_text TEXT, result TEXT, units REAL, settled_at TEXT, note TEXT, origin TEXT)")
    for i, r in enumerate(rows):
        con.execute("INSERT INTO tracked (key, source, date, sport, market, toward, line, price, clv, result, units, note) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (f"k{i}", *r))
    con.commit()
    con.close()
    return p


def _rows(days=8, bad_seg=True):
    rows = []
    for d in range(days):
        date = (dt.date(2026, 12, 1) + dt.timedelta(days=d)).isoformat()
        for j in range(6):   # ncaab spread favourites: lose 5 of 6 every day, never beat the close
            res = "W" if j == 0 else "L"
            rows.append(("opening_value", date, "ncaab", "spread", "home", -5.5, -110, -0.5, res, 0.909 if res == "W" else -1.0, ""))
        for j in range(6):   # ncaab dogs: break even
            res = "W" if j % 2 else "L"
            rows.append(("opening_value", date, "ncaab", "spread", "away", 5.5, -110, 0.5, res, 0.909 if res == "W" else -1.0, ""))
    return rows


def test_side_type_and_segment():
    assert learn.side_type("spread", "home", -3.5, -110) == "spread_fav"
    assert learn.side_type("puck line", "away", 1.5, -150) == "spread_dog"
    assert learn.side_type("total", "under", 140, -110) == "under"
    assert learn.side_type("moneyline", "away", None, 120) == "ml_dog"
    assert learn.segment("NCAAB", "spread", "home", -2, -110) == "ncaab|spread_fav"


def test_walk_forward_uses_only_earlier_days(tmp_path):
    plays = learn.load_plays(_db(tmp_path, _rows()), tmp_path / "none.sqlite")
    wf = learn.walk_forward(plays, "segment_blocks")
    assert [f["date"] for f in wf["folds"]][0] == "2026-12-03"        # first two days are training only
    assert wf["params_now"]["blocked_segments"] == ["ncaab|spread_fav"]


def test_clear_loser_is_adopted_and_applied_then_rolled_back(tmp_path):
    db = _db(tmp_path, _rows())
    rules, log = tmp_path / "learned_rules.json", tmp_path / "learn_log.jsonl"
    res = learn.run(dt.date(2026, 12, 9), apply=True, tracking=db, bets=tmp_path / "none.sqlite", rules_path=rules, log_path=log)
    seg = next(s for s in res["results"] if s["rule"] == "segment_blocks")
    assert seg["adopt"] and seg["gain_units"] > 0
    doc = json.loads(rules.read_text())
    assert doc["adopted"]["segment_blocks"]["params"]["blocked_segments"] == ["ncaab|spread_fav"]
    assert log.exists() and doc["lessons"]
    st, why = learn.check("ncaab", "spread", "home", -4.5, -110, rules=doc)
    assert st == "fail" and "lost" in why
    assert learn.check("ncaab", "spread", "away", 4.5, -110, rules=doc)[0] == "pass"
    # after adoption the blocked segment starts winning -> rollback
    later = [("opening_value", (dt.date(2026, 12, 10) + dt.timedelta(days=d)).isoformat(), "ncaab", "spread", "home", -5.5, -110,
              1.0, "W", 0.909, "") for d in range(3) for _ in range(6)]
    db2 = _db(tmp_path / "x" if (tmp_path / "x").mkdir() is None else tmp_path, _rows() + later)
    res2 = learn.run(dt.date(2026, 12, 13), apply=True, tracking=db2, bets=tmp_path / "none.sqlite", rules_path=rules, log_path=log)
    assert any(c["action"] == "rollback" and c["rule"] == "segment_blocks" for c in res2["changes"])
    assert "segment_blocks" not in json.loads(rules.read_text())["adopted"]


def test_noise_is_not_adopted(tmp_path):
    import random
    rnd = random.Random(3)
    rows = []
    for d in range(8):
        date = (dt.date(2026, 12, 1) + dt.timedelta(days=d)).isoformat()
        for j in range(10):
            res = "W" if rnd.random() < 0.5 else "L"
            rows.append(("locksai_flag", date, rnd.choice(["nba", "ncaab"]), "spread", rnd.choice(["home", "away"]),
                         rnd.choice([-3.5, 3.5]), -110, 0.0, res, 0.909 if res == "W" else -1.0, ""))
    res = learn.run(dt.date(2026, 12, 9), tracking=_db(tmp_path, rows), bets=tmp_path / "none.sqlite",
                    rules_path=tmp_path / "r.json", log_path=tmp_path / "l.jsonl")
    assert not any(s["adopt"] for s in res["results"])


def test_probation_warns_and_missing_file_passes(tmp_path, monkeypatch):
    doc = {"probation": {"flag_min_ev": {"params": {"flag_min_ev": 0.05}, "adopted_on": "2026-12-14"}}}
    assert learn.check("nfl", "spread", "home", -3, -110, ev=0.03, rules=doc)[0] == "warn"
    assert learn.check("nfl", "spread", "home", -3, -110, ev=0.06, rules=doc)[0] == "pass"
    assert learn.check("nfl", "spread", "home", -3, -110, ev=None, rules=doc)[0] == "pass"
    monkeypatch.setenv("LOCKSAI_LEARNED_RULES", str(tmp_path / "missing.json"))
    g = pick_gates.gate_learned("nba", "spread", "Boston Celtics", -3, -110, 0.01, "A", "Boston Celtics")
    assert g["status"] == "pass"
    p = tmp_path / "rules.json"
    p.write_text(json.dumps({"adopted": {"segment_blocks": {"params": {"blocked_segments": ["nba|spread_fav"]}}}}))
    monkeypatch.setenv("LOCKSAI_LEARNED_RULES", str(p))
    assert pick_gates.gate_learned("nba", "spread", "Boston Celtics", -3, -110, None, "A", "Boston Celtics")["status"] == "fail"
    assert pick_gates.gate_learned("nba", "total", "Under 220", 220, -110, None, "A", "B")["status"] == "pass"
    assert "learned" in pick_gates.GATES


def _repo(tmp_path, minutes_old):
    t = (dt.datetime(2026, 12, 14, 20, 0, tzinfo=dt.timezone.utc) - dt.timedelta(minutes=minutes_old)).strftime("%Y-%m-%dT%H:%M:%SZ")
    (tmp_path / "status.json").write_text(json.dumps({"updated_at": t}))
    (tmp_path / "games.json").write_text(json.dumps({"updated_at": t}))
    (tmp_path / "control.json").write_text(json.dumps({"actions_mode": "on"}))
    import subprocess
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=x", "-c", "user.email=x@x", "commit", "-q", "--allow-empty", "-m", "x"], check=True)
    return tmp_path


def test_gate_stale_only(tmp_path):
    import gate
    now = dt.datetime(2026, 12, 14, 20, 0, tzinfo=dt.timezone.utc)
    run, why = gate.decide("hourly", _repo(tmp_path, 30), now, stale_only=True)
    assert not run and "fresh" in why
    run2, _ = gate.decide("hourly", _repo(tmp_path, 130), now, stale_only=True)
    assert run2
    assert gate.decide("hourly", _repo(tmp_path, 30), now)[0]          # the normal :10 cron is unchanged


def test_watchdog_actions_streaks():
    import watchdog
    runs = [{"name": "hourly", "status": "completed", "conclusion": "failure", "created_at": "2026-12-14T03"},
            {"name": "hourly", "status": "completed", "conclusion": "skipped", "created_at": "2026-12-14T02"},
            {"name": "hourly", "status": "completed", "conclusion": "failure", "created_at": "2026-12-14T01"},
            {"name": "hourly", "status": "completed", "conclusion": "success", "created_at": "2026-12-14T00"},
            {"name": "hourly", "status": "completed", "conclusion": "failure", "created_at": "2026-12-13T23"},
            {"name": "nightly", "status": "completed", "conclusion": "success", "created_at": "2026-12-14T03"},
            {"name": "picks", "status": "in_progress", "conclusion": None, "created_at": "2026-12-14T04"}]
    assert watchdog.actions_streaks(runs) == {"hourly": 2, "nightly": 0}


def test_per_sport_scope_and_pooled_fallback():
    doc = {"adopted": {"flag_min_ev@ncaab": {"params": {"flag_min_ev": 0.04}}},
           "probation": {"flag_min_ev": {"params": {"flag_min_ev": 0.05}}}}
    assert learn.check("ncaab", "spread", "home", -3, -110, ev=0.03, rules=doc)[0] == "fail"
    assert learn.check("ncaab", "spread", "home", -3, -110, ev=0.045, rules=doc)[0] == "pass"   # pooled skipped for NCAAB
    assert learn.check("nba", "spread", "home", -3, -110, ev=0.03, rules=doc)[0] == "pass"      # NBA learns its own
    assert learn.check("nfl", "spread", "home", -3, -110, ev=0.03, rules=doc)[0] == "warn"      # pooled for other sports
    assert learn.base_name("flag_min_ev@nhl") == ("flag_min_ev", "nhl")


def test_run_reports_every_sport_scope(tmp_path):
    res = learn.run(dt.date(2026, 12, 9), tracking=_db(tmp_path, _rows()), bets=tmp_path / "none.sqlite",
                    rules_path=tmp_path / "r.json", log_path=tmp_path / "l.jsonl")
    scopes = {s["scope"] for s in res["results"]}
    assert {"all", "nba", "nhl", "ncaab"} <= scopes          # (+ nfl / ncaaf for the lean rules since 2026-12-15)
