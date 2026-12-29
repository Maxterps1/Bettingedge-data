"""Follow-up checks, Dec 29 2026: integrity tolerances, non-blocking alerts, ledger merges, live-model comparison."""
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from betting_model import integrity  # noqa: E402


def _rec_errs(rec):
    errs = []
    integrity._check_rec("t", rec, errs)
    return errs


def test_one_play_rounding_is_not_a_false_alarm():
    assert _rec_errs({"plays": 1, "wins": 1, "losses": 0, "pushes": 0, "units": "+1.23", "roi": "+123.5%"}) == []
    assert _rec_errs({"plays": 1, "wins": 0, "losses": 1, "pushes": 0, "units": "-1.00", "roi": "-100.0%"}) == []


def test_pushes_count_as_plays():
    assert _rec_errs({"plays": 3, "wins": 1, "losses": 1, "pushes": 1, "units": "-0.10", "roi": "-3.3%"}) == []
    assert _rec_errs({"plays": 2, "wins": 0, "losses": 0, "pushes": 2, "units": "+0.00", "roi": "+0.0%"}) == []


def test_sized_record_uses_staked_total():
    rec = {"plays": 4, "wins": 2, "losses": 2, "pushes": 0, "units": "+0.61", "roi": "+18.2%",
           "units_sized": "+0.61", "staked_sized": "3.35"}
    assert _rec_errs(rec) == []


def test_real_roi_mismatch_is_still_caught():
    errs = _rec_errs({"plays": 10, "wins": 6, "losses": 4, "pushes": 0, "units": "+2.00", "roi": "+45.0%"})
    assert errs and "ROI" in errs[0]
    errs = _rec_errs({"plays": 4, "wins": 3, "losses": 1, "pushes": 1, "units": "+1.00", "roi": "+25.0%"})
    assert any("!=" in e for e in errs)


def test_new_market_type_is_grouped_with_spreads_and_totals():
    doc = {
        "scorecard": {"categories": {
            "daily_picks": {"combined": {"plays": 3, "wins": 2, "losses": 1, "pushes": 0, "units": "+0.82", "roi": "+27.3%"}},
        }},
        "market_groups": {"daily_picks": {
            "spreads_totals": {"plays": 2, "wins": 1, "losses": 1, "pushes": 0, "units": "-0.09", "roi": "-4.5%"},
            "moneylines": {"plays": 1, "wins": 1, "losses": 0, "pushes": 0, "units": "+0.91", "roi": "+91.0%"},
        }},
    }
    assert integrity.check_results_doc(doc) == []


def _db(path, rows):
    con = sqlite3.connect(path)
    con.execute("""CREATE TABLE tracked (key TEXT PRIMARY KEY, source TEXT, date TEXT, sport TEXT, market TEXT,
                   result TEXT, units REAL, trial_keep INTEGER, smg_keep INTEGER, trial_stake REAL, trial_frozen_at TEXT)""")
    con.executemany("INSERT INTO tracked VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    con.close()


def test_rescore_is_flagged_and_ledger_keeps_original(tmp_path):
    db = tmp_path / "t.sqlite"
    led = tmp_path / "ledger.json"
    _db(db, [("a", "locksai_flag", "2026-12-20", "ncaab", "spread", "W", 0.91, 1, 1, 1.0, "2026-12-29T06:00:00-08:00")])
    integrity.snapshot_ledger(db, led)
    con = sqlite3.connect(db)
    con.execute("UPDATE tracked SET result='L', units=-1.0 WHERE key='a'")
    con.commit()
    con.close()
    errs = integrity.check_ledger(db, led)
    assert any("result changed" in e for e in errs)
    integrity.snapshot_ledger(db, led)
    saved = json.loads(led.read_text())["plays"]["a"]
    assert saved["result"] == "W"
    assert integrity.check_ledger(db, led)


def test_box_backup_ledger_merge_keeps_both_sides(tmp_path):
    a = {"x": {"result": "W", "units": 0.9, "trial_keep": 1}}
    b = {"y": {"result": "L", "units": -1.0, "trial_keep": 0}, "x": {"result": "W", "units": 0.9, "trial_keep": None}}
    merged = integrity.merge_ledgers(a, b)
    assert set(merged) == {"x", "y"}
    assert merged["x"]["trial_keep"] == 1


def test_integrity_problems_do_not_fail_feed_validation(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "ci"))
    import validate_feeds
    monkeypatch.setattr(integrity, "check_all", lambda *a, **k: ["A graded result changed: fake"])
    res = validate_feeds.check(tmp_path)
    joined = " ".join(e for errs in res.values() for e in errs)
    assert "graded result changed" not in joined


def test_durable_alert_stays_after_problem_clears(tmp_path):
    ap = tmp_path / "alerts.json"
    import datetime as dt
    day = dt.date(2026, 12, 29)
    integrity.record_alerts(["A graded result changed: x"], ap, day)
    later = integrity.record_alerts([], ap, day + dt.timedelta(days=1))
    assert later and later[0]["active"] is False
    gone = integrity.record_alerts([], ap, day + dt.timedelta(days=10))
    assert gone == []


def test_live_model_comparison_is_forward_looking_and_history_unchanged():
    from betting_model import trials
    _, compare = trials.build(write_state=False)
    assert compare["trial"]["combined"]["plays"] >= 100
    assert "rolled back" in compare["trial"]["label"]
    live = compare["live_now"]
    assert live["since"] == "2026-12-29"
    assert "control" in live and "live" in live
    assert live["live"]["combined"]["plays"] <= live["control"]["combined"]["plays"]
