"""Dec 29 2026: backup persistence of weekly learning, honest watchdog reporting, and pregame feed freshness."""
import datetime as dt
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ci"))
import manifest
import pregame_recheck as pr

PT = ZoneInfo("America/Los_Angeles")


def at(hour, minute=0, day=29):
    return dt.datetime(2026, 12, day, hour, minute, tzinfo=PT)


def write(repo, name, doc):
    (repo / name).write_text(json.dumps(doc))


def card(repo, sport="NCAAB"):
    p = {"sport": sport, "game": "Away Team at Home Team", "pick": "Home Team +1.5",
         "tip_time": at(17).isoformat()}
    write(repo, "picks.json", {"date": "2026-12-29", "picks": [p]})
    return p


def status(repo, now):
    return next(f for f in manifest.build(repo, now)["feeds"] if f["file"] == "pregame.json")


def test_empty_pregame_is_daily_and_becomes_stale_if_daily_reset_fails(tmp_path):
    card(tmp_path)
    pr.run(tmp_path, at(0, 20), 45)
    s = status(tmp_path, at(16))
    assert s["status"] == "fresh" and s["expected_refresh_minutes"] == 1440 and s["rows"] == 0
    assert status(tmp_path, at(1, day=30))["status"] == "fresh"
    assert status(tmp_path, at(3, day=30))["status"] == "stale"
    pr.run(tmp_path, at(3, day=30), 45, only_needed=True)
    assert status(tmp_path, at(3, day=30))["status"] == "fresh"


def test_missing_and_failed_pregame_checks_remain_stale(tmp_path):
    p = card(tmp_path, "NHL")
    original = (tmp_path / "picks.json").read_bytes()
    pr.run(tmp_path, at(0, 20), 45)
    assert status(tmp_path, at(16, 20))["status"] == "fresh"  # grace period
    s = status(tmp_path, at(16, 31))
    assert s["status"] == "stale" and "missing" in s["note"]
    assert status(tmp_path, at(17, 10))["status"] == "stale"  # missed check stays visible after tip

    pr.run(tmp_path, at(16, 32), 45, fetchers={"nhl": lambda _: None}, only_needed=True)
    s = status(tmp_path, at(16, 33))
    assert s["status"] == "stale" and "could not reach" in s["note"]

    calls = []
    def good(_):
        calls.append(1)
        return [{"team": "Home Team", "goalie": "Home Goalie", "status": "Confirmed"},
                {"team": "Away Team", "goalie": "Away Goalie", "status": "Confirmed"}]
    doc = pr.run(tmp_path, at(16, 34), 45, fetchers={"nhl": good}, only_needed=True)
    assert len(calls) == 1 and doc["checks"][0]["pick"] == p["pick"]
    assert status(tmp_path, at(16, 35))["status"] == "fresh"
    saved = (tmp_path / "pregame.json").read_bytes()
    pr.run(tmp_path, at(16, 36), 45, fetchers={"nhl": good}, only_needed=True)
    assert len(calls) == 1 and (tmp_path / "pregame.json").read_bytes() == saved
    assert (tmp_path / "picks.json").read_bytes() == original


def test_corrupt_pregame_triggers_and_repairs(tmp_path):
    card(tmp_path)
    (tmp_path / "pregame.json").write_text("{broken")
    subprocess.run([sys.executable, str(ROOT / "pregame_recheck.py"), "--due", "--repo", str(tmp_path)],
                   check=True, capture_output=True, text=True)
    out = subprocess.run([sys.executable, str(ROOT / "pregame_recheck.py"), "--due", "--repo", str(tmp_path)],
                         check=True, capture_output=True, text=True).stdout
    assert out.startswith("run=true")
    assert status(tmp_path, at(12))["status"] != "fresh"
    pr.run(tmp_path, at(12), 45, only_needed=True)
    assert status(tmp_path, at(12))["status"] == "fresh"


def test_watchdog_reports_unsaved_learning_without_clearing_warning(tmp_path, monkeypatch):
    import watchdog
    (tmp_path / "history").mkdir()
    h = tmp_path / "history"
    write(h, "learned_rules.json", {"updated": "2026-12-14", "adopted": {}, "probation": {}, "n_plays": 224})
    write(h, "weekly_retune_status.json", {"asof": "2026-12-27", "mode": "apply", "runner": "github-actions",
          "ok": False, "steps": [{"step": "learn", "exit": 0}, {"step": "tests", "exit": 1}]})
    monkeypatch.setattr(watchdog, "ROOT", tmp_path)
    monkeypatch.setattr(watchdog, "NOW", at(2, 40))
    items = []
    watchdog.check_learning(items)
    assert items[0]["level"] == "CRITICAL"
    assert "2026-12-14" in items[0]["msg"] and "15 days ago" in items[0]["msg"]
    assert "not in the saved learned rules" in items[0]["msg"]

    # A successful later learning run clears the stale warning even if an unrelated test failed.
    write(h, "learned_rules.json", {"updated": "2026-12-27", "adopted": {}, "probation": {}, "n_plays": 684})
    items = []
    watchdog.check_learning(items)
    assert not [i for i in items if i["level"] == "WARN"]


def test_backup_commit_persists_all_shared_state(tmp_path):
    import engine_sync
    script = (ROOT / "ci" / "actions_commit.sh").read_text()
    begin = script.index("FEEDS=")
    end = script.index("FORCED=")
    for job in ("hourly", "nightly", "midnight", "picks", "weekly-retune"):
        cmd = script[begin:end] + '\nprintf "%s\\n" $STATE\n'
        out = subprocess.run(["bash", "-c", cmd], env={"JOB": job, "PATH": "/usr/bin:/bin"},
                             check=True, capture_output=True, text=True).stdout.split()
        expected = set(engine_sync.STATE)
        if job != "weekly-retune":
            expected -= {"calibration.json", "CHANGELOG.md", "history/retune_log.jsonl",
                         "history/weekly_retune_status.json", "history/move_samples_backfill.jsonl"}
        if job in ("hourly", "picks"):
            expected -= {"history/odds_api_tracking.json"}
        missing = {"engine/" + f for f in expected} - set(out)
        assert not missing, (job, missing)
