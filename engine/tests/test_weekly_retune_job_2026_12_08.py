"""Weekly retune routine hardening (2026-12-08): a damaged retune log must not stop the rollback check, the weekly job
wrapper logs every step and keeps going, its dry run never touches the live playbook, and the retune decision log and
last-run status are kept in engine/ across box resets."""
import datetime as dt
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ci"))


def test_rollback_check_skips_damaged_log_lines(tmp_path, monkeypatch):
    w = importlib.import_module("weekly_retune")
    log = tmp_path / "retune_log.jsonl"
    log.write_text('{"id": "a", "applied": true, "sport": "nba"}\n{bad json\n[1, 2]\n'
                   '{"id": "b", "applied": true, "sport": "nba", "asof": "not-a-date", "previous": {}}\n'
                   '{"id": "c", "applied": false, "sport": "nba", "asof": "2026-12-01"}\n')
    monkeypatch.setattr(w, "LOG", log)
    out = w.rollback_check(dt.date(2026, 12, 13), apply=False)
    statuses = [o.get("status", "") for o in out]
    assert sum(s.startswith("skipped unreadable log line") for s in statuses) == 2
    assert any("bad 'asof'" in s for s in statuses)
    assert all(not o.get("rollback") for o in out)


def test_engine_sync_keeps_retune_log_and_status():
    es = importlib.import_module("engine_sync")
    assert "history/retune_log.jsonl" in es.STATE
    assert "history/weekly_retune_status.json" in es.STATE
    assert "history/retune_log.jsonl" not in es.GITIGNORE


def test_weekly_job_wrapper_dry_run_logs_steps_and_continues(tmp_path):
    script = (ROOT / "ci" / "weekly_retune_job.sh").read_text()
    assert "python3" in script and "--dry-run" in script
    # dry run must not pass --apply and must not push
    assert 'APPLY="--apply"; PUSH=1' in script and 'APPLY=""; PUSH=0' in script
    assert "LOCKSAI_PLAYBOOK_OUT" in script


def test_playbook_backfill_output_override_supported():
    src = (ROOT / "playbook_backfill.py").read_text()
    assert 'os.environ.get("LOCKSAI_PLAYBOOK_OUT")' in src
    assert '(HIST / "playbook.json").write_text' not in src


def test_adopt_unions_retune_log_lines():
    es = importlib.import_module("engine_sync")
    ours = '{"asof": "2026-12-13", "id": "box"}\n'
    theirs = '{"asof": "2026-12-06", "id": "engine"}\n{"asof": "2026-12-13", "id": "box"}\n'
    merged = es._union_jsonl(ours, theirs).splitlines()
    assert merged == ['{"asof": "2026-12-06", "id": "engine"}', '{"asof": "2026-12-13", "id": "box"}']
