"""GitHub Actions backup for the Sunday weekly retune, and no duplicate slate export in the backup jobs (2026-12-08)."""
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ci"))
import gate  # noqa: E402

UTC = dt.timezone.utc


def _repo(tmp_path, status=None, mode="auto"):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    env = {"GIT_AUTHOR_NAME": "Maxterps1", "GIT_COMMITTER_NAME": "Maxterps1", "GIT_AUTHOR_DATE": "2026-01-01T10:00:00Z",
           "GIT_COMMITTER_DATE": "2026-01-01T10:00:00Z", "PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=Maxterps1", "-c", "user.email=t@t", "commit", "-q",
                    "--allow-empty", "-m", "box"], check=True, env=env)
    (tmp_path / "control.json").write_text(json.dumps({"actions_mode": mode}))
    if status is not None:
        p = tmp_path / "engine" / "history" / "weekly_retune_status.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(status if isinstance(status, str) else json.dumps(status))
    return tmp_path


SUN_0430_PST = dt.datetime(2026, 12, 13, 12, 30, tzinfo=UTC)   # Sunday 04:30 PST
SUN_0330_PST = dt.datetime(2026, 12, 13, 11, 30, tzinfo=UTC)   # Sunday 03:30 PST (other DST cron in winter)
SUN_0430_PDT = dt.datetime(2026, 7, 12, 11, 30, tzinfo=UTC)    # Sunday 04:30 PDT
TUE = dt.datetime(2026, 12, 8, 12, 30, tzinfo=UTC)


def test_weekly_runs_sunday_morning_when_box_did_not_retune(tmp_path):
    r = _repo(tmp_path)
    assert gate.decide("weekly-retune", r, SUN_0430_PST)[0] is True
    assert gate.decide("weekly-retune", r, SUN_0430_PDT)[0] is True


def test_weekly_skips_other_dst_cron_and_other_days(tmp_path):
    r = _repo(tmp_path)
    assert gate.decide("weekly-retune", r, SUN_0330_PST)[0] is False
    assert gate.decide("weekly-retune", r, TUE)[0] is False


def test_weekly_skips_when_box_completed_this_sunday(tmp_path):
    r = _repo(tmp_path, {"asof": "2026-12-13", "mode": "apply", "ok": True, "runner": "locksai-box"})
    run, why = gate.decide("weekly-retune", r, SUN_0430_PST)
    assert run is False and "completed" in why


def test_weekly_runs_when_status_is_failed_dry_run_old_or_damaged(tmp_path):
    for st in ({"asof": "2026-12-13", "mode": "apply", "ok": False},
               {"asof": "2026-12-13", "mode": "dry-run", "ok": True},
               {"asof": "2026-12-06", "mode": "apply", "ok": True},
               "{bad json"):
        r = _repo(tmp_path / str(abs(hash(str(st)))), st)
        assert gate.decide("weekly-retune", r, SUN_0430_PST)[0] is True, st


def test_weekly_mode_off_wins_even_forced(tmp_path):
    r = _repo(tmp_path, mode="off")
    assert gate.decide("weekly-retune", r, SUN_0430_PST)[0] is False
    assert gate.decide("weekly-retune", r, TUE, force=True)[0] is False


def test_weekly_forced_dispatch_ignores_window(tmp_path):
    r = _repo(tmp_path)
    assert gate.decide("weekly-retune", r, TUE, force=True)[0] is True


def test_retune_sunday():
    assert gate.retune_sunday(dt.date(2026, 12, 13)) == dt.date(2026, 12, 13)
    assert gate.retune_sunday(dt.date(2026, 12, 14)) == dt.date(2026, 12, 13)
    assert gate.retune_sunday(dt.date(2026, 12, 19)) == dt.date(2026, 12, 13)


def test_weekly_job_actions_mode_skips_box_steps():
    s = (ROOT / "ci" / "weekly_retune_job.sh").read_text()
    assert "--actions) RUNNER=\"github-actions\"; PUSH=0" in s
    assert 'if [ "$RUNNER" = "locksai-box" ]; then\n  step box_pre' in s


def test_actions_commit_includes_retune_outputs_for_weekly_job():
    s = (ROOT / "ci" / "actions_commit.sh").read_text()
    line = [l for l in s.splitlines() if l.startswith('[ "$JOB" = "weekly-retune" ]')][0]
    for f in ("engine/calibration.json", "engine/history/playbook.json".replace("playbook", "retune_log"),
              "engine/history/weekly_retune_status.json"):
        assert f in line


def test_box_adopts_backup_calibration():
    import engine_sync
    assert "calibration.json" in engine_sync.STATE


def test_backup_jobs_do_not_export_slate_twice():
    rj = (ROOT / "ci" / "run_job.sh").read_text()
    calls = [l for l in rj.splitlines() if "export_slate_games.py" in l and not l.strip().startswith("#")]
    assert calls == []
    rd = (ROOT / "run_daily.py").read_text()
    feed_block = rd[rd.index("# ---------------- JSON feed"):]
    assert '"export_slate_games.py"' in feed_block
