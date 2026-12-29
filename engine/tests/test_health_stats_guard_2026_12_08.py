"""Regression tests for the Dec 8 2026 site check: Model Health showed 'Backtest games 0' after the 10:19 AM PT
GitHub Actions backup (10,644 before), and a yellow 'Data issue' nav link appeared because stats.nba.com was
'degraded' with raw Python exception text in its note although the cached copy was used."""
from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

from betting_model import health

ROOT = Path(__file__).resolve().parent.parent
GUARD = ROOT / "ci" / "guard_feeds.py"
TIMEOUT_ERR = 'ReadTimeout(ReadTimeoutError("HTTPSConnectionPool(host=\'stats.nba.com\', port=443)'


def _iso(hours_ago: float) -> str:
    return (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=hours_ago)).isoformat()


def _pt(hours_ago: float) -> str:
    t = dt.datetime.now(health.TZ) - dt.timedelta(hours=hours_ago)
    return t.strftime("%b %-d, %-I:%M %p PT")


def test_cached_fallback_fresh_is_ok_with_plain_note():
    s = {"last_ok": _iso(3), "last_fail": _iso(0.1), "last_error": TIMEOUT_ERR}
    status, note = health._status(s, "stats.nba.com (NBA pace and efficiency)")
    assert status == "Using saved data"
    assert note == "stats.nba.com was slow; using the last saved copy"
    assert "ReadTimeout" not in note and "HTTPSConnectionPool" not in note


def test_cached_fallback_stale_is_down_with_plain_note():
    s = {"last_ok": _iso(30), "last_fail": _iso(0.1), "last_error": TIMEOUT_ERR}
    status, note = health._status(s, "stats.nba.com (NBA pace and efficiency)")
    assert status == "down"
    assert "ReadTimeout" not in note


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)


def _repo(tmp_path: Path, origin: dict[str, dict]) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    for name, doc in origin.items():
        (repo / name).write_text(json.dumps(doc, indent=2) + "\n")
    _git(repo, "add", *origin)
    _git(repo, "commit", "-q", "-m", "origin")
    return repo


def _guard(repo: Path) -> str:
    return subprocess.run([sys.executable, str(GUARD), "--ref", "HEAD", "--repo", str(repo)],
                          check=True, capture_output=True, text=True).stdout


def _health(updated, backtest, sources=None, settled=(10, 53)):
    return {"updated_at": updated, "sources": sources or [], "coverage": {},
            "history": {"backtest_games": backtest, "seasons": "2025-26 (tuning) and 2026-27 to date (out-of-sample test)",
                        "settled_picks": settled[0], "settled_moves": settled[1]},
            "clv": {"avg": "+0.08", "samples": 10, "note": ""}, "changes": [], "next_improvements": []}


def test_guard_carries_backtest_games_from_origin(tmp_path):
    repo = _repo(tmp_path, {"health.json": _health("2026-12-08T16:05:48Z", 10644)})
    (repo / "health.json").write_text(json.dumps(_health("2026-12-08T18:19:11Z", 0, settled=(0, 0)), indent=2))
    _guard(repo)
    h = json.loads((repo / "health.json").read_text())["history"]
    assert h["backtest_games"] == 10644
    assert (h["settled_picks"], h["settled_moves"]) == (10, 53)


def test_guard_keeps_new_nonzero_backtest(tmp_path):
    repo = _repo(tmp_path, {"health.json": _health("2026-12-08T16:05:48Z", 10644)})
    (repo / "health.json").write_text(json.dumps(_health("2026-12-08T18:19:11Z", 11000), indent=2))
    _guard(repo)
    assert json.loads((repo / "health.json").read_text())["history"]["backtest_games"] == 11000


def test_guard_carries_results_records(tmp_path):
    origin = {"updated_at": "2026-12-08T15:57:36Z",
              "record": {"wins": 2, "losses": 8, "pushes": 0, "units": "-5.12", "roi": "-51.2%"},
              "records": {"daily_picks": {"plays": 4, "wins": 0, "losses": 4, "pushes": 0},
                          "bet_alerts": {"plays": 0, "wins": 0, "losses": 0, "pushes": 0}},
              "recent": [{"a": 1}]}
    repo = _repo(tmp_path, {"results.json": origin})
    new = {"updated_at": "2026-12-08T18:09:18Z", "record": {"wins": 0, "losses": 0, "pushes": 0},
           "records": {"daily_picks": {"plays": 0, "wins": 0, "losses": 0, "pushes": 0}}, "recent": []}
    (repo / "results.json").write_text(json.dumps(new, indent=2))
    _guard(repo)
    got = json.loads((repo / "results.json").read_text())
    assert got["record"]["losses"] == 8
    assert got["records"]["daily_picks"]["plays"] == 4
    assert got["recent"] == [{"a": 1}]


def test_guard_turns_cached_fallback_degraded_into_ok(tmp_path):
    src = [{"name": "stats.nba.com (NBA pace and efficiency)", "status": "degraded", "last_ok": _pt(3),
            "note": f"latest fetch failed ({TIMEOUT_ERR}); cached copy used"},
           {"name": "KenPom", "status": "unavailable", "last_ok": "", "note": "paywalled; not used"}]
    repo = _repo(tmp_path, {"health.json": _health("2026-12-08T16:05:48Z", 10644)})
    (repo / "health.json").write_text(json.dumps(_health("2026-12-08T18:19:11Z", 10644, src), indent=2))
    _guard(repo)
    got = json.loads((repo / "health.json").read_text())["sources"]
    assert got[0]["status"] == "degraded" and got[0]["status_label"] == "Using saved data"
    assert got[0]["note"] == "Using saved data: stats.nba.com was slow; using the last saved copy"
    assert got[1]["status"] == "unavailable" and got[1]["note"] == "paywalled; not used"   # site nav "Data issue" condition
