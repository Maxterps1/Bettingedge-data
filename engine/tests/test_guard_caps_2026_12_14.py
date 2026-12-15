"""Dec 14 2026: backup runs failed validation (moves.json opening_value 21 > cap 20) because the guard restored lost
upcoming rows on top of a full list; the guard now trims to the feed caps. Also: finished games in text tip-time form."""
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ci"))
import guard_feeds  # noqa: E402


def test_upcoming_parses_text_tip_times():
    now = dt.datetime(2026, 12, 15, 5, 40, tzinfo=dt.timezone.utc)   # Dec 14, 9:40 PM PT
    assert guard_feeds.upcoming({"tip_time": "Mon Dec 14, 5:15 PM PT"}, now) is False
    assert guard_feeds.upcoming({"tip_time": "Tue Dec 15, 2:30 PM PT"}, now) is True


def test_guard_trims_restored_rows_to_cap(tmp_path):
    def row(sport, i):
        return {"sport": sport, "game": f"A{i} at B{i}", "tip_time": "Tue Dec 15, 2:30 PM PT"}
    old = {"updated_at": "2026-12-14T20:00:00Z", "moves": [], "opening_value": [row("NHL", 99)]}
    new = {"updated_at": "2026-12-14T21:00:00Z", "moves": [], "opening_value": [row("NCAAB", i) for i in range(20)]}
    repo = tmp_path / "r"
    repo.mkdir()
    def git(*a):
        subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, text=True)
    git("init", "-q"); git("config", "user.email", "t@e.com"); git("config", "user.name", "t")
    (repo / "moves.json").write_text(json.dumps(old)); git("add", "moves.json"); git("commit", "-q", "-m", "o")
    (repo / "moves.json").write_text(json.dumps(new))
    import os
    subprocess.run([sys.executable, str(ROOT / "ci" / "guard_feeds.py"), "--ref", "HEAD", "--repo", str(repo)],
                   check=True, capture_output=True, text=True, env={**os.environ, "GUARD_NOW": "2026-12-14T22:00:00Z"})
    got = json.loads((repo / "moves.json").read_text())
    assert len(got["opening_value"]) == 20
