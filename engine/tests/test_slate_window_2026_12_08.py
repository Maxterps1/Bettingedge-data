"""Regression tests for the Dec 8 2026 10:26 AM PT bug: a box run_daily.py wrote a today-only games.json (55 games)
while the GitHub Actions backup had today+tomorrow (96 games), and model.json lost its NFL/NCAAF/UFC flags and
totals_leans. The stashed box copy was git stash@{0} in the data repo."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GUARD = ROOT / "ci" / "guard_feeds.py"


def _game(sport, game, tip, **extra):
    row = {"sport": sport, "game": game, "tip_time": tip, "locksai_margin": "X -1.0", "locksai_total": "140.0",
           "locksai_win_prob_home": "55%", "market_spread": "-1.5", "market_total": "141.5", "agreement": "agree"}
    row.update(extra)
    return row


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


def _run_guard(repo: Path):
    return subprocess.run([sys.executable, str(GUARD), "--ref", "HEAD", "--repo", str(repo)],
                          check=True, capture_output=True, text=True,
                          env={**os.environ, "GUARD_NOW": "2026-12-08T18:30:00Z"}).stdout


ORIGIN_GAMES = {"updated_at": "2026-12-08T18:16:19Z", "games": [
    _game("NCAAB", "Bucknell Bison at UMBC Retrievers", "2026-12-08T15:00-08:00"),
    _game("NHL", "New York Rangers at Carolina Hurricanes", "2026-12-08T16:00-08:00"),
    _game("NCAAB", "Duke Blue Devils at Kansas Jayhawks", "2026-12-09T16:00-08:00"),
    _game("NCAAB", "Baylor Bears at Iowa State Cyclones", "2026-12-09T18:00-08:00"),
    _game("NHL", "Seattle Kraken at San Jose Sharks", "2026-12-09T19:00-08:00"),
]}


def test_guard_restores_tomorrow_games_when_today_is_present(tmp_path):
    repo = _repo(tmp_path, {"games.json": ORIGIN_GAMES})
    today_only = {"updated_at": "2026-12-08T18:26:06Z", "games": ORIGIN_GAMES["games"][:2]}   # newer, today only
    (repo / "games.json").write_text(json.dumps(today_only, indent=2) + "\n")
    out = _run_guard(repo)
    got = json.loads((repo / "games.json").read_text())
    names = {(g["sport"], g["game"]) for g in got["games"]}
    assert names == {(g["sport"], g["game"]) for g in ORIGIN_GAMES["games"]}
    assert "2026-12-09" in out and "restored 3" in out
    tips = [g["tip_time"] for g in got["games"]]
    assert tips == sorted(tips)
    assert got["updated_at"] == "2026-12-08T18:26:06Z"   # newer run time kept


def test_guard_does_not_duplicate_or_touch_complete_slate(tmp_path):
    repo = _repo(tmp_path, {"games.json": ORIGIN_GAMES})
    newer = {"updated_at": "2026-12-08T18:40:00Z", "games": [dict(g) for g in ORIGIN_GAMES["games"]]}
    (repo / "games.json").write_text(json.dumps(newer, indent=2) + "\n")
    before = (repo / "games.json").read_text()
    _run_guard(repo)
    assert (repo / "games.json").read_text() == before


def test_guard_does_not_resurrect_started_games(tmp_path):
    past = {"updated_at": "2020-01-01T00:00:00Z", "games": [
        _game("NCAAB", "A at B", "2020-01-01T10:00-08:00"),
        _game("NCAAB", "C at D", "2020-01-02T10:00-08:00")]}
    repo = _repo(tmp_path, {"games.json": past})
    (repo / "games.json").write_text(json.dumps({"updated_at": "2020-01-01T01:00:00Z", "games": []}) + "\n")
    _run_guard(repo)
    assert json.loads((repo / "games.json").read_text())["games"] == []


def test_guard_restores_model_totals_leans_and_lost_flag_sports(tmp_path):
    origin_model = {"updated_at": "2026-12-08T18:09:14Z", "model": "locksAI",
                    "record": {"wins": 2, "losses": 8, "pushes": 0},
                    "flags": [{"sport": "NCAAB", "game": "A @ B"}, {"sport": "NFL", "game": "C @ D"},
                              {"sport": "UFC", "game": "E vs F"}],
                    "totals_leans": [{"sport": "NCAAB", "game": "A at B"}], "totals_leans_note": "note"}
    repo = _repo(tmp_path, {"model.json": origin_model})
    box = {k: v for k, v in origin_model.items() if not k.startswith("totals_leans")}
    box["updated_at"] = "2026-12-08T18:26:06Z"
    box["flags"] = [{"sport": "NCAAB", "game": "A @ B"}]
    (repo / "model.json").write_text(json.dumps(box, indent=2) + "\n")
    _run_guard(repo)
    got = json.loads((repo / "model.json").read_text())
    assert got["totals_leans"] == origin_model["totals_leans"]
    assert {f["sport"] for f in got["flags"]} == {"NCAAB", "NFL", "UFC"}


def test_run_daily_rebuilds_today_tomorrow_slate():
    """run_daily.py must end its feed block with export_slate_games.py so a box run keeps tomorrow's games."""
    src = (ROOT / "run_daily.py").read_text()
    feed_block = src[src.index("# ---------------- JSON feed"):]
    assert '"export_slate_games.py"' in feed_block
    assert feed_block.index("refresh_edge_and_leans(feed_dir)") < feed_block.index('"export_slate_games.py"')


def test_box_push_runs_guard_before_manifest():
    src = (ROOT / "ci" / "box_push.sh").read_text()
    assert "guard_feeds.py" in src
    assert src.index("guard_feeds.py") < src.index('manifest.py" --repo')
