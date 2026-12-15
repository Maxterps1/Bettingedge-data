"""Dec 8 2026: public.json leaves out games whose public betting splits are entirely blank (the site showed them as
empty rows). Rows with only some splits stay, and the guard must not put the blank rows back from origin."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import monitor

ROOT = Path(__file__).resolve().parent.parent
GUARD = ROOT / "ci" / "guard_feeds.py"
SPLIT_KEYS = ("spread_tickets_home", "spread_money_home", "ml_tickets_home", "ml_money_home",
              "total_over_tickets", "total_over_money")


def _snap(home, away, **splits):
    s = {"sport": "ncaab", "home": home, "away": away, "start_utc": "2026-12-09T20:00:00Z"}
    s.update({k: None for k in SPLIT_KEYS})
    s.update(splits)
    return s


def test_public_games_drops_fully_blank_rows_keeps_partial():
    snaps = [
        _snap("Brown Bears", "Wheaton Lyons"),                                           # nothing posted
        _snap("Zero State", "Zero Tech", spread_tickets_home=0, spread_money_home=0),     # 0/0 = missing
        _snap("Xavier Musketeers", "Purdue Fort Wayne Mastodons", ml_tickets_home=3, ml_money_home=4),  # partial
        _snap("Maryland Terrapins", "Michigan State Spartans", spread_tickets_home=13, spread_money_home=4,
              ml_tickets_home=7, ml_money_home=5),
    ]
    rows = monitor.public_games(snaps)
    games = [r["game"] for r in rows]
    assert not any("Wheaton" in g or "Zero Tech" in g for g in games)
    assert len(rows) == 2
    partial = next(r for r in rows if "Xavier" in r["game"])
    assert partial["ml_tickets_home"] == "3%" and partial["spread_tickets_home"] == ""
    assert all("Public split not posted yet" not in r["note"] for r in rows)


def test_public_games_all_blank_gives_empty_list():
    assert monitor.public_games([_snap("A", "B"), _snap("C", "D")]) == []


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)


def _row(sport, game, **splits):
    r = {"sport": sport, "game": game, "tip_time": "Wed Dec 9, 5:00 PM PT"}
    r.update({k: "" for k in SPLIT_KEYS})
    r.update(splits)
    r["note"] = "x"
    return r


def _guard_repo(tmp_path, origin_rows, new_rows):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "public.json").write_text(json.dumps({"updated_at": "2026-12-09T04:00:00Z", "games": origin_rows}))
    _git(repo, "add", "public.json")
    _git(repo, "commit", "-q", "-m", "origin")
    (repo / "public.json").write_text(json.dumps({"updated_at": "2026-12-09T04:30:00Z", "games": new_rows}))
    subprocess.run([sys.executable, str(GUARD), "--ref", "HEAD", "--repo", str(repo)],
                   check=True, capture_output=True, text=True, env={**os.environ, "GUARD_NOW": "2026-12-09T04:30:00Z"})
    return json.loads((repo / "public.json").read_text())["games"]


def test_guard_does_not_restore_blank_public_rows_of_missing_sport(tmp_path):
    origin = [_row("NCAAB", "A at B"), _row("NCAAB", "C at D"), _row("NHL", "E at F", ml_tickets_home="60%")]
    new = [_row("NHL", "E at F", ml_tickets_home="61%")]
    rows = _guard_repo(tmp_path, origin, new)
    assert [r["sport"] for r in rows] == ["NHL"]


def test_guard_still_restores_public_rows_with_splits_of_missing_sport(tmp_path):
    origin = [_row("NCAAB", "A at B"), _row("NCAAB", "C at D", spread_tickets_home="55%", spread_money_home="50%"),
              _row("NHL", "E at F", ml_tickets_home="60%")]
    new = [_row("NHL", "E at F", ml_tickets_home="61%")]
    rows = _guard_repo(tmp_path, origin, new)
    ncaab = [r["game"] for r in rows if r["sport"] == "NCAAB"]
    assert ncaab == ["C at D"]


def test_moves_text_when_public_row_missing_matches_blank_row_wording(tmp_path):
    from betting_model.feed import fix_moves_public_text
    (tmp_path / "public.json").write_text(json.dumps({"updated_at": "x", "games": []}))
    (tmp_path / "moves.json").write_text(json.dumps({"updated_at": "x", "moves": [
        {"sport": "NCAAB", "game": "A at B", "market": "spread", "public_vs_sharp": "Public split not available", "why": "w"},
        {"sport": "NCAAB", "game": "C at D", "market": "total", "public_vs_sharp": "Public split not available", "why": "w"},
    ], "opening_value": []}))
    assert fix_moves_public_text(tmp_path) == 2
    mv = json.loads((tmp_path / "moves.json").read_text())["moves"]
    assert mv[0]["public_vs_sharp"] == "No public split for the spread"
    assert mv[1]["public_vs_sharp"] == "No public split for the total"
