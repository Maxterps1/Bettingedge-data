import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ci"))
import guard_feeds as g

NOW = dt.datetime(2026, 12, 29, 8, 30, tzinfo=dt.timezone.utc)


def game(name, tip):
    return {"sport": "NCAAB", "game": name, "tip_time": tip}


def test_rescheduled_game_is_not_restored_but_missing_game_is():
    moved = game("Akron Zips at Massachusetts Minutemen", "2026-12-30T15:00-08:00")
    old = {"games": [game("Akron Zips at Massachusetts Minutemen", "2026-12-29T16:00-08:00"),
                     game("Duke Blue Devils at Kansas Jayhawks", "2026-12-29T17:00-08:00")]}
    new = {"games": [moved]}
    assert g.restore_missing_days("games", "games", new, old, "HEAD", NOW)
    assert [x["tip_time"] for x in new["games"] if x["game"].startswith("Akron")] == [moved["tip_time"]]
    assert any(x["game"].startswith("Duke") for x in new["games"])

    clean = {"games": [moved]}
    assert not g.restore_missing_days("games", "games", clean, {"games": [old["games"][0]]}, "HEAD", NOW)
