"""Dec 15 2026 backend audit: started games leave every side feed, the guard never lets a backup card replace a posted
card, the box writes its own status message."""
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ci"))
import guard_feeds  # noqa: E402
from betting_model import feed  # noqa: E402


def _w(d, name, doc):
    (d / name).write_text(json.dumps(doc))


def test_side_feeds_drop_started_games(tmp_path):
    now = dt.datetime(2026, 12, 15, 8, 30, tzinfo=dt.timezone.utc)      # Dec 15, 12:30 AM PT
    done = "Toronto Raptors at Charlotte Hornets"                         # tipped Dec 14 4 PM PT
    live = "Denver Nuggets at Portland Trail Blazers"                     # Dec 15 8 PM PT
    _w(tmp_path, "games.json", {"updated_at": "x", "games": [{"sport": "NBA", "game": live, "tip_time": "2026-12-15T20:00-08:00"}]})
    _w(tmp_path, "odds_check.json", {"updated_at": "x", "games": [
        {"sport": "NBA", "game": done, "tip_time": "2026-12-14T16:00-08:00"},
        {"sport": "NBA", "game": "Recent at Start", "tip_time": "2026-12-14T23:30-08:00"},     # 1 hour ago: inside the 2 h grace
        {"sport": "NBA", "game": live, "tip_time": "2026-12-15T20:00-08:00"}]})
    _w(tmp_path, "injuries.json", {"updated_at": "x", "games": [{"sport": "NBA", "game": done, "notes": []},
                                                                {"sport": "NBA", "game": live, "notes": []},
                                                                {"sport": "NBA", "game": "Unknown at Game", "notes": []}]})
    _w(tmp_path, "player_props.json", {"updated_at": "x", "props": [{"sport": "NBA", "game": done}, {"sport": "NBA", "game": live}]})
    _w(tmp_path, "public.json", {"updated_at": "x", "games": [
        {"sport": "NBA", "game": "A at B", "tip_time": "Mon Dec 14, 5:15 PM PT"},
        {"sport": "NBA", "game": live, "tip_time": "Tue Dec 15, 8:00 PM PT"}]})
    _w(tmp_path, "moves.json", {"updated_at": "x", "moves": [{"sport": "NBA", "game": done, "tip_time": "2026-12-14T16:00-08:00"}],
                                "opening_value": [{"sport": "NBA", "game": live, "tip_time": "2026-12-15T20:00-08:00"}]})
    st = feed.prune_started_feeds(tmp_path, now=now)
    # Dec 22 2026: injuries/props keep today's started games until the end of the Pacific day; earlier days are dropped
    assert st["injuries_previous_days_dropped"] == 1 and st["player_props_previous_days_dropped"] == 1
    assert st["public_started_dropped"] == 1 and st["moves_started_dropped"] == 1 and st["odds_check_started_dropped"] == 1
    inj = json.loads((tmp_path / "injuries.json").read_text())
    assert [g["game"] for g in inj["games"]] == [live, "Unknown at Game"]       # unknown tip time: kept
    assert [g["game"] for g in json.loads((tmp_path / "odds_check.json").read_text())["games"]] == ["Recent at Start", live]
    assert json.loads((tmp_path / "injuries.json").read_text())["updated_at"] == "x"
    assert feed.prune_started_feeds(tmp_path, now=now) == {"games_dropped": 0, "football_dropped": 0, "flags_dropped": 0}   # idempotent


def test_keep_posted_picks_rules():
    box = {"date": "2026-12-15", "picks": [{}], "updated_at": "a"}
    mid = {"date": "2026-12-15", "source": "github-backup", "card": "midnight"}
    am10 = {"date": "2026-12-15", "source": "github-backup", "card": "10am"}
    assert guard_feeds.keep_posted_picks(box, mid) is True            # backup never replaces the box's card
    assert guard_feeds.keep_posted_picks(am10, mid) is True           # midnight never replaces 10 AM
    assert guard_feeds.keep_posted_picks(mid, am10) is False          # 10 AM replaces midnight
    assert guard_feeds.keep_posted_picks(mid, box) is False           # the box may replace a backup card
    assert guard_feeds.keep_posted_picks({"date": "2026-12-15"}, {"date": "2026-12-14", "source": "github-backup"}) is True
    assert guard_feeds.keep_posted_picks({"date": "2026-12-14"}, mid) is False


def test_guard_restores_box_picks_over_backup(tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    def git(*a):
        subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, text=True)
    git("init", "-q"); git("config", "user.email", "t@e.com"); git("config", "user.name", "t")
    box = {"date": "2026-12-15", "updated_at": "2026-12-15T18:10:00Z", "picks": []}
    bk = {"date": "2026-12-15", "updated_at": "2026-12-15T18:50:00Z", "picks": [], "source": "github-backup", "card": "10am"}
    (repo / "picks.json").write_text(json.dumps(box)); git("add", "picks.json"); git("commit", "-q", "-m", "o")
    (repo / "picks.json").write_text(json.dumps(bk))        # newer updated_at, but a backup card
    r = subprocess.run([sys.executable, str(ROOT / "ci" / "guard_feeds.py"), "--ref", "HEAD", "--repo", str(repo)],
                       check=True, capture_output=True, text=True)
    assert "outranks" in r.stdout
    assert json.loads((repo / "picks.json").read_text()) == box


def test_box_status_message_is_fresh(tmp_path):
    (tmp_path / "status.json").write_text(json.dumps({"updated_at": "x", "message": "Automatic backup refresh 8:45 PM PT (GitHub Actions backup)",
                                                     "source": "github-actions"}))
    subprocess.run([sys.executable, str(ROOT / "ci" / "write_status.py"), "--source", "locksai-box", "--repo", str(tmp_path)],
                   check=True, capture_output=True, text=True)
    doc = json.loads((tmp_path / "status.json").read_text())
    assert doc["source"] == "locksai-box" and doc["message"].startswith("locksAI update ") and "backup" not in doc["message"]
    subprocess.run([sys.executable, str(ROOT / "ci" / "write_status.py"), "--source", "github-actions", "--message", "m", "--repo", str(tmp_path)],
                   check=True, capture_output=True, text=True)
    assert json.loads((tmp_path / "status.json").read_text())["message"] == "m"


def test_near_close_keeps_published_closes(tmp_path):
    import near_close
    now = dt.datetime(2026, 12, 15, 20, 0, tzinfo=dt.timezone.utc)
    old = {"games": [
        {"sport": "NBA", "game": "A at B", "start_time": "2026-12-14T16:00-08:00", "close_total": 220.5},     # kept
        {"sport": "NBA", "game": "C at D", "start_time": "2026-12-10T16:00-08:00", "close_total": 1.0},       # older than 3 days: dropped
        {"sport": "NBA", "game": "E at F", "start_time": "2026-12-15T10:00-08:00", "close_total": 1.0}]}    # rebuilt below
    (tmp_path / "closing.json").write_text(json.dumps(old))
    new = {"updated_at": "x", "note": "n", "games": [{"sport": "NBA", "game": "E at F", "start_time": "2026-12-15T10:00-08:00", "close_total": 9.5}]}
    out = near_close.carry_published_closes(tmp_path / "closing.json", new, now)
    assert [(g["game"], g["close_total"]) for g in out["games"]] == [("A at B", 220.5), ("E at F", 9.5)]
    assert near_close.carry_published_closes(tmp_path / "missing.json", new, now) == new

