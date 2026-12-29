"""Dec 22 2026 parity-audit backend fixes: Odds API budget text on backup runs, injuries/props for tomorrow and
today's started games kept through the Pacific day, and the guard no longer restoring started model flags."""
import datetime as dt
import json
import subprocess
from pathlib import Path

from betting_model import feed, health, side_feeds

PT = dt.timezone(dt.timedelta(hours=-8))


def _w(d, name, doc):
    (Path(d) / name).write_text(json.dumps(doc))


def test_side_feeds_keep_started_games_until_end_of_pt_day(tmp_path):
    evening = dt.datetime(2026, 12, 23, 4, 0, tzinfo=dt.timezone.utc)        # Dec 22, 8:00 PM PT
    _w(tmp_path, "closing.json", {"updated_at": "x", "games": [
        {"sport": "NBA", "game": "A at B", "start_time": "2026-12-22T16:00-08:00"},
        {"sport": "NBA", "game": "C at D", "start_time": "2026-12-21T19:00-08:00"}]})
    _w(tmp_path, "games.json", {"updated_at": "x", "games": [
        {"sport": "NBA", "game": "E at F", "tip_time": "2026-12-23T19:00-08:00"}]})
    rows = [{"sport": "NBA", "game": g, "notes": []} for g in ("A at B", "C at D", "E at F")]
    _w(tmp_path, "injuries.json", {"updated_at": "x", "games": rows})
    _w(tmp_path, "player_props.json", {"updated_at": "x", "props": [{"sport": "NBA", "game": g} for g in ("A at B", "C at D", "E at F")]})
    feed.prune_started_side_feeds(tmp_path, evening)
    inj = [g["game"] for g in json.loads((tmp_path / "injuries.json").read_text())["games"]]
    props = [g["game"] for g in json.loads((tmp_path / "player_props.json").read_text())["props"]]
    assert inj == ["A at B", "E at F"] and props == ["A at B", "E at F"]   # started today kept, yesterday dropped
    morning = dt.datetime(2026, 12, 23, 9, 0, tzinfo=dt.timezone.utc)       # Dec 23, 1:00 AM PT
    feed.prune_started_side_feeds(tmp_path, morning)
    assert [g["game"] for g in json.loads((tmp_path / "injuries.json").read_text())["games"]] == ["E at F"]


def test_loose_tip_matches_spelling_and_order():
    t = dt.datetime(2026, 12, 22, 19, 0, tzinfo=PT)
    tips = {("NCAAB", "uc davis aggies at seattle redhawks"): t,
            ("NCAAB", "eastern washington eagles at washington state cougars"): t}
    assert side_feeds._loose_tip(("NCAAB", "uc davis aggies at seattle u redhawks"), tips) == t
    assert side_feeds._loose_tip(("NCAAB", "washington state cougars at eastern washington eagles"), tips) == t
    assert side_feeds._loose_tip(("NBA", "uc davis aggies at seattle u redhawks"), tips) is None


def _git(repo, *a, date=None):
    env = None
    if date:
        import os
        env = dict(os.environ, GIT_AUTHOR_DATE=date, GIT_COMMITTER_DATE=date)
    subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, env=env)


def test_backup_health_reads_real_budget_from_published_history(tmp_path, monkeypatch):
    repo = tmp_path
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    good = {"sources": [{"name": "The Odds API (Pinnacle + US books)", "note":
            "97 games fetched; Free tier: 473 of 500 monthly requests left; budget guard 15/15 credits used today, reserve floor 40"}]}
    bad = {"sources": [{"name": "The Odds API (Pinnacle + US books)", "note":
           "0 games fetched; Free tier: ? of 500 monthly requests left; budget guard 0/15 credits used today, reserve floor 40; key not set on this runner"}]}
    _w(repo, "health.json", good)
    _git(repo, "add", "health.json")
    today_pt = dt.datetime.now(dt.timezone.utc).astimezone(health.TZ).date()
    base = dt.datetime.combine(today_pt, dt.time(12, 0), tzinfo=health.TZ)   # midday PT today
    _git(repo, "commit", "-q", "-m", "live", date=base.isoformat())
    _w(repo, "health.json", bad)
    _git(repo, "commit", "-q", "-am", "backup", date=(base + dt.timedelta(hours=1)).isoformat())
    monkeypatch.setattr(health, "_health_git_roots", lambda: [repo])
    now = base + dt.timedelta(hours=2)                                        # same Pacific day as the commits
    assert health.published_budget(now) == {"remaining": 473, "daily_used": 15}
    nxt = now + dt.timedelta(days=1)                                          # next Pacific day: daily resets
    if nxt.astimezone(health.TZ).month == now.astimezone(health.TZ).month:
        assert health.published_budget(nxt) == {"remaining": 473, "daily_used": 0}
    from betting_model import odds_api
    monkeypatch.setattr(odds_api, "BUDGET", tmp_path / "missing.json")
    rem, used = health._budget_for_note({}, {})
    assert rem == 473


def test_guard_does_not_restore_started_model_flags(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("guard_feeds", Path(__file__).resolve().parent.parent / "ci" / "guard_feeds.py")
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    repo = tmp_path
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    dal = {"sport": "NBA", "game": "Dallas Mavericks @ Golden State Warriors", "model_line": 225.4}
    nfl = {"sport": "NFL", "game": "X @ Y"}
    _w(repo, "games.json", {"updated_at": "2026-12-23T02:00:00Z", "games": [{"sport": "NFL", "game": "X at Y"}]})
    _w(repo, "model.json", {"updated_at": "2026-12-23T02:17:46Z", "flags": [dal, nfl]})
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "ref")
    _w(repo, "model.json", {"updated_at": "2026-12-23T02:17:46Z", "flags": [nfl]})   # prune removed the started NBA flag
    guard.main.__globals__  # noqa
    subprocess.run(["python3", str(Path(guard.__file__)), "--ref", "HEAD", "--repo", str(repo)], check=True, capture_output=True)
    flags = json.loads((repo / "model.json").read_text())["flags"]
    assert dal not in flags
    # a sport lost by a source failure while its games are still on the board is still restored
    _w(repo, "games.json", {"updated_at": "2026-12-23T02:00:00Z", "games": [
        {"sport": "NFL", "game": "X at Y"}, {"sport": "NBA", "game": "Dallas Mavericks at Golden State Warriors"}]})
    subprocess.run(["python3", str(Path(guard.__file__)), "--ref", "HEAD", "--repo", str(repo)], check=True, capture_output=True)
    assert dal in json.loads((repo / "model.json").read_text())["flags"]


def test_fuzzy_tip_matches_college_spelling_variants_but_not_la_teams():
    t = dt.datetime(2026, 12, 22, 10, 0, tzinfo=PT)
    tips = {("NCAAB", "alabama a&m bulldogs at north carolina state wolfpack"): t,
            ("NCAAB", "liu sharks at san diego state aztecs"): t,
            ("NCAAB", "umbc retrievers at grand canyon antelopes"): t,
            ("NCAAB", "oklahoma sooners at southern methodist mustangs"): t,
            ("NCAAB", "tennessee-martin skyhawks at davidson wildcats"): t,
            ("NBA", "denver nuggets at los angeles lakers"): t}
    assert side_feeds._row_tip({"sport": "NCAAB", "game": "Alabama A&M Bulldogs at NC State Wolfpack"}, tips, None) == t
    assert side_feeds._row_tip({"sport": "NCAAB", "game": "Long Island University Sharks at San Diego State Aztecs"}, tips, None) == t
    assert side_feeds._row_tip({"sport": "NCAAB", "game": "UMBC Retrievers at Grand Canyon Lopes"}, tips, None) == t
    assert side_feeds._row_tip({"sport": "NCAAB", "game": "Oklahoma Sooners at SMU Mustangs"}, tips, None) == t
    assert side_feeds._row_tip({"sport": "NCAAB", "game": "UT Martin Skyhawks at Davidson Wildcats"}, tips, None) == t
    assert side_feeds._row_tip({"sport": "NBA", "game": "Denver Nuggets at Los Angeles Clippers"}, tips, None) is None
