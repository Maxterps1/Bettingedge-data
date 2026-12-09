"""ESPN injury source health name/migration, injury fetch robustness, and doubled ESPN team names."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from betting_model import health, injuries  # noqa: E402
from betting_model.teamnames import clean_team_name  # noqa: E402


def test_clean_team_name_fixes_doubled_schools_only():
    assert clean_team_name({"displayName": "Wheaton (MA) WHEATON (MA)", "shortDisplayName": "Wheaton (MA)",
                            "location": "Wheaton (MA)", "name": "WHEATON (MA)", "abbreviation": "WCMA"}) == "Wheaton (MA)"
    assert clean_team_name({"displayName": "Cornerstone CORNERSTNE", "shortDisplayName": "Cornerstone",
                            "location": "Cornerstone", "name": "CORNERSTNE"}) == "Cornerstone"
    assert clean_team_name({"displayName": "McPherson McPHERSON", "location": "McPherson", "name": "McPHERSON"}) == "McPherson"
    assert clean_team_name({"displayName": "Oklahoma Panhandle PANHANDLE ST", "location": "Oklahoma Panhandle",
                            "name": "PANHANDLE ST"}) == "Oklahoma Panhandle"
    # normal names unchanged
    assert clean_team_name({"displayName": "Brown Bears", "location": "Brown", "name": "Bears"}) == "Brown Bears"
    assert clean_team_name({"displayName": "Utah Jazz", "location": "Utah", "name": "Jazz"}) == "Utah Jazz"
    assert clean_team_name({"displayName": "UConn Huskies", "location": "UConn", "name": "Huskies"}) == "UConn Huskies"
    assert clean_team_name({"displayName": "Canada", "location": "Canada", "name": "Canada"}) == "Canada"
    assert clean_team_name({"displayName": "TBD", "location": "TBD", "name": "TBD"}) == "TBD"
    assert clean_team_name({"displayName": "Texas A&M Aggies"}) == "Texas A&M Aggies"
    assert clean_team_name({}) == ""


def _event(team_h, team_a):
    return {"date": "2026-12-09T00:00Z", "competitions": [{"status": {"type": {"completed": True}}, "competitors": [
        {"homeAway": "home", "team": team_h, "score": "70"}, {"homeAway": "away", "team": team_a, "score": "60"}]}]}


def test_espn_slate_and_finals_use_clean_names(monkeypatch):
    import datetime as dt
    from betting_model import source_merge
    wh = {"displayName": "Wheaton (MA) WHEATON (MA)", "location": "Wheaton (MA)", "name": "WHEATON (MA)", "abbreviation": "WCMA"}
    br = {"displayName": "Brown Bears", "location": "Brown", "name": "Bears", "abbreviation": "BRWN"}
    monkeypatch.setattr(source_merge, "get_json", lambda *a, **k: {"events": [_event(br, wh)]})
    s = source_merge.espn_slate("ncaab", dt.date(2026, 12, 8))
    assert s[0]["home"] == "Brown Bears" and s[0]["away"] == "Wheaton (MA)"
    f = source_merge.espn_finals("ncaab", dt.date(2026, 12, 8))
    assert f[0]["away"] == "Wheaton (MA)"


def test_injury_source_renamed_and_stale_placeholder_removed():
    assert "ESPN injury reports (NBA, NHL, NFL, NCAAF)" in health.SOURCES
    st = {"ESPN injury reports (NBA, NHL)": {"last_ok": "2026-12-09T04:00:42+00:00", "last_ok_pt": "Dec 8, 8:00 PM PT"},
          "ESPN injury reports (NBA, NHL, NFL, NCAAF)": {}, "Some gone source": {}, "NBA official injury report": {"last_ok": "x"}}
    out = health.migrate_status(st)
    assert out["ESPN injury reports (NBA, NHL, NFL, NCAAF)"]["last_ok"] == "2026-12-09T04:00:42+00:00"
    assert "ESPN injury reports (NBA, NHL)" not in out and "Some gone source" not in out
    assert out["NBA official injury report"] == {"last_ok": "x"}


def test_update_status_records_espn_injury_success(tmp_path, monkeypatch):
    monkeypatch.setattr(health, "STATE", tmp_path / "source_status.json")
    health.STATE.write_text('{"ESPN injury reports (NBA, NHL, NFL, NCAAF)": {}}')
    monkeypatch.setattr(health, "SUCCESSES", {"ESPN nba injuries": 1})
    st = health.update_status()
    assert st["ESPN injury reports (NBA, NHL, NFL, NCAAF)"]["last_ok"]


def test_espn_reports_parses_and_fails_gracefully(monkeypatch):
    import betting_model.fetch as fetch
    doc = {"injuries": [{"displayName": "Atlanta Hawks", "injuries": [
        {"status": "Out", "date": "d", "athlete": {"displayName": "A B", "links": [{"href": "https://x/player/_/id/123/a-b"}]},
         "details": {"type": "Knee"}}]}]}
    monkeypatch.setattr(fetch, "get_json", lambda *a, **k: doc)
    r = injuries.espn_reports("nba")
    assert len(r) == 1 and r[0]["pid"] == "123" and r[0]["team"] == "Atlanta Hawks" and r[0]["play_prob"] == 0.0
    monkeypatch.setattr(fetch, "get_json", lambda *a, **k: None)
    assert injuries.espn_reports("nba") == []
    monkeypatch.setattr(fetch, "get_json", lambda *a, **k: {"injuries": "bad"})
    assert injuries.espn_reports("nba") == []
    monkeypatch.setattr(fetch, "get_json", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down")))
    assert injuries.espn_reports("nba") == []
