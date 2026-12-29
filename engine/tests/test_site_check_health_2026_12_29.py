import json
import time


def test_final_board_recomputes_health_coverage(tmp_path, monkeypatch):
    from betting_model import config, results_feed
    cache = tmp_path / "cache"
    monkeypatch.setattr(config, "CACHE", cache)
    repo = tmp_path / "repo"
    repo.mkdir()
    board = [{"sport": "NBA", "game": "Away Team at Home Team"},
             {"sport": "NHL", "game": "Other Away at Other Home"}]
    (repo / "games.json").write_text(json.dumps({"games": board}))
    (repo / "health.json").write_text(json.dumps({"coverage": {"games_total": 1}}))
    snaps = [
        {"sport": "NBA", "away": "Away Team", "home": "Home Team", "open_spread_home": -3},
        {"sport": "NHL", "away": "Other Away", "home": "Other Home", "ml_tickets_home": 60},
    ]
    tilts = [{"sport": "NHL", "away": "Other Away", "home": "Other Home", "has_report": True, "goalie_info": True}]
    results_feed.save_coverage_inputs(snaps, tilts, repo)
    cov = results_feed.refresh_coverage(repo)
    assert cov["games_total"] == 2
    assert cov["games_with_injury_data"] == 1
    assert cov["games_with_opening_line"] == 1
    assert cov["games_with_public_split"] == 1
    assert cov["games_with_goalie_or_lineup_info"] == 1
    assert json.loads((repo / "health.json").read_text())["coverage"] == cov


def test_props_health_does_not_degrade_for_unposted_tomorrow(tmp_path, monkeypatch):
    from betting_model import fanduel, health
    p = tmp_path / "pf.json"
    p.write_text(json.dumps({"built_at": time.time(), "fanduel_lines": 10, "an_lines": 20,
                             "an_problem": "had not posted lines for this date yet"}))
    monkeypatch.setattr(fanduel, "PROPS_STATE", p)
    rows = [{"name": "Action Network player props page", "status": "ok", "last_ok": "", "note": ""}]
    health._apply_fallback_notes(rows)
    assert rows[0]["status"] == "ok"
    monkeypatch.setattr(fanduel, "prop_lines_for_date", lambda sport, stat, date: {"A B": 10.5})
    fanduel.merged_prop_lines("nba", "pts", "2026-12-29", lambda s, st, d: ({}, "prop page unavailable"))
    rows = [{"name": "Action Network player props page", "status": "ok", "last_ok": "", "note": ""}]
    health._apply_fallback_notes(rows)
    assert rows[0]["status"] == "degraded"
    assert "did not respond" in rows[0]["note"]
