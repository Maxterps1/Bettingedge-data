"""Dec 21 2026: ESPN NBA box-score fallback, NCAAB ratings backup, FanDuel props fallback, Pinnacle check inputs."""
import gzip
import json
import sqlite3

import pandas as pd
import pytest

from betting_model import fanduel, health, nba_stats, ncaab_backup, pinnacle_anchor


def _summary(home="LAL", away="NO"):
    def team(ab, ha, fg, ft, oreb, tov, ttov):
        return {"team": {"abbreviation": ab}, "homeAway": ha, "statistics": [
            {"name": "fieldGoalsMade-fieldGoalsAttempted", "displayValue": fg},
            {"name": "freeThrowsMade-freeThrowsAttempted", "displayValue": ft},
            {"name": "offensiveRebounds", "displayValue": oreb},
            {"name": "turnovers", "displayValue": tov},
            {"name": "totalTurnovers", "displayValue": ttov}]}
    return {"boxscore": {"teams": [team(away, "away", "39-87", "17-21", "14", "17", "17"),
                                 team(home, "home", "43-84", "13-19", "10", "18", "19")]}}


def test_parse_espn_team_box_matches_nba_fields():
    rows = nba_stats.parse_espn_team_box(_summary(), "1", "2026-27", "2026-12-14", 4)
    assert len(rows) == 2
    home = [r for r in rows if r[5] == 1][0]
    # game_id, season, date, team, opp, home, mins, fga, oreb, tov, fta, pts
    assert home[3] == "LAL" and home[4] == "NOP"          # ESPN NO -> NBA NOP
    assert home[6] == 240.0
    assert home[7] == 84.0 and home[8] == 10.0 and home[9] == 19.0 and home[10] == 19.0
    ot = nba_stats.parse_espn_team_box(_summary("GS", "NY"), "2", "2026-27", "2026-12-14", 6)
    assert ot[0][6] == 290.0                               # two overtimes
    assert {r[3] for r in ot} == {"GSW", "NYK"}


def test_parse_espn_team_box_incomplete():
    assert nba_stats.parse_espn_team_box({"boxscore": {"teams": []}}, "1", "2026-27", "2026-12-14", 4) == []


def _espn_log():
    rows = []
    teams = ["BOS", "NYK"]
    for i in range(6):
        d = f"2026-12-{i + 1:02d}"
        rows.append((f"espn{i}", "2026-27", d, "BOS", "NYK", 1, 240, 88, 10, 12, 20, 115))
        rows.append((f"espn{i}", "2026-27", d, "NYK", "BOS", 0, 240, 86, 9, 13, 22, 108))
    df = pd.DataFrame(rows, columns=["GAME_ID", "season", "date", "TEAM_ABBREVIATION", "opp", "h", "MIN", "FGA",
                                     "OREB", "TOV", "FTA", "PTS"])
    df["MATCHUP"] = [f"{t} vs. {o}" if h else f"{t} @ {o}" for t, o, h in zip(df.TEAM_ABBREVIATION, df.opp, df.h)]
    df["home"] = df.MATCHUP.str.contains(" vs. ")
    return df.drop(columns=["season", "opp", "h"]), teams


def test_current_season_falls_back_to_espn_when_stats_nba_is_stale(monkeypatch, tmp_path):
    espn, teams = _espn_log()
    monkeypatch.setattr(nba_stats, "FALLBACK_STATE", tmp_path / "fb.json")

    def fake_get(endpoint, params, max_age_s, ns, season=""):
        nba_stats.LAST_FETCH[season] = {"fresh": False, "cached_at": 0, "error": "ReadTimeout"}
        return None
    monkeypatch.setattr(nba_stats, "_get", fake_get)
    monkeypatch.setattr(nba_stats, "espn_team_game_log", lambda season, today=None: espn)
    log = nba_stats.team_game_log("2026-27", current=True)
    assert len(log) == 12 and set(log.TEAM_ABBREVIATION) == set(teams)
    st = nba_stats.fallback_state()
    assert st["active"] is True and st["games"] == 6 and st["latest_game"] == "2026-12-06"
    r = nba_stats.current_team_ratings(log)
    assert r.loc["BOS", "net"] > 0 > r.loc["NYK", "net"]


def test_stats_nba_stays_primary_when_fresh(monkeypatch, tmp_path):
    monkeypatch.setattr(nba_stats, "FALLBACK_STATE", tmp_path / "fb.json")
    headers = ["GAME_ID", "TEAM_ABBREVIATION", "GAME_DATE", "MATCHUP", "MIN", "FGA", "OREB", "TOV", "FTA", "PTS"]
    j = {"resultSets": [{"headers": headers, "rowSet": [["002", "BOS", "2026-12-01", "BOS vs. NYK", 240, 88, 10, 12, 20, 115],
                                                       ["002", "NYK", "2026-12-01", "NYK @ BOS", 240, 86, 9, 13, 22, 108]]}]}

    def fake_get(endpoint, params, max_age_s, ns, season=""):
        nba_stats.LAST_FETCH[season] = {"fresh": True, "cached_at": 0, "error": None}
        return j

    def boom(*a, **k):
        raise AssertionError("ESPN fallback must not run when stats.nba.com is fresh")
    monkeypatch.setattr(nba_stats, "_get", fake_get)
    monkeypatch.setattr(nba_stats, "espn_team_game_log", boom)
    log = nba_stats.team_game_log("2026-27", current=True)
    assert len(log) == 2 and nba_stats.fallback_state()["active"] is False


def test_health_reports_espn_fallback_active(monkeypatch, tmp_path):
    import time
    p = tmp_path / "fb.json"
    p.write_text(json.dumps({"active": True, "built_at": time.time(), "teams": 30, "games": 434,
                             "latest_game": "2026-12-21"}))
    monkeypatch.setattr(nba_stats, "FALLBACK_STATE", p)
    rows = [{"name": "stats.nba.com (NBA pace and efficiency)", "status": "down", "last_ok": "", "note": "stale"}]
    health._apply_fallback_notes(rows)
    assert rows[0]["status"] == "degraded" and "ESPN fallback active" in rows[0]["note"] and "30 teams" in rows[0]["note"]


def test_fanduel_college_prop_names_drop_team_suffix():
    assert fanduel.clean_prop_name("Malik Mack (PROV)") == "Malik Mack"
    assert fanduel.clean_prop_name("LeBron James") == "LeBron James"
    assert fanduel.clean_prop_name("Michael Porter Jr.") == "Michael Porter Jr."


def test_props_use_fanduel_when_action_network_is_empty(monkeypatch, tmp_path):
    monkeypatch.setattr(fanduel, "PROPS_STATE", tmp_path / "pf.json")
    monkeypatch.setattr(fanduel, "prop_lines_for_date", lambda sport, stat, date: {"Malik Mack": 13.5, "A B": 10.5})
    merged, note = fanduel.merged_prop_lines("ncaab", "pts", "2026-12-22", lambda s, st, d: ({}, "prop page unavailable"))
    assert merged == {"Malik Mack": 13.5, "A B": 10.5}
    st = fanduel.props_fallback_state()
    assert st["fanduel_lines"] == 2 and st["an_problem"] == "did not respond"
    rows = [{"name": "Action Network player props page", "status": "down", "last_ok": "", "note": "x"}]
    health._apply_fallback_notes(rows)
    assert rows[0]["status"] == "degraded" and "FanDuel direct is supplying player prop lines" in rows[0]["note"]


def test_haslametrics_name_matching():
    H = {"grambling st": 1, "miami fl": 2, "pv aandm": 3, "usc upstate": 4}
    assert ncaab_backup._hasla_team(H, ["Grambling"]) == 1
    assert ncaab_backup._hasla_team(H, ["Prairie View A&M"]) == 3
    assert ncaab_backup._hasla_team(H, ["South Carolina Upstate", "SC Upstate"]) == 4
    assert ncaab_backup._hasla_team(H, ["Duke"]) is None


def test_ncaab_backup_fills_upcoming_games_only_when_trank_stale(monkeypatch, tmp_path):
    monkeypatch.setattr(ncaab_backup, "STATE", tmp_path / "nb.json")
    monkeypatch.setattr(ncaab_backup, "barttorvik_status", lambda y=2027: {"fresh": False, "age_h": 40.0})
    monkeypatch.setattr(ncaab_backup, "espn_bpi", lambda: {"1": 20.0, "2": 0.0, "3": 5.0, "4": 1.0})
    monkeypatch.setattr(ncaab_backup, "haslametrics", lambda: {})
    monkeypatch.setattr(ncaab_backup, "ncaa_net", lambda: {})
    g = pd.DataFrame({"date": ["2026-12-20", "2026-12-22"], "completed": [True, False],
                      "home": ["A", "C"], "away": ["B", "D"], "home_name": ["A", "C"], "away_name": ["B", "D"],
                      "home_id": ["1", "3"], "away_id": ["2", "4"], "neutral": [False, False],
                      "trank_margin_home": [12.0, 1.0]})
    out = ncaab_backup.apply_backup(g, "2026-12-21")
    assert out.loc[0, "trank_margin_home"] == 12.0                       # finished game untouched
    assert out.loc[1, "trank_margin_home"] == pytest.approx((5.0 - 1.0) * 67.5 / 70 + 3.0, abs=0.01)
    st = ncaab_backup.backup_state()
    assert st["active"] and st["sources"] == ["ESPN BPI"]


def test_ncaab_backup_inactive_when_trank_fresh(monkeypatch, tmp_path):
    monkeypatch.setattr(ncaab_backup, "STATE", tmp_path / "nb.json")
    monkeypatch.setattr(ncaab_backup, "barttorvik_status", lambda y=2027: {"fresh": True, "age_h": 0.5})
    g = pd.DataFrame({"date": ["2026-12-22"], "completed": [False], "home": ["C"], "away": ["D"],
                      "home_id": ["3"], "away_id": ["4"], "neutral": [False], "trank_margin_home": [1.0]})
    out = ncaab_backup.apply_backup(g, "2026-12-21")
    assert out.loc[0, "trank_margin_home"] == 1.0 and ncaab_backup.backup_state()["active"] is False


def test_pinnacle_check_reads_committed_consensus_copies(tmp_path):
    sharp = tmp_path / "sharp.sqlite"
    con = sqlite3.connect(sharp)
    con.execute("CREATE TABLE ref (ts TEXT, sport TEXT, home TEXT, away TEXT, start TEXT, book TEXT, spread_home REAL, "
                "spread_odds TEXT, spread_other_odds TEXT, total REAL, over_odds TEXT, under_odds TEXT, ml_home TEXT, ml_away TEXT)")
    for ts in ("2026-12-20T18:00:00Z", "2026-12-20T22:00:00Z", "2026-12-21T00:30:00Z"):
        con.execute("INSERT INTO ref VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (ts, "nba", "Boston Celtics", "Miami Heat", "", "Pinnacle", -3.5, "-110", "-110", 220.5, "-110",
                     "-110", "-150", "130"))
    con.commit()
    con.close()
    hist = tmp_path
    (hist / "near_close").mkdir()
    cols = ["ts", "sport", "an_id", "start_utc", "home", "away", "status", "n_books", "spread_home", "spread_odds_home",
            "spread_odds_away", "total", "p_home"]
    cons = [["2026-12-20T17:00:00Z", "nba", 1, "2026-12-21T00:30:00.000Z", "Boston Celtics", "Miami Heat", "scheduled", 9,
             -3.0, -110, -110, 221.0, 0.58],
            ["2026-12-20T21:00:00Z", "nba", 1, "2026-12-21T00:30:00.000Z", "Boston Celtics", "Miami Heat", "scheduled", 9,
             -3.5, -110, -110, 220.5, 0.6]]
    with gzip.open(hist / "near_close" / "2026-12-20.json.gz", "wt") as f:
        json.dump({"cons_cols": cols, "cons": cons, "snaps": []}, f)
    monkey_missing = tmp_path / "missing_lines.sqlite"
    days, first, n = pinnacle_anchor.days_with_close(sharp, monkey_missing)
    assert days == 1 and n == 1
