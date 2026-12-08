"""Offline tests for the added sources: NBA official injury PDF text, FanDuel parsing, merge helpers, stats blend."""
import numpy as np
import pandas as pd

from betting_model import fanduel, nba_official, source_merge
from betting_model.model import finalize, load_params

PDF_TEXT = """
12/03/2026   07:30 (ET)   WAS@MIA   Washington Wizards          Beekman, Reece           Out              G League - Two-Way
                                                                Champagnie, Justin       Out              Injury/Illness - Right Foot Surgery
                                    Miami Heat                  Antetokounmpo, Giannis   Available
             08:00 (ET)   CLE@CHI   Cleveland Cavaliers         Harden, James            Questionable     Injury/Illness - Illness
                                                                Udeh Jr., Ernest         Out              G League - Two-Way
"""


def test_nba_official_parse():
    rows = nba_official.parse_text(PDF_TEXT)
    names = [r["player"] for r in rows]
    assert names == ["Reece Beekman", "Justin Champagnie", "Giannis Antetokounmpo", "James Harden", "Ernest Udeh Jr."]
    assert rows[2]["team"] == "Miami Heat" and rows[3]["team"] == "Cleveland Cavaliers"
    assert rows[3]["status"] == "Questionable" and rows[3]["play_prob"] == 0.5 and rows[3]["matchup"] == "CLE@CHI"


def test_fanduel_game_lines(monkeypatch):
    def run(t, h=None, o=-110, name="x"):
        return {"result": {"type": t}, "handicap": h, "runnerName": name,
                "winRunnerOdds": {"americanDisplayOdds": {"americanOddsInt": o}}}
    data = {"attachments": {"events": {"1": {"eventId": 1, "name": "Away Team @ Home Team", "openDate": "2026-12-04T01:00:00.000Z"}},
            "markets": {"a": {"eventId": 1, "marketStatus": "OPEN", "marketType": "MATCH_HANDICAP_(2-WAY)",
                              "runners": [run("AWAY", 3.5, -105), run("HOME", -3.5, -115)]},
                        "b": {"eventId": 1, "marketStatus": "OPEN", "marketType": "TOTAL_POINTS_(OVER/UNDER)",
                              "runners": [run("OVER", 220.5), run("UNDER", 220.5)]},
                        "c": {"eventId": 1, "marketStatus": "OPEN", "marketType": "MONEY_LINE",
                              "runners": [run("AWAY", None, 140), run("HOME", None, -160)]}}}}
    monkeypatch.setattr(fanduel, "_get", lambda *a, **k: data)
    g = fanduel.game_lines("nba")[0]
    assert (g["home"], g["away"], g["spread_home"], g["spread_odds_home"], g["total"], g["ml_home"]) == \
        ("Home Team", "Away Team", -3.5, -115, 220.5, -160)


def test_same_team():
    assert source_merge._same_team("Milwaukee", "Milwaukee Panthers")
    assert not source_merge._same_team("Kansas", "Kansas State Wildcats")
    assert not source_merge._same_team("Missouri", "Missouri State Bears")
    assert source_merge._same_team("Grambling Tigers", "Grambling State Tigers")
    assert source_merge._same_team("UT Rio Grande Valley Vaqueros", "Texas Rio Grande Valley Vaqueros", "RGV", "UTRGV")
    assert source_merge._same_team("Long Beach State Beach", "Long Beach State 49ers", "LBSU", "LBSU")
    assert source_merge._same_team("Augustana (IL) Vikings", "Augustana College Vikings")
    assert source_merge._same_team("Loyola Chicago Ramblers", "Loyola (IL) Ramblers")
    assert not source_merge._same_team("Loyola Chicago Ramblers", "Loyola Marymount Lions")
    assert source_merge._pt_iso("2026-12-04T01:10:00Z") == "2026-12-03T17:10-08:00"


def test_slate_window_excludes_sunday():
    import datetime as dt
    today = dt.date(2026, 12, 3)  # Thursday
    assert source_merge.in_slate_window("2026-12-03T16:30-08:00", today)
    assert source_merge.in_slate_window("2026-12-04T19:00-08:00", today)
    assert not source_merge.in_slate_window("2026-12-06T10:00-08:00", today)  # Sunday
    assert not source_merge.in_slate_window("2026-12-02T19:00-08:00", today)
    assert not source_merge.in_slate_window("", today)


def test_stats_blend_only_when_configured():
    t = pd.DataFrame({"ridge_home": [110.0], "ridge_away": [105.0], "adj_home": [0.0], "stats_margin": [1.0]})
    prm = {**load_params("nba"), "stats_blend": None}
    base = finalize("nba", t, prm).proj_margin.iloc[0]
    assert np.isclose(base, 5.0)
    prm["stats_blend"] = {"weight": 0.1, "offset": 1.5}
    assert np.isclose(finalize("nba", t, prm).proj_margin.iloc[0], 0.9 * 5.0 + 0.1 * 2.5)


def test_canonicalize_spreads_and_range():
    from betting_model.actionnetwork import canonicalize_spreads, is_side_flip, mode_spread, spread_range
    assert is_side_flip(1.5, -1.5) and is_side_flip(-1.5, 1.5)
    assert not is_side_flip(-1.5, -1.5) and not is_side_flip(-3.5, 1.5)
    # 4 books list +1.5, 2 list -1.5 -> consensus +1.5, range 0 (same line, both sides)
    vals = [1.5, 1.5, 1.5, 1.5, -1.5, -1.5]
    assert canonicalize_spreads(vals) == [1.5, 1.5, 1.5, 1.5, 1.5, 1.5]
    assert mode_spread(vals) == 1.5
    assert spread_range(vals) == 0
    # tie prefers the home-favorite (negative) side
    assert mode_spread([1.5, -1.5]) == -1.5
    assert spread_range([1.5, -1.5, -2.5]) == 1.0   # ±1.5 collapses to -1.5, real disagreement remains with -2.5
    # a real 2-point move is unchanged
    assert mode_spread([-3.5, -3.5, -5.5]) == -3.5
    assert spread_range([-3.5, -3.5, -5.5]) == 2.0
