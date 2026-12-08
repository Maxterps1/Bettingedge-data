"""Tests for the football (NFL/NCAAF) additions and the UFC model/feed."""
import datetime as dt
import json

import numpy as np
import pandas as pd

from betting_model import football, ufc
from betting_model.config import SPORTS
from betting_model.ratings import _targets
from betting_model.source_merge import in_slate_window


# ------------------------------------------------------------------ football
def test_margin_cap_keeps_total():
    h = pd.DataFrame({"home_score": [56.0, 20.0], "away_score": [3.0, 17.0]})
    hs, as_ = _targets(h, SPORTS["ncaaf"], "home_score", "away_score", margin_cap=21)
    assert hs[0] - as_[0] == 21 and hs[0] + as_[0] == 59
    assert hs[1] == 20 and as_[1] == 17


def test_football_configs():
    for s in ("nfl", "ncaaf"):
        assert s in SPORTS and "2026-27" in SPORTS[s].seasons


def test_week_window():
    start = dt.date(2026, 12, 3)
    assert in_slate_window("2026-12-07T17:15-08:00", start, 7)
    assert not in_slate_window("2026-12-10T17:15-08:00", start, 7)
    assert not in_slate_window("2026-12-05T10:00-08:00", start, 2)


def _box(team, qbs):
    return {"team": {"id": team}, "statistics": [{"name": "passing", "keys": ["completions/passingAttempts"],
            "athletes": [{"athlete": {"id": i, "displayName": n}, "stats": [ca]} for i, n, ca in qbs]}]}


def test_starting_qb_is_most_attempts():
    j = {"boxscore": {"players": [_box("1", [("a", "Backup", "2/3"), ("b", "Starter", "20/31")])]}}
    assert football._starting_qbs(j) == {"1": ("b", "Starter")}


def test_qb_change_flags_new_starter():
    g = pd.DataFrame([{"game_id": str(i), "start_utc": f"2026-10-{1 + 7 * i:02d}T17:00:00Z", "season": "2026-27",
                       "completed": True, "home_id": "1", "away_id": "2"} for i in range(4)])
    st = {"0": {"1": ("q1", "Q1")}, "1": {"1": ("q1", "Q1")}, "2": {"1": ("q2", "Q2")}, "3": {"1": ("q1", "Q1")}}
    t = qbt = football.qb_change_table(g, st).set_index("game_id")
    assert list(qbt.home_qb_change) == [0.0, 0.0, 1.0, 0.0]
    assert (t.away_qb_change == 0).all()


def test_injury_notes_plain_and_ordered():
    inj = {"injuries": [{"displayName": "Team A", "injuries": [
        {"status": "Questionable", "athlete": {"displayName": "WR One", "position": {"abbreviation": "WR"}}},
        {"status": "Out", "athlete": {"displayName": "QB One", "position": {"abbreviation": "QB"}}},
        {"status": "Active", "athlete": {"displayName": "Fine", "position": {"abbreviation": "RB"}}}]}]}
    notes = football.injury_notes(inj, "Team A", "QB One")
    assert [n["player"] for n in notes] == ["QB One", "WR One"]
    assert notes[0]["impact"] == "starting QB" and notes[0]["play_prob"].startswith("0%")
    assert all(isinstance(v, str) for n in notes for v in n.values())


# ------------------------------------------------------------------ UFC
def test_card_segments():
    s = ufc._segments(["2026-12-05T23:00Z", "2026-12-06T01:00Z", "2026-12-06T03:00Z", "2026-12-06T03:00Z"])
    assert s["2026-12-06T03:00Z"] == "Main card" and s["2026-12-06T01:00Z"] == "Prelims"
    assert s["2026-12-05T23:00Z"] == "Early prelims"


def test_same_fighter():
    assert ufc.same_fighter("Jan Błachowicz", "Jan Blachowicz")
    assert not ufc.same_fighter("Israel Adesanya", "Shara Magomedov")


def test_elo_walk_forward_no_lookahead():
    t0 = pd.Timestamp("2025-01-01", tz="UTC")
    f = pd.DataFrame([{"a_id": "x", "b_id": "y", "t": t0 + pd.Timedelta(days=30 * i), "completed": True,
                       "winner": "a", "decision": True} for i in range(3)])
    out, R = ufc.fit_elo(f, {"k": 60, "init": 1500, "new_boost": 1.0, "finish_mult": 1.3, "decay": 0.3})
    assert out.p_a.iloc[0] == 0.5                 # first fight: nothing known yet
    assert out.p_a.iloc[1] > 0.5 and out.p_a.iloc[2] > out.p_a.iloc[1]
    assert list(out.min_prior_fights) == [0, 1, 2]


def test_fair_line_and_ev():
    assert ufc.fair_line(0.5) in ("+100", "-100")
    assert ufc.fair_line(0.75) == "-300"
    assert abs(ufc.ev(0.5, 100)) < 1e-9 and ufc.ev(0.6, 100) > 0


def test_ufc_doc_schema_empty_and_bad():
    doc = ufc.build_doc([], {"model_weight": 0.1})
    assert ufc.validate(doc) == []
    assert list(doc) == ["updated_at", "events", "record", "recent", "picks", "picks_note"]
    assert doc["picks"] == [] and doc["picks_note"].startswith("No UFC pick")
    bad = json.loads(json.dumps(doc))
    bad["events"] = [{"event": "<b>x</b>", "date": "", "venue": "-", "fights": []}]
    assert ufc.validate(bad)


# ------------------------------------------------------------------ calibration.json preservation (backtest.py bug)
def test_backtest_save_keeps_factor_and_injury_sections(tmp_path, monkeypatch):
    from betting_model import backtest as bt
    f = tmp_path / "calibration.json"
    f.write_text(json.dumps({"nba": {"ridge": 1, "injury": {"adopted": True, "k": 0.3},
                                     "factors": {"three_in_four": {"adopted": True, "coef": -1.2}},
                                     "factors_asof": "2026-12-03"},
                             "nhl": {"ridge": 2}}))
    monkeypatch.setattr(bt, "PARAMS_FILE", f)
    bt.clear_params("nba")
    after_clear = json.loads(f.read_text())
    assert "ridge" not in after_clear["nba"] and after_clear["nba"]["injury"]["k"] == 0.3
    bt.save_params("nba", {"ridge": 5, "factors": {"stale": {"adopted": False}}})
    d = json.loads(f.read_text())
    assert d["nba"]["ridge"] == 5
    assert d["nba"]["factors"] == {"three_in_four": {"adopted": True, "coef": -1.2}}
    assert d["nba"]["injury"] == {"adopted": True, "k": 0.3} and d["nba"]["factors_asof"] == "2026-12-03"
    assert d["nhl"] == {"ridge": 2}
    bt.clear_params("nhl")                       # nothing to preserve: entry removed as before
    assert "nhl" not in json.loads(f.read_text())
