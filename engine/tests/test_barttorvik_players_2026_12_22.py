"""BartTorvik player-level NCAAB injury impact trial (Dec 22 2026)."""
import csv
import gzip
import io
import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from betting_model import barttorvik_players as BP


def _row(player="John Doe", team="Duke", gp=10, min_pct=75, usage=26, porpag=6.0, bpm=7.0, year=2027):
    r = [""] * 78
    r[0], r[1], r[2] = player, team, "ACC"
    r[3], r[4], r[6] = str(gp), str(min_pct), str(usage)
    r[28], r[31], r[50] = str(porpag), str(year), str(bpm)
    r[54] = "30"
    return r


def _csv(rows):
    b = io.StringIO()
    csv.writer(b).writerows(rows)
    return b.getvalue()


def test_parse_csv_columns_and_season():
    text = _csv([_row(), _row(player="Old Guy", year=2026)])
    rows = BP.parse_csv(text)
    assert len(rows) == 1
    r = rows[0]
    assert r["player"] == "John Doe" and r["team"] == "Duke" and r["min_pct"] == 75
    assert r["porpag"] == 6.0 and r["bpm"] == 7.0 and r["usage"] == 26 and r["gp"] == 10


def test_parse_rejects_bot_check_html():
    assert BP.parse_csv("<!DOCTYPE html><html><title>Human Verification</title>") == []
    assert BP.parse_csv("") == []


def test_fetch_caches_and_falls_back(tmp_path, monkeypatch):
    monkeypatch.setattr(BP, "DIR", tmp_path)
    monkeypatch.setattr(BP, "STATUS_FILE", tmp_path / "status.json")
    body = _csv([_row(player=f"P{i}") for i in range(1200)])

    class R:
        status_code = 200
        text = body
    rows, info = BP.fetch_players(getter=lambda u: R())
    assert info["source"] == "fresh" and len(rows) == 1200
    rows, info = BP.fetch_players(getter=lambda u: (_ for _ in ()).throw(RuntimeError("no network")))
    assert info["source"] == "cache" and len(rows) == 1200

    import os, time
    p = BP._cache_file(2027)
    old = time.time() - 30 * 3600
    os.utime(p, (old, old))

    class Bad:
        status_code = 403
        text = "<html>Human Verification</html>"
    rows, info = BP.fetch_players(getter=lambda u: Bad())
    assert info["source"] == "stale_cache" and len(rows) == 1200
    old = time.time() - 10 * 24 * 3600
    os.utime(p, (old, old))
    rows, info = BP.fetch_players(getter=lambda u: Bad())
    assert rows == [] and info["source"] == "none"


def test_name_matching_suffixes_initials_hyphens():
    idx = BP.PlayerIndex(BP.parse_csv(_csv([
        _row(player="K.J. Windham Jr.", team="James Madison"),
        _row(player="Tyus Parrish-Tillman", team="UC Riverside"),
        _row(player="Kany Musungay Tchanda", team="Longwood"),
        _row(player="Matthew Hodge", team="Duke"),
    ])))
    assert idx.find(["James Madison"], "KJ Windham")["player"] == "K.J. Windham Jr."
    assert idx.find(["UC Riverside"], "Tyus Parrish Tillman")["player"] == "Tyus Parrish-Tillman"
    assert idx.find(["Longwood"], "Kany Musungay")["player"] == "Kany Musungay Tchanda"
    assert idx.find(["Duke"], "Matt Hodge")["player"] == "Matthew Hodge"
    assert idx.find(["Duke"], "Nobody Here") is None
    assert idx.find(["Kansas"], "Matthew Hodge") is None   # team must match


def test_team_alias_espn_to_barttorvik():
    idx = BP.PlayerIndex(BP.parse_csv(_csv([_row(player="Some Guard", team="Mississippi")])))
    assert idx.find(["Ole Miss", "Ole Miss Rebels"], "Some Guard") is not None


def test_star_role_bench_scaling_and_caps():
    star = BP.player_value({"porpag": 6.5, "bpm": 9, "gp": 12, "min_pct": 80})
    role = BP.player_value({"porpag": 2.0, "bpm": 2, "gp": 12, "min_pct": 45})
    bench = BP.player_value({"porpag": 0.6, "bpm": -3, "gp": 12, "min_pct": 10})
    assert 2.0 <= star <= 4.0
    assert 0.5 <= role <= 1.5
    assert 0.0 <= bench <= 0.4
    assert BP.player_value({"porpag": 6.9, "bpm": 90, "gp": 12, "min_pct": 85}) <= 4.0
    assert BP.player_value({"porpag": -2.0, "bpm": -8, "gp": 12, "min_pct": 30}) == 0.0
    early = BP.player_value({"porpag": 6.5, "bpm": 9, "gp": 1, "min_pct": 80})
    assert early < star   # small samples shrunk


def test_status_absence_multipliers():
    assert BP.absence_tonight("Out (Covers, Knee)", 0.0) == 1.0
    assert BP.absence_tonight("Doubtful (Covers)", 0.2) == 0.75
    assert BP.absence_tonight("Questionable (Covers, Ankle)", 0.5) == 0.35
    assert BP.absence_tonight("Not on report, missed last 1 game (estimate)", 0.4) == pytest.approx(0.6)
    out = BP.team_adjustment([{"pid": "1", "name": "S", "status": "Out", "play_prob": 0, "baseline_played": 1,
                               "bt": {"porpag": 6.5, "bpm": 9, "gp": 12, "min_pct": 80, "usage": 28}}])
    q = BP.team_adjustment([{"pid": "1", "name": "S", "status": "Questionable", "play_prob": 0.5, "baseline_played": 1,
                             "bt": {"porpag": 6.5, "bpm": 9, "gp": 12, "min_pct": 80, "usage": 28}}])
    d = BP.team_adjustment([{"pid": "1", "name": "S", "status": "Doubtful", "play_prob": 0.2, "baseline_played": 1,
                             "bt": {"porpag": 6.5, "bpm": 9, "gp": 12, "min_pct": 80, "usage": 28}}])
    assert out["margin"] < d["margin"] < q["margin"] < 0
    assert q["margin"] == pytest.approx(0.35 * out["margin"], abs=1e-3)
    assert d["margin"] == pytest.approx(0.75 * out["margin"], abs=1e-3)
    assert out["total"] < 0


def test_already_missing_player_not_double_counted():
    r = BP.team_adjustment([{"pid": "1", "name": "S", "status": "Out", "play_prob": 0, "baseline_played": 0.0,
                             "bt": {"porpag": 6.5, "bpm": 9, "gp": 12, "min_pct": 80, "usage": 28}}])
    assert r["margin"] == 0.0


def test_unmatched_player_keeps_old_estimate_and_team_cap():
    r = BP.team_adjustment([{"pid": "1", "name": "U", "status": "Out", "play_prob": 0, "baseline_played": 1,
                             "bt": None, "old_impact": -0.3}])
    assert r["margin"] == pytest.approx(-0.3) and not r["players"][0]["matched"]
    many = [{"pid": str(i), "name": "S", "status": "Out", "play_prob": 0, "baseline_played": 1,
             "bt": {"porpag": 6.5, "bpm": 9, "gp": 12, "min_pct": 80, "usage": 28}} for i in range(3)]
    assert BP.team_adjustment(many)["margin"] == -BP.TEAM_CAP


def test_trial_apply_control_and_total():
    from betting_model import trial_model as TM
    t = pd.DataFrame({"game_id": ["1", "2"], "proj_margin": [5.0, -3.0], "proj_total": [140.0, 150.0],
                      "proj_margin_control": [4.0, -3.0], "btv_margin_shift": [-1.5, 0.0],
                      "btv_total_adj": [-1.0, 0.0], "trial_features": ["ncaab_blend", ""]})
    o = TM.apply_btv_injury_trial("ncaab", t)
    assert list(o["btv_margin_control"]) == [6.5, -3.0]
    assert list(o["proj_margin_control"]) == [5.5, -3.0]   # blend control also gets the previous injury adjustment
    assert list(o["proj_total"]) == [139.0, 150.0]
    assert list(o["btv_total_control"]) == [140.0, 150.0]
    assert TM.BTV_INJURY_TRIAL in o["trial_features"].iloc[0]
    assert TM.BTV_INJURY_TRIAL not in o["trial_features"].iloc[1]
    assert TM.apply_btv_injury_trial("nba", t) is t


def test_log_rows_writes_btv_columns(tmp_path):
    from betting_model import trial_model as TM
    db = tmp_path / "log.sqlite"
    t = pd.DataFrame({"game_id": ["9"], "date": ["2099-01-01"], "proj_margin": [5.0], "proj_total": [139.0],
                      "p_home_win": [0.6], "btv_margin_shift": [-1.5], "btv_total_adj": [-1.0]})
    t = TM.apply_btv_injury_trial("ncaab", t)
    assert TM.log_rows("ncaab", t, db=db) == 1
    con = sqlite3.connect(db)
    row = con.execute("SELECT btv_margin_control, btv_margin_trial, btv_total_control, btv_total_trial FROM g").fetchone()
    con.close()
    assert row == (6.5, 5.0, 139.0, 138.0)


def test_grading_item_shape(tmp_path):
    from betting_model import model_trials as MT
    r = MT.grade_btv_injuries(db=tmp_path / "missing.sqlite")
    assert r["games"] == 0
    item = MT.btv_injuries_item(write_state=False)
    assert item["key"] == "ncaab_barttorvik_player_injuries" and item["status"] in ("trial", "rolled back")


def test_rolled_back_trial_uses_previous_adjustment(monkeypatch):
    from betting_model import injuries as I
    monkeypatch.setattr(I, "btv_trial_live", lambda: False)
    cols = I._btv_game_columns({"home": {"total_pts": -1.0, "matched": 1}}, 0.5, 0.5, True, True)
    assert cols["btv_total_adj"] == 0.0 and cols["btv_margin_shift"] == 0.0


def test_injuries_json_schema_note_keys():
    note = {"team": "Duke", "player": "John Doe", "status": "Out (Covers, Knee)", "play_prob": "0%", "impact": "-2.4 pts"}
    txt = BP.note_text({"bt": {"min_pct": 74, "porpag": 5.1, "bpm": 4.2}, "margin": -2.4})
    note["status"] = f"{note['status']}; {txt}"
    assert set(note) == {"team", "player", "status", "play_prob", "impact"}
    assert "74% min" in txt and "-2.4 pts" in txt


def test_health_row(tmp_path, monkeypatch):
    from betting_model import health as H
    row = H._barttorvik_players_row()
    if row is not None:
        assert set(row) == {"name", "status", "last_ok", "note"}
        assert row["name"] == "BartTorvik NCAAB player stats"
