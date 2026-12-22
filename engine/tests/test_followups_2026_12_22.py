"""Dec 22 2026 follow-ups: KenPom Luck/SOS + NCAAB totals blend, Odds API CLV / line-move tracking, 4 CBB shadow trials."""
import json
import sqlite3
from types import SimpleNamespace

import pandas as pd
import pytest

from betting_model import kenpom, ncaab_backup, trial_model, odds_api_tracking as oat, shadow_trials as st


# ------------------------------------------------------------------ 1. KenPom
def test_kenpom_cache_has_luck_and_sos():
    c = kenpom.cached()
    teams = c.get("teams") or {}
    if not teams:
        pytest.skip("no KenPom cache on this machine")
    assert all(t.get("luck") is not None and t.get("sos") is not None for t in teams.values())
    assert all(t.get("adj_o") is not None and t.get("adj_d") is not None and t.get("adj_t") is not None for t in teams.values())


def test_kenpom_project_total_formula():
    lg = {"adj_o": 100.0}
    h = {"adj_o": 110.0, "adj_d": 95.0, "adj_t": 70.0}
    a = {"adj_o": 105.0, "adj_d": 100.0, "adj_t": 60.0}
    # tempo 65; home eff 110+100-100=110, away eff 105+95-100=100 -> 65*210/100
    assert kenpom.project_total(h, a, lg) == pytest.approx(136.5)


def _kp_teams():
    return {"Alpha": {"team": "Alpha", "rank": 1, "conf": "ACC", "adj_em": 20.0, "adj_o": 115.0, "adj_d": 95.0,
                      "adj_t": 70.0, "luck": 0.05, "luck_rank": 10, "sos": 5.0, "sos_rank": 20},
            "Beta": {"team": "Beta", "rank": 50, "conf": "SEC", "adj_em": 5.0, "adj_o": 108.0, "adj_d": 103.0,
                     "adj_t": 66.0, "luck": -0.03, "luck_rank": 300, "sos": 2.0, "sos_rank": 80}}


def test_totals_blend_uses_kenpom(monkeypatch):
    monkeypatch.setattr(ncaab_backup, "haslametrics", lambda *a, **k: {})
    games = pd.DataFrame({"home": ["Alpha"], "away": ["Beta"], "home_name": ["Alpha"], "away_name": ["Beta"],
                          "trank_total": [140.0]})
    b = ncaab_backup.totals_blend(games, hm={}, kenpom=_kp_teams())
    kp = kenpom.project_total(_kp_teams()["Alpha"], _kp_teams()["Beta"], kenpom.league_averages(_kp_teams()))
    assert b["blend_total"].iloc[0] == pytest.approx(round((kp * 0.35 + 140.0 * 0.35) / 0.70, 3))
    assert "KenPom" in b["blend_total_sources"].iloc[0]
    none = ncaab_backup.totals_blend(games, hm={}, kenpom={})
    assert none["blend_total_delta"].iloc[0] == 0.0 and pd.isna(none["blend_total"].iloc[0])


def test_total_trial_keeps_control(monkeypatch):
    monkeypatch.setattr(trial_model, "is_live", lambda k: True)
    t = pd.DataFrame({"proj_total": [150.0, 140.0], "trial_ncaab_total_blend": [146.0, float("nan")]})
    o = trial_model.apply_total_trials("ncaab", t)
    assert list(o["proj_total_control"]) == [150.0, 140.0]
    assert o["proj_total"].iloc[0] == pytest.approx(148.0)
    assert o["proj_total"].iloc[1] == pytest.approx(140.0)
    assert "ncaab_totals_blend" in o["trial_features"].iloc[0]
    other = trial_model.apply_total_trials("nba", t)
    assert "proj_total_control" not in other


def test_total_trial_rolled_back_is_noop(monkeypatch):
    monkeypatch.setattr(trial_model, "is_live", lambda k: False)
    t = pd.DataFrame({"proj_total": [150.0], "trial_ncaab_total_blend": [140.0]})
    assert trial_model.apply_total_trials("ncaab", t)["proj_total"].iloc[0] == 150.0


def test_totals_trial_logged_and_graded(tmp_path, monkeypatch):
    db = tmp_path / "log.sqlite"
    t = pd.DataFrame({"game_id": ["1"], "date": ["2099-01-01"], "start_utc": ["2099-01-02T00:00:00Z"],
                      "home_name": ["Alpha"], "away_name": ["Beta"], "trial_features": ["ncaab_totals_blend"],
                      "proj_margin_control": [3.0], "proj_margin": [4.0], "p_home_win_control": [0.6],
                      "p_home_win": [0.62], "spread_home": [-3.5], "proj_total_control": [150.0],
                      "proj_total": [148.0], "total": [147.5]})
    assert trial_model.log_rows("ncaab", t, db) == 1
    con = sqlite3.connect(db)
    assert con.execute("select total_control, total_trial, total_line from g").fetchone() == (150.0, 148.0, 147.5)
    con.close()
    from betting_model import model_trials
    res = pd.DataFrame({"game_id": ["1"], "home_score": [80], "away_score": [70], "completed": [True]})
    monkeypatch.setattr(model_trials, "_results", lambda sport, dates: res)
    g = model_trials.grade_totals(db)
    assert g["games"] == 1 and g["mae_control"] == 0.0 and g["mae_trial"] == 2.0


# ------------------------------------------------------------------ 2. Odds API tracking
def _db(tmp_path, rows):
    db = tmp_path / "sharp.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE odds_api (ts TEXT, sport TEXT, event_id TEXT, start TEXT, home TEXT, away TEXT, book TEXT, "
                "spread_home REAL, spread_odds TEXT, spread_other_odds TEXT, total REAL, over_odds TEXT, under_odds TEXT, "
                "ml_home TEXT, ml_away TEXT)")
    con.executemany("INSERT INTO odds_api VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    con.close()
    return db


def _r(ts, book, sh, tot, mh="-150", ma="+130", start="2026-12-22T20:00:00Z"):
    return (ts, "ncaab", "e1", start, "New Hampshire Wildcats", "Fairfield Stags", book, sh, "-110", "-110", tot,
            "-110", "-110", mh, ma)


def test_tracking_close_and_moves(tmp_path):
    rows = [_r("2026-12-22T10:00:00Z", "Pinnacle", -3.5, 140.5), _r("2026-12-22T19:30:00Z", "Pinnacle", -5.5, 142.5),
            _r("2026-12-22T21:00:00Z", "Pinnacle", -9.5, 150.5),          # after start: ignored
            _r("2026-12-22T10:00:00Z", "DraftKings", -3.5, 140.5), _r("2026-12-22T19:30:00Z", "DraftKings", -4.5, 141.5)]
    db = _db(tmp_path, rows)
    doc = oat.record(db, out=tmp_path / "t.json", plays=[
        {"date": "2026-12-22", "sport": "ncaab", "game": "Fairfield Stags at New Hampshire Wildcats", "market": "spread",
         "toward": "home", "line": -4.5, "price": -110, "result": "W", "clv": 1.0},
        {"date": "2026-12-22", "sport": "ncaab", "game": "Fairfield Stags at New Hampshire Wildcats", "market": "total",
         "toward": "under", "line": 141.5, "price": -110, "result": "L", "clv": 0.0}])
    g = doc["game_rows"][0]
    assert g["pinnacle_close"]["spread_home"] == -5.5 and g["pinnacle_close"]["minutes_before_start"] == 30
    assert g["pinnacle_spread_move"] == -2.0 and g["pinnacle_total_move"] == 2.0
    assert g["us_books"]["DraftKings"]["spread_move"] == -1.0
    assert doc["graded_plays_with_pinnacle_close"] == 2
    assert doc["plays"][0]["clv_vs_pinnacle_close"] == 1.0       # got -4.5, closed -5.5
    assert doc["plays"][1]["clv_vs_pinnacle_close"] == -1.0      # under 141.5, closed 142.5
    assert json.loads((tmp_path / "t.json").read_text())["games"] == 1


def test_tracking_missing_db_is_empty(tmp_path):
    doc = oat.record(tmp_path / "nope.sqlite", out=tmp_path / "t.json", plays=[])
    assert doc["games"] == 0 and doc["plays"] == []


# ------------------------------------------------------------------ 3. CBB shadow trials
def _game(**kw):
    d = dict(game_id="g1", home="Home", away="Away", home_name="Home", away_name="Away", neutral=False,
             spread_home=-3.0, ml_home=-150.0)
    d.update(kw)
    return SimpleNamespace(**d)


KP = {("Lucky", "Lucky Lions"): {"luck_rank": 5, "adj_t_rank": 330, "rank": 200, "conf": "BSky"},
      ("Unlucky", "Unlucky Owls"): {"luck_rank": 300, "adj_t_rank": 10, "rank": 20, "conf": "ACC"}}


def kp_find(*names):
    for n in names:
        if (n,) in [(k[0],) for k in KP] or (n,) in [(k[1],) for k in KP]:
            for k, v in KP.items():
                if n in k:
                    return v
    return None


def test_luck_fade():
    g = _game(home="Unlucky", home_name="Unlucky Owls", away="Lucky", away_name="Lucky Lions", spread_home=1.0)
    assert st.luck_fade_match({"market": "spread", "toward": "home"}, g, kp_find, 1.0) is True   # fade lucky away fav
    assert st.luck_fade_match({"market": "spread", "toward": "away"}, g, kp_find, 1.0) is False  # opponent unlucky
    g2 = _game(home="Unlucky", home_name="Unlucky Owls", away="Lucky", away_name="Lucky Lions", spread_home=-8.0)
    assert st.luck_fade_match({"market": "spread", "toward": "home"}, g2, kp_find, -8.0) is False  # lucky team big dog
    assert st.luck_fade_match({"market": "total", "toward": "over"}, g, kp_find, 1.0) == "skip"


def test_pace_under():
    g = _game(home="Lucky", home_name="Lucky Lions", away="Unlucky", away_name="Unlucky Owls")
    assert st.pace_under_match({"market": "total", "toward": "under"}, g, kp_find) is True
    assert st.pace_under_match({"market": "total", "toward": "over"}, g, kp_find) is False
    assert st.pace_under_match({"market": "spread", "toward": "home"}, g, kp_find) == "skip"


def test_conf_home_dog():
    g = _game(spread_home=4.5)
    flags = {"g1": {"conf": True, "neutral": False, "rank_home": None, "rank_away": 12}}
    assert st.conf_home_dog_match({"market": "spread", "toward": "home", "line": 4.5}, g, flags, kp_find) is True
    assert st.conf_home_dog_match({"market": "spread", "toward": "away", "line": -4.5}, g, flags, kp_find) is False
    flags2 = {"g1": {"conf": False, "neutral": False, "rank_home": None, "rank_away": 12}}
    assert st.conf_home_dog_match({"market": "spread", "toward": "home", "line": 4.5}, g, flags2, kp_find) is False
    fav = _game(spread_home=-4.5)
    assert st.conf_home_dog_match({"market": "spread", "toward": "home", "line": -4.5}, fav, flags, kp_find) is False


def test_pinnacle_steam():
    mk = lambda ts, sh: (ts, "ncaab", "Slow State", "Fast Tech", sh, "-110", "-110", 140.5, "-110", "-110", "-150", "+130")
    pin = st.Pinnacle([mk("2026-12-22T10:00:00Z", -2.5), mk("2026-12-22T15:00:00Z", -4.5)])
    row = {"game": "Fast Tech at Slow State", "market": "spread", "toward": "home", "line": -3.5, "book": "DraftKings",
           "detected_at": "2026-12-22T16:00:00Z"}
    g = _game(home_name="Slow State", away_name="Fast Tech")
    assert st.pinnacle_steam_match(row, g, pin, None, lambda h, a: "low") is True
    assert st.pinnacle_steam_match(dict(row, line=-4.5), g, pin, None, lambda h, a: "low") is False  # US book kept up
    assert st.pinnacle_steam_match(row, g, pin, None, lambda h, a: "major") == "skip"
    small = st.Pinnacle([mk("2026-12-22T10:00:00Z", -2.5), mk("2026-12-22T15:00:00Z", -3.5)])
    assert st.pinnacle_steam_match(row, g, small, None, lambda h, a: "mid") is False


def test_cbb_trials_registered_tracking_only():
    its = {i["key"]: i for i in st.items()}
    for k in st.CBB_KEYS:
        assert its[k]["status"] == "tracking only"
        assert its[k]["started"] == "2026-12-22"
    assert "30+ graded plays" in its[k]["rule"] and "52%" in its[k]["rule"]
