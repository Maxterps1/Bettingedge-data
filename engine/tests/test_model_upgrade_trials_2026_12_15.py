"""2026-12-15 model upgrade trials: player lineups, goalie GSAx, NFL EPA, book signals, line-move timing, NCAAB tiers."""
import datetime as dt
import json

import numpy as np
import pandas as pd

from betting_model import book_intel, model_trials, pick_signals, trial_model
from betting_model.model import finalize, load_params


def _comp(sport="nba"):
    return pd.DataFrame({"game_id": ["1", "2"], "ridge_home": [110.0, 100.0], "ridge_away": [105.0, 104.0],
                         "adj_home": [0.0, -2.0], "injury_adj": [0.0, -2.0], "home_name": ["H1", "H2"], "away_name": ["A1", "A2"],
                         "date": ["2099-01-01"] * 2, "start_utc": ["2099-01-01T00:00:00+00:00"] * 2})


def test_finalize_without_trial_columns_is_unchanged(tmp_path, monkeypatch):
    prm = load_params("nba")
    f = finalize("nba", _comp(), prm)
    assert "proj_margin_control" not in f and "trial_features" not in f


def test_nba_lineup_trial_replaces_injury_adj_and_keeps_control(tmp_path, monkeypatch):
    monkeypatch.setattr(trial_model, "LOG_DB", tmp_path / "log.sqlite")
    monkeypatch.setattr(trial_model, "STATE", tmp_path / "state.json")
    c = _comp().assign(trial_lineup_diff=[2.0, np.nan])
    prm = load_params("nba")
    f = finalize("nba", c, prm)
    t = trial_model.MARGIN_TRIALS["nba_player_lineup"]
    assert abs(f.proj_margin_control.iloc[0] - 5.0) < 1e-9
    assert abs(f.proj_margin.iloc[0] - (t["A"] * 5.0 + t["B"] * 2.0 + t["C"])) < 1e-9
    assert abs(f.proj_margin.iloc[1] - f.proj_margin_control.iloc[1]) < 1e-9     # no feature: control kept
    assert f.trial_features.iloc[0] == "nba_player_lineup" and "p_home_win_control" in f


def test_rolled_back_trial_is_not_applied(tmp_path, monkeypatch):
    st = tmp_path / "state.json"
    st.write_text(json.dumps({"nba_player_lineup": {"status": "rolled back"}}))
    monkeypatch.setattr(trial_model, "STATE", st)
    f = finalize("nba", _comp().assign(trial_lineup_diff=[2.0, 1.0]), load_params("nba"))
    assert "proj_margin_control" not in f


def test_pinnacle_prob_and_soft_book_lag(monkeypatch, tmp_path):
    monkeypatch.setattr(pick_signals, "STATE", tmp_path / "s.json")
    odds = {"reference_lines": [{"book": "Pinnacle", "spread": "Home Team -3", "spread_odds": "-105", "spread_other_odds": "-105",
                                 "total": "220", "over_odds": "-110", "under_odds": "-110", "moneyline_home": "-150",
                                 "moneyline_away": "+130"}]}
    r = {"sport": "nba", "matchup": "Away Team at Home Team", "market": "spread", "side": "Home Team", "line_value": -2.0,
         "price": -110, "book": "BetRivers", "model_margin_home": 3.0, "ev_best": 0.03}
    p, pin_line = pick_signals.pinnacle_prob(r, odds)
    assert pin_line == -3 and 0.52 < p < 0.54
    s = pick_signals.score(dict(r), odds, {})
    assert "soft_book_lag" in s["signals"] and s["mult"] > 1.0
    r2 = dict(r, market="total", side="Under", line_value=218.0)
    p2, l2 = pick_signals.pinnacle_prob(r2, odds)
    assert l2 == 220 and p2 < 0.5


def test_apply_keeps_control_rank_and_logs(monkeypatch, tmp_path):
    monkeypatch.setattr(pick_signals, "STATE", tmp_path / "s.json")
    monkeypatch.setattr(pick_signals, "LOG_DB", tmp_path / "c.sqlite")
    cands = [{"sport": "nba", "matchup": "A at B", "market": "moneyline", "side": "B", "price": -110, "ev_best": 0.04},
             {"sport": "nba", "matchup": "C at D", "market": "moneyline", "side": "D", "price": -110, "ev_best": 0.03}]
    out = pick_signals.apply(cands, {}, lambda s: s.lower(), dt.datetime(2026, 12, 15, tzinfo=dt.timezone.utc))
    assert [r["rank_control"] for r in out] == [1, 2] and all("trial_score" in r for r in out)


def test_book_intel_lag_event_and_clv():
    rows = []
    t0 = pd.Timestamp("2026-12-10T10:00Z")
    for i, (a, b, c) in enumerate([(-3, -3, -3), (-4, -4, -3), (-4, -4, -4), (-4.5, -4.5, -4.5)]):
        for book, v in ((68, a), (69, b), (71, c)):
            rows.append({"ts": str(t0 + pd.Timedelta(hours=i)), "sport": "nba", "an_id": 1, "book": book, "spread_home": v,
                         "total": 220.0, "t": t0 + pd.Timedelta(hours=i), "start": t0 + pd.Timedelta(hours=10)})
    d = pd.DataFrame(rows)
    ev = book_intel.lag_events(d, "nba", "spread", min_gap=1.0)
    assert len(ev) == 1 and ev.iloc[0].book == "BetRivers" and ev.iloc[0].side == "home" and ev.iloc[0].clv == 1.5


def test_drop_bad_lines_blanks_glitches():
    d = pd.DataFrame({"ts": ["t"] * 4, "sport": ["nba"] * 4, "an_id": [1] * 4, "book": [1, 2, 3, 4],
                      "spread_home": [-7.5, -7.5, -7, -30.5], "total": [211.5, 212, 211.5, 11.5]})
    out = book_intel.drop_bad_lines(d)
    assert out.spread_home.isna().sum() == 1 and out.total.isna().sum() == 1


def test_grade_play():
    g = pd.Series({"home_name": "H", "away_name": "A", "home_score": 100, "away_score": 95})
    r = pd.Series({"side": "A", "market": "spread", "line_value": 5.5, "price": -110})
    assert model_trials._grade_play(r, g)[0] == "W"
    r2 = pd.Series({"side": "Over", "market": "total", "line_value": 195.0, "price": 100})
    assert model_trials._grade_play(r2, g) == ("P", 0.0)


def test_nfl_epa_walk_forward_is_pregame_only():
    from betting_model import nfl_epa
    tg = pd.DataFrame({"game_id": ["g1", "g1", "g2", "g2"], "game_date": ["2025-09-07"] * 2 + ["2025-09-14"] * 2,
                       "home_team": ["KC", "KC", "KC", "KC"], "away_team": ["LV", "LV", "DEN", "DEN"],
                       "posteam": ["KC", "LV", "KC", "DEN"], "off_epa": [0.3, -0.2, 0.1, 0.0], "plays": [60] * 4,
                       "season": [2025] * 4})
    wf = nfl_epa.walk_forward(tg).set_index("nfl_game_id")
    assert wf.loc["g1", "epa_net_home"] == 0.0            # nothing known before the first game
    assert wf.loc["g2", "home_off"] > 0                    # second game sees the first game only


def test_ncaab_low_major_not_boosted_mid_major_boosted(monkeypatch, tmp_path):
    import betting_model.ncaab_tiers as nt
    monkeypatch.setattr(pick_signals, "STATE", tmp_path / "s.json")
    r = {"sport": "ncaab", "matchup": "A at B", "market": "moneyline", "side": "B", "price": -110, "ev_best": 0.05}
    monkeypatch.setattr(nt, "game_tier", lambda h, a, *x: "low")
    s = pick_signals.score(dict(r), None, {})
    assert s["mult"] == 1.0 and "ncaab_low_major_tracking" in s["signals"]
    monkeypatch.setattr(nt, "game_tier", lambda h, a, *x: "mid")
    s = pick_signals.score(dict(r), None, {})
    assert s["mult"] == 1.15 and "ncaab_mid_major" in s["signals"]
