"""Trial guard + trial feed labels (Dec 14 2026)."""
import json

import pandas as pd

import trial_guard as tg
from betting_model import feed


def test_shadow_log_keeps_last_pregame_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(tg, "SHADOW", tmp_path / "trial_shadow.csv")
    f = pd.DataFrame([
        {"sport": "nba", "game_id": 1, "start_utc": "2099-01-01T00:00:00+00:00", "home_name": "H", "away_name": "A",
         "proj_margin": 3.0, "shadow_margin_adj": -1.0},
        {"sport": "nba", "game_id": 2, "start_utc": "2000-01-01T00:00:00+00:00", "home_name": "H2", "away_name": "A2",
         "proj_margin": 1.0, "shadow_margin_adj": 0.5},
    ])
    assert tg.log_shadow([f]) == 1          # started game not logged
    f.loc[0, "proj_margin"] = 4.0
    tg.log_shadow([f])
    out = pd.read_csv(tmp_path / "trial_shadow.csv")
    assert len(out) == 1 and float(out.proj_margin.iloc[0]) == 4.0


def test_rollback_marks_trial_rolled_back(tmp_path, monkeypatch):
    cal = tmp_path / "calibration.json"
    cal.write_text(json.dumps({"nba": {"injury": {"adopted": True, "trial": True}},
                               "nfl": {"qb_value": {"adopted": True, "trial": True}, "pos_injury": {"trial": True}}}))
    monkeypatch.setattr(tg, "CAL", cal)
    monkeypatch.setattr(tg, "LOG", tmp_path / "trial_log.jsonl")
    done = tg.apply_rollbacks({"asof": "2026-12-28", "sports": {"nba": {"rollback": True}, "nfl": {"rollback": False}}})
    c = json.loads(cal.read_text())
    assert done == ["nba.injury"] and c["nba"]["injury"]["rolled_back"] is True
    assert "rolled_back" not in c["nfl"]["qb_value"]
    from betting_model.injuries import load_injury_params
    assert feed.trial_label("NBA").startswith("trial adjustments live")


def test_note_keys_end_with_trial_label():
    assert feed.NOTE_KEYS[-1] == "model_trial"
