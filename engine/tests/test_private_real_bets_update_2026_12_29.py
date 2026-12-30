import runpy
import sys
from pathlib import Path

import pandas as pd

from betting_model import betlog, pipeline


def test_update_loads_sports_with_only_private_real_bets(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(betlog, "REAL_DB", tmp_path / "real.sqlite")
    monkeypatch.setattr(betlog, "DB", tmp_path / "paper.sqlite")
    betlog.add_bet("2026-12-29", "nhl", "1", "A at B", "moneyline", "B", None, -110, kind="real")
    betlog.add_bet("2026-12-29", "nba", "2", "C at D", "spread", "D", -2.5, -110, kind="paper")
    loaded = []

    def load_sport(sport, today):
        loaded.append(sport)
        return pd.DataFrame()

    monkeypatch.setattr(pipeline, "load_sport", load_sport)
    monkeypatch.setattr(sys, "argv", ["bets.py", "update"])
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "bets.py"), run_name="__main__")
    assert loaded == ["nba", "nhl"]
