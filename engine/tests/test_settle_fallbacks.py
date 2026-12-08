"""Settlement: NaN 'toward' on locksAI flags must be parsed, and ESPN finals fill missing Action Network scores."""
import datetime as dt
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from betting_model import tracking  # noqa: E402


def test_missing_detects_none_and_nan():
    assert tracking._missing(None)
    assert tracking._missing(float("nan"))
    assert not tracking._missing("home")


def test_espn_final_fallback_orients_to_snapshot_home(monkeypatch):
    from betting_model import source_merge as sm
    monkeypatch.setattr(sm, "espn_finals", lambda sport, d: [
        {"home": "Seattle Kraken", "away": "Dallas Stars", "home_score": 4.0, "away_score": 3.0}]
        if d == dt.date(2026, 12, 3) else [])
    g = {"home": "Seattle Kraken", "away": "Dallas Stars", "status": "scheduled"}
    out = tracking._with_espn_final(g, "nhl", dt.date(2026, 12, 3), dt.date(2026, 12, 7), {})
    assert out["home_score"] == 4.0 and out["away_score"] == 3.0
    assert "home_score" not in g  # cached snapshot not mutated
    r = pd.Series({"toward": "home", "market": "moneyline", "line": None, "price": 190.0})
    s = tracking.settle_row(r, out)
    assert s["result"] == "W"
