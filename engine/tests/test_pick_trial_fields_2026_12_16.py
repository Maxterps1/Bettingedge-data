"""picks.json optional trial_features / signal_notes (the Dec 16 site prompt reads them)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from betting_model import feed  # noqa: E402


def _base():
    return {"sport": "NBA", "game": "A at B", "tip_time": "2026-12-15T19:00-08:00", "pick": "B -3.5", "line": "-3.5", "price": "-110",
            "book": "FanDuel", "checked_at": "Dec 15, 12:20 AM PT", "confidence": "Low", "edge": "e", "reasoning": "r", "risk": "k",
            "units": "0.5", "bet_timing": "now", "trial_features": "move_timing_now,sharp_pinnacle",
            "signal_notes": "Pinnacle EV +1.2% move predictor says bet now"}


def test_picks_validate_trial_fields():
    base = _base()
    doc = {"updated_at": "2026-12-15T08:00:00Z", "date": "2026-12-15", "picks": [base]}
    assert feed.validate("picks", doc) == []
    assert feed.validate("picks", {**doc, "picks": [dict(base, trial_features="Move Timing")]})
    assert feed.validate("picks", {**doc, "picks": [dict(base, signal_notes="x" * 300)]})
    lone = {k: v for k, v in base.items() if k not in ("trial_features", "signal_notes")}
    assert feed.validate("picks", {**doc, "picks": [lone]}) == []
    wrong_order = {**{k: v for k, v in base.items() if k != "bet_timing"}, "bet_timing": "now"}
    assert feed.validate("picks", {**doc, "picks": [wrong_order]})   # keys must stay in the documented order
