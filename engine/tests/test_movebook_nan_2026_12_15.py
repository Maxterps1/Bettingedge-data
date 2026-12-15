"""Playbook moneyline rows never print nan% when some closing prices are missing."""
from betting_model import movebook


def _s(p):
    return {"sport": "nba", "market": "moneyline", "size_ratio": 1.0, "tags": [], "follow": "W", "open_side": "W", "p_close": p}


def test_moneyline_note_ignores_nan_closing_price():
    rows = movebook.build_playbook([_s(0.6), _s(float("nan")), _s(0.4)])
    notes = [r["note"] for r in rows]
    assert all("nan" not in n for n in notes)
    assert any("50.0%" in n for n in notes)


def test_moneyline_note_all_nan_has_no_percentage():
    rows = movebook.build_playbook([_s(float("nan"))])
    assert all("nan" not in r["note"] and "closing no-vig" not in r["note"] for r in rows)
