import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from betting_model.display_copy import injury_status, last7_text, plain_calibration, plain_move, plain_parlay_note
from betting_model.results_feed import build_injuries, build_records


def test_last_seven_days_are_labelled():
    rows = {"daily_picks": {"plays": 15, "wins": 8, "losses": 7, "pushes": 0, "units": "+0.26", "roi": "+1.7%",
                            "last7": {"wins": 0, "losses": 0, "pushes": 0, "units": "+0.00"}}}
    assert build_records({"by_category": rows})["daily_picks"]["last7"] == "Last 7 days: no graded plays"
    assert last7_text({"wins": 6, "losses": 12, "pushes": 0, "units": "-1.67"}) == "Last 7 days: 6-12-0, -1.67 units"


def test_published_injury_note_shows_impact_once():
    note = {"team": "Virginia Cavaliers", "player": "Martin Carrere",
            "status": "Out; BartTorvik 23% min, PORPAGATU +1.5, BPM +9.2, worth -0.5 pts",
            "play_prob": "0%", "impact": "-0.5 pts"}
    out = build_injuries([{"sport": "NCAAB", "game": "Virginia Cavaliers at Clemson Tigers", "notes": [note]}])
    published = out["games"][0]["notes"][0]
    assert published["impact"] == "-0.5 pts"
    assert "worth" not in published["status"]
    assert "PORPAGATU" not in published["status"]
    assert "worth -0.5 pts" in note["status"]  # internal model note is unchanged
    different = dict(note, impact="-0.3 pts")
    assert "worth -0.5 pts" in injury_status(different)


def test_moneyline_move_uses_actual_change():
    move = {"from": "Colorado Buffaloes 92% win chance (no-vig)",
            "to": "Colorado Buffaloes 88% win chance (no-vig)",
            "change": "+46% relative toward Denver Pioneers"}
    plain = plain_move(move)
    assert plain == "Win chance for Denver Pioneers rose from 8% to 12%"
    assert plain_move(dict(move, change=plain)) == plain
    assert plain_move({"change": "+3 pts toward Denver Pioneers"}) == "+3 pts toward Denver Pioneers"


def test_parlay_and_saved_calibration_wording():
    note = "No parlay: only 1 spread (Prairie View A&M Panthers +36.5) and 0 totals passed all gates (fewer than 3 solid legs)."
    assert plain_parlay_note(note) == (
        "No parlay: only 1 spread (Prairie View A&M Panthers +36.5) and 0 totals passed every check. "
        "A parlay needs at least 3 qualifying picks.")
    block = {"method": "p_calibrated = p_market + k x (p_blended - p_market), k from 0 to 1 per sport and market group, "
                       "fit by log loss on 2025-26 and tested on 2026-27. Platt and isotonic fits are reported for comparison.",
             "fit": {"k": 0.3}}
    out = plain_calibration(block)
    assert "p_calibrated" not in out["method"]
    assert out["fit"] == {"k": 0.3}
