"""Results headline CLV and Lab scorecard unified CLV must agree."""
import datetime as dt

from betting_model import results_feed, staking
from betting_model.clv import row_clv_ev_pct


def test_scorecard_uses_saved_close_price_not_assumed_even_close():
    # Unchanged spread whose saved close price is -116.5, not -110.
    row = {
        "source": "locksai_flag", "date": "2026-12-20", "sport": "nba", "game": "A at B",
        "market": "spread", "toward": "home", "line": -3.5, "price": -110,
        "close_line": -3.5, "close_price": -116.5, "clv": 0.0, "result": "W",
    }
    scored = staking.clv_rows([row], gs=[])[0]
    assert scored["cons_pct"] == row_clv_ev_pct(row)
    assert scored["cons_pct"] != -4.55


def test_including_fallback_is_consensus_for_every_headline_play():
    rows = [
        {"sport": "nba", "market": "spread", "result": "W", "source": "daily_pick",
         "pin": 0.5, "cons": 0.0, "pin_pct": 4.0, "cons_pct": -1.0},
        {"sport": "nba", "market": "spread", "result": "L", "source": "locksai_flag",
         "pin": None, "cons": 0.0, "pin_pct": None, "cons_pct": -3.0},
        {"sport": "ncaab", "market": "spread", "result": "W", "source": "bet_alert",
         "pin": 1.0, "cons": 1.0, "pin_pct": 9.0, "cons_pct": 8.0},
    ]
    block = staking._block(rows, "market")
    unified = block["unified_clv_pct"]
    assert unified["including_fallback"]["plays"] == 2
    assert unified["including_fallback"]["average"] == -2.0
    assert unified["pinnacle"]["plays"] == 1
    assert unified["pinnacle"]["average"] == 4.0
    assert unified["consensus_fallback"]["plays"] == 1
    assert unified["consensus_fallback"]["average"] == -3.0
    # Win-loss on the scorecard still includes the bet alert.
    assert block["graded"] == 3


def test_live_results_headline_matches_scorecard():
    doc, _ = results_feed.build_results(dt.date(2026, 12, 29))
    assert results_feed.unified_clv_disagreements(doc) == []
    top = doc["clv_ev_pct"]
    overall = doc["clv_scorecard"]["overall"]["unified_clv_pct"]
    assert top["plays"] == overall["including_fallback"]["plays"]
    assert top["average"] == overall["including_fallback"]["average"]
    pin = overall["pinnacle"]
    fb = overall["consensus_fallback"]
    assert pin["plays"] + fb["plays"] == top["plays"]
    oa = doc["clv_scorecard"]["odds_api_tracking"]
    assert oa["avg_clv_ev_pct_vs_pinnacle_close"] == pin["average"]
    assert "neither is part of this one" in doc["record_label"]
    groups = doc["market_groups"]["flagged_plays"]["spreads_totals"]
    assert groups["avg_clv_ev_pct"] is not None
    assert groups["clv_pct_excl_ties"]
    assert doc["record"]["wins"] + doc["record"]["losses"] + doc["record"]["pushes"] > 0
