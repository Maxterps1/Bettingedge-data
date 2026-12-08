"""best_bets.py: started games, book splits, stale lines, ranking, the EV maths and the 'nothing worth betting' case."""
import datetime as dt
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import best_bets as bb  # noqa: E402
from betting_model.odds import expected_value  # noqa: E402

NOW = dt.datetime(2026, 12, 8, 17, 0, tzinfo=dt.timezone.utc)   # 9:00 AM PT
FRESH = "2026-12-08T16:00:00Z"


def _lines(spread="Home U -4.5", total="143.5", n=3, price="-110"):
    return [{"book": f"B{i}", "via": "x", "spread": spread, "spread_odds": price, "total": total, "over_odds": "-110",
             "moneyline_home": "-190", "moneyline_away": "+160"} for i in range(n)]


def _docs(tip="2026-12-08T15:00-08:00", status="agree", margin="Home U -12.0", lines=None, total="150.0"):
    game = "Away U at Home U"
    return {
        "games": {"updated_at": FRESH, "games": [{"sport": "NCAAB", "game": game, "tip_time": tip,
                                                   "locksai_margin": margin, "locksai_total": total,
                                                   "locksai_win_prob_home": "80%", "market_spread": "-4.5",
                                                   "market_total": "143.5", "agreement": "disagree"}]},
        "odds_check": {"updated_at": FRESH, "games": [{"sport": "NCAAB", "game": game, "tip_time": tip,
                                                        "consensus_spread": "Home U -4.5", "consensus_total": "143.5",
                                                        "books_quoted": "3", "status": status,
                                                        "lines": lines if lines is not None else _lines()}]},
        "model": {"updated_at": FRESH, "flags": []},
        "picks": {"date": "2026-12-03", "updated_at": "2026-12-03T18:00:00Z", "picks": []},
        "moves": {"updated_at": FRESH, "moves": []},
        "injuries": {"updated_at": FRESH, "games": []},
    }


def test_margin_parse_signs():
    assert bb.parse_model_margin("Home U -12.0", "Home U", "Away U") == 12.0     # home favoured by 12
    assert bb.parse_model_margin("Home U +2.9", "Home U", "Away U") == -2.9      # home 2.9-point underdog
    assert bb.parse_model_margin("Away U -3.0", "Home U", "Away U") == -3.0
    assert bb.parse_model_margin("Nobody +1", "Home U", "Away U") is None


def test_flagged_play_is_found_and_ev_matches_blended_probability():
    c, ex, _ = bb.build_candidates(_docs(), pd.DataFrame(), NOW, min_ev=0.0)
    assert c, ex
    top = c[0]
    assert top["row_source"] == "feed screen"
    assert abs(top["ev_best"] - expected_value(top["p_blended"], top["price"], top.get("p_push", 0.0))) < 1e-3
    assert top["p_blended"] < top["p_model_raw"]            # always shrunk toward the market


def test_started_games_are_dropped():
    c, ex, _ = bb.build_candidates(_docs(tip="2026-12-08T08:00-08:00"), pd.DataFrame(), NOW, min_ev=0.0)   # 8 AM PT, started
    assert c == [] and ex == []


def test_book_split_is_excluded():
    c, ex, _ = bb.build_candidates(_docs(status="books split"), pd.DataFrame(), NOW, min_ev=0.0)
    assert c == [] and "split" in ex[0]["why"]


def test_game_without_lines_is_excluded():
    c, ex, _ = bb.build_candidates(_docs(lines=[]), pd.DataFrame(), NOW, min_ev=0.0)
    assert c == [] and ex


def test_stale_model_run_line_is_excluded():
    docs = _docs()
    row = {"sport": "ncaab", "game_id": "g", "date": "2026-12-08", "start_utc": "2026-12-08T23:00:00+00:00",
           "matchup": "Away U @ Home U", "market_source": "consensus", "model_margin_home": 12.0, "model_total": 150.0,
           "market": "spread", "side": "Away U", "line": "+3.5", "line_value": 3.5, "price": -110.0, "book": "B0",
           "price_median": -110.0, "model_minus_market": 7.5, "p_model_raw": 0.8, "p_market_fair": 0.5,
           "model_weight": 0.15, "p_blended": 0.545, "p_push": 0.0, "ev_best": 0.04, "ev_median": 0.04,
           "stake_pct_bankroll": 1.0, "warnings": ""}
    c, ex, _ = bb.build_candidates(docs, pd.DataFrame([row]), NOW, min_ev=0.0)
    assert not any(r["row_source"] == "model run" for r in c)       # line +3.5 is not quoted any more (feed has +4.5)
    assert any("no longer quoted" in e["why"] for e in ex)


def test_rank_by_ev_then_confidence_and_top():
    c, _, _ = bb.build_candidates(_docs(), pd.DataFrame(), NOW, min_ev=0.0)
    evs = [r["ev_best"] for r in c]
    assert evs == sorted(evs, reverse=True)
    text = bb.render(c, [], [], 1, NOW)
    assert "#" in text and "EV" in text and "not guarantees" in text


def test_nothing_worth_betting_message():
    text = bb.render([], [], [], 10, NOW)
    assert "Nothing worth betting" in text


def test_stale_feed_warning_and_old_picks_warning():
    docs = _docs()
    docs["odds_check"]["updated_at"] = "2026-12-08T01:00:00Z"
    _, _, warns = bb.build_candidates(docs, pd.DataFrame(), NOW)
    assert any("odds_check.json" in w for w in warns)
    assert any("picks.json is from" in w for w in warns)


def test_sport_and_date_filters():
    c, _, _ = bb.build_candidates(_docs(), pd.DataFrame(), NOW, sport="nhl", min_ev=0.0)
    assert c == []
    c, _, _ = bb.build_candidates(_docs(), pd.DataFrame(), NOW, date="2026-12-09", min_ev=0.0)
    assert c == []
    c, _, _ = bb.build_candidates(_docs(), pd.DataFrame(), NOW, date="2026-12-08", min_ev=0.0)
    assert c
