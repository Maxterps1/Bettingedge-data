"""Tests for the Dec 29, 2026 post-freeze locksAI model changes:
1. daily_card_moneylines live trial:
   - Excludes ML favorites heavier than -500 (-550, -600) while allowing -500
   - Preserves +300 longshot safeguard
   - Payout-aware EV ranking across spreads, totals, and moneylines (high-prob heavy favorite with lower EV ranks below higher-EV play)
   - One pick per game (never both a spread and moneyline from the same game)
   - Strict NFL bar still applies to NFL moneylines
   - Feed validation accepts line="ML"
   - Grading, CLV, and pregame recheck handle moneyline daily picks
   - Auto-rollback in trials.py after 30+ graded ML daily picks when negative & trailing control (or <= -5% with < 50% CLV)
2. Stale learned rules removal (flag_min_ev@ncaab, flag_min_ev, low_conf_flags@ncaab):
   - Removed from history/learned_rules.json, segment_blocks preserved, no lean_min_gap rules adopted
   - Top 10 / learn.check no longer emit the 4% NCAAB rule
   - learn.py respects 21-day rollback cooldown in learn_log.jsonl
   - watchdog.check_learning reports INFO (no stale warning)
3. One-time 30-play negative-ROI review flag for prob_calibration and soft_book_lag:
   - Fires once at 30+ plays when negative without changing the 50-play auto-rollback threshold
   - Surfaces in trials["alerts"] and daily_report()
   - Does not re-fire on subsequent runs
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from betting_model import edges, feed, learn, model_trials, pick_gates, pick_signals, results_feed, scorecard, top10, tracking, trials
from betting_model.odds import expected_value
from ci import early_picks
import pregame_recheck as pr
import watchdog

PT = ZoneInfo("America/Los_Angeles")
NOW = dt.datetime(2026, 12, 29, 17, 0, tzinfo=dt.timezone.utc)
TIP = NOW + dt.timedelta(hours=3)


def _odds(books=3, spread_home="-3.5", total="145.5", ml_h="-150", ml_a="+130", away="Away", home="Home"):
    lines = [{"book": f"Book{i}", "spread": f"{home} {spread_home}", "total": total,
              "moneyline_home": ml_h, "moneyline_away": ml_a} for i in range(books)]
    return {"game": f"{away} at {home}", "status": "agree", "books_quoted": books,
            "spread_range": 0.0, "total_range": 0.0,
            "consensus_spread": f"{home} {spread_home}", "consensus_total": total,
            "lines": lines}


def _inj():
    return {"game": "Away at Home", "notes": [{"team": "Home", "player": "Bench Guy", "status": "Not on report", "play_prob": "", "impact": ""}]}


# --------------------------------------------------------------------------- 1. Moneyline price bounds (-500..+300)
def test_moneyline_price_bounds_exclude_heavier_than_minus_500_and_longshots(monkeypatch):
    monkeypatch.setattr(trials, "is_live", lambda k: True)
    odds = _odds(books=3, ml_h="-500", ml_a="+350")
    base_row = {"sport_up": "NBA", "market": "moneyline", "side": "Home", "line": "ML", "line_value": None,
                "tip": TIP, "matchup": "Away at Home", "warnings": ""}

    # -500 is allowed
    assert early_picks.house_rule_reason({**base_row, "price": -500}, odds, NOW) is None
    assert pick_gates.gate_price(-500, market="moneyline")["status"] == "pass"

    # -550 and -600 are excluded
    assert early_picks.house_rule_reason({**base_row, "price": -550}, odds, NOW) == "moneyline favorite heavier than -500"
    assert early_picks.house_rule_reason({**base_row, "price": -600}, odds, NOW) == "moneyline favorite heavier than -500"
    assert pick_gates.gate_price(-550, market="moneyline")["status"] == "fail"
    assert pick_gates.gate_price(-600, market="moneyline")["status"] == "fail"

    # +300 allowed, +350 longshot excluded
    assert early_picks.house_rule_reason({**base_row, "side": "Away", "price": 300}, odds, NOW) is None
    assert early_picks.house_rule_reason({**base_row, "side": "Away", "price": 350}, odds, NOW) == "moneyline longshot worse than +300"
    assert pick_gates.gate_price(350, market="moneyline")["status"] == "fail"

    # edges.flag also excludes -600 and +350 while allowing -500
    df = pd.DataFrame([
        {"market": "moneyline", "price": -500.0, "ev_best": 0.04, "p_model_raw": 0.90, "p_market_fair": 0.83, "model_minus_market": 3.0},
        {"market": "moneyline", "price": -600.0, "ev_best": 0.04, "p_model_raw": 0.92, "p_market_fair": 0.85, "model_minus_market": 3.0},
        {"market": "moneyline", "price": 350.0, "ev_best": 0.04, "p_model_raw": 0.30, "p_market_fair": 0.22, "model_minus_market": 3.0},
    ])
    out = edges.flag(df, "nba")
    assert list(out["flagged"]) == [True, False, False]


# --------------------------------------------------------------------------- 2. Payout-aware EV ranking (never raw win prob)
def test_payout_aware_ev_ranking_heavy_favorite_below_higher_ev_pick(monkeypatch):
    monkeypatch.setattr(pick_signals, "_state", lambda: {"prob_calibration": {"status": "rolled back"}})
    # Heavy favorite: -450 (implied ~81.8%), 84% blended win prob -> EV = 0.84*(1+100/450) - 1 = +2.67%
    ev_heavy = round(expected_value(0.84, -450.0), 4)
    # Spread pick: -110, 56% blended win prob -> EV = 0.56*(1+100/110) - 1 = +6.91%
    ev_spread = round(expected_value(0.56, -110.0), 4)
    # Underdog ML: +150, 43% blended win prob -> EV = 0.43*(2.5) - 1 = +7.50%
    ev_dog = round(expected_value(0.43, 150.0), 4)
    assert ev_heavy < ev_spread < ev_dog

    cands = [
        {"sport": "nba", "sport_up": "NBA", "matchup": "A at B", "market": "moneyline", "side": "B",
         "line": "ML", "line_value": None, "price": -450.0, "book": "FanDuel", "p_model_raw": 0.88,
         "p_market_fair": 0.818, "p_blended": 0.84, "p_push": 0.0, "ev_best": ev_heavy, "confidence": "lean"},
        {"sport": "nba", "sport_up": "NBA", "matchup": "C at D", "market": "spread", "side": "D",
         "line": "-3.5", "line_value": -3.5, "price": -110.0, "book": "FanDuel", "p_model_raw": 0.60,
         "p_market_fair": 0.50, "p_blended": 0.56, "p_push": 0.0, "ev_best": ev_spread, "confidence": "medium"},
        {"sport": "nba", "sport_up": "NBA", "matchup": "E at F", "market": "moneyline", "side": "E",
         "line": "ML", "line_value": None, "price": 150.0, "book": "FanDuel", "p_model_raw": 0.48,
         "p_market_fair": 0.40, "p_blended": 0.43, "p_push": 0.0, "ev_best": ev_dog, "confidence": "medium"},
    ]
    ranked = pick_signals.apply(cands, {}, lambda s: s.lower(), NOW, record=False)
    # Highest EV (+150 dog ML) first, then -110 spread, then -450 heavy favorite last despite 84% raw win prob
    assert [r["matchup"] for r in ranked] == ["E at F", "C at D", "A at B"]


# --------------------------------------------------------------------------- 3. One pick per game + strict NFL bar + feed validation
def test_one_pick_per_game_never_pairs_spread_and_moneyline():
    cands = [
        {"matchup": "Away at Home", "market": "moneyline", "ev_best": 0.06},
        {"matchup": "Away at Home", "market": "spread", "ev_best": 0.05},
        {"matchup": "OtherA at OtherB", "market": "spread", "ev_best": 0.04},
    ]
    kept, dropped = pick_gates.select_one_per_game(cands, 4)
    assert len(kept) == 2
    assert [r["market"] for r in kept] == ["moneyline", "spread"]
    assert len(dropped) == 1 and "one pick per game" in dropped[0][1]


def test_strict_nfl_bar_applies_to_nfl_moneyline(monkeypatch):
    monkeypatch.setattr(trials, "is_live", lambda k: True)
    odds = _odds(books=3, ml_h="-140", ml_a="+120")
    g_fail = pick_gates.evaluate_trial(
        sport="nfl", market="moneyline", side="Home", line=None, price=-140, tip=TIP, now=NOW,
        away="Away", home="Home", odds_row=odds, inj_row=_inj(), p_model=0.63, p_market=0.56,
        market_real=True, p_blended=0.60, ev=0.035, trial_live=True,
    )
    assert g_fail["sport_market"]["status"] == "fail"
    assert not pick_gates.all_pass(g_fail)

    g_pass = pick_gates.evaluate_trial(
        sport="nfl", market="moneyline", side="Home", line=None, price=-140, tip=TIP, now=NOW,
        away="Away", home="Home", odds_row=odds, inj_row=_inj(), p_model=0.65, p_market=0.56,
        market_real=True, p_blended=0.62, ev=0.05, ev_vs_pinnacle=0.01, trial_live=True,
    )
    assert g_pass["sport_market"]["status"] == "pass"
    assert g_pass["price"]["status"] == "pass"


def test_feed_validate_accepts_ml_line_and_pregame_and_tracking_handle_ml():
    pick = {
        "sport": "NBA", "game": "Away Team at Home Team", "tip_time": "2026-12-29T19:00-08:00",
        "pick": "Home Team ML", "line": "ML", "price": "-140", "book": "FanDuel",
        "checked_at": "1:00 PM PT", "confidence": "Low-medium",
        "edge": "locksAI Home Team by 5.0; EV about +4.2% at FanDuel -140.",
        "reasoning": "Passed every check.", "risk": "Recheck injuries before tip.",
    }
    doc = {"date": "2026-12-29", "updated_at": "2026-12-29T21:00:00Z", "picks": [pick]}
    assert feed.validate("picks", doc) == []

    # Pregame recheck extracts picked team from ML pick
    assert pr.picked_team(pick) == "Home Team"

    # Tracking parses and settles ML pick with CLV
    g = {"home": "Home Team", "away": "Away Team", "home_abbr": "HOM", "away_abbr": "AWY",
         "home_score": 110, "away_score": 102, "p_home": 0.62, "ml_home": -160, "ml_away": 140}
    parsed = tracking.parse_pick("Home Team ML", g)
    assert parsed == {"market": "moneyline", "toward": "home", "line": None}
    settled = tracking.settle_row(pd.Series({"toward": "home", "market": "moneyline", "line": None, "price": -140.0}), g)
    assert settled["result"] == "W"
    assert settled["units"] == round(100.0 / 140.0, 3)
    assert settled["clv"] > 0 and settled["clv_text"].endswith("%")


# --------------------------------------------------------------------------- 4. daily_card_moneylines auto-rollback
def test_daily_card_moneylines_auto_rollback(monkeypatch, tmp_path):
    state_p = tmp_path / "trials_state.json"
    monkeypatch.setattr(trials, "STATE", state_p)
    rows = []
    # 20 profitable spread daily picks (+20% ROI)
    for i in range(20):
        rows.append({"source": "daily_pick", "date": "2026-12-30", "sport": "NBA", "market": "spread",
                     "toward": "home", "line": -3.5, "price": -110, "ev_value": 0.04, "stake": 1.0,
                     "result": "W" if i < 13 else "L", "units": 0.91 if i < 13 else -1.0, "clv": 0.5})
    # 30 losing moneyline daily picks (-20% ROI, 33% CLV)
    for i in range(30):
        rows.append({"source": "daily_pick", "date": "2026-12-30", "sport": "NBA", "market": "moneyline",
                     "toward": "home", "line": None, "price": -120, "ev_value": 0.04, "stake": 1.0,
                     "result": "W" if i < 10 else "L", "units": 0.83 if i < 10 else -1.0, "clv": 1.0 if i < 10 else -1.0})
    monkeypatch.setattr(scorecard, "load_rows", lambda: rows)
    monkeypatch.setattr(model_trials, "items", lambda *a, **k: [])
    monkeypatch.setattr(model_trials, "totals_item", lambda **k: {"key": "t", "status": "trial"})
    monkeypatch.setattr(model_trials, "weather_totals_item", lambda **k: {"key": "w", "status": "trial"})
    monkeypatch.setattr(model_trials, "btv_injuries_item", lambda **k: {"key": "b", "status": "trial"})

    tr, _ = trials.build(dt.date(2027, 1, 15), write_state=True)
    item = next(i for i in tr["items"] if i["key"] == "daily_card_moneylines")
    assert item["status"] == "rolled back"
    assert json.loads(state_p.read_text())["daily_card_moneylines"]["status"] == "rolled back"
    assert any(a["key"] == "daily_card_moneylines" and a["kind"] == "rollback" for a in tr.get("alerts", []))
    assert not trials.is_live("daily_card_moneylines")


# --------------------------------------------------------------------------- 5. Learned rules removal + cooldown + watchdog
def test_stale_learned_rules_removed_and_top10_clean():
    rules = learn.load_rules(learn.RULES_FILE)
    assert "flag_min_ev@ncaab" not in (rules.get("adopted") or {})
    assert "flag_min_ev" not in (rules.get("probation") or {})
    assert "low_conf_flags@ncaab" not in (rules.get("probation") or {})
    assert "segment_blocks" in (rules.get("probation") or {})
    assert not any(k.startswith("lean_min_gap:") for k in (rules.get("adopted") or {}))
    assert not any(k.startswith("lean_min_gap:") for k in (rules.get("probation") or {}))
    # 2.5% NCAAB edge no longer fails learned gate
    st, why = learn.check("ncaab", "spread", "away", 5.5, -110, 0.025, rules=rules)
    assert st == "pass" and why == ""


def test_learn_rollback_cooldown_prevents_immediate_readoption(tmp_path):
    log_p = tmp_path / "learn_log.jsonl"
    log_p.write_text(json.dumps({
        "at": "2026-12-29T21:00:00Z", "asof": "2026-12-29", "n_plays": 684,
        "changes": [{"action": "rollback", "rule": "flag_min_ev@ncaab"}], "results": [],
    }) + "\n")
    assert "flag_min_ev@ncaab" in learn.recently_rolled_back(log_p, dt.date(2027, 1, 3))
    assert "flag_min_ev@ncaab" not in learn.recently_rolled_back(log_p, dt.date(2027, 2, 1))


def test_watchdog_learning_no_stale_warning_after_update(monkeypatch):
    items = []
    monkeypatch.setattr(watchdog, "NOW", dt.datetime(2026, 12, 29, 21, 0, tzinfo=dt.timezone.utc))
    watchdog.check_learning(items)
    learning_warns = [i for i in items if i["area"] == "learning" and i["level"] in ("WARN", "CRITICAL")]
    assert learning_warns == []


# --------------------------------------------------------------------------- 6. One-time 30-play review flag
def test_one_time_30_play_review_flag_for_prob_calibration_and_soft_book_lag(monkeypatch, tmp_path):
    state_p = tmp_path / "trials_state.json"
    state_p.write_text("{}\n")
    monkeypatch.setattr(model_trials, "STATE", state_p)
    monkeypatch.setattr(model_trials, "grade_model", lambda: {})

    rows = []
    # 30 losing prob_calibration (cal_keep) + soft_book_lag plays, 20 winning control (cal_drop) plays
    for i in range(30):
        rows.append({"sport": "nba", "signals": "cal_keep,soft_book_lag", "result": "L" if i < 20 else "W",
                     "units": -1.0 if i < 20 else 0.91, "rank_control": 1, "rank_trial": 1})
    for i in range(20):
        rows.append({"sport": "nba", "signals": "cal_drop", "result": "W" if i < 14 else "L",
                     "units": 0.91 if i < 14 else -1.0, "rank_control": 2, "rank_trial": 2})
    monkeypatch.setattr(model_trials, "grade_signals", lambda today=None: pd.DataFrame(rows))

    # First run: fires one-time review alert, keeps status == "trial" (50-play auto-rollback unchanged!)
    items1 = model_trials.items(today=dt.date(2027, 1, 10), write_state=True)
    for k in ("prob_calibration", "soft_book_lag"):
        it = next(x for x in items1 if x["key"] == k)
        assert it["status"] == "trial"
        assert it["review_alert"]["kind"] == "review_30"
        assert it["review_alert"]["is_new"] is True
        assert "50 plays" in it["review_alert"]["message"]

    saved = json.loads(state_p.read_text())
    assert saved["prob_calibration"]["status"] == "trial"
    assert saved["prob_calibration"]["review_30"]["flagged_at"] == "2027-01-10"
    assert saved["soft_book_lag"]["review_30"]["flagged_at"] == "2027-01-10"

    # Second run next day: does NOT re-fire review_alert (strictly one-time!)
    items2 = model_trials.items(today=dt.date(2027, 1, 11), write_state=True)
    for k in ("prob_calibration", "soft_book_lag"):
        it = next(x for x in items2 if x["key"] == k)
        assert it["status"] == "trial"
        assert "review_alert" not in it
