"""Tests for the 2026-12-21 model & pick upgrades:
  1. Sport & market-aware pick gates trial (pick_gates.evaluate_trial, trials.py rollback, early_picks.py)
  2. NCAAB 3-source rating blend trial (ncaab_backup.three_source_margins, trial_model.py, model_trials.py)
  3. Pinnacle vs soft-book lag highlights on picks (pick_signals.py)
"""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd

from betting_model import model_trials, ncaab_backup, pick_gates, pick_signals, trial_model, trials
from ci import early_picks


NOW = dt.datetime(2026, 12, 22, 16, 0, tzinfo=dt.timezone.utc)
TIP = NOW + dt.timedelta(hours=3)


def _odds(books=3, spread_home="-3.5", total="145.5", ml_h="-150", ml_a="+130", away="Away", home="Home"):
    lines = [{"book": f"Book{i}", "spread": f"{home} {spread_home}", "total": total,
              "moneyline_home": ml_h, "moneyline_away": ml_a} for i in range(books)]
    return {"game": f"{away} at {home}", "status": "ok", "books_quoted": books,
            "spread_range": 0.0, "total_range": 0.0,
            "consensus_spread": f"{home} {spread_home}", "consensus_total": total,
            "lines": lines}


def _inj_ok(sport="ncaab", away="Away", home="Home", confirmed_goalies=False):
    notes = []
    if sport == "nhl" and confirmed_goalies:
        notes = [
            {"player": "Goalie A (G)", "team": away, "status": "Confirmed"},
            {"player": "Goalie H (G)", "team": home, "status": "Confirmed"},
        ]
    return {"game": f"{away} at {home}", "notes": notes}


# --------------------------------------------------------------------------- 1. Sport & market-aware gates
def test_sport_market_gates_tightens_totals_and_nfl(monkeypatch):
    monkeypatch.setattr("betting_model.learn.check", lambda *a, **k: ("pass", "ok"))
    odds = _odds(books=3)
    # Total with 3.5% EV passes control, fails sport_market_gates trial (< 5% bar)
    g_ctrl = pick_gates.evaluate(
        sport="ncaab", market="total", side="Under", line=145.5, price=-110, tip=TIP, now=NOW,
        away="Away", home="Home", odds_row=odds, inj_row=_inj_ok("ncaab"),
        p_model=0.58, p_market=0.50, market_real=True, p_blended=0.55, ev=0.035,
    )
    g_trial = pick_gates.evaluate_trial(
        sport="ncaab", market="total", side="Under", line=145.5, price=-110, tip=TIP, now=NOW,
        away="Away", home="Home", odds_row=odds, inj_row=_inj_ok("ncaab"),
        p_model=0.58, p_market=0.50, market_real=True, p_blended=0.55, ev=0.035, ev_vs_pinnacle=0.01, trial_live=True,
    )
    assert pick_gates.all_pass(g_ctrl)
    assert not pick_gates.all_pass(g_trial)
    assert g_trial["sport_market"]["status"] == "fail"

    # Total with 5.5% EV but negative Pinnacle EV still fails trial
    g_neg_pin = pick_gates.evaluate_trial(
        sport="ncaab", market="total", side="Under", line=145.5, price=-110, tip=TIP, now=NOW,
        away="Away", home="Home", odds_row=odds, inj_row=_inj_ok("ncaab"),
        p_model=0.60, p_market=0.50, market_real=True, p_blended=0.56, ev=0.055, ev_vs_pinnacle=-0.01, trial_live=True,
    )
    assert not pick_gates.all_pass(g_neg_pin)

    # NFL spread at 3.5% EV fails trial (< 4.5% bar)
    g_nfl = pick_gates.evaluate_trial(
        sport="nfl", market="spread", side="Home", line=-3.5, price=-110, tip=TIP, now=NOW,
        away="Away", home="Home", odds_row=odds, inj_row=_inj_ok("nfl"),
        p_model=0.58, p_market=0.50, market_real=True, p_blended=0.55, ev=0.035, ev_vs_pinnacle=0.01, trial_live=True,
    )
    assert not pick_gates.all_pass(g_nfl)
    assert g_nfl["sport_market"]["status"] == "fail"


def test_sport_market_gates_soft_markets_and_safety_preserved(monkeypatch):
    # Simulate NCAAB 4% flat learned gate blocking a 3.3% EV NCAAB spread
    monkeypatch.setattr("betting_model.learn.check", lambda *a, **k: ("fail", "NCAAB needs at least 4% edge"))
    odds = _odds(books=3)
    g_ctrl = pick_gates.evaluate(
        sport="ncaab", market="spread", side="Home", line=-3.5, price=-110, tip=TIP, now=NOW,
        away="Away", home="Home", odds_row=odds, inj_row=_inj_ok("ncaab"),
        p_model=0.58, p_market=0.50, market_real=True, p_blended=0.54, ev=0.033,
    )
    g_trial = pick_gates.evaluate_trial(
        sport="ncaab", market="spread", side="Home", line=-3.5, price=-110, tip=TIP, now=NOW,
        away="Away", home="Home", odds_row=odds, inj_row=_inj_ok("ncaab"),
        p_model=0.58, p_market=0.50, market_real=True, p_blended=0.54, ev=0.033, trial_live=True,
    )
    assert not pick_gates.all_pass(g_ctrl)
    assert pick_gates.all_pass(g_trial)

    # Safety check: split books STILL fail even in soft market
    split_odds = {**odds, "status": "books split"}
    g_split = pick_gates.evaluate_trial(
        sport="ncaab", market="spread", side="Home", line=-3.5, price=-110, tip=TIP, now=NOW,
        away="Away", home="Home", odds_row=split_odds, inj_row=_inj_ok("ncaab"),
        p_model=0.58, p_market=0.50, market_real=True, p_blended=0.54, ev=0.05, trial_live=True,
    )
    assert not pick_gates.all_pass(g_split)
    assert g_split["books"]["status"] == "fail"

    # Underdog ML (+180) with 2 books + Pinnacle sharp support clears trial, BUT NHL unconfirmed goalies still fail!
    odds2 = _odds(books=2, ml_h="-200", ml_a="+180")
    g_nhl_no_g = pick_gates.evaluate_trial(
        sport="nhl", market="moneyline", side="Away", line=None, price=180, tip=TIP, now=NOW,
        away="Away", home="Home", odds_row=odds2, inj_row=_inj_ok("nhl", confirmed_goalies=False),
        p_model=0.40, p_market=0.35, market_real=True, p_blended=0.38, ev=0.04, ev_vs_pinnacle=0.02, trial_live=True,
    )
    assert not pick_gates.all_pass(g_nhl_no_g)
    assert g_nhl_no_g["goalie"]["status"] == "fail"

    g_nhl_ok = pick_gates.evaluate_trial(
        sport="nhl", market="moneyline", side="Away", line=None, price=180, tip=TIP, now=NOW,
        away="Away", home="Home", odds_row=odds2, inj_row=_inj_ok("nhl", confirmed_goalies=True),
        p_model=0.40, p_market=0.35, market_real=True, p_blended=0.38, ev=0.04, ev_vs_pinnacle=0.02, trial_live=True,
    )
    assert pick_gates.all_pass(g_nhl_ok)

    # Rollback: trial_live=False returns exact control gates
    g_rb = pick_gates.evaluate_trial(
        sport="ncaab", market="spread", side="Home", line=-3.5, price=-110, tip=TIP, now=NOW,
        away="Away", home="Home", odds_row=odds, inj_row=_inj_ok("ncaab"),
        p_model=0.58, p_market=0.50, market_real=True, p_blended=0.54, ev=0.033, trial_live=False,
    )
    assert g_rb == g_ctrl


def test_sport_market_gates_auto_rollback_in_trials(monkeypatch, tmp_path):
    state_p = tmp_path / "trials_state.json"
    monkeypatch.setattr(trials, "STATE", state_p)
    # 60 graded rows since SINCE: control keeps all (positive ROI), trial keeps NCAAB spreads (negative ROI)
    fake_rows = []
    for i in range(60):
        # 55 NCAAB spreads that lose (kept by smg_keep) + 5 NFL spreads that win big (dropped by smg_keep)
        if i < 55:
            fake_rows.append({
                "date": "2026-12-18", "source": "locksai_flag", "sport": "NCAAB", "market": "spread",
                "toward": "home", "line": -3.5, "price": -110, "ev_value": 0.045, "stake": 1.0,
                "result": "L" if i < 35 else "W", "units": -1.0 if i < 35 else 0.91, "clv": None,
            })
        else:
            fake_rows.append({
                "date": "2026-12-18", "source": "locksai_flag", "sport": "NFL", "market": "spread",
                "toward": "home", "line": -3.5, "price": 200, "ev_value": 0.03, "stake": 1.0,
                "result": "W", "units": 2.0, "clv": None,
            })
    monkeypatch.setattr("betting_model.scorecard.load_rows", lambda: fake_rows)
    monkeypatch.setattr("betting_model.learn.check", lambda *a, **k: ("pass", "ok"))
    monkeypatch.setattr("betting_model.market_rules.row_hits", lambda rs: [set() for _ in rs])
    monkeypatch.setattr("betting_model.market_rules.trial_features", lambda rs, fn: {})
    monkeypatch.setattr("betting_model.model_trials.items", lambda *a, **k: [])

    tr_doc, _ = trials.build(today=dt.date(2026, 12, 22), write_state=True)
    item = next(x for x in tr_doc["items"] if x["key"] == "sport_market_gates")
    assert item["status"] == "rolled back"
    assert json.loads(state_p.read_text())["sport_market_gates"]["status"] == "rolled back"
    assert not trials.is_live("sport_market_gates")


def test_early_picks_allows_underdog_ml_and_ranks_spread_ahead_of_total(monkeypatch):
    monkeypatch.setattr(trials, "is_live", lambda k: True)
    odds = _odds(books=3, ml_h="-200", ml_a="+180")
    r_ml = {"sport_up": "NCAAB", "market": "moneyline", "side": "Away", "line": None, "line_value": None,
            "price": 180, "tip": TIP, "matchup": "Away at Home", "warnings": ""}
    assert early_picks.house_rule_reason(r_ml, odds, NOW) is None
    # Dec 29 daily_card_moneylines trial allows favorites down to -500, blocks heavier than -500
    r_fav = {**r_ml, "side": "Home", "price": -150}
    assert early_picks.house_rule_reason(r_fav, odds, NOW) is None
    r_heavy = {**r_ml, "side": "Home", "price": -600}
    assert early_picks.house_rule_reason(r_heavy, odds, NOW) is not None
    # Rolled back -> moneylines blocked again (old spreads/totals control)
    monkeypatch.setattr(trials, "is_live", lambda k: False if k == "daily_card_moneylines" else True)
    assert early_picks.house_rule_reason(r_ml, odds, NOW) is not None


# --------------------------------------------------------------------------- 2. NCAAB 3-source rating blend
def test_ncaab_three_source_blend_and_rollback(monkeypatch, tmp_path):
    games = pd.DataFrame([
        {"game_id": "1", "home_id": "10", "away_id": "20", "home": "Duke", "away": "UNC",
         "home_name": "Duke Blue Devils", "away_name": "North Carolina Tar Heels",
         "neutral": False, "trank_margin_home": 6.0},
        {"game_id": "2", "home_id": "99", "away_id": "98", "home": "UnknownA", "away": "UnknownB",
         "home_name": "UnknownA", "away_name": "UnknownB",
         "neutral": False, "trank_margin_home": 4.0},
    ])
    bpi = {"10": 15.0, "20": 10.0}  # (15-10)*67.5/70 + 3.4 = 8.221
    hm = {"teams": {"duke": {"oe": 120.0, "de": 95.0, "u": 70.0},
                    "unc": {"oe": 112.0, "de": 98.0, "u": 70.0}},
          "lg_e": 108.0, "lg_u": 67.5, "ha": 3.5}
    res = ncaab_backup.three_source_margins(games, bpi=bpi, hm=hm, kenpom={})   # 3-source path (no KenPom)
    # Row 0 has all 3 sources -> blend differs from T-Rank 6.0
    assert res.iloc[0]["blend_sources"] == "BartTorvik + ESPN BPI + Haslametrics"
    assert res.iloc[0]["blend_delta"] > 0.5
    # Row 1 has only BartTorvik -> degrades gracefully with delta == 0.0
    assert res.iloc[1]["blend_sources"] == "BartTorvik"
    assert res.iloc[1]["blend_delta"] == 0.0

    # Apply via trial_model.apply_margin_trials using trank_weight = 0.75
    state_p = tmp_path / "trials_state.json"
    state_p.write_text("{}")
    monkeypatch.setattr(trial_model, "STATE", state_p)
    t = pd.DataFrame([{"proj_margin": 5.0, "trial_ncaab_blend_delta": 2.0}])
    out = trial_model.apply_margin_trials("ncaab", t, {"trank_weight": 0.75})
    assert out.iloc[0]["proj_margin_control"] == 5.0
    assert np.isclose(out.iloc[0]["proj_margin"], 6.5)
    assert "ncaab_three_source_blend" in out.iloc[0]["trial_features"]

    # Rollback stops it
    state_p.write_text(json.dumps({"ncaab_three_source_blend": {"status": "rolled back"}}))
    assert "ncaab_three_source_blend" not in trial_model.live_features("ncaab")
    assert "ncaab_three_source_blend" in model_trials.ITEMS
    assert model_trials.MIN_GAMES["ncaab"] == 150


# --------------------------------------------------------------------------- 3. Pinnacle vs soft-book lag
def test_pinnacle_soft_book_price_lag_on_moneyline():
    # Pinnacle fair ~33.9% (+195) on Away; BetMGM hangs +220 (+8.5% EV vs Pinnacle)
    odds = {
        "game": "St. Louis Blues at Tampa Bay Lightning",
        "reference_lines": [{"book": "Pinnacle", "moneyline_home": "-205", "moneyline_away": "+185"}],
    }
    r = {
        "sport": "nhl", "market": "moneyline", "matchup": "St. Louis Blues at Tampa Bay Lightning",
        "side": "St. Louis Blues", "price": 220, "book": "BetMGM", "p_push": 0.0,
    }
    s = pick_signals.score(r, odds, {})
    assert "soft_book_lag" in s["signals"]
    assert s["mult"] > 1.0
    assert any("Soft-book lag: BetMGM +220 vs Pinnacle fair" in n and "% vs sharp" in n for n in s["notes"])

    # Pinnacle itself should NOT trigger soft_book_lag
    r_pin = {**r, "book": "Pinnacle"}
    s_pin = pick_signals.score(r_pin, odds, {})
    assert "soft_book_lag" not in s_pin["signals"]
