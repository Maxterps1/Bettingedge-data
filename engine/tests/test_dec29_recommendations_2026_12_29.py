"""Tests for the Dec 29, 2026 locksAI recommendations rollout."""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

import bet_alerts as ba
import parlay
import watchdog
from betting_model import (
    betlog,
    clv,
    integrity,
    learn,
    model_trials,
    pick_signals,
    ratings_h2h,
    results_feed,
    scorecard,
    staking,
    trials,
)
from ci import early_picks as ep


def test_unified_clv_ev_pct_unchanged_minus110_and_all_markets():
    # Unchanged -110 spread/total is ~-4.55% EV vs 50/50 no-vig close
    sp0 = clv.clv_ev_pct("spread", sport="ncaab", toward="home", line=-3.5, price=-110, close_line=-3.5)
    assert sp0 == pytest.approx(-4.55, abs=0.05)
    tot0 = clv.clv_ev_pct("total", sport="nba", toward="over", line=220.5, price=-110, close_line=220.5)
    assert tot0 == pytest.approx(-4.55, abs=0.05)
    # Better line (+2.0 pts in NCAAB) moves EV positive
    sp_good = clv.clv_ev_pct("spread", sport="ncaab", toward="home", line=-1.5, price=-110, close_line=-3.5)
    assert sp_good is not None and sp_good > 0.0
    # Moneyline at +110 vs 50% no-vig close is +5.0%
    ml = clv.clv_ev_pct("moneyline", sport="nba", toward="home", price=110, close_p=0.50)
    assert ml == pytest.approx(5.0, abs=0.05)


def test_staking_kelly_reference_only_and_unit_aware_verdicts():
    k = staking.kelly_units(0.53, -110)
    assert "reference only" in k["note"].lower()
    assert "minimum 0.5u" in k["note"].lower() or "min 0.5u" in k["note"].lower()
    assert staking.staking_rules()["reference_only"] is True
    # Unit-aware verdicts: points use +/-0.25, % uses +/-0.5, unified % uses +1.5 / -4.5 with 150-play min sample
    assert staking._verdict(35, 0.30, "market", "points")[0] == "positive edge"
    assert staking._verdict(35, 0.30, "market", "%")[0] == "flat"
    assert staking._verdict(46, 2.0, "overall", "%_unified")[0] == "building sample"
    assert staking._verdict(150, -3.0, "overall", "%_unified")[0] == "flat"
    assert staking._verdict(150, 0.8, "overall", "%_unified")[0] == "flat"
    assert staking._verdict(150, 1.6, "overall", "%_unified")[0] == "positive edge"
    assert staking._verdict(150, -5.0, "overall", "%_unified")[0] == "negative"


def test_pick_signals_does_not_reorder_live_picks_while_tracking_only(monkeypatch, tmp_path):
    monkeypatch.setattr(pick_signals, "STATE", tmp_path / "state.json")
    monkeypatch.setattr(pick_signals, "LOG_DB", tmp_path / "ps.sqlite")
    # Candidate A has higher raw EV (0.05) than B (0.04), even if B gets a soft-book lag boost
    odds = {"c at d": {"reference_lines": [{"book": "Pinnacle", "spread": "D -5.0", "spread_odds": "-110", "spread_other_odds": "-110"}]}}
    cands = [
        {"sport": "nba", "matchup": "A at B", "market": "spread", "side": "B", "line_value": -3.5, "price": -110, "book": "FanDuel", "ev_best": 0.05, "confidence": "medium"},
        {"sport": "nba", "matchup": "C at D", "market": "spread", "side": "D", "line_value": -3.0, "price": -110, "book": "BetRivers", "ev_best": 0.04, "confidence": "medium"},
    ]
    out = pick_signals.apply(cands, odds, lambda s: s.lower(), dt.datetime(2026, 12, 29, tzinfo=dt.timezone.utc), record=True)
    # Control order preserved (A at B first) even though trial_score boosted C at D
    assert [r["matchup"] for r in out] == ["A at B", "C at D"]
    assert out[0]["rank_control"] == 1 and out[1]["rank_control"] == 2
    assert "rank_trial" in out[0] and "rank_trial" in out[1]


def test_bet_alerts_agreeing_only_requires_positive_ev_at_offered_price():
    skipped = []
    # 52.1% beats 50% no-vig market, but loses to -110 break-even (52.38%) -> MUST skip!
    bad = [{"game": "Xavier at Georgetown", "model_prob": 0.521, "market_prob": 0.50, "price": "-110"}]
    assert ba.agreeing_only(bad, skipped) == []
    assert any("break-even" in why for _, why in skipped)
    # 55.0% beats both no-vig market and -110 break-even -> passes
    good = [{"game": "Xavier at Georgetown", "model_prob": 0.55, "market_prob": 0.50, "price": "-110"}]
    assert len(ba.agreeing_only(good, [])) == 1


def test_totals_tracking_only_blocks_card_parlay_and_alerts(monkeypatch):
    monkeypatch.setattr(trials, "is_live", lambda k: True)
    now = dt.datetime(2026, 12, 29, 12, 0, tzinfo=dt.timezone(dt.timedelta(hours=-8)))
    tip = now + dt.timedelta(hours=3)
    tot_cand = {"sport_up": "NCAAB", "matchup": "A at B", "market": "total", "side": "Over",
                "line": "158.5", "line_value": 158.5, "price": -110, "book": "DraftKings",
                "tip": tip, "gates_ok": True, "ev_best": 0.05, "p_blended": 0.55}
    assert "tracking only" in (ep.house_rule_reason(tot_cand, None, now) or "")
    pdoc = parlay.build([tot_cand, dict(tot_cand, matchup="C at D")], now)
    assert pdoc["legs"] == []
    assert "at least 2" in pdoc["note"]


def test_ml_underdog_cap_200_rollback_matches_written_rule(monkeypatch, tmp_path):
    monkeypatch.setattr(trials, "STATE", tmp_path / "state.json")
    monkeypatch.setattr(trials, "ALERTS_FILE", tmp_path / "alerts.json")
    # 30 graded +201..+300 plays winning (+50% ROI) vs 10 graded -500..+200 plays losing (-20% ROI)
    fake_rows = []
    for i in range(30):
        fake_rows.append({"source": "locksai_flag", "date": "2026-12-30", "sport": "ncaab", "market": "moneyline",
                          "price": 250.0, "line": None, "result": "W" if i < 15 else "L", "units": 2.5 if i < 15 else -1.0,
                          "clv": 2.0, "stake": 1.0, "trial_keep": 1, "smg_keep": 1, "trial_frozen_at": "2026-12-30", "note": ""})
    for i in range(10):
        fake_rows.append({"source": "locksai_flag", "date": "2026-12-30", "sport": "ncaab", "market": "moneyline",
                          "price": 150.0, "line": None, "result": "L", "units": -1.0,
                          "clv": -1.0, "stake": 1.0, "trial_keep": 1, "smg_keep": 1, "trial_frozen_at": "2026-12-30", "note": ""})
    monkeypatch.setattr(trials, "_rows", lambda: fake_rows)
    monkeypatch.setattr(model_trials, "items", lambda *a, **k: [])
    t, mc = trials.build(dt.date(2027, 1, 10), write_state=True)
    cap_item = next(x for x in t["items"] if x["key"] == "ml_underdog_cap_200")
    assert cap_item["status"] == "rolled back"
    assert cap_item["control_rec"]["plays"] == 30
    assert cap_item["trial_rec"]["plays"] == 10
    assert mc["primary"] == "live_now"


def test_unknown_market_warning_and_props_lineless_hidden(tmp_path):
    db = tmp_path / "t.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE tracked (source TEXT, market TEXT, result TEXT)")
    con.execute("INSERT INTO tracked VALUES ('locksai_flag', 'team_total', 'W')")
    con.commit()
    con.close()
    assert integrity.unknown_markets(db) == ["team_total"]
    assert any("team_total" in w for w in integrity.check_warnings(db))

    props = [
        {"sport": "NBA", "game": "A at B", "player": "P1", "stat": "Points", "line": 20.5, "model_projection": 22.0},
        {"sport": "NBA", "game": "C at D", "player": "P2", "stat": "Points", "line": None, "model_projection": 18.0},
    ]
    trimmed = results_feed.trim_lineless_props(props)
    assert len(trimmed) == 1 and trimmed[0]["player"] == "P1"


def test_watchdog_thresholds_and_private_real_bets(monkeypatch, tmp_path):
    assert watchdog.REPO_SIZE_WARN_MB == 750
    assert watchdog.REPO_SIZE_CRIT_MB == 900
    monkeypatch.setattr(betlog, "REAL_DB", tmp_path / "real.sqlite")
    monkeypatch.setattr(betlog, "DB", tmp_path / "paper.sqlite")
    betlog.add_bet("2026-12-29", "ncaab", "1", "A at B", "spread", "B", -3.5, -110, stake=1.0, kind="real")
    betlog.add_bet("2026-12-29", "ncaab", "2", "C at D", "spread", "D", -2.5, -110, stake=1.0, kind="paper")
    assert (tmp_path / "real.sqlite").exists() and (tmp_path / "paper.sqlite").exists()
    rep_real = betlog.report("real")
    assert "real bets: 1 logged" in rep_real and "paper bets" not in rep_real


def test_nba_context_trials_referee_parse_and_shadow_log(monkeypatch, tmp_path):
    from betting_model import nba_context_trials as nct
    sample_html = """
    <table>
      <tr><th>Game</th><th>Crew Chief</th><th>Referee</th><th>Umpire</th><th>Alternate</th></tr>
      <tr><td>Chicago @ Atlanta</td><td>Courtney Kirkland (#61)</td><td>Dedric Taylor (#21)</td><td>Matt Kallio (#53)</td><td></td></tr>
    </table>
    """
    parsed = nct.parse_referee_html(sample_html)
    assert len(parsed) == 1
    assert parsed[0]["crew_chief"] == "Courtney Kirkland (#61)"
    assert parsed[0]["home"] == "Atlanta" and parsed[0]["away"] == "Chicago"

    # Graceful degradation on network error
    monkeypatch.setattr(nct, "REF_CACHE", tmp_path / "ref_cache.json")
    def boom(*a, **k):
        raise OSError("network down")
    monkeypatch.setattr(nct.urllib.request, "urlopen", boom)
    res = nct.fetch_referees(allow_fetch=True)
    assert res["status"] == "error" and res["games"] == []

    # Shadow logging (tracking only)
    db = tmp_path / "nba_ctx.sqlite"
    proj = pd.DataFrame([{
        "sport": "nba", "game_id": "999", "date": "2026-12-30",
        "start_utc": "2099-01-01T00:00:00+00:00",
        "home_name": "Denver Nuggets", "away_name": "Miami Heat",
        "proj_margin": 5.5, "spread_home": -5.0, "total": 225.5,
    }])
    assert nct.log_nba_slate(proj, allow_ref_fetch=False, db=db) == 1
    its = nct.items(db=db)
    assert {x["key"] for x in its} == {"nba_rest_shadow", "nba_altitude_shadow", "nba_referee_shadow"}
    assert all(x["status"] == "tracking only" for x in its)


def test_clv_skewed_puckline_and_pinnacle_spread_odds_keys():
    ev_with_cp = clv.clv_ev_pct("spread", sport="nhl", toward="away", line=-1.5, price=240, close_line=-1.5, close_price=200)
    assert ev_with_cp is not None and 5.0 < ev_with_cp < 12.0
    ev_no_cp = clv.clv_ev_pct("spread", sport="nhl", toward="away", line=-1.5, price=240, close_line=-1.5)
    assert ev_no_cp is None
    from betting_model import odds_api_tracking as oat
    gs = [{
        "sport": "nhl", "home": "Montreal Canadiens", "away": "Dallas Stars",
        "start": "2026-12-28T00:10:00Z",
        "pinnacle_close": {"spread_home": 1.5, "spread_odds": "-237", "spread_other_odds": "+204"},
    }]
    row = {"date": "2026-12-27", "sport": "nhl", "game": "Dallas Stars at Montreal Canadiens",
           "market": "spread", "toward": "away", "line": -1.5, "price": 240}
    pin_ev = oat.play_clv_pct(row, gs)
    assert pin_ev is not None and 7.0 < pin_ev < 10.0


def test_large_spread_split_relax_separates_relaxed_vs_strict():
    relaxed_row = {"sport": "ncaab", "market": "spread", "line": 24.5, "tags": '{"book_range": 1.25, "large_spread_relaxed": true}', "note": ""}
    strict_row = {"sport": "ncaab", "market": "spread", "line": 24.5, "tags": '{"book_range": 0.5, "large_spread_relaxed": false}', "note": ""}
    assert trials._is_large_spread_relaxed(relaxed_row) is True
    assert trials._is_large_spread_relaxed(strict_row) is False


def test_nba_context_trials_altitude_fade_and_ref_signal(tmp_path):
    from betting_model import nba_context_trials as nct
    assert nct.ALT_PTS_HOME < 0
    db = tmp_path / "nba_ctx.sqlite"
    con = nct._connect(db)
    con.execute(
        "INSERT INTO nba_ctx (game_id,date,home,away,base_margin,base_total,spread_home,total_line,rest_diff,alt_flag,"
        "crew_chief,referee,umpire,margin_rest,margin_alt,ref_total_adj,total_ref,home_score,away_score,logged_at,graded_at) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("g1", "2026-12-28", "Denver Nuggets", "Miami Heat", 5.0, 220.0, -5.0, 220.0, 1.0, 1.0,
         "Scott Foster", "Tony Brothers", "Bill Kennedy", 5.45, 4.2, 0.0, 220.0, 120.0, 110.0, "2026-12-28T00:00:00Z", "2026-12-29T00:00:00Z"),
    )
    con.commit()
    adj = nct._prior_ref_total_adj(con, ["Scott Foster", "Tony Brothers", "Bill Kennedy"], "2026-12-29")
    con.close()
    assert adj > 0
    g = nct.grade(db)
    assert g["referees"]["avg_total_vs_line"] == 10.0
    assert g["referees"]["total_mae_control"] == 10.0
