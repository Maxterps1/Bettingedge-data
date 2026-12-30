
import copy
import datetime as dt
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ci"))

import best_bets as bb
import bet_alerts as ba
import early_picks
from betting_model import edge_rank, pick_gates, source_merge

NOW = dt.datetime(2026, 12, 8, 17, 0, tzinfo=dt.timezone.utc)


def odds(splits=(), status="books split"):
    lines = [
        {"book": b, "via": "Action Network", "spread": "Home U -4.5", "spread_odds": "-110",
         "total": "143.5", "over_odds": "-110", "moneyline_home": "-190", "moneyline_away": "+160"}
        for b in ("DraftKings", "FanDuel", "BetMGM", "Fanatics")
    ]
    if "spread" in splits:
        lines[-1]["spread"] = "Home U -6.5"
    if "total" in splits:
        lines[-1]["total"] = "146.5"
    return {"sport": "NCAAB", "game": "Away U at Home U", "tip_time": "2026-12-08T15:00-08:00",
            "consensus_spread": "Home U -4.5", "consensus_total": "143.5", "books_quoted": "4",
            "spread_range": "2" if "spread" in splits else "0",
            "total_range": "3" if "total" in splits else "0", "status": status, "note": "", "lines": lines}


def docs(o):
    fresh = "2026-12-08T16:00:00Z"
    return {
        "games": {"updated_at": fresh, "games": [{"sport": "NCAAB", "game": o["game"], "tip_time": o["tip_time"],
                   "locksai_margin": "Home U -12.0", "locksai_total": "151.0", "locksai_win_prob_home": "80%",
                   "market_spread": "-4.5", "market_total": "143.5", "agreement": "disagree"}]},
        "odds_check": {"updated_at": fresh, "games": [o]},
        "model": {"updated_at": fresh, "flags": []},
        "picks": {"updated_at": fresh, "picks": []},
        "moves": {"updated_at": fresh, "moves": []},
        "injuries": {"updated_at": fresh, "games": []},
    }


@pytest.mark.parametrize("affected", ["spread", "total"])
def test_split_blocks_only_its_own_market(affected):
    other = "total" if affected == "spread" else "spread"
    o = odds((affected,))
    assert pick_gates.gate_books("ncaab", affected, o)["status"] == "fail"
    assert pick_gates.gate_books("ncaab", other, o)["status"] == "pass"
    base = {"sport": "ncaab", "game_id": "g", "date": "2026-12-08", "start_utc": "2026-12-08T23:00:00+00:00",
            "matchup": "Away U @ Home U", "market_source": "consensus", "model_margin_home": 12.0,
            "model_total": 151.0, "price": -110.0, "book": "DraftKings", "price_median": -110.0,
            "model_minus_market": 7.5, "p_model_raw": 0.8, "p_market_fair": 0.5,
            "model_weight": 0.15, "p_blended": 0.545, "p_push": 0.0, "ev_best": 0.04, "ev_median": 0.04,
            "stake_pct_bankroll": 1.0, "warnings": ""}
    rows = [dict(base, market="spread", side="Away U", line="+4.5", line_value=4.5),
            dict(base, market="total", side="Over", line="143.5", line_value=143.5)]
    candidates, exclusions, _ = bb.build_candidates(docs(o), pd.DataFrame(rows), NOW, min_ev=0.0)
    markets = {c["market"] for c in candidates}
    assert other in markets, (candidates, exclusions)
    assert affected not in markets

    for market in ("spread", "total"):
        c = {"market": market, "price": -110.0,
             "line": 4.5 if market == "spread" else 143.5,
             "line_value": 4.5 if market == "spread" else 143.5,
             "side": "Away U" if market == "spread" else "Over",
             "matchup": o["game"], "sport_up": "NCAAB", "tip": NOW + dt.timedelta(hours=5), "warnings": ""}
        reason = early_picks.house_rule_reason(c, o, NOW)
        assert (reason == "books split") == (market == affected), (market, reason)
        if market == other:
            assert reason is None


@pytest.mark.parametrize("status", ["books split", "source conflict"])
def test_unknown_split_still_blocks_every_market(status):
    o = odds(status=status)
    for market in ("spread", "total", "moneyline"):
        assert pick_gates.gate_books("ncaab", market, o)["status"] == "fail"


@pytest.mark.parametrize("affected", ["spread", "total"])
def test_deduplicated_source_conflict_remains_market_specific(affected):
    o = odds(status="source conflict")
    if affected == "spread":
        o["spread_range"] = "1"
        o["note"] = "DraftKings spread: -4.5 on Action Network vs -5.5 on ESPN"
    else:
        o["total_range"] = "1"
        o["note"] = "DraftKings total: 143.5 on Action Network vs 144.5 on ESPN"
    other = "total" if affected == "spread" else "spread"
    assert pick_gates.gate_books("ncaab", affected, o)["status"] == "fail"
    assert pick_gates.gate_books("ncaab", other, o)["status"] == "pass"


def test_both_markets_can_be_split():
    o = odds(("spread", "total"))
    for market in ("spread", "total", "moneyline"):
        assert pick_gates.gate_books("ncaab", market, o)["status"] == "fail"
    candidates, exclusions, _ = bb.build_candidates(docs(o), pd.DataFrame(), NOW, min_ev=0.0)
    assert candidates == []
    assert any("split" in e["why"] for e in exclusions)


def test_prairie_view_spread_still_fails_its_own_existing_range_limit():
    rows = [("DraftKings", -36.5, 164.5), ("FanDuel", -36.5, 165.5), ("BetRivers", -35.5, 164.5),
            ("BetMGM", -36.5, 164.5), ("bet365", -36.5, 164.5), ("Caesars", -36, 164.5),
            ("Fanatics", -36, 162.5), ("Bally Bet", -35.5, 164.5), ("Hard Rock", -36.5, 164.5)]
    o = {"sport": "NCAAB", "game": "Prairie View A&M Panthers at Texas A&M Aggies",
         "consensus_spread": "Texas A&M Aggies -36.5", "consensus_total": "164.5",
         "spread_range": "1", "total_range": "3", "status": "books split",
         "note": "books off the consensus: Fanatics 162.5; Caesars spread Texas A&M Aggies -36 vs consensus Texas A&M Aggies -36.5",
         "lines": [{"book": b, "via": "Action Network", "spread": f"Texas A&M Aggies {s:g}", "total": f"{t:g}"}
                   for b, s, t in rows]}
    assert source_merge.conflicting_markets(o) == {"total"}
    # On a 36.5-pt blowout spread (>= 20 pts), a 1.0-pt book range is within the 1.5-pt large-spread limit;
    # a 1.5-pt range still fails, and a 1.0-pt range on a normal (<20 pt) spread still fails.
    gate = pick_gates.gate_books("ncaab", "spread", o)
    assert gate["status"] == "pass"
    wide = copy.deepcopy(o)
    wide["spread_range"] = "1.5"
    assert pick_gates.gate_books("ncaab", "spread", wide)["status"] == "fail"
    normal = copy.deepcopy(o)
    normal["consensus_spread"] = "Texas A&M Aggies -5.5"
    assert pick_gates.gate_books("ncaab", "spread", normal)["status"] == "fail"
    agreed = copy.deepcopy(o)
    agreed["spread_range"] = "0"
    for line in agreed["lines"]:
        line["spread"] = agreed["consensus_spread"]
    assert pick_gates.gate_books("ncaab", "spread", agreed)["status"] == "pass"
    assert pick_gates.gate_books("ncaab", "total", agreed)["status"] == "fail"


def test_trial_gate_does_not_inherit_another_markets_split():
    o = odds(("total",))
    kw = dict(sport="ncaab", side="Away U", line=4.5, price=-110,
              tip=NOW + dt.timedelta(hours=5), now=NOW, away="Away U", home="Home U", odds_row=o,
              p_model=.6, p_market=.5, market_real=True, p_blended=.55, ev=.04, inj_row=None)
    spread = pick_gates.evaluate_trial(market="spread", trial_live=True, **kw)
    total = pick_gates.evaluate_trial(market="total", trial_live=True, **kw)
    assert spread["books"]["status"] == "pass"
    assert total["books"]["status"] == "fail"


def test_early_picks_warning_is_market_specific():
    o = odds(status="agree")
    c = {"market": "spread", "price": -110.0, "line": 4.5, "line_value": 4.5, "side": "Away U",
         "matchup": o["game"], "sport_up": "NCAAB", "tip": NOW + dt.timedelta(hours=5)}
    assert early_picks.house_rule_reason(dict(c, warnings="books split on total (range 2)"), o, NOW) is None
    assert early_picks.house_rule_reason(dict(c, warnings="books split on spread (range 2)"), o, NOW) == "books split"
    assert early_picks.house_rule_reason(dict(c, warnings="books split"), o, NOW) == "books split"


def test_edge_ranking_penalizes_only_split_market():
    o = odds(("total",))
    spread_o = odds(("spread",))
    assert edge_rank.line_factor(o, o, "spread", NOW, 0) == (1.0, "")
    assert "books split" in edge_rank.line_factor(o, o, "total", NOW, 0)[1]
    assert "books split" in edge_rank.line_factor(spread_o, spread_o, "spread", NOW, 0)[1]


def test_total_alert_ignores_spread_only_split():
    from tests.test_bet_alerts import PB, mv_total, qfn, qgame, NOW as ALERT_NOW
    move = mv_total()
    o = {"sport": "NHL", "game": "A Team at B Team", "status": "books split",
         "spread_range": "3", "total_range": "0", "lines": []}
    skipped = []
    alerts = ba.playbook_alerts([move], PB, {"a team at b team": o}, qfn(qgame()), ALERT_NOW, skipped)
    assert len(alerts) == 1, skipped
    o = dict(o, spread_range="0", total_range="1")
    assert ba.playbook_alerts([move], PB, {"a team at b team": o}, qfn(qgame()), ALERT_NOW, []) == []

import pytest as _pytest_tot
from betting_model import trials as _trials_tot

@_pytest_tot.fixture(autouse=True)
def _allow_totals_legacy(monkeypatch):
    _orig = _trials_tot.is_live
    monkeypatch.setattr(_trials_tot, "is_live", lambda k: False if k == "totals_tracking_only" else _orig(k))
