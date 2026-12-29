"""Tests for Dec 29, 2026 full audit, Unibet removal, large-spread split alignment, durable trial alerts,
and separate Spreads & Totals vs Moneylines groups across daily card, Top 10, and results."""
import datetime as dt
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

import best_bets
import watchdog
from betting_model import actionnetwork, feed, pick_gates, props, results_feed, source_merge, top10, trials, ufc
from ci import early_picks

PT = ZoneInfo("America/Los_Angeles")
NOW = dt.datetime(2026, 12, 29, 13, 0, tzinfo=PT)


def test_unibet_removed_from_live_books_and_kept_in_retired():
    assert 247 not in actionnetwork.BOOKS
    assert 247 not in actionnetwork.REAL_BOOKS
    assert actionnetwork.RETIRED_BOOKS.get(247) == "Unibet"
    assert "247" not in props.AN_BOOK_NAMES
    assert 247 not in ufc.AN_BOOKS
    assert 247 not in ufc.REAL


def test_watchdog_check_books_flags_retired_and_low_coverage():
    games = []
    active_books = [actionnetwork.BOOKS[b] for b in actionnetwork.REAL_BOOKS]
    for i in range(25):
        lines = [{"book": b} for b in active_books if b != "Hard Rock"]
        if i == 0:
            lines.append({"book": "Unibet"})
            lines.append({"book": "Hard Rock"})
        games.append({"game": f"A{i} at B{i}", "lines": lines})
    items = []
    watchdog.check_books({"odds_check.json": {"games": games}}, items)
    msgs = [it["msg"] for it in items]
    assert any("Unibet" in m and "retired" in m for m in msgs)
    assert any("Hard Rock" in m and "low live coverage" in m for m in msgs)


def test_market_split_limit_large_spread_and_status_alignment():
    assert source_merge.market_split_limit("ncaab", "spread", 5.5) == 1.0
    assert source_merge.market_split_limit("ncaab", "spread", -36.5) == 1.5
    assert source_merge.market_split_limit("ncaab", "total", 164.5) == 1.0
    assert source_merge.market_split_limit("ncaaf", "spread", -24.5) == 2.0

    # Large spread with 1.0 range passes gate_books; 1.5 fails; normal spread with 1.0 fails
    o_big = {"sport": "NCAAB", "consensus_spread": "Home -28.5", "spread_range": "1", "total_range": "0.5", "status": "agree"}
    assert pick_gates.gate_books("ncaab", "spread", o_big)["status"] == "pass"
    o_big_wide = dict(o_big, spread_range="1.5")
    assert pick_gates.gate_books("ncaab", "spread", o_big_wide)["status"] == "fail"
    o_norm = dict(o_big, consensus_spread="Home -4.5")
    assert pick_gates.gate_books("ncaab", "spread", o_norm)["status"] == "fail"


def test_durable_trial_alerts_survive_repeated_runs(monkeypatch, tmp_path):
    af = tmp_path / "trial_alerts.json"
    monkeypatch.setattr(trials, "ALERTS_FILE", af)
    d1 = dt.date(2026, 12, 29)
    a = [{"key": "prob_calibration", "kind": "review_30", "label": "Cal", "at": "2026-12-29", "message": "Review at 30 plays"}]
    out1 = trials._persist_alerts(a, d1, write_state=True)
    assert len(out1) == 1 and af.exists()
    # Second run same day with no new alerts still returns the persisted alert
    out2 = trials._persist_alerts([], d1, write_state=True)
    assert len(out2) == 1 and out2[0]["key"] == "prob_calibration"
    # Expired after 3 days
    out3 = trials._persist_alerts([], dt.date(2027, 1, 2), write_state=True)
    assert out3 == []


def test_early_picks_separates_spreads_totals_and_moneylines(monkeypatch, tmp_path):
    tip = NOW + dt.timedelta(hours=4)
    def mk_cand(idx, market, price=-110, line=-3.5, ev=0.05):
        return {
            "sport": "ncaab", "sport_up": "NCAAB", "matchup": f"Away{idx} at Home{idx}",
            "market": market, "side": f"Home{idx}", "line": "ML" if market == "moneyline" else f"{line:+g}",
            "line_value": None if market == "moneyline" else line,
            "price": price, "book": "FanDuel", "tip": tip, "ev_best": ev,
            "p_model_raw": 0.60, "p_market_fair": 0.52, "p_blended": 0.58,
            "confidence": "Low-medium", "model_minus_market": 3.0, "warnings": "",
            "gates": {"started": {"status": "pass", "why": ""}}, "gates_ok": True,
            "gates_trial": {"started": {"status": "pass", "why": ""}}, "gates_trial_ok": True,
        }
    cands = [mk_cand(i, "spread", -110, -3.5, 0.06 - i * 0.002) for i in range(5)] + [
        mk_cand(10, "moneyline", 140, None, 0.09),
        mk_cand(11, "moneyline", -130, None, 0.08),
        mk_cand(12, "moneyline", 180, None, 0.07),
        mk_cand(0, "moneyline", 150, None, 0.10),  # same game as spread #0 -> must be skipped
    ]
    odds_games = [{"sport": "NCAAB", "game": c["matchup"], "status": "agree",
                   "consensus_spread": f"{c['side']} -3.5", "spread_range": "0.5", "total_range": "0.5",
                   "books_quoted": "8", "lines": []} for c in cands]
    docs = {"odds_check": {"games": odds_games}, "public": {"games": []}}
    monkeypatch.setattr(early_picks.bb, "build_candidates", lambda *a, **kw: (cands, [], []))
    monkeypatch.setattr(trials, "is_live", lambda k: k in ("daily_card_moneylines", "sport_market_gates"))
    rep = {}
    doc = early_picks.build(tmp_path, NOW, max_n=4, max_ml=2, card="morning", docs=docs, run=None, report=rep)
    assert len(doc["picks"]) == 4
    assert len(doc["moneylines"]) == 2
    assert all(p["line"] != "ML" for p in doc["picks"])
    assert all(p["line"] == "ML" for p in doc["moneylines"])
    # Game 0 was taken by spreads, so ML for Game 0 is excluded
    assert "Away0 at Home0" not in {p["game"] for p in doc["moneylines"]}
    assert feed.validate("picks", doc) == []


def test_results_feed_market_groups_structure():
    mg = results_feed.build_market_groups()
    assert set(mg.keys()) == {"daily_picks", "flagged_plays"}
    for cat in ("daily_picks", "flagged_plays"):
        assert set(mg[cat].keys()) == {"spreads_totals", "moneylines"}
        for grp in ("spreads_totals", "moneylines"):
            rec = mg[cat][grp]
            for k in ("plays", "wins", "losses", "pushes", "units", "roi", "clv_pct", "clv_plays"):
                assert k in rec
