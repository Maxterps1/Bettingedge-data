"""Part 3 (2026-12-22): Pinnacle CLV scorecard by sport/market + conservative quarter-Kelly staking."""
import json
from pathlib import Path

import pytest

from betting_model import feed, staking

REPO = Path("/workspace/bettingedge-data-repo")


def test_quarter_kelly_minus_110():
    k = staking.kelly_units(0.55, -110)
    b = 100 / 110
    f = (b * 0.55 - 0.45) / b
    assert k["quarter_kelly_units"] == pytest.approx(round(0.25 * f * 100, 2), abs=0.011)
    assert k["units"] == 1.38 and k["tier"] == "1.0u standard"


def test_quarter_kelly_minus_105_and_plus_150():
    k = staking.kelly_units(0.54, "-105")
    b = 100 / 105
    assert k["quarter_kelly_units"] == round(25 * (b * 0.54 - 0.46) / b, 2)
    k2 = staking.kelly_units(0.45, "+150")
    assert k2["quarter_kelly_units"] == round(25 * (1.5 * 0.45 - 0.55) / 1.5, 2)
    assert k2["units"] == 2.0 and k2["tier"] == "2.0u max"       # raw 2.08 -> capped


def test_negative_ev_returns_zero():
    for p, o in [(0.50, -110), (0.50, -105), (0.39, 150), (0.52, -110)]: 
        k = staking.kelly_units(p, o)
        assert k["units"] == 0.0 and k["tier"] == "no bet"
    assert staking.kelly_units(None, -110)["units"] == 0.0
    assert staking.kelly_units(0.6, None)["units"] == 0.0


def test_floor_and_cap():
    k = staking.kelly_units(0.53, -110)          # small positive edge -> raw quarter-Kelly under 0.5
    assert 0 < k["quarter_kelly_units"] < 0.5 and k["units"] == 0.5 and k["tier"] == "0.5u lean"
    k = staking.kelly_units(0.70, -110)
    assert k["units"] == 2.0 and k["tier"] == "2.0u max"
    for p in [i / 100 for i in range(30, 95)]:
        for o in (-150, -110, -105, 100, 150, 250):
            u = staking.kelly_units(p, o)["units"]
            assert u == 0.0 or 0.5 <= u <= 2.0


def test_risk_and_sample_cap_at_1u():
    assert staking.kelly_units(0.60, -110)["units"] == 2.0
    assert staking.kelly_units(0.60, -110, risk_flag=True)["units"] == 1.0
    assert staking.kelly_units(0.60, -110, confidence="Low")["units"] == 1.0
    assert staking.kelly_units(0.60, -110, sample_verified=False)["units"] == 1.0
    k = staking.kelly_units(0.60, -110, qualifying=False)
    assert k["units"] == 0.0
    assert "Quarter-Kelly" in staking.kelly_units(0.55, -110)["note"]


def test_risk_flag_detection():
    assert staking.risk_flagged({"risks": "injuries: Star Guard (X, OUT)"})
    assert staking.risk_flagged({"risks": "goalie: check the confirmed starter before betting"})
    assert not staking.risk_flagged({"risks": "injury model -0.30 pts (home view)"})
    assert not staking.risk_flagged({"risks": "gate injury: college injury reports are limited (only model estimates)"})


def _plays():
    rows = []
    for i in range(40):      # ncaab spreads: 40 with Pinnacle close, avg +0.5
        rows.append({"sport": "ncaab", "market": "spread", "result": "W" if i % 2 else "L", "pin": 0.5, "cons": 0.0})
    for i in range(10):      # nba totals: small sample
        rows.append({"sport": "nba", "market": "total", "result": "L", "pin": None, "cons": -1.0})
    for i in range(35):      # nhl moneylines: negative Pinnacle CLV
        rows.append({"sport": "nhl", "market": "moneyline", "result": "W", "pin": -1.0, "cons": None})
    return rows


def test_scorecard_grouping_and_verdicts(monkeypatch):
    plays = _plays()
    monkeypatch.setattr(staking, "clv_rows", lambda p=None, g=None: plays)
    sc = staking.clv_scorecard(plays=[], gs=[])
    assert set(staking.SPORTS) <= set(sc["by_sport"]) and set(sc["by_market"]) == {"spread", "total", "moneyline"}
    assert sc["by_sport"]["ncaab"]["graded_with_pinnacle_close"] == 40
    assert sc["by_sport"]["ncaab"]["verdict"] == "keep: positive CLV"
    assert sc["by_sport"]["nba"]["verdict"].startswith("building sample (n=0")
    assert sc["by_sport"]["nba"]["consensus_fallback_count"] == 10
    assert sc["by_sport"]["nhl"]["verdict"] == "watch/prune"
    assert sc["by_market"]["spread"]["graded"] == 40 and sc["by_market"]["moneyline"]["graded"] == 35
    assert sc["overall"]["graded"] == 85 and sc["overall"]["graded_with_pinnacle_close"] == 75
    assert sc["overall"]["status"] == "mixed"     # spreads were positive; moneylines were negative
    assert sc["overall"]["avg_clv_vs_pinnacle_close"] is None
    assert sc["overall"]["record"] == "55-30-0"
    assert "ncaab spread" in sc["by_sport_market"]


def test_scorecard_small_sample_overall(monkeypatch):
    plays = [{"sport": "nhl", "market": "spread", "result": "W", "pin": 0.0, "cons": 0.0}]
    monkeypatch.setattr(staking, "clv_rows", lambda p=None, g=None: plays)
    sc = staking.clv_scorecard(plays=[], gs=[])
    assert sc["overall"]["status"] == "building sample"
    assert sc["by_sport"]["ufc"]["graded"] == 0


def test_live_results_and_picks_schema_stable():
    if not (REPO / "results.json").exists():
        pytest.skip("no data repo")
    res = json.loads((REPO / "results.json").read_text())
    assert feed.validate_extra("results", res) == []
    picks = json.loads((REPO / "picks.json").read_text())
    assert feed.validate("picks", picks) == []
    for p in picks["picks"]:
        assert list(p)[:len(feed.PICK_KEYS)] == feed.PICK_KEYS
