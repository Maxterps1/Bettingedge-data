import datetime as dt
import json
import sqlite3
import sys
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from betting_model import feed, integrity, learn, market_join, pick_gates, source_merge, tracking, trials


def test_frozen_trial_fields_prevent_retroactive_rewrite(tmp_path):
    db = tmp_path / "tracking.sqlite"
    ledger = tmp_path / "results_ledger.json"
    with mock.patch.object(tracking, "DB", db):
        con = tracking.connect()
        con.close()
        # Insert a settled play with frozen trial_keep=0 (blocked when live)
        ok = tracking.add({
            "key": "test|k1", "source": "locksai_flag", "date": "2026-12-20", "sport": "ncaab",
            "game": "A at B", "market": "spread", "toward": "home", "side_text": "B -3.5",
            "line": -3.5, "price": -110.0, "result": "W", "units": 0.909,
            "ev_value": 0.032, "trial_keep": 0, "smg_keep": 1, "trial_stake": 0.75,
            "trial_frozen_at": "2026-12-20T10:00:00-08:00", "trial_rules_ver": "2026-12-14",
        })
        assert ok
        snap = integrity.snapshot_ledger(db_path=db, ledger_path=ledger)
        assert snap["total"] == 1
        assert integrity.check_ledger(db_path=db, ledger_path=ledger) == []

        # Mutating frozen trial_keep in sqlite must be caught by check_ledger
        con = sqlite3.connect(db)
        con.execute("UPDATE tracked SET trial_keep = 1 WHERE key = 'test|k1'")
        con.commit()
        con.close()
        errs = integrity.check_ledger(db_path=db, ledger_path=ledger)
        assert any("frozen trial_keep mutated" in e for e in errs)


def test_integrity_check_results_doc_catches_inconsistency():
    bad = {
        "scorecard": {"categories": {
            "daily_picks": {"combined": {"plays": 10, "wins": 6, "losses": 3, "pushes": 0, "units": "+2.50", "roi": "+25.0%"}},
        }},
        "market_groups": {"daily_picks": {
            "spreads_totals": {"plays": 5, "wins": 3, "losses": 2, "pushes": 0, "units": "+0.73", "roi": "+14.6%"},
            "moneylines": {"plays": 0, "wins": 0, "losses": 0, "pushes": 0, "units": "+0.00", "roi": "+0.0%"},
        }},
        "model_compare": {
            "control": {"combined": {"plays": 5, "wins": 3, "losses": 2, "pushes": 0, "units": "+0.73", "roi": "+14.6%"}},
            "trial": {"combined": {"plays": 8, "wins": 5, "losses": 3, "pushes": 0, "units": "+1.50", "roi": "+18.8%"}},
        },
    }
    errs = integrity.check_results_doc(bad)
    assert any("wins(6)+losses(3)+pushes(0) != plays(10)" in e for e in errs)
    assert any("market_groups.daily_picks plays (5) != scorecard.daily_picks (10)" in e for e in errs)
    assert any("model_compare.trial plays (8) > control plays (5)" in e for e in errs)


def test_moneylines_only_day_all_consumers(tmp_path):
    import pregame_recheck
    from ci import normalize_picks, ntfy

    now = dt.datetime(2026, 12, 29, 17, 0, tzinfo=dt.timezone.utc)
    tip = (now + dt.timedelta(minutes=30)).isoformat()
    ml_pick = {
        "sport": "NBA", "game": "A at B", "tip_time": tip,
        "pick": "B ML", "line": "ML", "price": "+145", "book": "FanDuel",
        "checked_at": "11:59 PM PT", "confidence": "Medium", "edge": "+4.2% EV",
        "reasoning": "Model likes B.", "risk": "None",
    }
    doc = {
        "date": "2026-12-29",
        "updated_at": "2026-12-29T18:00:00Z",
        "picks": [],
        "moneylines": [dict(ml_pick)],
    }

    # 1. pregame_recheck.due_picks sees moneyline picks
    due = pregame_recheck.due_picks(doc, now, 60)
    assert len(due) == 1 and due[0]["pick"] == "B ML"

    # 2. ci/ntfy.format_picks formats moneylines-only day
    _, body = ntfy.format_picks(doc)
    assert "Moneylines (trial):" in body and "B ML" in body and "No play passed" not in body

    # 3. ci/normalize_picks does NOT add no_bet_note on moneylines-only day
    (tmp_path / "picks.json").write_text(json.dumps(doc))
    assert normalize_picks.normalize(tmp_path) is False
    saved = json.loads((tmp_path / "picks.json").read_text())
    assert not saved.get("no_bet_note")

    # 4. feed.clamp_checked_at clamps moneylines checked_at
    clamped = feed.clamp_checked_at(doc)
    assert clamped["moneylines"][0]["checked_at"] != "11:59 PM PT"

    # 5. market_join includes moneylines
    assert "moneylines" in market_join.OTHER_FEED_LISTS["picks.json"]


def test_ml_underdog_cap_200_trial_and_rollback():
    with mock.patch.object(trials, "is_live", side_effect=lambda k: k == "ml_underdog_cap_200"):
        assert pick_gates.gate_price(-500, market="moneyline")["status"] == "pass"
        assert pick_gates.gate_price(-550, market="moneyline")["status"] == "fail"
        assert pick_gates.gate_price(200, market="moneyline")["status"] == "pass"
        assert pick_gates.gate_price(220, market="moneyline")["status"] == "fail"

    with mock.patch.object(trials, "is_live", return_value=False):
        assert pick_gates.gate_price(250, market="moneyline")["status"] == "pass"
        assert pick_gates.gate_price(350, market="moneyline")["status"] == "fail"


def test_large_spread_split_relax_trial_and_rollback():
    with mock.patch.object(trials, "is_live", side_effect=lambda k: k == "large_spread_split_relax"):
        assert source_merge.market_split_limit("ncaab", "spread", -25.5) == 1.5
    with mock.patch.object(trials, "is_live", return_value=False):
        assert source_merge.market_split_limit("ncaab", "spread", -25.5) == 1.0


def test_learn_anti_overfit_thresholds():
    assert learn.MIN_GAIN_U >= 3.0
    assert learn.MIN_KEPT >= 25
    assert learn.MIN_BLOCKED >= 20
    assert learn.SEG_MIN_N >= 12
    assert learn.MIN_BOOT >= 0.90
