
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "ci"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from betting_model import health, learn, tracking
import guard_feeds


def plays():
    return pd.DataFrame([
        {"market": "spread", "clv": 1.0},
        {"market": "spread", "clv": 0.0},
        {"market": "total", "clv": -0.5},
        {"market": "moneyline", "clv": 2.0},
        {"market": "moneyline", "clv": None},
    ])


def test_overall_clv_separates_units():
    d = plays()
    assert tracking.clv_display(d) == "spreads +0.50 pts (2); totals -0.50 pts (1); moneylines +2.00% (1)"
    assert tracking.clv_rate_note(d) == "Got a better number than the close on 67% of 3 plays whose line changed; 1 unchanged."
    assert tracking.clv_display(d.iloc[0:0]) == ""
    import market_theory_live
    assert market_theory_live._split_clv_average(d) is None
    assert market_theory_live._split_clv_average(d[d.market == "moneyline"]) == 2.0


def test_learning_report_splits_units():
    d = plays().assign(sport="nba", result="W", units=1.0)
    row = learn.segment_table(d, ["sport"])[0]
    assert row["clv_avg"] is None
    assert row["clv_by_market"]["moneyline"]["average"] == 2.0
    assert learn.segment_table(d[d.market == "spread"], ["sport"])[0]["clv_avg"] == 0.5


def test_published_health_keeps_machine_status():
    rows = [{"name": "KenPom", "status": health.USING_SAVED, "last_ok": "", "note": "KenPom refused the request"},
            {"name": "ESPN", "status": "ok", "last_ok": "", "note": "fine"}]
    health.public_status(rows)
    assert rows[0]["status"] == "degraded"
    assert rows[0]["status_label"] == "Using saved data"
    assert rows[0]["note"] == "Using saved data: KenPom refused the request"
    assert rows[1] == {"name": "ESPN", "status": "ok", "last_ok": "", "note": "fine"}
    health.public_status(rows)
    assert rows[0]["note"].count("Using saved data:") == 1

    import datetime as dt
    doc = {"sources": [{"name": "KenPom", "status": "Using saved data", "last_ok": "", "note": "saved copy"}]}
    assert guard_feeds.fix_source_notes(doc, dt.datetime.now(dt.timezone.utc))
    assert doc["sources"][0]["status"] == "degraded"
    assert doc["sources"][0]["status_label"] == "Using saved data"


def test_guard_does_not_restore_mixed_health_clv():
    new = {"clv": {"avg": "", "samples": 0, "note": "No settled plays with a closing line yet."}}
    old = {"clv": {"avg": "+0.55", "samples": 10, "note": "Average points or percent."}}
    guard_feeds.carry_stats("health", new, old, "origin/main")
    assert new["clv"]["avg"] == ""
    old["clv"] = {"avg": "spreads +0.50 pts (2)", "samples": 2, "note": "Average closing line value by bet type: spreads and totals in points, moneylines in percent."}
    guard_feeds.carry_stats("health", new, old, "origin/main")
    assert new["clv"]["avg"] == "spreads +0.50 pts (2)"


def test_publishing_paths_include_only_selected_odds_and_correct_kenpom_repo():
    push = (ROOT / "ci/box_push.sh").read_text()
    line = next(i for i, l in enumerate(push.splitlines()) if "ci/reference_lines.py" in l)
    assert '*" odds_check.json "*' in push.splitlines()[line - 1]
    actions = (ROOT / "ci/actions_commit.sh").read_text()
    export = next(l for l in actions.splitlines() if "kenpom.export_shared" in l)
    assert '" ..)' in export or " ..)" in export
    assert "LOCKSAI_WARM_KENPOM=1" in (ROOT / "ci/run_job.sh").read_text()

def test_pinnacle_lesson_keeps_units_separate():
    from betting_model.results_feed import pinnacle_lesson
    sc = {"overall": {"graded_with_pinnacle_close": 3},
          "by_market": {
              "spread": {"pinnacle_clv": {"plays": 2, "average": 0.5}},
              "total": {"pinnacle_clv": {"plays": 0, "average": None}},
              "moneyline": {"pinnacle_clv": {"plays": 1, "average": 1.25}}}}
    note = pinnacle_lesson(sc)
    assert "spreads +0.50 pts (2)" in note
    assert "moneylines +1.25% (1)" in note
    assert "totals" not in note
    assert pinnacle_lesson({}) == ""
