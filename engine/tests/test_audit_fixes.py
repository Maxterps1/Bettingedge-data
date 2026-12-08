"""Tests for the backend-audit fixes: pick import/price parsing, the weekly retune gate and rollback rule, the feed
manifest, and the calibration sandbox."""
import datetime as dt
import importlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from betting_model import tracking  # noqa: E402


def test_price_parses_text_and_numbers():
    assert tracking._price("-110") == -110.0
    assert tracking._price("-110 (Caesars, 10:24 AM PT)") == -110.0
    assert tracking._price("+105 (BetMGM)") == 105.0
    assert tracking._price(-111) == -111.0
    assert tracking._price(None) == -110.0
    assert tracking._price("") == -110.0


def test_import_picks_skips_list_json(tmp_path, monkeypatch):
    (tmp_path / "page_rows_2026-12-03.json").write_text(json.dumps([["NBA", "A", "B"]]))
    (tmp_path / "2026-12-03.json").write_text(json.dumps({"date": "2026-12-03", "picks": []}))
    monkeypatch.setattr(tracking, "PICKS_LOG", tmp_path)
    monkeypatch.setattr(tracking, "FEED_PICKS", tmp_path / "none.json")
    s = tracking.import_picks(dt.date(2026, 12, 3))
    assert s["files"] == 2 and s["picks"] == 0 and s["new"] == 0


def test_settle_row_handles_numeric_price():
    r = pd.Series({"toward": "home", "market": "spread", "line": -1.5, "price": tracking._price("-110 (Caesars)")})
    out = tracking.settle_row(r, {"home_score": 80, "away_score": 70, "spread_home": -2.5})
    assert out["result"] == "W" and out["units"] == 0.909 and out["clv"] == 1.0


def _retune():
    return importlib.import_module("weekly_retune")


def test_gate_requires_gain_both_halves_sample_and_no_mae_regression():
    w = _retune()
    live = {"n": 400, "logloss": 0.6300, "margin_mae": 10.0}
    good = {"n": 400, "logloss": 0.6290, "margin_mae": 10.0}
    assert w.gate(live, good, [0.63, 0.63], [0.629, 0.629])[0]
    assert not w.gate(live, {**good, "n": 100}, [0.63, 0.63], [0.629, 0.629])[0]                 # too few games
    assert not w.gate(live, {**good, "logloss": 0.6299}, [0.63, 0.63], [0.6299, 0.6299])[0]     # gain too small
    assert not w.gate(live, good, [0.63, 0.63], [0.629, 0.6301])[0]                              # one half worse
    assert not w.gate(live, {**good, "margin_mae": 10.01}, [0.63, 0.63], [0.629, 0.629])[0]      # error worse


def test_rollback_rule():
    w = _retune()
    prev = {"n": 150, "logloss": 0.60, "margin_mae": 9.0}
    assert w.should_rollback({"n": 150, "logloss": 0.602, "margin_mae": 9.1}, prev)[0]
    assert not w.should_rollback({"n": 150, "logloss": 0.602, "margin_mae": 8.9}, prev)[0]      # error better
    assert not w.should_rollback({"n": 150, "logloss": 0.6005, "margin_mae": 9.1}, prev)[0]     # tiny
    assert not w.should_rollback({"n": 50, "logloss": 0.7, "margin_mae": 12}, prev)[0]           # too few games


def test_manifest_flags_stale_and_is_stable(tmp_path):
    m = importlib.import_module("manifest")
    (tmp_path / "moves.json").write_text(json.dumps({"updated_at": "2026-12-03T10:00:00Z", "moves": [1, 2]}))
    (tmp_path / "games.json").write_text(json.dumps({"updated_at": "2026-12-03T19:00:00Z", "games": [1]}))
    now = dt.datetime(2026, 12, 3, 20, 0, tzinfo=dt.timezone.utc)
    d = m.build(tmp_path, now)
    by = {f["file"]: f for f in d["feeds"]}
    assert by["moves.json"]["status"] == "stale" and by["moves.json"]["rows"] == 2
    assert by["games.json"]["status"] == "fresh" and len(by["games.json"]["version"]) == 12


def test_sandbox_redirects_calibration(tmp_path):
    from betting_model import backtest, injuries, model, sandbox
    old = (model.PARAMS_FILE, injuries.PARAMS_FILE, backtest.PARAMS_FILE)
    try:
        p = sandbox.use_sandbox(tmp_path / "sb")
        assert model.PARAMS_FILE == p == injuries.PARAMS_FILE == backtest.PARAMS_FILE and p.exists()
        assert p != old[0]
    finally:
        model.PARAMS_FILE, injuries.PARAMS_FILE, backtest.PARAMS_FILE = old
