"""Schema tests for the bettingedge.grok.me JSON feed (picks.json, model.json, games.json)."""
import json

import pandas as pd
import pytest

from betting_model import feed

START = "2026-12-04T03:00:00Z"   # 7:00 PM PT on Dec 3


def flagged_df():
    return pd.DataFrame([{
        "sport": "nhl", "game_id": "1", "start_utc": START, "matchup": "Utah Mammoth @ Vegas Golden Knights",
        "market": "moneyline", "side": "Utah Mammoth", "line": "ML", "line_value": None, "price": 165.0, "book": "Caesars",
        "price_median": 154.0, "p_model_raw": 0.437, "p_market_fair": 0.378, "model_weight": 0.15, "p_blended": 0.387,
        "ev_best": 0.0236, "stake_pct_bankroll": 0.4, "model_minus_market": None, "confidence": "lean",
        "external_check": "", "warnings": "goalies not both confirmed <b>", "flagged": True}])


def all_markets_df():
    return pd.DataFrame([
        {"sport": "nba", "matchup": "Washington Wizards @ Miami Heat", "market": "total", "side": "Over", "line_value": 230.5,
         "model_margin_home": 8.0, "model_total": 237.5, "model_minus_market": 7.0, "flagged": False},
        {"sport": "nba", "matchup": "Washington Wizards @ Miami Heat", "market": "spread", "side": "Washington Wizards",
         "line_value": 10.5, "model_margin_home": 8.0, "model_total": 237.5, "model_minus_market": 2.5, "flagged": False},
        {"sport": "nba", "matchup": "Washington Wizards @ Miami Heat", "market": "spread", "side": "Miami Heat",
         "line_value": -10.5, "model_margin_home": 8.0, "model_total": 237.5, "model_minus_market": -2.5, "flagged": False}])


def proj_df():
    return pd.DataFrame([
        {"sport": "nba", "game_id": "2", "start_utc": "2026-12-04T00:30:00Z", "away_name": "Washington Wizards",
         "home_name": "Miami Heat", "proj_margin": 8.0, "proj_total": 237.5, "p_home_win": 0.73, "spread_home": -10.5, "total": 230.5},
        {"sport": "ncaab", "game_id": "3", "start_utc": START, "away_name": "A", "home_name": "B",
         "proj_margin": -2.0, "proj_total": 140.0, "p_home_win": 0.43, "spread_home": float("nan"), "total": float("nan")}])


def test_picks_schema():
    doc = feed.build_picks(flagged_df(), "2026-12-03")
    assert list(doc) == ["date", "updated_at", "picks"]
    assert feed.validate("picks", doc) == []
    p = doc["picks"][0]
    assert list(p)[:len(feed.PICK_KEYS)] == feed.PICK_KEYS   # 2026-12-22: optional trailing recommended_units / staking_note
    assert all(k in feed.PICK_OPTIONAL for k in list(p)[len(feed.PICK_KEYS):])
    assert p["price"] == "+165" and p["line"] == "" and p["sport"] == "NHL"
    assert p["book"] == "Caesars" and p["checked_at"].endswith("PT")
    assert p["pick"] == "Utah Mammoth"
    assert p["tip_time"] == "2026-12-03T19:00-08:00"
    assert "<" not in p["risk"]           # plain text only
    assert "..." not in p["risk"] and len(p["risk"]) <= 280


def test_empty_picks_valid():
    doc = feed.build_picks(pd.DataFrame(), "2026-12-03")
    assert doc["picks"] == [] and feed.validate("picks", doc) == []


def test_model_schema_and_flags():
    rec = {"wins": 3, "losses": 2, "pushes": 1, "last7": {"wins": 1, "losses": 0, "pushes": 0}}
    doc = feed.build_model(all_markets_df(), pd.DataFrame(), rec)
    assert doc["model"] == "locksAI" and feed.validate("model", doc) == []
    assert list(doc) == ["updated_at", "model", "record", "flags"]
    assert doc["record"]["last7"] == {"wins": 1, "losses": 0, "pushes": 0}
    flags = doc["flags"]
    assert [list(f) for f in flags] == [feed.FLAG_KEYS] * 2
    sp = next(f for f in flags if "spread" in f["note"])
    assert sp["model_line"] == "-8.0" and sp["market_line"] == "-10.5" and sp["gap"] == 2.5


def test_games_schema_and_agreement():
    doc = feed.build_games(proj_df())
    assert feed.validate("games", doc) == []
    g0, g1 = doc["games"]
    assert list(g0) == feed.GAME_KEYS
    assert g0["agreement"] == "disagree"          # 8.0 vs 10.5 = 2.5 pts gap, NBA unit 1.0 -> 2.5x
    assert g1["market_spread"] is None and g1["agreement"] == "no market"
    json.dumps(doc, allow_nan=False)              # strict JSON: no NaN


def test_validation_catches_problems():
    bad = {"date": "12/3", "updated_at": "now", "picks": [{"sport": "NBA"}]}
    assert len(feed.validate("picks", bad)) >= 3
    leak = feed.build_games(proj_df())
    leak["games"][0]["game"] = "x github_pat_" + "A" * 30
    assert any("secret" in e for e in feed.validate("games", leak))


def test_plain_strips_markup_and_secrets():
    assert feed.plain("**Heat** <i>-3</i> | token: abc123") == "Heat -3 removed"
    assert feed.plain("reverse_line_move") == "reverse_line_move"  # mid-word underscores are kept
    assert feed.plain("_italic_") == "italic"


def test_write_feed_only_writes_json(tmp_path):
    docs = {"picks": feed.build_picks(flagged_df(), "2026-12-03"),
            "model": feed.build_model(all_markets_df(), pd.DataFrame(), {"last7": {}}),
            "games": feed.build_games(proj_df())}
    paths = feed.write_feed(tmp_path, docs)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["games.json", "model.json", "picks.json"]
    for name, p in paths.items():
        assert json.loads(p.read_text()) == json.loads(json.dumps(docs[name]))
    docs["picks"]["date"] = "bad"
    with pytest.raises(ValueError):
        feed.write_feed(tmp_path, docs)
