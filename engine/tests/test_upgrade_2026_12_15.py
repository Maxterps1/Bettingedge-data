"""2026-12-15 upgrade: edge sizing, sharp signal (info only), scorecard, parlay rules, pregame recheck, feed validation."""
import datetime as dt
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ci"))

from betting_model import feed, scorecard, sharp, sizing  # noqa: E402
import parlay  # noqa: E402
import pregame_recheck as pr  # noqa: E402


def test_units_ladder():
    assert sizing.units_for(0.02, -110, force=True) == 0.5
    assert sizing.units_for(0.03, -110, force=True) == 0.75
    assert sizing.units_for(0.05, -110, force=True) == 1.5
    assert sizing.units_for(0.20, -110, force=True) == 2.0
    assert sizing.units_for(0.0, -110, force=True) is None and sizing.units_for(None, -110, force=True) is None
    assert sizing.units_for(0.03, "+150", force=True) == 0.5          # same edge at plus money -> smaller stake


def test_sharp_signal_info_only():
    row = {"spread_tickets_home": "30%", "spread_money_home": "55%", "total_over_tickets": "", "total_over_money": ""}
    assert sharp.sharp_signal(row, "spread", True).startswith("Sharp lean with")
    assert sharp.sharp_signal(row, "spread", False).startswith("Sharp lean against")
    assert sharp.sharp_signal(row, "total", True) == ""
    assert sharp.VALIDATED is False


def test_scorecard(tmp_path, monkeypatch):
    db = tmp_path / "t.sqlite"
    c = sqlite3.connect(db)
    c.execute("create table tracked (key text, source text, date text, sport text, game text, market text, toward text, line real, price real, clv real, "
              "result text, units real, note text)")
    rows = [("a", "daily_pick", "2026-12-14", "nba", "A at B", "spread", "home", -3, -110, 1.0, "W", 0.91, ""),
            ("b", "daily_pick", "2026-12-14", "nhl", "C at D", "total", "under", 6, -110, -0.5, "L", -1.0, ""),
            ("c", "locksai_flag", "2026-12-14", "nba", "E at F", "spread", "away", 4, -110, None, "P", 0.0, "paper bet id 9")]
    c.executemany("insert into tracked values (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    c.commit()
    monkeypatch.setattr(scorecard, "BETS_DB", tmp_path / "none.sqlite")
    monkeypatch.setattr(scorecard, "PICKS_LOG", tmp_path / "nolog")
    sc = scorecard.build(db)
    d = sc["categories"]["daily_picks"]
    assert d["status"] == "picks" and d["combined"]["wins"] == 1 and d["combined"]["clv_pct"] == "50%"
    assert set(d["by_sport"]) == {"NBA", "NHL"}
    assert sc["categories"]["flagged_plays"]["status"] == "tracking only"
    doc = json.loads((Path("/workspace/bettingedge-data-repo/results.json")).read_text()) if \
        Path("/workspace/bettingedge-data-repo/results.json").exists() else None
    if doc:
        doc["scorecard"] = sc
        assert not [e for e in feed.validate_extra("results", doc) if "scorecard" in e]


def _cand(game, market, ev, book="FanDuel", ok=True, p=0.55):
    return {"matchup": game, "market": market, "side": "Under" if market == "total" else game.split(" at ")[0],
            "line": 140.5 if market == "total" else 3.5, "price": -110, "book": book, "p_blended": p, "ev_best": ev,
            "gates_ok": ok, "sport_up": "NBA", "tip": dt.datetime(2026, 12, 15, 3, tzinfo=dt.timezone.utc)}


def test_parlay_rules():
    now = dt.datetime(2026, 12, 15, 1, tzinfo=dt.timezone.utc)
    cands = [_cand("A at B", "spread", .06), _cand("A at B", "total", .05), _cand("C at D", "total", .04),
             _cand("E at F", "spread", .03, ok=False), _cand("G at H", "spread", .035), _cand("I at J", "total", .031),
             _cand("K at L", "spread", .03)]
    doc = parlay.build(cands, now)
    games = [l["game"] for l in doc["legs"]]
    assert 2 <= len(games) <= 4 and len(set(games)) == len(games) and "E at F" not in games
    assert doc["book"] == "FanDuel" and doc["model_hit_prob"].endswith("%")
    assert parlay.build([_cand("A at B", "spread", .06)], now)["legs"] == []


def test_pregame_rules():
    p = {"sport": "NHL", "game": "Buffalo Sabres at Ottawa Senators", "pick": "Ottawa Senators +1.5", "tip_time": "x"}
    base = {"notes": [{"team": "Ottawa Senators", "player": "Samuel Ersson (G)", "status": "Starter Confirmed"},
                      {"team": "Buffalo Sabres", "player": "Colten Ellis (G)", "status": "Starter Confirmed"}]}
    dfo = [{"team": "Ottawa Senators", "goalie": "Leevi Merilainen", "status": "Confirmed"},
           {"team": "Buffalo Sabres", "goalie": "Colten Ellis", "status": "Confirmed"}]
    assert pr.check_nhl(p, base, dfo)[0] == "pulled"
    p2 = dict(p, pick="Buffalo Sabres +1.5")
    assert pr.check_nhl(p2, base, dfo)[0] == "downgraded"
    assert pr.check_nhl(p, base, None)[0] == "ok"
    nba = {"sport": "NBA", "game": "Philadelphia 76ers at Orlando Magic", "pick": "Orlando Magic -3.5"}
    nbase = {"notes": [{"team": "Orlando Magic", "player": "Paolo Banchero", "status": "GTD", "impact": "-3.1 pts"}]}
    assert pr.check_nba(nba, nbase, [{"team": "Orlando Magic", "player": "Paolo Banchero", "status": "Out"}])[0] == "pulled"
    assert pr.check_nba(nba, nbase, [{"team": "Philadelphia 76ers", "player": "X Y", "status": "Out"}])[0] == "downgraded"
    assert pr.check_nba(nba, nbase, [])[0] == "ok"


def test_feed_validation_new_fields():
    pick = {k: "x" for k in feed.PICK_KEYS}
    pick.update(price="-110", line="+3.5", checked_at="Dec 15, 9:00 AM PT", tip_time="2026-12-15T16:00-08:00")
    ok = dict(pick, units="1.25", sharp_signal="No sharp signal: 50% of money on 50% of bets")
    assert not [e for e in feed.validate("picks", {"date": "2026-12-15", "picks": [ok]}) if "keys" in e or "units" in e]
    bad = dict(pick, sharp_signal="x", units="1")
    assert [e for e in feed.validate("picks", {"date": "2026-12-15", "picks": [bad]}) if "keys" in e]
    doc = {"updated_at": "2026-12-15T06:00:00Z", "checks": [{"date": "2026-12-15", "sport": "NHL", "game": "A at B",
           "pick": "B +1.5", "tip_time": "t", "status": "pulled", "reason": "r", "checked_at": "1:00 PM PT"}]}
    assert feed.validate_extra("pregame", doc) == []
    doc["checks"][0]["status"] = "maybe"
    assert feed.validate_extra("pregame", doc)


def test_trials_rollback_and_compare(tmp_path, monkeypatch):
    from betting_model import trials
    monkeypatch.setattr(trials, "STATE", tmp_path / "trials_state.json")
    rows = []
    for i in range(60):   # sized plays lose on big stakes, win on small ones: sized ROI far below flat
        big = i % 2 == 0
        rows.append({"source": "locksai_flag", "date": "2026-12-20", "sport": "nba", "game": f"g{i}", "market": "spread",
                     "toward": "home", "line": -3, "price": -110, "clv": 0.5, "result": "L" if big else "W",
                     "units": -1.0 if big else 0.91, "note": "", "stake": 2.0 if big else 0.5, "ev_value": None})
    monkeypatch.setattr(trials.scorecard, "load_rows", lambda: rows)
    t, c = trials.build()
    st = {i["key"]: i["status"] for i in t["items"]}
    assert st["edge_sizing"] == "rolled back" and st["sharp_signal"] == "info only"
    assert not trials.is_live("edge_sizing")
    assert sizing.units_for(0.05, -110) == 1.0 and sizing.units_for(0.05, -110, force=True) == 1.5
    assert c["control"]["combined"]["plays"] == 60 and "NBA" in c["trial"]["by_sport"]
