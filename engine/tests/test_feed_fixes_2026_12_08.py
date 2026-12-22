"""Fixes from the Dec 8 live site check: results categories, model record, started games, clipped chances,
Caesars note, football empty state, picks.json untouched."""
import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from betting_model import feed, tracking  # noqa: E402
from betting_model import results_feed  # noqa: E402

TODAY = dt.date(2026, 12, 8)


def _row(source, date, game, side, result, units, market="spread", toward="home", key=None):
    return {"key": key or f"{source}|{date}|{game}|{side}", "source": source, "date": date, "sport": "ncaab", "game": game,
            "market": market, "toward": toward, "side_text": side, "line": -1.5, "price": -110.0, "result": result,
            "units": units, "clv_text": "+0.0 pts", "settled_at": f"{date}T23:00:00-08:00"}


@pytest.fixture()
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, "DB", tmp_path / "t.sqlite")
    rows = [_row("daily_pick", "2026-12-03", "A at B", "B -1.5", "L", -1.0),
            _row("daily_pick", "2026-12-03", "C at D", "D -2.5", "L", -1.0),
            _row("locksai_flag", "2026-12-03", "A at B", "B -1.5", "L", -1.0),  # same bet as the first daily pick
            _row("locksai_flag", "2026-12-03", "E at F", "E 12.5", "W", 0.98, toward="away"),
            _row("big_move", "2026-12-04", "G at H", "follow H spread", "W", 0.91),
            _row("big_move", "2026-12-04", "I at J", "follow J spread", "L", -1.0),
            _row("big_move", "2026-11-20", "K at L", "follow L spread", "W", 0.91),  # older than 7 days
            _row("opening_value", "2026-12-03", "M at N", "N", "W", 1.2, market="moneyline")]
    for r in rows:
        tracking.add(r)
    return rows


def test_category_records_and_recent(db):
    s = tracking.summary(TODAY)
    c = s["by_category"]
    assert (c["daily_picks"]["wins"], c["daily_picks"]["losses"]) == (0, 2)
    assert (c["flagged_plays"]["wins"], c["flagged_plays"]["losses"]) == (1, 1)
    assert (c["move_signals"]["wins"], c["move_signals"]["losses"]) == (2, 1)  # includes the old Nov row (all-time)
    assert c["daily_picks"]["units"] == "-2.00" and c["daily_picks"]["roi"] == "-100.0%"
    # backward compatible record = daily picks + flagged plays only
    assert (s["record"]["wins"], s["record"]["losses"]) == (1, 3)
    rec = s["recent_all"]
    assert len(rec) == 7  # the Nov 20 row is outside the 7 day window
    assert [r["category"] for r in rec[:2]] == ["daily_picks", "daily_picks"]  # daily picks first
    assert {r["category"] for r in rec} == {"daily_picks", "flagged_plays", "move_signals", "opening_value_signals", "bet_alerts"} - {"bet_alerts"}
    assert all(r["pick"].endswith(")") for r in rec)
    assert s["overlap_plays"] == 1
    dup = [r for r in rec if r.get("note")]
    assert len(dup) == 1 and dup[0]["category"] == "flagged_plays"


def test_results_doc_validates_and_label_matches(db, monkeypatch):
    monkeypatch.setattr(results_feed, "playbook_rows", lambda: ([], 0))
    doc, _ = results_feed.build_results(TODAY)
    assert feed.validate_extra("results", doc) == []
    assert list(doc)[:8] == ["updated_at", "record", "last7", "by_sport", "clv_avg", "recent", "lessons", "move_playbook"]
    assert list(doc["records"]) == ["daily_picks", "flagged_plays", "move_signals", "opening_value_signals", "bet_alerts", "totals_leans"]
    assert "Daily picks + flagged plays only" in doc["record_label"] and "4 settled plays" in doc["record_label"]
    assert "appears in both lists" in doc["record_label"]
    assert doc["records"]["daily_picks"]["plays"] == 2
    assert all(isinstance(doc["records"][k]["wins"], int) for k in doc["records"])


def test_old_results_layout_still_validates():
    old = {"updated_at": "2026-12-08T05:44:59Z", "record": {"wins": 2, "losses": 8, "pushes": 0, "units": "-5.12", "roi": "-51.2%"},
           "last7": {"wins": 2, "losses": 8, "pushes": 0, "units": "-5.12", "roi": "-51.2%"}, "by_sport": {}, "clv_avg": "+0.08",
           "recent": [{"date": "2026-12-04", "sport": "NHL", "game": "A at B", "pick": "x", "result": "Win", "clv": ""}],
           "lessons": [], "move_playbook": []}
    assert feed.validate_extra("results", old) == []


def test_model_record_matches_results_record(db):
    s = tracking.summary(TODAY)
    mr = tracking.model_record(TODAY)
    assert mr["wins"] == s["record"]["wins"] and mr["losses"] == s["record"]["losses"]
    assert mr["last7"]["losses"] == s["last7"]["losses"] == 3
    assert (mr["wins"], mr["losses"], mr["pushes"]) == (1, 3, 0)


def test_sync_model_record_writes_validated_file(tmp_path):
    doc = {"updated_at": "2026-12-08T05:37:45Z", "model": "locksAI",
           "record": {"wins": 0, "losses": 0, "pushes": 0, "last7": {"wins": 0, "losses": 0, "pushes": 0}}, "flags": []}
    (tmp_path / "model.json").write_text(json.dumps(doc))
    rec = {"wins": 2, "losses": 8, "pushes": 0, "last7": {"wins": 2, "losses": 8, "pushes": 0}}
    assert feed.sync_model_record(tmp_path, rec) is True
    out = json.loads((tmp_path / "model.json").read_text())
    assert out["record"] == rec and out["updated_at"] == doc["updated_at"]
    assert feed.sync_model_record(tmp_path, rec) is False  # idempotent


def test_prune_started_games_flags_and_clip(tmp_path):
    now = dt.datetime(2026, 12, 8, 8, 30, tzinfo=dt.timezone.utc)  # 12:30 AM PT Dec 8
    games = {"updated_at": "2026-12-08T05:42:06Z", "games": [
        {"sport": "NBA", "game": "Miami Heat at Indiana Pacers", "tip_time": "2026-12-07T16:00-08:00", "locksai_win_prob_home": "41%"},
        {"sport": "NCAAB", "game": "Mississippi Valley State Delta Devils at UConn Huskies", "tip_time": "2026-12-08T16:00-08:00",
         "locksai_win_prob_home": "100%"},
        {"sport": "NCAAB", "game": "Wagner Seahawks at St. John's Red Storm", "tip_time": "2026-12-08T15:30-08:00",
         "locksai_win_prob_home": "0%"}]}
    model = {"updated_at": "x", "model": "locksAI", "record": {}, "flags": [
        {"sport": "NBA", "game": "Miami Heat @ Indiana Pacers", "note": "n"},
        {"sport": "NCAAB", "game": "Mississippi Valley State Delta Devils @ UConn Huskies", "note": "n"}]}
    fw = {"updated_at": "x", "window": "w", "games": [
        {"sport": "NFL", "game": "Dallas Cowboys at Seattle Seahawks", "tip_time": "2026-12-07T17:15-08:00"},
        {"sport": "NFL", "game": "Minnesota Vikings at New England Patriots", "tip_time": "2026-12-10T17:15-08:00"}]}
    for n, d in (("games", games), ("model", model), ("football_week", fw)):
        (tmp_path / f"{n}.json").write_text(json.dumps(d))
    st = feed.prune_started_feeds(tmp_path, now=now)
    assert st == {"games_dropped": 1, "football_dropped": 1, "flags_dropped": 1}
    g = json.loads((tmp_path / "games.json").read_text())
    assert [x["game"].split(" at ")[0] for x in g["games"]] == ["Mississippi Valley State Delta Devils", "Wagner Seahawks"]
    assert [x["locksai_win_prob_home"] for x in g["games"]] == ["98%", "2%"]
    assert g["updated_at"] == "2026-12-08T05:42:06Z"
    assert len(json.loads((tmp_path / "model.json").read_text())["flags"]) == 1
    f = json.loads((tmp_path / "football_week.json").read_text())
    assert len(f["games"]) == 1
    assert f["empty_state"]["NFL"] == "" and "NCAAF" in f["empty_state"]["NCAAF"]
    assert feed.prune_started_feeds(tmp_path, now=now) == {"games_dropped": 0, "football_dropped": 0, "flags_dropped": 0}


def test_build_games_clips_and_drops_started():
    proj = pd.DataFrame([
        {"sport": "ncaab", "away_name": "A", "home_name": "B", "start_utc": "2026-12-08T00:00:00Z", "proj_margin": 5.0,
         "proj_total": 140.0, "p_home_win": 0.7, "spread_home": -3.5, "total": 140.5},
        {"sport": "ncaab", "away_name": "C", "home_name": "D", "start_utc": "2026-12-09T00:00:00Z", "proj_margin": 35.0,
         "proj_total": 140.0, "p_home_win": 0.9999, "spread_home": -40.5, "total": 140.5}])
    now = dt.datetime(2026, 12, 8, 8, 0, tzinfo=dt.timezone.utc)
    allg = feed.build_games(proj)["games"]
    assert len(allg) == 2 and allg[1]["locksai_win_prob_home"] == 0.98
    live = feed.build_games(proj, drop_started=True, now=now)["games"]
    assert [g["game"] for g in live] == ["C @ D"]
    assert feed.validate("games", feed.build_games(proj)) == []
    bad = {"updated_at": "2026-12-08T00:00:00Z", "games": [{**allg[0], "locksai_win_prob_home": 1.0}]}
    assert any("win prob" in p for p in feed.validate("games", bad))


def test_build_flags_drops_started():
    am = pd.DataFrame([
        {"sport": "nba", "market": "total", "model_minus_market": 6.0, "model_total": 230.0, "line_value": 224.0, "side": "Over",
         "matchup": "A @ B", "flagged": False, "start_utc": "2026-12-07T20:00:00Z", "model_margin_home": 1.0},
        {"sport": "nba", "market": "total", "model_minus_market": 7.0, "model_total": 231.0, "line_value": 224.0, "side": "Over",
         "matchup": "C @ D", "flagged": False, "start_utc": "2026-12-09T03:00:00Z", "model_margin_home": 1.0}])
    now = dt.datetime(2026, 12, 8, 8, 0, tzinfo=dt.timezone.utc)
    flags = feed.build_flags(am, am, now=now)
    assert [f["game"] for f in flags] == ["C @ D"]


def test_stringify_clips_percent(tmp_path):
    import subprocess
    p = tmp_path / "games.json"
    p.write_text(json.dumps({"updated_at": "2026-12-08T00:00:00Z", "games": [
        {"sport": "NCAAB", "game": "A @ B", "tip_time": "2026-12-09T16:00-08:00", "locksai_margin": 30.0, "locksai_total": 140.0,
         "locksai_win_prob_home": 0.9991, "market_spread": -40.5, "market_total": 141.0, "agreement": "disagree"}]}))
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(root / "stringify_games.py"), str(p)], check=True, cwd=root)
    assert json.loads(p.read_text())["games"][0]["locksai_win_prob_home"] == "98%"


def test_football_empty_state():
    assert feed.football_empty_state([]) == {"NFL": feed.EMPTY_STATE_TEXT["NFL"], "NCAAF": feed.EMPTY_STATE_TEXT["NCAAF"]}
    es = feed.football_empty_state([{"sport": "NCAAF"}, {"sport": "NFL"}])
    assert es == {"NFL": "", "NCAAF": ""}
    assert all(feed.plain(t) == t and t.isascii() for t in feed.EMPTY_STATE_TEXT.values())


def test_caesars_note_in_odds_check_source():
    src = (Path(__file__).resolve().parents[1] / "betting_model" / "source_merge.py").read_text()
    assert "Caesars spread" in src and "Caesars total" in src


def test_export_never_writes_picks(tmp_path):
    d = tmp_path / "2026-12-08"
    d.mkdir()
    for n in ("flagged", "all_markets", "projections"):
        (d / f"{n}_2026-12-08.csv").write_text("")
    (tmp_path / "out").mkdir()
    paths = feed.export("2026-12-08", tmp_path, {"wins": 1, "losses": 2, "pushes": 0, "last7": {}}, tmp_path / "out")
    assert set(paths) == {"model", "games"}
    m = json.loads((tmp_path / "out" / "model.json").read_text())
    assert m["record"]["wins"] == 1 and m["record"]["losses"] == 2


def test_watchdog_content_checks():
    import watchdog
    items = []
    now = watchdog.NOW
    old_tip = (now - dt.timedelta(hours=5)).astimezone(dt.timezone(dt.timedelta(hours=-8))).isoformat(timespec="minutes")
    docs = {"games.json": {"games": [{"sport": "NBA", "game": "A at B", "tip_time": old_tip, "locksai_win_prob_home": "100%"}]},
            "model.json": {"record": {"wins": 0, "losses": 0, "pushes": 0},
                           "flags": [{"sport": "NBA", "game": "X @ Y"}]},
            "football_week.json": {"games": []},
            "results.json": {"record": {"wins": 2, "losses": 8, "pushes": 0}}}
    watchdog.check_content(docs, items)
    msgs = " | ".join(i["msg"] for i in items)
    assert "outside 2% to 98%" in msgs and "started over 75 min ago" in msgs
    assert "flag(s) for games not in games.json" in msgs and "empty_state" in msgs
    assert "differs from results.json" in msgs and "per-category records" in msgs


def test_orient_to_board_swaps_home_away(tmp_path):
    from betting_model.market_join import orient_to_board
    (tmp_path / "games.json").write_text(json.dumps({"updated_at": "x", "games": [
        {"sport": "NCAAB", "game": "Alabama Crimson Tide at Houston Cougars", "tip_time": "2026-12-08T15:30-08:00"}]}))
    (tmp_path / "odds_check.json").write_text(json.dumps({"updated_at": "x", "games": [
        {"sport": "NCAAB", "game": "Houston Cougars at Alabama Crimson Tide", "consensus_spread": "Alabama Crimson Tide +10.5",
         "lines": [{"book": "Caesars", "spread": "Alabama Crimson Tide +11", "moneyline_home": "+460", "moneyline_away": "-650"}],
         "public": [{"source": "Action Network", "market": "moneyline", "home_tickets": "5%", "home_money": "20%"}]}]}))
    (tmp_path / "public.json").write_text(json.dumps({"updated_at": "x", "games": [
        {"sport": "NCAAB", "game": "Houston Cougars at Alabama Crimson Tide", "spread_tickets_home": "42%", "spread_money_home": "29%",
         "ml_tickets_home": "", "ml_money_home": "", "total_over_tickets": "89%", "total_over_money": "75%"}]}))
    st = orient_to_board(tmp_path)
    assert st["odds_check"] == 1 and st["public"] == 1
    o = json.loads((tmp_path / "odds_check.json").read_text())["games"][0]
    assert o["game"] == "Alabama Crimson Tide at Houston Cougars"
    assert o["lines"][0]["moneyline_home"] == "-650" and o["lines"][0]["moneyline_away"] == "+460"
    assert o["lines"][0]["spread"] == "Alabama Crimson Tide +11"  # names its team: unchanged
    assert o["public"][0]["home_tickets"] == "95%" and o["public"][0]["home_money"] == "80%"
    p = json.loads((tmp_path / "public.json").read_text())["games"][0]
    assert p["game"] == "Alabama Crimson Tide at Houston Cougars"
    assert (p["spread_tickets_home"], p["spread_money_home"], p["ml_tickets_home"]) == ("58%", "71%", "")
    assert p["total_over_tickets"] == "89%"  # over/under is not home-relative
    st2 = orient_to_board(tmp_path)  # idempotent
    assert st2["odds_check"] == 0 and st2["public"] == 0


def test_orient_to_board_renames_alias(tmp_path):
    from betting_model.market_join import orient_to_board
    (tmp_path / "games.json").write_text(json.dumps({"updated_at": "x", "games": [
        {"sport": "NCAAB", "game": "UAlbany Great Danes at Cornell Big Red", "tip_time": "2026-12-08T16:00-08:00"}]}))
    (tmp_path / "public.json").write_text(json.dumps({"updated_at": "x", "games": [
        {"sport": "NCAAB", "game": "Albany Great Danes at Cornell Big Red", "spread_tickets_home": "60%", "spread_money_home": "55%",
         "ml_tickets_home": "", "ml_money_home": ""}]}))
    assert orient_to_board(tmp_path) == {"odds_check": 0, "public": 1}
    p = json.loads((tmp_path / "public.json").read_text())["games"][0]
    assert p["game"] == "UAlbany Great Danes at Cornell Big Red" and p["spread_tickets_home"] == "60%"


def test_public_zero_zero_is_missing():
    import monitor
    snap = {"sport": "ncaab", "home": "TCU Horned Frogs", "away": "Alabama State Hornets", "start_utc": "2026-12-09T01:00:00Z",
            "spread_tickets_home": 0, "spread_money_home": 0, "ml_tickets_home": None, "ml_money_home": None,
            "total_over_tickets": 98, "total_over_money": 98}
    row = monitor.public_games([snap])[0]
    assert row["spread_tickets_home"] == "" and row["spread_money_home"] == ""
    assert row["total_over_tickets"] == "98%" and "100% of spread tickets" not in row["note"]


def test_orient_merges_duplicate_rows_after_alias(tmp_path):
    from betting_model.market_join import orient_to_board
    (tmp_path / "games.json").write_text(json.dumps({"updated_at": "x", "games": [
        {"sport": "NCAAB", "game": "UAlbany Great Danes at Cornell Big Red", "tip_time": "2026-12-08T16:00-08:00"}]}))
    full = {"sport": "NCAAB", "game": "Albany Great Danes at Cornell Big Red", "consensus_spread": "Cornell Big Red -10.5",
            "lines": [{"book": "Caesars", "via": "Action Network", "spread": "Cornell Big Red -10.5"}], "public": []}
    thin = {"sport": "NCAAB", "game": "UAlbany Great Danes at Cornell Big Red", "consensus_spread": "",
            "lines": [{"book": "DraftKings", "via": "ESPN", "spread": "Cornell Big Red -10.5"}], "public": []}
    (tmp_path / "odds_check.json").write_text(json.dumps({"updated_at": "x", "games": [thin, full]}))
    orient_to_board(tmp_path)
    g = json.loads((tmp_path / "odds_check.json").read_text())["games"]
    assert len(g) == 1 and g[0]["game"] == "UAlbany Great Danes at Cornell Big Red"
    assert g[0]["consensus_spread"] == "Cornell Big Red -10.5" and len(g[0]["lines"]) == 2


def test_recent_balanced_across_categories_and_9am_label():
    rows = ([{"date": f"2026-12-{15 + (i % 6):02d}", "category": "flagged_plays", "game": f"F{i}"} for i in range(160)]
            + [{"date": "2026-12-20", "category": "move_signals", "game": f"M{i}"} for i in range(30)]
            + [{"date": "2026-12-20", "category": "opening_value_signals", "game": f"O{i}"} for i in range(25)]
            + [{"date": "2026-12-20", "category": "totals_leans", "game": f"T{i}"} for i in range(20)]
            + [{"date": "2026-12-13", "category": "daily_picks", "game": f"D{i}"} for i in range(5)]
            + [{"date": "2026-12-08", "category": "bet_alerts", "game": f"A{i}"} for i in range(2)])
    got = results_feed._select_recent(rows, cap=120)
    assert len(got) == 120
    cats = {r["category"] for r in got}
    assert cats == {"flagged_plays", "move_signals", "opening_value_signals", "totals_leans", "daily_picks", "bet_alerts"}
    assert [r["date"] for r in got] == sorted([r["date"] for r in got], reverse=True)
    assert "9 AM" in results_feed.RECORD_LABELS["daily_picks"]
