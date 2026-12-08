"""Fixes from the Dec 8 full site check: hidden implausible football totals, signed home-view spread flags, no internal
file names in feed text, market-aware public splits, one odds_check row per book, merged renamed games, tracking names."""
import json
import shutil

import pytest

from betting_model import feed, market_join, tracking
from betting_model.health import no_file_names


def _fw():
    return {"updated_at": "2026-12-08T00:00:00Z", "window": "w", "games": [
        {"sport": "NFL", "game": "Minnesota Vikings at New England Patriots", "tip_time": "2026-12-10T17:15-08:00",
         "locksai_margin": "New England Patriots -0.9", "locksai_total": "37.5", "locksai_win_prob_home": "53%",
         "market_spread": "+5.5", "market_total": "39.5", "agreement": "disagree"},
        {"sport": "NCAAF", "game": "Navy Midshipmen at Army Black Knights", "tip_time": "2026-12-12T12:00-08:00",
         "locksai_margin": "Army Black Knights -1.2", "locksai_total": "55.2", "locksai_win_prob_home": "54%",
         "market_spread": "-1.5", "market_total": "37.5", "agreement": "agree"}]}


def test_signed_spread_text():
    assert feed.signed_spread(5.5) == "+5.5"
    assert feed.signed_spread(-0.9) == "-0.9"
    assert feed.signed_spread(0) == "PK"


def test_football_spread_flags_are_signed_home_view():
    ff = feed.football_flags(_fw())
    sp = [f for f in ff if f["note"].startswith("spread")]
    assert sp[0]["model_line"] == "-0.9" and sp[0]["market_line"] == "+5.5"


def test_implausible_football_total_hidden_in_flags_and_feed(tmp_path):
    (tmp_path / "football_week.json").write_text(json.dumps(_fw()))
    (tmp_path / "model.json").write_text(json.dumps({"updated_at": "2026-12-08T00:00:00Z", "model": "locksAI",
                                                     "record": {"wins": 0, "losses": 0, "pushes": 0,
                                                                "last7": {"wins": 0, "losses": 0, "pushes": 0}},
                                                     "flags": []}))
    assert feed.suppress_implausible_football_totals(tmp_path)["football_week.json"] == 1
    fw = json.loads((tmp_path / "football_week.json").read_text())["games"]
    assert fw[1]["locksai_total"] == "not shown" and fw[0]["locksai_total"] == "37.5"
    feed.refresh_extra_flags(tmp_path)
    flags = json.loads((tmp_path / "model.json").read_text())["flags"]
    tot = [f for f in flags if f["sport"] == "NCAAF" and f["note"].startswith("total")]
    assert len(tot) == 1 and tot[0]["model_line"] == "not shown" and tot[0]["gap"] is None
    assert "more than 12 points" in tot[0]["note"]
    # idempotent
    assert feed.suppress_implausible_football_totals(tmp_path)["football_week.json"] == 0
    feed.refresh_extra_flags(tmp_path)
    assert len(json.loads((tmp_path / "model.json").read_text())["flags"]) == len(flags)


def test_ufc_flag_note_has_no_file_name():
    doc = {"events": [{"fights": [{"fighter_a": "A", "fighter_b": "B", "a_win_prob": "61%", "market_a": "+165",
                                   "market_b": "-200"}]}],
           "picks": [{"fighter": "A", "opponent": "B"}]}
    uf = feed.ufc_flags(doc)
    assert uf and ".json" not in uf[0]["note"] and "UFC picks list" in uf[0]["note"]


def test_health_text_has_no_file_names():
    s = no_file_names("games.json gains edge fields from betting_model/edge_rank.py; tracked as results.json records")
    assert ".json" not in s and ".py" not in s and "/" not in s


def test_public_text_uses_total_split_for_total_moves():
    import monitor
    snap = {"home": "Atlanta Hawks", "away": "Boston Celtics", "spread_tickets_home": 50, "spread_money_home": 28,
            "total_over_tickets": 76, "total_over_money": 71, "ml_tickets_home": 23, "ml_money_home": 27}
    assert monitor.public_text(snap, "total").startswith("Total: 76% of tickets and 71% of money on the over")
    assert monitor.public_text(snap, "spread").startswith("Spread:")
    assert monitor.public_text(snap, "moneyline").startswith("Moneyline: 77% of tickets")
    snap["total_over_tickets"] = None
    assert monitor.public_text(snap, "total") == "No public split for the total"
    assert monitor.UNKNOWN_REASON == "No clear cause found (no injury or public-money explanation)"


def _line(book, via, spread="-4.5", odds="-110", total="140.5"):
    return {"book": book, "via": via, "spread": f"Home {spread}", "spread_odds": odds, "total": total, "over_odds": "",
            "moneyline_home": "", "moneyline_away": ""}


def test_one_row_per_book_prefers_direct_with_prices():
    doc = {"games": [{"sport": "NCAAB", "game": "A at Home", "lines": [
        _line("FanDuel", "Action Network"), _line("DraftKings", "Action Network", odds="-115"),
        _line("FanDuel", "FanDuel direct", odds="-105"), _line("DraftKings", "ESPN", odds="")]}]}
    assert market_join.dedupe_book_lines(doc) == 2
    lines = doc["games"][0]["lines"]
    assert [(l["book"], l["via"]) for l in lines] == [("FanDuel", "FanDuel direct"), ("DraftKings", "Action Network")]
    assert lines[0]["spread_odds"] == "-105" and lines[1]["spread_odds"] == "-115"
    assert doc["games"][0]["books_quoted"] == "2"


def test_alias_merge_and_empty_duplicate_rows():
    doc = {"games": [
        {"sport": "NCAAB", "game": "Northwestern State Demons at Grand Canyon Antelopes", "tip_time": "2026-12-08T18:00-08:00",
         "consensus_spread": "Grand Canyon Antelopes -24.5", "lines": [_line("DraftKings", "Action Network")]},
        {"sport": "NCAAB", "game": "Northwestern State Demons at Grand Canyon Lopes", "tip_time": "2026-12-08T18:00-08:00",
         "consensus_spread": "", "lines": [_line("DraftKings", "ESPN", odds="")]},
        {"sport": "NCAAB", "game": "Saint Xavier Cougars at Valparaiso Beacons", "tip_time": "2026-12-08T17:00-08:00",
         "lines": []},
        {"sport": "NCAAB", "game": "St Xavier at Valparaiso Beacons", "tip_time": "2026-12-08T17:00-08:00", "lines": []},
    ]}
    board = {("NCAAB", "northwestern state demons at grand canyon lopes")}
    market_join.apply_team_aliases(doc)
    market_join._merge_duplicate_rows(doc)
    market_join.dedupe_book_lines(doc)
    market_join.drop_duplicate_empty_games(doc, board)
    games = [g["game"] for g in doc["games"]]
    assert games == ["Northwestern State Demons at Grand Canyon Lopes"]
    assert doc["games"][0]["consensus_spread"] == "Grand Canyon Lopes -24.5"
    assert len(doc["games"][0]["lines"]) == 1 and doc["games"][0]["lines"][0]["spread_odds"] == "-110"


def test_tracked_game_renamed_to_board_order(tmp_path, monkeypatch):
    db = tmp_path / "tracking.sqlite"
    monkeypatch.setattr(tracking, "DB", db)
    tracking.add({"key": "move|1", "source": "big_move", "date": "2026-12-08", "sport": "ncaab", "an_id": 1,
                  "game": "Houston Cougars at Alabama Crimson Tide", "market": "moneyline", "toward": "home",
                  "side_text": "follow Alabama Crimson Tide moneyline"})
    board = [{"sport": "NCAAB", "game": "Alabama Crimson Tide at Houston Cougars"}]
    assert tracking.align_tracked_games_to_board(board) == 1
    con = tracking.connect()
    row = con.execute("SELECT game, toward FROM tracked").fetchone()
    con.close()
    assert row == ("Alabama Crimson Tide at Houston Cougars", "home")   # toward unchanged: grading unaffected
    assert tracking.align_tracked_games_to_board(board) == 0


def test_espn_fallback_handles_swapped_home_away(monkeypatch):
    from betting_model import source_merge as sm
    monkeypatch.setattr(sm, "espn_finals", lambda sport, d: [
        {"home": "Houston Cougars", "away": "Alabama Crimson Tide", "home_score": 80.0, "away_score": 70.0}])
    import datetime as dt
    g = {"home": "Alabama Crimson Tide", "away": "Houston Cougars", "home_score": None}
    out = tracking._with_espn_final(g, "ncaab", dt.date(2026, 12, 8), dt.date(2026, 12, 8), {})
    assert out["home_score"] == 70.0 and out["away_score"] == 80.0   # Alabama (AN home) scored 70


def test_normalize_model_flags_signs_and_file_names():
    from betting_model.feed import normalize_model_flags
    flags = [
        {"sport": "NCAAB", "game": "A at B", "model_line": -32.4, "market_line": -44.5, "gap": 12.1,
         "note": "spread (home view): model likes B"},
        {"sport": "NFL", "game": "C at D", "model_line": "-0.9", "market_line": "5.5", "gap": 6.4,
         "note": "spread (home view): model likes D"},
        {"sport": "UFC", "game": "E vs F", "model_line": 61.0, "market_line": 36.0, "gap": 25.0,
         "note": "moneyline win chance in percent: model likes E; paper pick, low confidence (see ufc.json picks)"},
        {"sport": "NBA", "game": "G at H", "model_line": 230.5, "market_line": 225.5, "gap": 5.0,
         "note": "total: model likes the over"},
    ]
    out = normalize_model_flags(flags)
    assert out[0]["model_line"] == "-32.4" and out[0]["market_line"] == "-44.5"
    assert out[1]["model_line"] == "-0.9" and out[1]["market_line"] == "+5.5"
    assert out[2]["note"] == "moneyline win chance in percent: model likes E; paper pick, low confidence"
    assert out[3]["model_line"] == 230.5  # totals stay numbers


def test_moves_public_text_uses_moved_market(tmp_path):
    import json
    from betting_model.feed import fix_moves_public_text
    (tmp_path / "public.json").write_text(json.dumps({"updated_at": "x", "games": [
        {"sport": "NBA", "game": "Boston Celtics at Atlanta Hawks", "spread_tickets_home": "50%",
         "spread_money_home": "28%", "ml_tickets_home": "23%", "ml_money_home": "27%",
         "total_over_tickets": "76%", "total_over_money": "71%"},
        {"sport": "NCAAB", "game": "Maine Black Bears at DePaul Blue Demons", "spread_tickets_home": "",
         "spread_money_home": "", "ml_tickets_home": "", "ml_money_home": "",
         "total_over_tickets": "91%", "total_over_money": "93%"},
    ]}))
    (tmp_path / "moves.json").write_text(json.dumps({"updated_at": "x", "moves": [
        {"sport": "NBA", "game": "Boston Celtics at Atlanta Hawks", "market": "total",
         "public_vs_sharp": "Spread: 50% of tickets and 28% of money on Atlanta Hawks (tickets heavier than money: bigger bettors lean Boston Celtics)",
         "why": "public side (most tickets are on the side the line moved toward)"},
        {"sport": "NBA", "game": "Boston Celtics at Atlanta Hawks", "market": "spread",
         "public_vs_sharp": "Spread: 50% of tickets and 28% of money on Atlanta Hawks (tickets heavier than money: bigger bettors lean Boston Celtics)",
         "why": "Reason unknown"},
        {"sport": "NCAAB", "game": "Maine Black Bears at DePaul Blue Demons", "market": "moneyline",
         "public_vs_sharp": "Public split not available", "why": "public side"},
    ]}))
    assert fix_moves_public_text(tmp_path) >= 2
    mv = json.loads((tmp_path / "moves.json").read_text())["moves"]
    assert mv[0]["public_vs_sharp"] == "Total: 76% of tickets and 71% of money on the over"
    assert mv[1]["public_vs_sharp"].startswith("Spread: 50% of tickets and 28% of money on Atlanta Hawks")
    assert mv[1]["why"].startswith("No clear cause found")
    assert mv[2]["public_vs_sharp"] == "No public split for the moneyline"
    assert fix_moves_public_text(tmp_path) == 0  # idempotent


def test_health_changes_plain_language(tmp_path):
    import json
    from betting_model.feed import clean_health_text
    from betting_model.health import changes
    (tmp_path / "health.json").write_text(json.dumps({"changes": [
        {"date": "2026-12-08",
         "change": "games.json gains six optional edge fields (edge_rank) from betting_model/edge_rank.py",
         "reason": "Owner wants the biggest edges first. Rollback: remove the refresh_edge_and_leans calls"},
    ]}))
    clean_health_text(tmp_path)
    c = json.loads((tmp_path / "health.json").read_text())["changes"][0]
    assert c["change"].startswith("Games now show an edge score")
    for bad in (".json", ".py", "Rollback", "Owner wants", "refresh_edge_and_leans"):
        assert bad not in c["change"] + c["reason"]
    for c in changes():
        for bad in (".json", ".py", "Rollback", "Owner wants", "Owner chose", "Owner asked"):
            assert bad not in c["change"] + c["reason"], c
