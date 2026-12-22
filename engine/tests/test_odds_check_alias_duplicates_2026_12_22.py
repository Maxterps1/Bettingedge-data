"""2026-12-22 morning site check: odds_check.json listed three games twice under Action Network spellings
('North Carolina State Wolfpack', 'Delaware Fightin Blue Hens', 'West Virginia Tech') next to the ESPN/board names."""
import json

from betting_model.market_join import orient_to_board


def _line(book, spread, total="146.5"):
    return {"book": book, "via": "Action Network", "spread": spread, "spread_odds": "-110", "total": total,
            "over_odds": "-110", "moneyline_home": "", "moneyline_away": ""}


def test_alias_spellings_merge_into_board_rows(tmp_path):
    games = {"updated_at": "2026-12-22T15:07:24Z", "games": [
        {"sport": "NCAAB", "game": "Alabama A&M Bulldogs at NC State Wolfpack", "tip_time": "2026-12-22T10:00-08:00"},
        {"sport": "NCAAF", "game": "Delaware Blue Hens at Miami (OH) RedHawks", "tip_time": "2026-12-22T10:30-08:00"},
    ]}
    odds = {"updated_at": "2026-12-22T15:11:09Z", "games": [
        {"sport": "NCAAB", "game": "Alabama A&M Bulldogs at NC State Wolfpack", "tip_time": "2026-12-22T10:00-08:00",
         "consensus_spread": "", "consensus_total": "", "books_quoted": "2",
         "lines": [{"book": "FanDuel", "via": "FanDuel direct", "spread": "NC State Wolfpack -28.5", "total": "146.5"},
                   {"book": "DraftKings", "via": "ESPN", "spread": "NC State Wolfpack -28.5", "total": "146.5"}]},
        {"sport": "NCAAB", "game": "Alabama A&M Bulldogs at North Carolina State Wolfpack",
         "tip_time": "2026-12-22T10:00-08:00", "consensus_spread": "North Carolina State Wolfpack -28.5",
         "consensus_total": "146.5", "books_quoted": "9",
         "lines": [_line("DraftKings", "North Carolina State Wolfpack -28.5", "145.5"),
                   _line("Caesars", "North Carolina State Wolfpack -29", "146")]},
        {"sport": "NCAAF", "game": "Delaware Blue Hens at Miami (OH) RedHawks", "tip_time": "2026-12-22T10:30-08:00",
         "consensus_spread": "Miami (OH) RedHawks +3", "consensus_total": "57.5", "books_quoted": "8",
         "lines": [_line("DraftKings", "Miami (OH) RedHawks +3", "57.5")]},
        {"sport": "NCAAF", "game": "Delaware Fightin Blue Hens at Miami (OH) RedHawks",
         "tip_time": "2026-12-22T10:30-08:00", "consensus_spread": "Miami (OH) RedHawks +3",
         "consensus_total": "57.5", "books_quoted": "8",
         "lines": [_line("DraftKings", "Miami (OH) RedHawks +3", "57.5")]},
        {"sport": "NCAAB", "game": "WVU Tech Golden Bears at Marshall Thundering Herd",
         "tip_time": "2026-12-23T16:00-08:00", "consensus_spread": "", "consensus_total": "", "books_quoted": "0",
         "lines": []},
        {"sport": "NCAAB", "game": "West Virginia Tech at Marshall Thundering Herd",
         "tip_time": "2026-12-23T16:00-08:00", "consensus_spread": "", "consensus_total": "", "books_quoted": "0",
         "lines": []},
        {"sport": "NCAAB", "game": "North Dakota Fighting Hawks at Colorado Buffaloes",
         "tip_time": "2026-12-22T12:00-08:00", "consensus_spread": "Colorado Buffaloes -19.5",
         "consensus_total": "150.5", "books_quoted": "9", "lines": [_line("DraftKings", "Colorado Buffaloes -19.5")]},
    ]}
    (tmp_path / "games.json").write_text(json.dumps(games))
    (tmp_path / "odds_check.json").write_text(json.dumps(odds))
    orient_to_board(tmp_path)
    out = json.loads((tmp_path / "odds_check.json").read_text())["games"]
    names = [g["game"] for g in out]
    assert names.count("Alabama A&M Bulldogs at NC State Wolfpack") == 1
    assert "Alabama A&M Bulldogs at North Carolina State Wolfpack" not in names
    assert names.count("Delaware Blue Hens at Miami (OH) RedHawks") == 1
    assert "Delaware Fightin Blue Hens at Miami (OH) RedHawks" not in names
    assert "West Virginia Tech at Marshall Thundering Herd" not in names
    assert names.count("WVU Tech Golden Bears at Marshall Thundering Herd") == 1
    assert "North Dakota Fighting Hawks at Colorado Buffaloes" in names   # unrelated 'Fighting' name untouched
    aam = next(g for g in out if g["game"] == "Alabama A&M Bulldogs at NC State Wolfpack")
    assert aam["consensus_spread"] == "NC State Wolfpack -28.5"
    books = {(l["book"], l["via"]) for l in aam["lines"]}
    assert ("FanDuel", "FanDuel direct") in books and ("Caesars", "Action Network") in books
    assert all("North Carolina State" not in (l.get("spread") or "") for l in aam["lines"])
