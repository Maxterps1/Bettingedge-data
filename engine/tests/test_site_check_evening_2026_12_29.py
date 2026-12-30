import json
from pathlib import Path

from betting_model.feed import align_injury_coverage, finalize_feeds
from betting_model.market_join import orient_to_board


def test_evening_aliases_join_public_and_opening_value(tmp_path: Path):
    (tmp_path / "games.json").write_text(json.dumps({"games": [
        {"sport": "NCAAB", "game": "American University Eagles at Lehigh Mountain Hawks"},
        {"sport": "NCAAB", "game": "Boston University Terriers at Loyola Maryland Greyhounds"},
        {"sport": "NCAAB", "game": "California Golden Bears at North Carolina Tar Heels"},
        {"sport": "NCAAB", "game": "Lindenwood Lions at SIU Edwardsville Cougars"},
    ]}))
    (tmp_path / "public.json").write_text(json.dumps({"games": [
        {"sport": "NCAAB", "game": "American Eagles at Lehigh Mountain Hawks"},
        {"sport": "NCAAB", "game": "Boston University Terriers at Loyola (MD) Greyhounds"},
        {"sport": "NCAAB", "game": "California Bears at North Carolina Tar Heels"},
    ]}))
    (tmp_path / "moves.json").write_text(json.dumps({
        "moves": [],
        "opening_value": [{"sport": "NCAAB", "game": "Lindenwood Lions at SIU-Edwardsville Cougars"}],
    }))
    (tmp_path / "odds_check.json").write_text(json.dumps({"games": [
        {"sport": "NCAAB", "game": "Lincoln (MO) Blue Tigers at Kansas City Roos", "tip_time": "2026-12-30T17:30-08:00", "lines": []},
        {"sport": "NCAAB", "game": "Lincoln Tigers at Kansas City Roos", "tip_time": "2026-12-30T17:30-08:00", "lines": []},
    ]}))
    orient_to_board(tmp_path)
    public = [g["game"] for g in json.loads((tmp_path / "public.json").read_text())["games"]]
    assert public == [
        "American University Eagles at Lehigh Mountain Hawks",
        "Boston University Terriers at Loyola Maryland Greyhounds",
        "California Golden Bears at North Carolina Tar Heels",
    ]
    opening = json.loads((tmp_path / "moves.json").read_text())["opening_value"]
    assert opening[0]["game"] == "Lindenwood Lions at SIU Edwardsville Cougars"
    odds = [g["game"] for g in json.loads((tmp_path / "odds_check.json").read_text())["games"]]
    assert odds == ["Lincoln (MO) Blue Tigers at Kansas City Roos"]


def test_injury_coverage_counts_board_notes_when_tilts_are_yesterday(tmp_path: Path):
    (tmp_path / "games.json").write_text(json.dumps({"games": [
        {"sport": "NBA", "game": "Washington Wizards at Toronto Raptors"},
        {"sport": "NHL", "game": "Buffalo Sabres at Florida Panthers"},
    ]}))
    (tmp_path / "injuries.json").write_text(json.dumps({"games": [
        {"sport": "NBA", "game": "Washington Wizards at Toronto Raptors", "notes": [{"player": "A"}]},
        {"sport": "NHL", "game": "Buffalo Sabres at Florida Panthers", "notes": []},
        {"sport": "NBA", "game": "Chicago Bulls at Atlanta Hawks", "notes": [{"player": "B"}]},
    ]}))
    (tmp_path / "health.json").write_text(json.dumps({"coverage": {
        "games_total": 2, "games_with_injury_data": 0,
    }}))
    assert align_injury_coverage(tmp_path) == 1
    cov = json.loads((tmp_path / "health.json").read_text())["coverage"]
    assert cov["games_with_injury_data"] == 1
    assert align_injury_coverage(tmp_path) == 0
