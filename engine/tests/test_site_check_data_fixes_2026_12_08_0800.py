"""Data-side fixes from the Dec 8 7:54 AM PT site check: moves.json game order / team names, BetMGM NBA partial-game
lines, watchdog freshness on the 4-hour cadence."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from betting_model import actionnetwork as an  # noqa: E402
from betting_model.market_join import blank_partial_game_lines, orient_to_board  # noqa: E402


def _w(p, doc):
    p.write_text(json.dumps(doc))


def test_orient_fixes_moves_order_and_albany_and_keeps_model_separator(tmp_path):
    _w(tmp_path / "games.json", {"games": [
        {"sport": "NCAAB", "game": "Alabama Crimson Tide at Houston Cougars"},
        {"sport": "NCAAB", "game": "UAlbany Great Danes at Cornell Big Red"}]})
    _w(tmp_path / "moves.json", {"moves": [{"sport": "NCAAB", "game": "Houston Cougars at Alabama Crimson Tide"}],
                                 "opening_value": [{"sport": "NCAAB", "game": "Albany Great Danes at Cornell Big Red"}]})
    _w(tmp_path / "model.json", {"flags": [{"sport": "NCAAB", "game": "UAlbany Great Danes @ Cornell Big Red"}]})
    st = orient_to_board(tmp_path)
    mv = json.loads((tmp_path / "moves.json").read_text())
    assert mv["moves"][0]["game"] == "Alabama Crimson Tide at Houston Cougars"
    assert mv["opening_value"][0]["game"] == "UAlbany Great Danes at Cornell Big Red"
    assert st["moves.json"] == 2
    assert json.loads((tmp_path / "model.json").read_text())["flags"][0]["game"] == "UAlbany Great Danes @ Cornell Big Red"


def _books():
    return {
        68: {"spread_home": 8.5, "spread_odds_home": -112, "spread_odds_away": -108, "total": 219.5, "over_odds": -108},
        69: {"spread_home": 8.5, "spread_odds_home": -106, "spread_odds_away": -114, "total": 218.5, "over_odds": -115},
        71: {"spread_home": 8.5, "spread_odds_home": -112, "spread_odds_away": -110, "total": 219.5, "over_odds": -112},
        75: {"spread_home": -1.5, "spread_odds_home": 290, "spread_odds_away": -425, "total": 21.5, "over_odds": -130},
    }


def test_drop_partial_game_lines_betmgm_nba():
    b = _books()
    assert an.drop_partial_game_lines(b, "nba") == 2
    assert b[75]["total"] is None and b[75]["spread_home"] is None
    assert b[68]["total"] == 219.5 and b[68]["spread_home"] == 8.5


def test_nhl_side_flip_is_not_partial():
    b = {68: {"spread_home": -1.5, "total": 6.0}, 69: {"spread_home": 1.5, "total": 6.5},
         71: {"spread_home": -1.5, "total": 6.0}}
    assert an.drop_partial_game_lines(b, "nhl") == 0


def test_pick_main_total_prefers_paired_over_under():
    ev = {"total": [{"side": "over", "value": 146.5, "odds": -110}, {"side": "under", "value": 146.5, "odds": -110},
                    {"side": "over", "value": 158.5, "odds": 290}]}
    assert an._pick_main_total(ev)[0] == 146.5


def test_odds_check_partial_lines_blanked():
    doc = {"games": [{"sport": "NBA", "game": "San Antonio Spurs at Memphis Grizzlies", "lines": [
        {"book": "DraftKings", "spread": "Memphis Grizzlies +8.5", "spread_odds": "-112", "total": "219.5", "over_odds": "-108"},
        {"book": "FanDuel", "spread": "Memphis Grizzlies +8.5", "spread_odds": "-106", "total": "218.5", "over_odds": "-115"},
        {"book": "BetRivers", "spread": "Memphis Grizzlies +8.5", "spread_odds": "-112", "total": "219.5", "over_odds": "-112"},
        {"book": "BetMGM", "spread": "Memphis Grizzlies -1.5", "spread_odds": "+290", "total": "21.5", "over_odds": "-130"}]}]}
    assert blank_partial_game_lines(doc) == 2
    mgm = doc["games"][0]["lines"][3]
    assert mgm["spread"] == "" and mgm["total"] == "" and mgm["spread_odds"] == ""
    assert doc["games"][0]["lines"][0]["total"] == "219.5"


def test_watchdog_four_hour_thresholds():
    import watchdog
    assert watchdog.FRESH_WARN_MIN == 270 and watchdog.FRESH_CRIT_MIN == 360
