"""games.json market lines filled from odds_check.json (sport + both teams, either away/home order)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from betting_model.market_join import fill_markets  # noqa: E402


def _g(sport, game, spread="", total="", tip="2026-12-08T16:00-08:00", model="X -1.0"):
    return {"sport": sport, "game": game, "tip_time": tip, "locksai_margin": model, "locksai_total": "1",
            "locksai_win_prob_home": "50%", "market_spread": spread, "market_total": total, "agreement": "no market"}


def test_same_order_consensus():
    games = {"games": [_g("NCAAB", "Bucknell Bison at UMBC Retrievers", model="UMBC Retrievers -4.4")]}
    odds = {"games": [{"sport": "NCAAB", "game": "Bucknell Bison at UMBC Retrievers", "tip_time": "2026-12-08T15:00-08:00",
                       "consensus_spread": "UMBC Retrievers -4.5", "consensus_total": "143.5", "books_quoted": "6",
                       "lines": []}]}
    st = fill_markets(games, odds)
    g = games["games"][0]
    assert g["market_spread"] == "-4.5" and g["market_total"] == "143.5" and g["agreement"] == "agree"
    assert st["filled_spread"] == 1


def test_swapped_order_flips_spread_and_prefers_consensus_row():
    games = {"games": [_g("NCAAB", "Alabama Crimson Tide at Houston Cougars", tip="2026-12-08T15:30-08:00",
                          model="Houston Cougars -12.2")]}
    odds = {"games": [
        {"sport": "NCAAB", "game": "Alabama Crimson Tide at Houston Cougars", "tip_time": "2026-12-08T15:30-08:00",
         "consensus_spread": "", "consensus_total": "", "books_quoted": "2",
         "lines": [{"spread": "Houston Cougars -10.5", "total": "156.5"}]},
        {"sport": "NCAAB", "game": "Houston Cougars at Alabama Crimson Tide", "tip_time": "2026-12-08T15:30-08:00",
         "consensus_spread": "Alabama Crimson Tide +10.5", "consensus_total": "156.5", "books_quoted": "6", "lines": []},
    ]}
    fill_markets(games, odds)
    g = games["games"][0]
    # games.json home is Houston: Alabama +10.5 == Houston -10.5
    assert g["market_spread"] == "-10.5" and g["market_total"] == "156.5"


def test_never_overwrites_existing_or_writes_blank():
    games = {"games": [_g("NFL", "Dallas Cowboys at Seattle Seahawks", "-6.5", "51.5"),
                       _g("NBA", "Miami Heat at Indiana Pacers")]}
    odds = {"games": [{"sport": "NFL", "game": "Dallas Cowboys at Seattle Seahawks", "consensus_spread": "",
                       "consensus_total": "", "lines": []},
                      {"sport": "NBA", "game": "Miami Heat at Indiana Pacers", "consensus_spread": "",
                       "consensus_total": "", "lines": []}]}
    fill_markets(games, odds)
    assert games["games"][0]["market_spread"] == "-6.5" and games["games"][0]["market_total"] == "51.5"
    assert games["games"][1]["market_spread"] == "" and games["games"][1]["agreement"] == "no market"


def test_book_line_fallback_when_consensus_blank():
    games = {"games": [_g("NCAAB", "UAlbany Great Danes at Cornell Big Red")]}
    odds = {"games": [{"sport": "NCAAB", "game": "UAlbany Great Danes at Cornell Big Red", "consensus_spread": "",
                       "consensus_total": "", "books_quoted": "1",
                       "lines": [{"spread": "Cornell Big Red -11.5", "total": "158.5"}]}]}
    fill_markets(games, odds)
    assert games["games"][0]["market_spread"] == "-11.5" and games["games"][0]["market_total"] == "158.5"


def test_odds_check_swapped_duplicate_keeps_richer_row():
    from betting_model.source_merge import drop_swapped_duplicates
    rows = [
        {"sport": "NCAAB", "game": "Alabama Crimson Tide at Houston Cougars", "tip_time": "2026-12-08T15:30-08:00",
         "consensus_spread": "", "consensus_total": "", "books_quoted": "2", "lines": [{}, {}]},
        {"sport": "NCAAB", "game": "Houston Cougars at Alabama Crimson Tide", "tip_time": "2026-12-08T15:30-08:00",
         "consensus_spread": "Alabama Crimson Tide +10.5", "consensus_total": "156.5", "books_quoted": "6",
         "lines": [{}, {}, {}, {}, {}, {}]},
        {"sport": "NBA", "game": "TBD at TBD", "tip_time": "2026-12-07T21:00-08:00", "books_quoted": "0", "lines": []},
        {"sport": "NBA", "game": "TBD at TBD", "tip_time": "2026-12-07T21:00-08:00", "books_quoted": "0", "lines": []},
    ]
    out = drop_swapped_duplicates(rows)
    names = [r["game"] for r in out]
    assert "Alabama Crimson Tide at Houston Cougars" not in names
    assert "Houston Cougars at Alabama Crimson Tide" in names
    assert names.count("TBD at TBD") == 2
