"""Tests for the injury model engine, move detection/playbook, tracking/settlement and the extra JSON feeds
(injuries.json, moves.json, results.json, public.json, health.json)."""
import datetime as dt
import json

import pandas as pd
import pytest

from betting_model import feed, injuries, movebook, tracking
from betting_model.results_feed import build_injuries

NOW = "2026-12-03T10:00:00Z"


# ------------------------------------------------------------------ injury model
def _pg(rows):
    return pd.DataFrame(rows, columns=["sport", "game_id", "team_id", "player_id", "name", "pos", "starter", "dnp",
                                       "minutes", "gmsc", "pm", "sa", "saves", "goalie"])


def _games(n):
    return pd.DataFrame([{"game_id": str(i), "date": (dt.date(2026, 11, 1) + dt.timedelta(days=i)).isoformat(),
                          "start_utc": f"2026-11-{1 + i:02d}T03:00:00Z", "season": "2026-27", "completed": True,
                          "home_id": "H", "away_id": "A"} for i in range(n)])


def test_star_absence_lowers_team():
    rows = []
    for i in range(10):
        star_dnp = 1 if i == 9 else 0
        rows += [("nba", str(i), "H", "star", "Star", "G", 1, star_dnp, 0 if star_dnp else 36, 0 if star_dnp else 25, 0, 0, 0, 0),
                 ("nba", str(i), "H", "bench", "Bench", "G", 0, 0, 20, 4, 0, 0, 0, 0),
                 ("nba", str(i), "A", "x", "X", "G", 1, 0, 30, 10, 0, 0, 0, 0)]
    feats, eng = injuries.history_features("nba", _games(10), _pg(rows), 40, 0.85)
    last = feats[feats.game_id == "9"].iloc[0]
    assert last.home_inj < -3          # star (well above replacement, 36 min) missing
    assert abs(last.away_inj) < 1e-6
    assert "Star" in last.home_missing
    first = feats[feats.game_id == "1"].iloc[0]
    assert abs(first.home_inj) < 1e-6  # everyone available = no change vs baseline


def test_status_probs():
    assert injuries.status_prob("Out") == 0.0
    assert injuries.status_prob("Day-To-Day", "GTD") == injuries.STATUS_PLAY_PROB["gtd"]
    assert injuries.status_prob("Questionable") == 0.5
    assert injuries.status_prob("weird") == 0.5


def test_goalie_delta_sign():
    eng = injuries.Availability("nhl", 60)
    b = _pg([("nhl", "1", "T", "g1", "Good", "G", 0, 0, 60, 0, 0, 3000, 2790, 1),
             ("nhl", "1", "T", "g2", "Bad", "G", 0, 0, 60, 0, 0, 1000, 860, 1)])
    eng.update("T", b)
    assert eng.goalie_delta("T", {"g1": 1.0}) > 0 > eng.goalie_delta("T", {"g2": 1.0})


# ------------------------------------------------------------------ moves
def test_detect_thresholds():
    mv = movebook.detect("nba", {"spread_home": -3.0, "total": 220.0, "p_home": 0.40},
                         {"spread_home": -5.0, "total": 222.5, "p_home": 0.47})
    kinds = {m["market"]: m for m in mv}
    assert kinds["spread"]["toward"] == "home" and kinds["spread"]["change"] == -2.0
    assert "total" not in kinds                      # 2.5 under the 3.0 threshold
    assert kinds["moneyline"]["toward"] == "home"    # 40% to 47% = +17.5% relative
    assert movebook.detect("nhl", {"total": 6.0}, {"total": 6.5})[0]["toward"] == "over"
    assert movebook.detect("nba", {"p_home": 0.40}, {"p_home": 0.45}) == []   # +12.5% relative


def test_causes_and_grade():
    mv = {"market": "spread", "from": -3.0, "to": -5.0, "change": -2.0, "toward": "home"}
    snap = {"spread_tickets_home": 30, "spread_money_home": 55}
    tags = movebook.causes(mv, snap, injury_tilt=2.0, injury_unit=1.5, steam=True)
    assert {"sharp_money", "reverse_line_move", "injury_news", "steam"} <= set(tags)
    assert movebook.causes(mv, {}) == []
    g = movebook.grade(mv, {"home_score": 110, "away_score": 105})
    assert g == {"follow": "P", "open_side": "W"}     # 5-point win: push at -5, win at -3


def test_playbook_insufficient():
    rows = movebook.build_playbook([{"sport": "nba", "market": "spread", "size_ratio": 1.0, "tags": [],
                                     "follow": "W", "open_side": "W"}] * 5)
    allrow = next(r for r in rows if r["type"] == "spread move, all")
    assert allrow["samples"] == 5 and "insufficient data" in allrow["note"]


def test_playbook_uses_plain_labels():
    rows = movebook.build_playbook([{"sport": "nba", "market": "spread", "size_ratio": 1.0,
                                     "tags": ["reverse_line_move", "sharp_money"], "follow": "W", "open_side": "W"}] * 8
                                   + [{"sport": "nba", "market": "total", "size_ratio": 1.0, "tags": [],
                                       "follow": "L", "open_side": "L"}] * 8)
    types = {r["type"] for r in rows}
    assert "spread move, reverse line movement" in types
    assert "spread move, sharp money" in types
    assert "total move, no clear cause" in types
    blob = " ".join(types)
    for raw in ("reverselinemove", "reverse_line_move", "sharpmoney", "sharp_money", "noclearcause", "no_clear_cause"):
        assert raw not in blob


def test_detect_rejects_side_flip_and_zero():
    assert movebook.detect("nhl", {"spread_home": 1.5}, {"spread_home": -1.5}) == []
    assert movebook.detect("nhl", {"spread_home": -1.5}, {"spread_home": -1.5}) == []
    mv = movebook.detect("nhl", {"spread_home": 1.5, "total": 6.5}, {"spread_home": -1.5, "total": 5.5})
    assert [m["market"] for m in mv] == ["total"]
    real = movebook.detect("nba", {"spread_home": -3.5}, {"spread_home": 1.5})
    assert real and real[0]["market"] == "spread" and real[0]["change"] == 5.0


# ------------------------------------------------------------------ tracking
GAME = {"an_id": 1, "home": "Miami Heat", "away": "Washington Wizards", "home_abbr": "MIA", "away_abbr": "WSH",
        "sport": "nba", "home_score": 120, "away_score": 108, "spread_home": -10.5, "total": 229.5, "p_home": 0.8}


def test_parse_pick_and_find_game():
    assert tracking.find_game([GAME], "WSH at MIA", "nba")["an_id"] == 1
    assert tracking.find_game([GAME], "Washington Wizards @ Miami Heat")["an_id"] == 1
    assert tracking.parse_pick("Miami Heat -9.5 (spread)", GAME) == {"market": "spread", "toward": "home", "line": -9.5}
    assert tracking.parse_pick("Over 228.5", GAME)["toward"] == "over"
    assert tracking.parse_pick("WSH ML", GAME)["market"] == "moneyline"


def test_settle_row_clv():
    r = pd.Series({"toward": "home", "market": "spread", "line": -9.5, "price": -110})
    s = tracking.settle_row(r, GAME)
    assert s["result"] == "W" and s["clv"] == 1.0 and s["units"] == pytest.approx(0.909, abs=1e-3)
    r = pd.Series({"toward": "under", "market": "total", "line": 228.0, "price": -110})
    s = tracking.settle_row(r, GAME)
    assert s["result"] == "P" and s["units"] == 0.0


# ------------------------------------------------------------------ extra feeds
def injuries_doc():
    return build_injuries([{"sport": "NBA", "game": "Washington Wizards at Miami Heat", "notes": [
        {"team": "Miami Heat", "player": "Tyler Herro", "status": "Questionable", "play_prob": "50%", "impact": "-1.2 pts"}]}])


def moves_doc():
    m = {"sport": "NBA", "game": "Washington Wizards at Miami Heat", "detected_at": "Dec 3, 9:00 AM PT",
         "tip_time": "2026-12-03T16:30-08:00", "market": "spread",
         "from": "Miami Heat -8.5", "to": "Miami Heat -10.5", "change": "-2 pts toward Miami Heat", "why": "Reason unknown",
         "public_vs_sharp": "Spread: 62% of tickets", "model_view": "locksAI agrees", "play_note": "Not a guarantee."}
    o = {k: "x" for k in feed.OPEN_KEYS}
    return {"updated_at": NOW, "moves": [m], "opening_value": [o]}


def results_doc():
    rec = {"wins": 1, "losses": 0, "pushes": 0, "units": "+0.91", "roi": "+90.9%"}
    return {"updated_at": NOW, "record": rec, "last7": rec, "by_sport": {"NBA": rec}, "clv_avg": "+1.00",
            "recent": [{"date": "2026-12-03", "sport": "NBA", "game": "WSH at MIA", "pick": "MIA -9.5", "result": "Win", "clv": "+1.0 pts"}],
            "lessons": ["Too early to judge."],
            "move_playbook": [{"type": "spread move, all", "sport": "NBA", "samples": 40, "follow_win_pct": "51.0%",
                               "fade_win_pct": "49.0%", "note": "break-even at -110 is 52.4%"}]}


def public_doc():
    return {"updated_at": NOW, "games": [{"sport": "NBA", "game": "WSH at MIA", "tip_time": "Thu Dec 3, 4:30 PM PT",
                                          "spread_tickets_home": "62%", "spread_money_home": "48%", "ml_tickets_home": "",
                                          "ml_money_home": "", "total_over_tickets": "55%", "total_over_money": "70%",
                                          "note": "Public heavy on MIA"}]}


def health_doc():
    cov = {k: 3 for k in feed.COVERAGE_INTS}
    cov["note"] = "3 games in games.json (today and tomorrow, Pacific)."
    return {"updated_at": NOW, "sources": [{"name": "ESPN", "status": "ok", "last_ok": "Dec 3, 1:00 AM PT", "note": "fine"}],
            "coverage": cov,
            "history": {"backtest_games": 100, "seasons": "2025-26 and 2026-27", "settled_picks": 0, "settled_moves": 0},
            "clv": {"avg": "", "samples": 0, "note": "none yet"},
            "changes": [{"date": "2026-12-03", "change": "x", "reason": "y"}], "next_improvements": ["more data"]}


@pytest.mark.parametrize("name,maker", [("injuries", injuries_doc), ("moves", moves_doc), ("results", results_doc),
                                        ("public", public_doc), ("health", health_doc)])
def test_extra_valid(name, maker):
    assert feed.validate_extra(name, maker()) == []


@pytest.mark.parametrize("name,maker,path", [
    ("moves", moves_doc, ("moves", 0, "why")), ("public", public_doc, ("games", 0, "note")),
    ("injuries", injuries_doc, ("games", 0, "game")), ("results", results_doc, ("lessons", 0))])
def test_extra_rejects_html_and_secrets(name, maker, path):
    for bad in ("<script>x</script>", "token: abcdef123456", "ghp_" + "a" * 30):
        doc = maker()
        tgt = doc
        for p in path[:-1]:
            tgt = tgt[p]
        tgt[path[-1]] = bad
        assert feed.validate_extra(name, doc), bad


def test_extra_rejects_wrong_types():
    d = public_doc()
    d["games"][0]["spread_tickets_home"] = 62
    assert feed.validate_extra("public", d)
    h = health_doc()
    h["sources"][0]["status"] = "great"
    assert feed.validate_extra("health", h)
    r = results_doc()
    r["move_playbook"][0]["samples"] = "40"
    assert feed.validate_extra("results", r)


def test_write_extra_atomic(tmp_path):
    paths = feed.write_extra(tmp_path, {"public": public_doc(), "health": health_doc()})
    assert json.loads(paths["public"].read_text())["games"][0]["spread_tickets_home"] == "62%"
    bad = moves_doc()
    bad["moves"][0]["why"] = "<b>x</b>"
    with pytest.raises(ValueError):
        feed.write_extra(tmp_path, {"moves": bad})
    assert not (tmp_path / "moves.json").exists()


def test_export_skips_picks(tmp_path):
    d = tmp_path / "reports" / "2026-12-03"
    d.mkdir(parents=True)
    rec = {"wins": 0, "losses": 0, "pushes": 0, "last7": {"wins": 0, "losses": 0, "pushes": 0}}
    paths = feed.export("2026-12-03", tmp_path / "reports", rec, tmp_path / "out")
    assert "picks" not in paths and not (tmp_path / "out" / "picks.json").exists()


# ------------------------------------------------------------------ factors and player props
def test_team_factors_no_lookahead():
    from betting_model.factors import team_factors
    rows = []
    for i in range(8):
        rows.append({"game_id": str(i), "date": f"2026-11-{1 + 2 * i:02d}", "start_utc": f"2026-11-{1 + 2 * i:02d}T03:00:00Z",
                     "season": "2026-27", "completed": True, "home_id": "H" if i % 2 == 0 else "A",
                     "away_id": "A" if i % 2 == 0 else "H", "home_score": 110.0, "away_score": 100.0})
    tf = team_factors(pd.DataFrame(rows)).set_index("game_id")
    assert tf.loc["0"].streak == 0 and tf.loc["0"].form5 == 0           # first game: nothing known yet
    # home team always wins: game 0 H beat A, game 1 A beat H. Before game 2 (H at home) H is on a 1-game
    # losing streak and A on a 1-game winning streak, so home-minus-away streak = -1 - 1 = -2.
    assert tf.loc["2"].streak == -2
    assert tf.loc["1"].rest == 0                                         # both teams 2 days rest
    assert set(tf.columns) >= {"home_away_split", "form5", "streak", "rest", "three_in_four", "road_trip"}


def props_doc():
    return {"updated_at": NOW, "props": [{"sport": "NBA", "game": "WSH at MIA", "player": "Tyler Herro", "stat": "Points",
                                          "projection": "21.4", "market_line": "20.5", "edge": "+0.9",
                                          "note": "Estimate only."}]}


def test_props_valid_and_rejects():
    assert feed.validate_extra("player_props", props_doc()) == []
    assert feed.validate_extra("player_props", {"updated_at": NOW, "props": []}) == []
    d = props_doc()
    d["props"][0]["projection"] = 21.4
    assert feed.validate_extra("player_props", d)
    d = props_doc()
    d["props"][0]["note"] = "<i>x</i>"
    assert feed.validate_extra("player_props", d)


def test_props_rates_shrink():
    from betting_model.props import Rates
    eng = Rates("nba")
    r = type("R", (), {"player_id": "p", "minutes": 30.0, "pts": 30.0, "reb": 5.0, "ast": 5.0, "fg3": 3.0})
    for _ in range(3):
        eng.update(r)
    proj, naive, mins = eng.project("p", "pts")
    assert naive == 30.0 and mins == pytest.approx(30.0)
    assert proj == pytest.approx(30.0, rel=0.01)    # league rate equals the player's here, so no pull
    assert eng.project("nobody", "pts")[0] is None


def test_health_unavailable_is_allowed():
    from betting_model.feed import validate_extra
    doc = health_doc()
    doc["sources"].append({"name": "KenPom", "status": "unavailable", "last_ok": "", "note": "paywalled; not used"})
    assert validate_extra("health", doc) == []


def test_coverage_uses_games_json_denominator():
    from betting_model.results_feed import coverage_from
    snaps = [
        {"sport": "nba", "home": "Miami Heat", "away": "Washington Wizards",
         "open_spread_home": -8.5, "spread_tickets_home": 60},
        {"sport": "nba", "home": "Atlanta Hawks", "away": "Philadelphia 76ers",
         "open_spread_home": -2.0, "spread_tickets_home": 55},
    ]
    tilts = [{"sport": "nba", "home_name": "Miami Heat", "away_name": "Washington Wizards", "n_notes": 2, "has_report": True},
             {"sport": "nba", "home_name": "Atlanta Hawks", "away_name": "Philadelphia 76ers", "n_notes": 1}]
    board = [{"sport": "NBA", "game": "Washington Wizards at Miami Heat"}]
    cov = coverage_from(snaps, tilts, board)
    assert cov["games_total"] == 1
    assert cov["games_with_injury_data"] == 1
    assert cov["games_with_opening_line"] == 1
    assert cov["games_with_public_split"] == 1
    assert "on the board" in cov["note"] and ".json" not in cov["note"]


def test_change_phrase_singular():
    from monitor import change_phrase
    assert change_phrase("nhl", "total", -1) == "-1 goal"
    assert change_phrase("nhl", "total", 1) == "+1 goal"
    assert change_phrase("nhl", "total", 0.5) == "+0.5 goals"
    assert change_phrase("nba", "spread", -2) == "-2 pts"
    assert change_phrase("ncaab", "spread", 1) == "+1 pt"
    assert change_phrase("nba", "moneyline", 0.2) == "+20% relative"
