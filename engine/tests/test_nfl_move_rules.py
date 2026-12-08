"""NFL line-move alert rules chosen by the user on 2026-12-08:
spread 2.0+ pts, total 3.0+ pts, plus any smaller NFL spread move that crosses key number 3 or 7 (absolute value).
Other sports keep their old thresholds."""
from betting_model.config import MOVE_THRESHOLDS
from betting_model.movebook import detect, key_number_tag, key_numbers_crossed


def _spread(sport, a, b):
    return [m for m in detect(sport, {"spread_home": a}, {"spread_home": b}) if m["market"] == "spread"]


def _total(sport, a, b):
    return [m for m in detect(sport, {"total": a}, {"total": b}) if m["market"] == "total"]


def test_nfl_thresholds_are_2_and_3():
    assert MOVE_THRESHOLDS["nfl"]["spread"] == 2.0
    assert MOVE_THRESHOLDS["nfl"]["total"] == 3.0


def test_other_sports_unchanged():
    assert MOVE_THRESHOLDS["nba"] == {"spread": 2.0, "total": 3.0, "ml_rel": 0.15}
    assert MOVE_THRESHOLDS["ncaab"] == {"spread": 2.0, "total": 3.0, "ml_rel": 0.15}
    assert MOVE_THRESHOLDS["nhl"] == {"spread": 1.0, "total": 0.5, "ml_rel": 0.15}
    assert MOVE_THRESHOLDS["ncaaf"] == {"spread": 2.0, "total": 3.0, "ml_rel": 0.15}
    # NCAAF -2.5 -> -3.5 crosses 3 but key numbers are NFL-only
    assert _spread("ncaaf", -2.5, -3.5) == []


def test_nfl_spread_1_5_without_key_cross_no_alert():
    assert _spread("nfl", -4.5, -6.0) == []
    assert _spread("nfl", -1.0, -2.5) == []


def test_nfl_spread_2_0_alerts():
    mv = _spread("nfl", -4.0, -6.0)
    assert len(mv) == 1 and mv[0]["change"] == -2.0 and mv[0]["toward"] == "home"
    assert "key_numbers" not in mv[0]


def test_nfl_total_2_5_no_alert():
    assert _total("nfl", 44.5, 47.0) == []


def test_nfl_total_3_0_alerts():
    mv = _total("nfl", 44.5, 47.5)
    assert len(mv) == 1 and mv[0]["toward"] == "over"
    assert _total("nfl", 47.5, 44.5)[0]["toward"] == "under"


def test_nfl_spread_minus_2_5_to_minus_3_5_key_cross_3():
    mv = _spread("nfl", -2.5, -3.5)
    assert len(mv) == 1 and mv[0]["key_numbers"] == [3.0]
    assert key_number_tag(mv[0]["key_numbers"]) == "crossed key number 3"


def test_nfl_spread_plus_6_5_to_plus_7_5_key_cross_7():
    mv = _spread("nfl", 6.5, 7.5)
    assert len(mv) == 1 and mv[0]["key_numbers"] == [7.0]
    assert key_number_tag(mv[0]["key_numbers"]) == "crossed key number 7"


def test_nfl_landing_exactly_on_key_number_counts():
    assert key_numbers_crossed(-3.0, -3.5) == [3.0]
    assert key_numbers_crossed(-6.5, -7.0) == [7.0]
    assert _spread("nfl", -3.0, -3.5) and _spread("nfl", -6.5, -7.0)


def test_nfl_leaving_key_number_counts_and_big_move_crossing_both():
    assert key_numbers_crossed(-3.5, -3.0) == [3.0]
    assert key_numbers_crossed(-2.5, -7.5) == [3.0, 7.0]
    assert key_number_tag([3.0, 7.0]) == "crossed key numbers 3 and 7"


def test_nfl_no_move_or_side_flip_is_not_a_key_cross():
    assert key_numbers_crossed(-3.0, -3.0) == []
    assert detect("nfl", {"spread_home": 3.0}, {"spread_home": -3.0}) == []   # puck/point-line side flip protection
    assert _spread("nfl", -6.5, -6.5) == []


def test_bet_alert_reason_carries_key_tag():
    import bet_alerts as ba
    row = {"sport": "NFL", "game": "A Team at B Team", "tip_time": "Dec 13, 1:25 PM PT", "market": "spread",
           "from": "B Team -2.5", "to": "B Team -3.5", "change": "-1 pts toward B Team",
           "why": "crossed key number 3; Reason unknown (no injury, goalie, public-money or steam evidence found)"}
    p = ba.parse_move(row)
    assert p is not None and p["key_tag"] == "crossed key number 3" and p["tags"] == ["no clear cause"]
    from test_bet_alerts import NOW, TIP, qfn, qgame, row as pb_row
    row["tip_time"] = TIP
    pb = [pb_row("spread move, all", "NFL", 400, 60.0)]
    out = ba.playbook_alerts([row], pb, {}, qfn(qgame(spread_home=-3.5)), NOW, [])
    assert len(out) == 1
    assert "Crossed key number 3." in out[0]["reason"]
