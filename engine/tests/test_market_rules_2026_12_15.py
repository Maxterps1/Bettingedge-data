"""Market-behavior trial rules (market_rules.py): flags, sizing, live context, scoring and rollback."""
import datetime as dt

from betting_model import market_rules as mr


def ctx(**kw):
    base = {"sport": "nba", "market": "spread", "line": -4.5, "price": -110, "tip": "2026-12-19T03:00:00Z", "toward": "home",
            "side_name": "Boston Celtics", "home": "Boston Celtics", "away": "Miami Heat", "move": None, "tickets_pct": None, "money_pct": None}
    base.update(kw)
    return base


def keys(c):
    return {f["key"] for f in mr.evaluate(c, live_only=False)}


def test_popular_names_do_not_match_lookalikes():
    assert mr.popular_team("ncaab", "Duke Blue Devils")
    assert not mr.popular_team("ncaab", "Florida Atlantic Owls")
    assert not mr.popular_team("ncaab", "Tennessee State Tigers")
    assert mr.popular_team("nba", "Los Angeles Lakers")
    assert not mr.popular_team("nba", "Utah Jazz")


def test_primetime_proxy():
    assert mr.is_primetime("nfl", "2026-12-15T01:15:00Z")          # Monday 8:15 pm ET
    assert not mr.is_primetime("nfl", "2026-12-13T18:00:00Z")      # Sunday 1 pm ET
    assert mr.is_primetime("nba", "2026-12-19T01:00:00Z")          # Friday 8 pm ET
    assert not mr.is_primetime("nba", "2026-12-16T00:00:00Z")      # Tuesday 7 pm ET


def test_ml_longshot_caution_all_sports():
    for sp in ("nba", "nhl", "ncaab", "nfl", "ncaaf"):
        assert "ml_longshot" in keys(ctx(sport=sp, market="moneyline", line=None, price=275))
    assert "ml_longshot" not in keys(ctx(market="moneyline", line=None, price=180))


def test_prime_and_move_and_hook_rules():
    k = keys(ctx(move=-2.5))
    assert {"prime_fav", "against_big_move"} <= k
    assert "prime_dog" in keys(ctx(line=4.5))
    assert "against_big_move" not in keys(ctx(move=-1.0))
    assert "against_big_move" in keys(ctx(sport="nfl", move=-1.5, tip="2026-12-13T18:00:00Z"))
    assert "hook7_dog" in keys(ctx(sport="nfl", line=7.5, tip="2026-12-13T18:00:00Z"))
    assert "hook7_dog" not in keys(ctx(sport="nfl", line=7.0))
    assert "against_big_move" not in keys(ctx(sport="ncaab", move=-4))      # untested sport: no rule


def test_popular_underdog_and_bigger_bettors():
    c = ctx(sport="ncaab", line=5.5, toward="away", side_name="Duke Blue Devils", home="Wake Forest Demon Deacons", away="Duke Blue Devils",
            tip="2026-12-16T01:00:00Z")
    assert "pop_dog" in keys(c)
    assert "pop_dog" not in keys(dict(c, home="Kentucky Wildcats"))          # both popular: no tilt
    assert "bigger_bettors_with" in keys(ctx(tickets_pct=40, money_pct=55))
    assert "bigger_bettors_against" in keys(ctx(tickets_pct=70, money_pct=52))
    assert not {"bigger_bettors_with", "bigger_bettors_against"} & keys(ctx(tickets_pct=50, money_pct=55))


def test_nhl_puck_line_only_gets_money_line_rules():
    assert keys(ctx(sport="nhl", market="puck line", line=-1.5, price=180)) == set()
    assert "ml_longshot" in keys(ctx(sport="nhl", market="moneyline", line=None, price=300))


def test_adjust_units_only_caution_and_floor():
    assert mr.adjust_units(1.5, [{"effect": "caution"}]) == 0.75
    assert mr.adjust_units(0.5, [{"effect": "caution"}]) == 0.5
    assert mr.adjust_units(1.5, [{"effect": "support"}]) == 1.5
    assert mr.adjust_units(None, [{"effect": "caution"}]) is None
    assert mr.adjust_units(2.0, []) == 2.0


def test_live_flags_reads_moves_and_public_rows():
    r = {"matchup": "Miami Heat at Boston Celtics", "market": "spread", "side": "Boston Celtics", "line_value": -4.5, "price": -110,
         "tip": dt.datetime(2026, 12, 19, 3, 0, tzinfo=dt.timezone.utc), "sport_up": "NBA"}
    moves = [{"market": "spread", "change": "+3 pts toward Miami Heat"}]
    pub = {"spread_tickets_home": "72%", "spread_money_home": "55%"}
    got = {f["key"] for f in mr.live_flags(r, moves, pub)}
    assert {"prime_fav", "against_big_move"} <= got
    # The bigger-bettors caution was rolled back after flagged plays did better than the rest, so live flags omit it.
    # Detection itself still works when rolled-back rules are included.
    detected = {f["key"] for f in mr.evaluate({
        "sport": "nba", "market": "spread", "line": -4.5, "price": -110,
        "tip": r["tip"], "toward": "home", "home": "Boston Celtics", "away": "Miami Heat",
        "side_name": "Boston Celtics", "move": -3, "tickets_pct": 72, "money_pct": 55,
    }, live_only=False)}
    assert "bigger_bettors_against" in detected
    if "bigger_bettors_against" not in got:
        from betting_model import trials
        assert not trials.is_live("mr_bigger_bettors_against")
    else:
        assert "bigger_bettors_against" in got
    moves = [{"market": "spread", "change": "+3 pts toward Boston Celtics"}]
    assert "against_big_move" not in {f["key"] for f in mr.live_flags(r, moves, None)}


def _rows(n, units, line=-4.5, price=-110):
    return [{"source": "locksai_flag", "date": "2026-12-16", "sport": "nfl", "game": f"A{i} at B{i}", "market": "moneyline", "toward": "away", "line": None,
             "price": 300, "result": "W" if units > 0 else "L", "units": units, "clv": None, "stake": None} for i in range(n)]


def _rec(rows, sized):
    w = sum(r["result"] == "W" for r in rows)
    u = sum(r["units"] for r in rows)
    return {"plays": len(rows), "wins": w, "units": u, "roi": (100 * u / len(rows)) if rows else None}


def test_caution_rule_rolls_back_when_flagged_plays_win():
    rows = _rows(35, 3.0) + [dict(r, price=-110, market="spread", line=-3.5, units=-1.0, result="L") for r in _rows(35, -1.0)]
    for r in rows:
        r["mr_hits"] = {"ml_longshot"} if r["market"] == "moneyline" else set()
    out = mr.trial_features(rows, _rec)
    assert out["mr_ml_longshot"]["rollback"] is True and out["mr_ml_longshot"]["n_flagged"] == 35


def test_caution_rule_stays_when_flagged_plays_lose():
    rows = _rows(35, -1.0) + [dict(r, price=-110, market="spread", line=-3.5, units=1.0, result="W") for r in _rows(35, 1.0)]
    for r in rows:
        r["mr_hits"] = {"ml_longshot"} if r["market"] == "moneyline" else set()
    out = mr.trial_features(rows, _rec)
    assert out["mr_ml_longshot"]["rollback"] is False
    # small sample never rolls back
    few = rows[:10] + rows[40:50]
    assert mr.trial_features(few, _rec)["mr_ml_longshot"]["rollback"] is False


def test_trim_row_respects_rollback(monkeypatch):
    r = {"stake": 1.5, "mr_hits": {"ml_longshot"}}
    monkeypatch.setattr(mr, "is_live", lambda k: True)
    assert mr.trim_row(r)["stake"] == 0.75
    monkeypatch.setattr(mr, "is_live", lambda k: False)
    assert mr.trim_row(r)["stake"] == 1.5


def test_feed_blocks_plain_and_complete():
    blocks = mr.feed_blocks()
    assert blocks is not None
    guide, study = blocks
    assert guide and all(set(g) == {"sport", "market", "when", "why", "confidence"} for g in guide)
    assert list(study) == ["asof", "note", "live_rules", "tested", "line_accuracy"]
    assert {r["key"] for r in study["live_rules"]} == set(mr.DEFAULTS)
    assert all("*" not in x["text"] and "<" not in x["text"] for x in study["live_rules"])
