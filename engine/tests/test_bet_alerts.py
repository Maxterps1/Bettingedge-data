"""bet_alerts.py: rule (a) playbook, rule (b) value, exclusions, dedupe, log, settlement category, validators."""
import datetime as dt
import json
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pytest
import bet_alerts as ba
from betting_model import trials as _trials


@pytest.fixture(autouse=True)
def _allow_totals_legacy(monkeypatch):
    _orig = _trials.is_live
    monkeypatch.setattr(_trials, "is_live", lambda k: False if k == "totals_tracking_only" else _orig(k))  # noqa: E402
from betting_model import feed, tracking  # noqa: E402

PT = ZoneInfo("America/Los_Angeles")
NOW = dt.datetime(2026, 12, 8, 10, 0, tzinfo=PT)
TIP = "2026-12-08T16:00-08:00"


def row(typ, sport, n, fw):
    return {"type": typ, "sport": sport, "samples": n, "follow_win_pct": f"{fw}%", "fade_win_pct": f"{round(100 - fw, 1)}%", "note": ""}


PB = [row("total move, reverse line movement", "NHL", 279, 42.3),
      row("spread move, big (1.5x threshold+)", "NCAAB", 1001, 43.2),
      row("spread move, sharp money", "NBA", 107, 42.1), row("spread move, injury news", "NBA", 377, 55.2),
      row("total move, public side", "NBA", 80, 30.0), row("total move, all", "NBA", 749, 52.1)]


def mv_total(sport="NHL", game="A Team at B Team", frm="6.5", to="6", change="-0.5 goals toward the under",
             why="reverse line movement (line moved against the side most tickets are on)", tip=TIP):
    return {"sport": sport, "game": game, "detected_at": "Dec 7, 9:23 PM PT", "tip_time": tip, "market": "total",
            "from": frm, "to": to, "change": change, "why": why}


def qgame(total=6.0, over=-110, under=-110, spread_home=None, odds_home=-110, odds_away=-110, books=(68, 69, 71)):
    b = {"total": total, "over_odds": over, "under_odds": under}
    if spread_home is not None:
        b.update(spread_home=spread_home, spread_odds_home=odds_home, spread_odds_away=odds_away)
    return {"home": "B Team", "away": "A Team", "home_abbr": "", "away_abbr": "", "books": {i: dict(b) for i in books}}


def qfn(qg):
    return lambda sport, d, home, away: qg


def test_parse_move_totals_and_spreads():
    p = ba.parse_move(mv_total())
    assert p["toward"] == "under" and (p["frm"], p["to"]) == (6.5, 6.0) and p["tags"] == ["reverse line movement"]
    m = {"sport": "NBA", "game": "Boston Celtics at Atlanta Hawks", "tip_time": TIP, "market": "spread",
         "from": "Atlanta Hawks +3.5", "to": "Atlanta Hawks +5.5", "change": "+2 pts toward Boston Celtics",
         "why": "sharp-money signal (money % well above tickets % on that side); injury or goalie news: x"}
    p = ba.parse_move(m)
    assert p["toward"] == "away" and (p["frm"], p["to"]) == (3.5, 5.5) and set(p["tags"]) == {"sharp money", "injury news"}
    assert ba.parse_move({**m, "change": "garbled"}) is None


def test_playbook_alert_fades_total_at_current_price():
    skipped = []
    a = ba.playbook_alerts([mv_total()], PB, {}, qfn(qgame()), NOW, skipped)
    assert len(a) == 1 and not skipped
    x = a[0]
    assert x["bet"] == "Over 6" and x["toward"] == "over" and x["price"] == -110 and x["kind"] == "playbook"
    assert x["playbook"]["samples"] == 279 and x["playbook"]["rate"] == "57.7%" and x["id"].startswith("2026-12-08|NHL|")
    assert x["market_prob"] == pytest.approx(0.5) and x["confidence"] == "Low-medium" or x["confidence"] == "Low"


def test_playbook_exclusions():
    q = qfn(qgame())
    for case, kw in {"started": {"now": NOW.replace(hour=17)}, "moved off": None, "split": None}.items():
        pass
    s = []
    assert ba.playbook_alerts([mv_total()], PB, {}, q, NOW.replace(hour=17), s) == [] and "started" in s[0][1]
    s = []
    assert ba.playbook_alerts([mv_total()], PB, {}, qfn(qgame(total=6.5)), NOW, s) == [] and "no longer" in s[0][1]
    s = []
    assert ba.playbook_alerts([mv_total()], PB, {"a team at b team": {"status": "books split"}}, q, NOW, s) == [] and "split" in s[0][1]
    s = []
    assert ba.playbook_alerts([mv_total()], PB, {}, qfn(qgame(over=-155, under=-155)), NOW, s) == [] and "worse than" in s[0][1]
    s = []   # sample size under 100 and rate under 55
    assert ba.playbook_alerts([mv_total("NBA", frm="220.5", to="224.5", change="+4 pts toward the over",
                                        why="public side (most tickets)")], PB, {}, q, NOW, s) == []
    assert "no playbook row" in s[0][1]
    s = []   # moneyline moves never qualify under rule (a)
    ml = {"sport": "NBA", "game": "A Team at B Team", "tip_time": TIP, "market": "moneyline", "from": "x", "to": "y",
          "change": "+20% relative toward A Team", "why": ""}
    assert ba.playbook_alerts([ml], PB, {}, q, NOW, s) == [] and "moneyline" in s[0][1]


def test_conflicting_playbook_rows_skip():
    mv = ba.parse_move({"sport": "NBA", "game": "A Team at B Team", "tip_time": TIP, "market": "spread",
                        "from": "B Team -3.5", "to": "B Team -5.5", "change": "+2 pts toward B Team",
                        "why": "sharp-money signal (money); injury or goalie news: x"})
    hit, why = ba.match_playbook(mv, PB)
    assert hit is None and "opposite" in why


def test_nhl_puck_line_flip_excluded():
    m = {"sport": "NHL", "game": "A Team at B Team", "tip_time": TIP, "market": "spread", "from": "B Team -1.5",
         "to": "B Team +1.5", "change": "+3 pts toward A Team", "why": "reverse line movement (x)"}
    s = []
    pb = PB + [row("spread move, reverse line movement", "NHL", 109, 29.4)]
    assert ba.playbook_alerts([m], pb, {}, qfn(qgame()), NOW, s) == [] and s[0][1] == "puck-line side flip"


def test_price_must_beat_breakeven_margin():
    pb = [row("total move, reverse line movement", "NHL", 279, 42.3)]   # fade 57.7%
    s = []
    # -140 needs 58.3% + 2 = 60.3% -> excluded even though better than -150
    assert ba.playbook_alerts([mv_total()], pb, {}, qfn(qgame(over=-140, under=-140)), NOW, s) == []
    assert "break-even" in s[0][1]


def test_best_price_picks_best_book_and_exact_number_only():
    qg = qgame()
    qg["books"][69]["over_odds"] = -105
    qg["books"][71]["total"] = 6.5
    qg["books"][71]["over_odds"] = +100
    price, book, p = ba.best_now(qg, "total", "over", 6.0)
    assert price == -105 and book == "FanDuel" and p == pytest.approx(0.5, abs=0.02)
    assert ba.best_now(qg, "total", "over", 7.0) is None


def test_value_alert_requires_real_model_medium_and_ev():
    tip = dt.datetime(2026, 12, 8, 16, 0, tzinfo=PT)
    base = {"matchup": "A Team at B Team", "market": "spread", "side": "A Team", "line_value": 3.5, "p_blended": 0.58,
            "p_model_raw": 0.62, "p_market_fair": 0.5, "p_push": 0.0, "confidence": "medium", "row_source": "model run",
            "tip": tip, "sport_up": "NBA"}
    qg = qgame(spread_home=-3.5, odds_home=-110, odds_away=-110)
    qf = qfn(qg)
    s = []
    out = ba.value_alerts([base], qf, NOW, s)
    assert len(out) == 1 and out[0]["bet"] == "A Team +3.5" and out[0]["toward"] == "away" and out[0]["ev"] > 0.03
    assert out[0]["confidence"] == "Medium" and out[0]["kind"] == "value"
    for bad, why in [({"row_source": "feed screen"}, "feed screen"), ({"confidence": "lean"}, "below medium"),
                     ({"p_blended": 0.53}, "EV"), ({"line_value": 4.5}, "no fresh quote")]:
        s = []
        assert ba.value_alerts([{**base, **bad}], qf, NOW, s) == [] and why in s[0][1], bad
    s = []   # priced worse than -150
    assert ba.value_alerts([{**base, "p_blended": 0.70}], qfn(qgame(spread_home=-3.5, odds_away=-160)), NOW, s) == []


def test_dedupe_log_open_and_results_key(tmp_path):
    a = ba.playbook_alerts([mv_total()], PB, {}, qfn(qgame()), NOW, [])
    state, log = {}, {}
    assert len(ba.dedupe(a, state, log)) == 1 and a[0]["id"] in log
    assert ba.dedupe(a, state, log) == [] and len(log) == 1          # same game and market: no second alert
    rows = ba.open_alerts(log, NOW)
    assert len(rows) == 1 and list(rows[0]) == ba.OPEN_KEYS and rows[0]["price"] == "-110" and rows[0]["line"] == "6"
    assert ba.open_alerts(log, NOW.replace(hour=17)) == []            # started games drop off
    pub = ba.public_view(a[0])
    for k in ("game", "sport", "tip_time_pt", "bet", "line", "price", "book", "reason", "playbook_sample", "playbook_rate",
              "model_prob", "market_prob", "confidence"):
        assert k in pub
    # results.json: key added at the end, other keys untouched, validators accept it
    doc = {"updated_at": "2026-12-08T00:00:00Z", "record": {"wins": 0, "losses": 0, "pushes": 0, "units": "+0.00", "roi": ""},
           "last7": {"wins": 0, "losses": 0, "pushes": 0, "units": "+0.00", "roi": ""}, "by_sport": {}, "clv_avg": "",
           "recent": [], "lessons": [], "move_playbook": [], "record_label": "x",
           "records": {k: {"label": "l", "plays": 0, "wins": 0, "losses": 0, "pushes": 0, "units": "+0.00", "roi": "", "last7": "0-0-0, +0.00 units"}
                       for k in feed.RECORD_CATEGORIES}}
    (tmp_path / "results.json").write_text(json.dumps(doc))
    assert ba.write_open_to_results(tmp_path, rows) is True
    got = json.loads((tmp_path / "results.json").read_text())
    assert list(got)[-1] == "open_bet_alerts" and got["updated_at"] == doc["updated_at"] and feed.validate_extra("results", got) == []
    assert ba.write_open_to_results(tmp_path, rows) is False         # unchanged: no rewrite


def test_validator_rejects_bad_open_alert_and_old_records():
    doc = {"updated_at": "2026-12-08T00:00:00Z", "record": {}, "last7": {}, "by_sport": {}, "clv_avg": "", "recent": [], "lessons": [],
           "move_playbook": [], "record_label": "x", "records": {"daily_picks": {}}, "open_bet_alerts": [{"game": "x"}]}
    errs = feed.validate_extra("results", doc)
    assert any("records: categories" in e for e in errs) and any("open_bet_alerts[0]" in e for e in errs)


def test_tracking_imports_and_settles_alert_category(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, "DB", tmp_path / "t.sqlite")
    a = ba.playbook_alerts([mv_total()], PB, {}, qfn(qgame()), NOW, [])[0]
    log = tmp_path / "log.json"
    log.write_text(json.dumps({a["id"]: a}))
    assert tracking.import_bet_alerts(log) == 1 and tracking.import_bet_alerts(log) == 0
    df = tracking.load()
    r = df.iloc[0]
    assert r.source == "bet_alert" and r.market == "total" and r.toward == "over" and r.line == 6.0 and r.price == -110
    # grade it like any other play: total 7 beats Over 6 at -110
    s = tracking.settle_row(r, {"home_score": 4, "away_score": 3, "total": 6.5})
    assert s["result"] == "W" and s["units"] == pytest.approx(0.909) and s["clv"] == pytest.approx(0.5)
    tracking.connect().execute("UPDATE tracked SET result='W', units=0.909, clv_text='+0.5 pts' WHERE key=?", (r.key,)).connection.commit()
    summ = tracking.summary(dt.date(2026, 12, 9))
    assert summ["by_category"]["bet_alerts"]["wins"] == 1 and summ["by_category"]["bet_alerts"]["plays"] == 1
    assert summ["recent_all"][0]["category"] == "bet_alerts" and summ["recent_all"][0]["pick"].endswith("(bet alert)")
    assert summ["record"]["wins"] == 0                                # the main record stays daily picks + flags
    from betting_model import results_feed
    rec = results_feed.build_records(summ)
    assert list(rec) == list(feed.RECORD_CATEGORIES) and rec["bet_alerts"]["label"].startswith("Bet alerts")


# ------------------------------------------------------------------------------------------------ range split filter
def oc(sport="NHL", status="agree", total_range="0", spread_range="0"):
    return {"a team at b team": {"sport": sport, "status": status, "total_range": total_range, "spread_range": spread_range}}


def test_range_split_reason_thresholds():
    assert ba.range_split_reason({"total_range": "1"}, "NHL", "total") == "books split on the total (range 1)"
    assert ba.range_split_reason({"total_range": "0.5"}, "NHL", "total") is None
    assert ba.range_split_reason({"total_range": "1.5"}, "NBA", "total") == "books split on the total (range 1.5)"
    assert ba.range_split_reason({"total_range": "1"}, "NCAAB", "total") is None
    assert ba.range_split_reason({"spread_range": "1"}, "NCAAB", "spread") == "books split on the spread (range 1)"
    assert ba.range_split_reason({"spread_range": "0.5"}, "NBA", "spread") is None
    # only the alerted market counts
    assert ba.range_split_reason({"total_range": "2", "spread_range": "0"}, "NBA", "spread") is None
    assert ba.range_split_reason({"total_range": "0"}, "NHL", "moneyline") is None
    assert ba.range_split_reason(None, "NHL", "total") is None


def test_playbook_nhl_total_range_1_skipped_even_when_status_agree():
    s = []
    assert ba.playbook_alerts([mv_total()], PB, oc(total_range="1"), qfn(qgame()), NOW, s) == []
    assert s[0][1] == "books split on the total (range 1)"
    s = []
    assert len(ba.playbook_alerts([mv_total()], PB, oc(total_range="0.5"), qfn(qgame()), NOW, s)) == 1 and not s


def test_playbook_nba_total_range_1_5_skipped():
    pb = [row("total move, public side", "NBA", 300, 40.0)]   # fade 60%
    m = mv_total("NBA", frm="220.5", to="224.5", change="+4 pts toward the over", why="public side (most tickets)")
    q = qfn(qgame(total=224.5))
    s = []
    assert ba.playbook_alerts([m], pb, oc("NBA", total_range="1.5"), q, NOW, s) == []
    assert s[0][1] == "books split on the total (range 1.5)"
    s = []
    assert len(ba.playbook_alerts([m], pb, oc("NBA", total_range="1"), q, NOW, s)) == 1, s


def test_value_path_range_split_skipped():
    tip = dt.datetime(2026, 12, 8, 16, 0, tzinfo=PT)
    base = {"matchup": "A Team at B Team", "market": "total", "side": "Over", "line_value": 6.0, "p_blended": 0.60,
            "p_model_raw": 0.62, "p_market_fair": 0.5, "p_push": 0.0, "confidence": "medium", "row_source": "model run",
            "tip": tip, "sport_up": "NHL"}
    qf = qfn(qgame())
    s = []
    assert len(ba.value_alerts([base], qf, NOW, s)) == 1, s          # no odds_check row given: unchanged behaviour
    s = []
    assert ba.value_alerts([base], qf, NOW, s, oc(total_range="1")) == []
    assert s[0][1] == "books split on the total (range 1)"
    s = []
    assert len(ba.value_alerts([base], qf, NOW, s, oc(total_range="0.5"))) == 1
    s = []
    nba = {**base, "sport_up": "NBA", "line_value": 224.5}
    assert ba.value_alerts([nba], qfn(qgame(total=224.5)), NOW, s, oc("NBA", total_range="1.5")) == []
    assert s[0][1] == "books split on the total (range 1.5)"
