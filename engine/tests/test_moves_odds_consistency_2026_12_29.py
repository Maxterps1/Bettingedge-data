import copy
import datetime as dt
import json

import pytest

import monitor
from betting_model import feed, market_join as mj, movebook, pick_gates, source_merge as sm

D = dt.date(2026, 12, 30)
AWAY, HOME = "St. John's Red Storm", "Providence Friars"
GAME = f"{AWAY} at {HOME}"
FIELDS = {
    "spread": ("spread_tickets_home", "spread_money_home"),
    "moneyline": ("ml_tickets_home", "ml_money_home"),
    "total": ("total_over_tickets", "total_over_money"),
}


@pytest.mark.parametrize("market", ["spread", "moneyline", "total"])
@pytest.mark.parametrize("data", [
    (None, None), (0, 0), ("0%", "0%"), (None, 80), (80, None),
    (float("nan"), 80), (80, float("nan")), (-1, 20), (120, 20), ("", ""),
])
def test_missing_or_invalid_public_data_never_explains_move(market, data):
    snap = dict(zip(FIELDS[market], data), home=HOME)
    for toward in (("over", "under") if market == "total" else ("home", "away")):
        assert movebook.causes({"market": market, "toward": toward}, snap) == []
    text = monitor.public_text(snap, market)
    assert text.startswith(("No public split", "Public split not available"))


@pytest.mark.parametrize("market", ["spread", "moneyline", "total"])
def test_only_same_market_public_data_supports_public_cause(market):
    directions = ("over", "under") if market == "total" else ("home", "away")
    other = "spread" if market == "total" else "total"
    wrong = dict(zip(FIELDS[other], (90, 90)))
    for toward in directions:
        assert movebook.causes({"market": market, "toward": toward}, wrong) == []
    first, second = directions
    snap = dict(zip(FIELDS[market], (75, 75)))
    assert movebook.causes({"market": market, "toward": first}, snap) == ["public_side"]
    assert movebook.causes({"market": market, "toward": second}, snap) == ["reverse_line_move"]
    snap = dict(zip(FIELDS[market], (20, 25)))
    assert movebook.causes({"market": market, "toward": second}, snap) == ["public_side"]
    # A genuine unanimous split is different from the missing 0%/0% placeholder.
    snap = dict(zip(FIELDS[market], (100, 100)))
    assert movebook.causes({"market": market, "toward": second}, snap) == ["reverse_line_move"]
    snap = dict(zip(FIELDS[market], (0, 0)))
    assert movebook.causes({"market": "spread", "toward": "home"}, snap,
                           injury_tilt=3, steam=True) == ["injury_news", "steam"]


def _move(market="total", **kw):
    row = {"sport": "NCAAB", "game": GAME, "market": market, "change": "-3 pts toward the under",
           "why": monitor.CAUSE_TEXT["public_side"], "public_vs_sharp": "No public split for the total",
           "play_note": "Playbook (total move, public side): following won 49.6%. Not a guarantee."}
    row.update(kw)
    return row


def _write(path, doc):
    path.write_text(json.dumps(doc, indent=2))


def test_existing_feeds_and_lookahead_lose_only_unsupported_causes(tmp_path):
    bad = _move()
    combined = _move("spread", change="+2 pts toward Providence Friars",
                     why="crossed key number 3; " + monitor.CAUSE_TEXT["public_side"] + "; injury or goalie news",
                     public_vs_sharp="No public split for the spread", play_note="")
    good = _move(public_vs_sharp="Total: 20% of tickets and 25% of money on the over")
    wrong_direction = _move(public_vs_sharp="Total: 80% of tickets and 80% of money on the over")
    moneyline = _move("moneyline", change=f"Win chance for {AWAY} rose from 41% to 77%",
                      public_vs_sharp=f"Moneyline: 75% of tickets and 70% of money on {AWAY}")
    # Public data on another market must not restore a total explanation.
    doc = {"updated_at": "2026-12-29T20:52:05Z", "moves": [bad, combined, good, wrong_direction, moneyline]}
    _write(tmp_path / "moves.json", doc)
    _write(tmp_path / "lookahead.json", {"updated_at": doc["updated_at"], "moves": [copy.deepcopy(bad)]})
    _write(tmp_path / "public.json", {"games": [{"sport": "NCAAB", "game": GAME,
        "spread_tickets_home": "", "spread_money_home": "", "total_over_tickets": "",
        "total_over_money": "", "ml_tickets_home": "", "ml_money_home": ""}]})
    assert feed.fix_moves_public_text(tmp_path) == 6
    out = json.loads((tmp_path / "moves.json").read_text())
    assert out["updated_at"] == doc["updated_at"]
    assert out["moves"][0]["why"] == movebook.UNKNOWN_REASON
    assert "public side" not in out["moves"][0]["play_note"]
    assert out["moves"][1]["why"] == "crossed key number 3; injury or goalie news"
    assert feed.fix_moves_public_text(tmp_path) == 0
    assert json.loads((tmp_path / "lookahead.json").read_text())["moves"][0]["why"] == movebook.UNKNOWN_REASON

    _write(tmp_path / "moves.json", {"moves": [copy.deepcopy(good), copy.deepcopy(wrong_direction),
                                               copy.deepcopy(moneyline)]})
    (tmp_path / "public.json").unlink()
    feed.fix_moves_public_text(tmp_path)
    out = json.loads((tmp_path / "moves.json").read_text())["moves"]
    assert out[0] == good
    assert out[1]["why"] == movebook.UNKNOWN_REASON
    assert out[2] == moneyline


def _sources(monkeypatch, fd=4.5, dk=3.5, fd_total=152.5, dk_total=152.5, books=None, sport="ncaab"):
    base = {"home": HOME, "away": AWAY, "home_abbr": "PROV", "away_abbr": "SJU",
            "start_utc": "2026-12-30T23:00:00Z"}
    espn = {**base, "book": "DraftKings", "spread_home": dk, "total": dk_total,
            "spread_odds_home": -109, "over_odds": -109, "ml_home": 144, "ml_away": -175,
            "books": {}, "an_split": {}}
    fan = {**base, "spread_home": fd, "spread_odds_home": -120, "total": fd_total,
           "over_odds": -115, "ml_home": 146, "ml_away": -176}
    ang = [{**base, "books": copy.deepcopy(books), "an_split": {}}] if books else []
    monkeypatch.setattr(sm, "_an_day", lambda *a: copy.deepcopy(ang))
    monkeypatch.setattr(sm, "espn_slate", lambda *a: [copy.deepcopy(espn)])
    monkeypatch.setattr(sm.fanduel, "PAGE", {sport: "x"})
    monkeypatch.setattr(sm.fanduel, "game_lines", lambda *a: [copy.deepcopy(fan)])
    monkeypatch.setattr(sm, "sao_splits", lambda *a: [])


def test_providence_fallback_disagreement_reaches_pick_gate(monkeypatch):
    _sources(monkeypatch)
    g = sm.document(sports=("ncaab",), d=D, days=1)["games"][0]
    assert g["spread_range"] == "1"
    assert g["total_range"] == "0"
    assert "books differ on the spread by 1 point" in g["note"]
    assert pick_gates.gate_books("ncaab", "spread", g)["status"] == "fail"
    assert pick_gates.gate_books("ncaab", "total", g)["status"] == "pass"
    dk = next(l for l in g["lines"] if l["book"] == "DraftKings")
    assert (dk["spread_odds"], dk["over_odds"], dk["moneyline_home"], dk["moneyline_away"]) == (
        "-109", "-109", "+144", "-175")


@pytest.mark.parametrize("sport,fd,dk,ft,tt,market", [
    ("ncaab", 4.5, 2.5, 152.5, 152.5, "spread"),
    ("ncaab", 4.5, 4.5, 156.5, 152.5, "total"),
    ("nhl", -1.5, -2.5, 6.5, 6.5, "spread"),
    ("nba", -3.5, -5.5, 220.5, 220.5, "spread"),
])
def test_fallback_only_large_disagreements_are_book_splits(monkeypatch, sport, fd, dk, ft, tt, market):
    _sources(monkeypatch, fd, dk, ft, tt, sport=sport)
    g = sm.build(sport, D)[0]
    assert g["status"] == "books split"
    assert float(g[f"{market}_range"]) > 0
    assert pick_gates.gate_books(sport, market, g)["status"] == "fail"


def test_fallback_agreement_and_puck_line_side_flips(monkeypatch):
    _sources(monkeypatch, dk=4.5)
    g = sm.build("ncaab", D)[0]
    assert (g["status"], g["spread_range"], g["total_range"]) == ("agree", "0", "0")
    _sources(monkeypatch, fd=-1.5, dk=1.5, fd_total=6, dk_total=6, sport="nhl")
    g = sm.build("nhl", D)[0]
    assert (g["status"], g["spread_range"]) == ("agree", "0")


def test_mixed_sources_include_fallback_and_preserve_same_book_conflicts(monkeypatch, tmp_path):
    books = {68: {"spread_home": 4.5, "spread_odds_home": -110, "total": 152.5, "over_odds": -110}}
    _sources(monkeypatch, fd=4.5, dk=2.5, books=books)
    g = sm.build("ncaab", D)[0]
    assert g["spread_range"] == "2"
    assert g["status"] == "source conflict"
    _write(tmp_path / "odds_check.json", {"games": [g]})
    from betting_model.market_join import orient_to_board
    _write(tmp_path / "games.json", {"games": [{"sport": "NCAAB", "game": GAME}]})
    orient_to_board(tmp_path)
    out = json.loads((tmp_path / "odds_check.json").read_text())["games"][0]
    assert out["status"] == "source conflict"
    assert out["spread_range"] == "2"
    assert pick_gates.gate_books("ncaab", "spread", out)["status"] == "fail"


def test_dedupe_does_not_copy_price_from_different_line():
    doc = {"games": [{"sport": "NCAAB", "game": GAME, "status": "agree", "note": "", "lines": [
        {"book": "DraftKings", "via": "Action Network", "spread": f"{HOME} +4", "spread_odds": "",
         "total": "152.5", "over_odds": "-110"},
        {"book": "DraftKings", "via": "ESPN", "spread": f"{HOME} +3.5", "spread_odds": "-109",
         "total": "152.5", "over_odds": "-109"},
    ]}]}
    mj.dedupe_book_lines(doc)
    assert doc["games"][0]["lines"][0]["spread_odds"] == ""


def test_final_check_after_merging_ignores_reference_lines(monkeypatch):
    _sources(monkeypatch, dk=4.5)
    a = sm.build("ncaab", D)[0]
    a["lines"] = a["lines"][:1]
    b = copy.deepcopy(a)
    b["lines"][0].update(book="DraftKings", via="ESPN", spread=f"{HOME} +2.5")
    doc = {"games": sm.merge_same_game_rows([a, b])}
    assert sm.reconcile_published_odds(doc) == 1
    assert doc["games"][0]["spread_range"] == "2"
    assert doc["games"][0]["status"] == "books split"
    assert sm.reconcile_published_odds(doc) == 0

    _sources(monkeypatch, dk=4.5)
    g = sm.document(sports=("ncaab",), d=D, days=1)
    g["games"][0]["reference_lines"] = [{"book": "Pinnacle", "spread": f"{HOME} +1", "total": "160"}]
    sm.reconcile_published_odds(g)
    assert g["games"][0]["status"] == "agree"
    assert g["games"][0]["spread_range"] == "0"


def _event(odds):
    return {"date": "2026-12-30T23:00Z", "competitions": [{"odds": [odds], "competitors": [
        {"homeAway": "home", "team": {"displayName": HOME, "abbreviation": "PROV"}},
        {"homeAway": "away", "team": {"displayName": AWAY, "abbreviation": "SJU"}}]}]}


def test_espn_reads_nested_current_prices(monkeypatch):
    odds = {"provider": {"name": "DraftKings"}, "overUnder": 152.5, "spread": 3.5,
            "homeTeamOdds": {}, "awayTeamOdds": {},
            "pointSpread": {"home": {"close": {"line": "+3.5", "odds": "-109"},
                                     "open": {"line": "+2.5", "odds": "-120"}},
                            "away": {"close": {"line": "-3.5", "odds": "-111"}}},
            "total": {"over": {"close": {"line": "o152.5", "odds": "-108"}},
                      "under": {"close": {"line": "o152.5".replace("o", "u"), "odds": "-112"}}},
            "moneyline": {"home": {"close": {"odds": "+144"}}, "away": {"close": {"odds": "-175"}}}}
    monkeypatch.setattr(sm, "get_json", lambda *a, **k: {"events": [_event(odds)]})
    e = sm.espn_slate("ncaab", D)[0]
    assert (e["spread_home"], e["spread_odds_home"], e["spread_odds_away"]) == (3.5, -109, -111)
    assert (e["over_odds"], e["under_odds"], e["ml_home"], e["ml_away"]) == (-108, -112, 144, -175)

    odds["pointSpread"]["home"]["current"] = {"line": "+4.5"}
    odds["total"]["over"]["close"] = {"odds": "-115", "line": "o151.5"}
    odds["moneyline"]["home"] = {"open": {"odds": "+130"}}
    e = sm.espn_slate("ncaab", D)[0]
    assert e["spread_home"] == 4.5
    assert e["spread_odds_home"] is None and e["spread_odds_away"] is None
    assert e["over_odds"] is None
    assert e["ml_home"] is None


def test_espn_legacy_moneyline_prices_still_work(monkeypatch):
    odds = {"provider": {"name": "DraftKings"}, "spread": 3.5,
            "homeTeamOdds": {"moneyLine": 145}, "awayTeamOdds": {"moneyLine": -175}}
    monkeypatch.setattr(sm, "get_json", lambda *a, **k: {"events": [_event(odds)]})
    e = sm.espn_slate("ncaab", D)[0]
    assert (e["spread_home"], e["ml_home"], e["ml_away"]) == (3.5, 145, -175)


def test_tracked_moves_corrected_only_with_original_missing_split(tmp_path, monkeypatch):
    from betting_model import linehistory, tracking
    monkeypatch.setattr(tracking, "DB", tmp_path / "tracking.sqlite")
    monkeypatch.setattr(linehistory, "DB", tmp_path / "lines.sqlite")
    linehistory.store("2026-12-29T19:56:19Z", [
        {"sport": "ncaab", "an_id": 1, "total_over_tickets": 0, "total_over_money": 0},
        {"sport": "ncaab", "an_id": 2, "total_over_tickets": 20, "total_over_money": 25},
    ])
    for aid in (1, 2, 3):
        tracking.add({"key": str(aid), "source": "big_move", "sport": "ncaab", "an_id": aid,
                      "market": "total", "toward": "under", "detected_at": "2026-12-29T19:56:19Z",
                      "tags": json.dumps({"tags": ["public_side", "steam"]}), "result": "W"})
    assert tracking.correct_unsupported_public_moves() == 1
    con = tracking.connect()
    rows = {k: (json.loads(t), r) for k, t, r in con.execute("select key, tags, result from tracked")}
    con.close()
    assert rows["1"] == ({"tags": ["steam"], "original_tags": ["public_side", "steam"]}, "W")
    assert rows["2"][0]["tags"] == rows["3"][0]["tags"] == ["public_side", "steam"]
    assert tracking.correct_unsupported_public_moves() == 0
