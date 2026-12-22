"""Shadow-only trials (2026-12-22): detectors, missing-data handling, and no effect on live picks."""
import datetime as dt

import pytest

from betting_model import shadow_trials as st


def _cons(ts, aid, spread_home, open_spread, home="Home Team", away="Away Team", sport="nba"):
    r = [None] * 26
    r[0], r[1], r[2], r[4], r[5] = ts, sport, aid, home, away
    r[8], r[15] = spread_home, open_spread
    return tuple(r)


def _snap(ts, aid, book, spread_home=None, sh=None, sa=None, ml_home=None, ml_away=None, total=None, over=None, under=None):
    return (ts, "ncaab", aid, book, spread_home, sh, sa, ml_home, ml_away, total, over, under)


def _pin(ts, sport, home, away, spread_home=None, so=None, sao=None, total=None, ov=None, un=None, mlh=None, mla=None):
    return (ts, sport, home, away, spread_home, so, sao, total, ov, un, mlh, mla)


GAME = "Away Team at Home Team"


# ------------------------------------------------------------------ Pinnacle lag window
def test_lag_spread_half_point_better_matches():
    pin = st.Pinnacle([_pin("2026-12-16T18:00:00Z", "ncaab", "Home Team", "Away Team", -3.5, "-110", "-110")])
    lines = st.Lines([], [])
    row = {"sport": "ncaab", "game": GAME, "market": "spread", "toward": "away", "line": 4.0, "price": -110,
           "detected_at": "2026-12-16T10:30:00-08:00", "book": "DraftKings"}
    assert st.lag_match(row, lines, pin) is True
    row["line"] = 3.5
    assert st.lag_match(row, lines, pin) is False


def test_lag_total_and_price_ev():
    pin = st.Pinnacle([_pin("2026-12-16T18:00:00Z", "ncaab", "Home Team", "Away Team", None, None, None, 145.5, "-110", "-110",
                            "-150", "+130")])
    lines = st.Lines([], [])
    over = {"sport": "ncaab", "game": GAME, "market": "total", "toward": "over", "line": 145.0, "price": -110,
            "detected_at": "2026-12-16T18:30:00Z"}
    assert st.lag_match(over, lines, pin) is True          # over 145 is 0.5 better than Pinnacle 145.5
    under = dict(over, toward="under", line=145.0)
    assert st.lag_match(under, lines, pin) is False
    # moneyline: +140 at a soft book vs Pinnacle no-vig (away +130 / home -150 -> away fair about 41.7%)
    ml = {"sport": "ncaab", "game": GAME, "market": "moneyline", "toward": "away", "line": None, "price": 150,
          "detected_at": "2026-12-16T18:30:00Z"}
    assert st.lag_match(ml, lines, pin) is True
    ml["price"] = 130
    assert st.lag_match(ml, lines, pin) is False


def test_lag_uses_other_soft_book_snapshots_and_ignores_sharp_books():
    pin = st.Pinnacle([_pin("2026-12-16T18:00:00Z", "ncaab", "Home Team", "Away Team", -6.5, "-110", "-110")])
    row = {"sport": "ncaab", "game": GAME, "market": "spread", "toward": "home", "line": -6.5, "price": -110,
           "detected_at": "2026-12-16T18:30:00Z", "an_id": 77}
    lines = st.Lines([_cons("2026-12-16T18:00:00Z", 77, -6.5, -6.5, sport="ncaab")],
                     [_snap("2026-12-16T18:00:00Z", 77, 75, -6.0, -110, -110)])    # BetMGM hangs -6
    assert st.lag_match(row, lines, pin) is True


def test_lag_missing_pinnacle_is_unknown():
    lines = st.Lines([], [])
    row = {"sport": "ncaab", "game": GAME, "market": "spread", "toward": "home", "line": -3.5, "price": -110,
           "detected_at": "2026-12-10T18:30:00Z"}
    assert st.lag_match(row, lines, st.Pinnacle([])) is None


# ------------------------------------------------------------------ NBA late injury fade
def test_nba_underdog_after_big_move_against_matches():
    lines = st.Lines([_cons("2026-12-17T18:00:00Z", 5, -8.5, -5.5)], [])
    dog = {"sport": "nba", "game": GAME, "market": "spread", "toward": "away", "line": 8.5, "price": -105,
           "detected_at": "2026-12-17T18:30:00Z", "an_id": 5}
    assert st.nba_match(dog, lines, set()) is True
    fav = dict(dog, toward="home", line=-8.5, price=-105)
    assert st.nba_match(fav, lines, set()) is False
    ml_dog = dict(dog, market="moneyline", line=None, price=255)
    assert st.nba_match(ml_dog, lines, set()) is True


def test_nba_small_move_only_matches_with_injury_tag():
    lines = st.Lines([_cons("2026-12-17T18:00:00Z", 5, 8.5, 7.5)], [])
    dog = {"sport": "nba", "game": GAME, "market": "moneyline", "toward": "home", "line": None, "price": 290,
           "detected_at": "2026-12-17T18:30:00Z", "an_id": 5}
    assert st.nba_match(dog, lines, set()) is False
    assert st.nba_match(dog, lines, {5}) is True


def test_nba_missing_lines_is_unknown_and_totals_do_not_match():
    dog = {"sport": "nba", "game": GAME, "market": "spread", "toward": "away", "line": 4.5, "price": -105,
           "detected_at": "2026-12-17T18:30:00Z", "an_id": 999}
    assert st.nba_match(dog, st.Lines([], []), set()) is None
    assert st.nba_match(dict(dog, market="total", toward="under"), st.Lines([], []), set()) is False


# ------------------------------------------------------------------ schedules
def _logs(dates_by_game):
    return {"T": [{"game_id": g, "date": d, "side": "home", "margin": m} for g, d, m in dates_by_game]}


def test_schedule_spots():
    logs = _logs([("a", "2026-12-10", 5), ("b", "2026-12-12", -3), ("c", "2026-12-13", 2), ("d", "2026-12-17", 1)])
    s = st.schedule_spot(logs, "T", "c", 4, 3)
    assert s["b2b"] is True and s["dense"] is True
    s = st.schedule_spot(logs, "T", "d", 5, 3)
    assert s["b2b"] is False and s["dense"] is False
    assert st.schedule_spot(logs, "missing", "d", 5, 3)["found"] is False


class G:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _game():
    return G(game_id="g5", home_id="H", away_id="A", home_abbr="COL")


def test_nhl_backup_travel_altitude():
    logs = {"A": [{"game_id": "g5", "date": "2026-12-20", "side": "away", "margin": None}],
            "H": [{"game_id": "g5", "date": "2026-12-20", "side": "home", "margin": None}]}
    home_pick = {"market": "moneyline", "toward": "home"}
    # away opponent visiting Colorado altitude
    assert st.nhl_match(home_pick, _game(), logs, {}) is True
    g2 = _game(); g2.home_abbr = "BOS"
    assert st.nhl_match(home_pick, g2, logs, {}) is False
    assert st.nhl_match(home_pick, g2, logs, {("g5", "A"): True}) is True      # opponent starts a backup
    assert st.nhl_match(home_pick, g2, logs, {("g5", "H"): True}) is False     # our own backup is not the angle
    assert st.nhl_match(home_pick, None, logs, {}) is None                     # game not found


def test_ncaab_letdown_after_upset_and_density():
    logs = {"A": [{"game_id": "p1", "date": "2026-12-15", "side": "away", "margin": 4.0},
                  {"game_id": "g5", "date": "2026-12-18", "side": "away", "margin": None}],
            "H": [{"game_id": "g5", "date": "2026-12-18", "side": "home", "margin": None}]}
    home_pick = {"market": "spread", "toward": "home"}
    assert st.ncaab_match(home_pick, _game(), logs, {"p1": -3.5}) is True       # opponent won as a +3.5 underdog
    assert st.ncaab_match(home_pick, _game(), logs, {"p1": 3.5}) is False      # opponent won as the favorite
    assert st.ncaab_match(home_pick, _game(), logs, {}) is False               # no closing line: not an upset flag
    dense = {"A": [{"game_id": "x", "date": "2026-12-14", "side": "home", "margin": -1},
                   {"game_id": "y", "date": "2026-12-16", "side": "home", "margin": -1},
                   {"game_id": "g5", "date": "2026-12-18", "side": "away", "margin": None}], "H": []}
    assert st.ncaab_match(home_pick, _game(), dense, {}) is True
    assert st.ncaab_match(home_pick, None, dense, {}) is None


def test_backup_goalie_share():
    games = [G(game_id=f"g{i}", start_utc=f"2026-11-{i + 1:02d}", home_id="H", away_id=f"O{i}") for i in range(8)]
    starts = {(f"g{i}", "H"): "Starter" for i in range(7)}
    starts[("g7", "H")] = "Backup"
    import pandas as pd
    flags = st.backup_flags(pd.DataFrame([g.__dict__ for g in games]), starts)
    assert flags[("g7", "H")] is True
    assert flags[("g6", "H")] is False


# ------------------------------------------------------------------ Lab rows + isolation from live picks
def test_items_shape_and_missing_optional_fields():
    rows = [{"source": "locksai_flag", "date": "2026-12-18", "sport": "nba", "game": GAME, "market": "moneyline",
             "toward": "home", "line": None, "price": 150.0, "result": "W", "units": 1.5, "clv": None, "stake": None}]
    items = st.items(rows)
    assert [i["key"] for i in items] == list(st.LABELS)
    for i in items:
        assert i["status"] == "tracking only"
        assert "shadow-only" in i["rule"] and "30+ graded plays" in i["rule"]
        assert "results.json" not in i["evidence"] and ".py" not in i["evidence"]
        assert i["trial_rec"] is not None and i["control_rec"] is not None


def test_items_never_raise(monkeypatch):
    monkeypatch.setattr(st, "evaluate", lambda rows=None: (_ for _ in ()).throw(RuntimeError("boom")))
    items = st.items([])
    assert len(items) == len(st.LABELS) == 8 and all(i["status"] == "tracking only" for i in items)


def test_trials_feed_contains_shadow_rows_and_plain_evidence():
    from betting_model import trials
    t, _ = trials.build(dt.date(2026, 12, 22), write_state=False)
    keys = {i["key"]: i for i in t["items"]}
    for k in st.LABELS:
        assert k in keys and keys[k]["status"] == "tracking only"
    assert not any("results.json" in str(i.get("evidence", "")) for i in t["items"])


def test_live_pick_selection_and_sizing_unchanged():
    import inspect
    import best_bets
    from betting_model import pick_gates, sizing
    for mod in (pick_gates, sizing, best_bets):
        assert "shadow_trials" not in inspect.getsource(mod)
    assert "shadow" not in inspect.getsource(pick_gates)
