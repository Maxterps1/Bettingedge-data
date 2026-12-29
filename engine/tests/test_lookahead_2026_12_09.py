"""Week-ahead tracking (2026-12-09): games beyond today+tomorrow and upcoming UFC cards are snapshotted, tracked against
their opener / first-seen line and projected, but kept out of games.json / moves.json / public.json / picks. They go to
lookahead.json. Alerts for them fire only on moves seen AFTER the first snapshot; thresholds are the existing ones."""
import datetime as dt
import json
from pathlib import Path

import pandas as pd
import pytest

import monitor
from betting_model import feed, linehistory, lookahead as la
from betting_model.config import LOOKAHEAD_DAYS, MOVE_THRESHOLDS, UFC_LOOKAHEAD_DAYS

TODAY = dt.date(2026, 12, 9)


def _utc(days, hour=18):
    d = dt.datetime(2026, 12, 9, hour, 0, tzinfo=dt.timezone.utc) + dt.timedelta(days=days)
    return d.strftime("%Y-%m-%dT%H:%M:%S.000Z")


def _snap(an_id, sport, days, **kw):
    s = {"an_id": an_id, "sport": sport, "start_utc": _utc(days), "status": "scheduled", "home": f"Home{an_id}", "away": f"Away{an_id}",
         "home_abbr": "H", "away_abbr": "A", "books": {}, "n_books": 5, "spread_home": -3.0, "open_spread_home": -3.0,
         "total": 44.5, "open_total": 44.5, "p_home": 0.60, "open_p_home": 0.60}
    s.update(kw)
    return s


# ------------------------------------------------------------------ horizons and config
def test_horizons_and_existing_thresholds_untouched():
    assert LOOKAHEAD_DAYS == {"nfl": 7, "ncaaf": 21, "nba": 5, "nhl": 4, "ncaab": 5}
    assert UFC_LOOKAHEAD_DAYS == 28
    assert MOVE_THRESHOLDS["nfl"] == {"spread": 2.0, "total": 3.0, "ml_rel": 0.15}
    assert MOVE_THRESHOLDS["nhl"] == {"spread": 1.0, "total": 0.5, "ml_rel": 0.15}


def test_football_snapshots_one_payload_filtered_by_horizon(monkeypatch):
    calls = []
    games = []
    for i, days in enumerate((0, 1, 2, 4, 6, 7, 20, 21, 30)):
        games.append({"id": 100 + i, "start_time": _utc(days), "status": "scheduled", "home_team_id": 1, "away_team_id": 2,
                      "teams": [{"id": 1, "full_name": f"H{i}", "abbr": "H"}, {"id": 2, "full_name": f"A{i}", "abbr": "A"}],
                      "markets": {}, "league": {"name": "ncaaf"}})
    import betting_model.actionnetwork as an
    monkeypatch.setattr(an, "_fetch_day", lambda sport, d, today: calls.append((sport, d)) or {"games": games})
    out = la.lookahead_snapshots("ncaaf", TODAY)
    assert sorted(s["days_ahead"] for s in out) == [2, 4, 6, 7, 20]        # today+tomorrow are the normal path; 21+ is past the horizon
    assert all(s["lookahead"] and s["sport"] == "ncaaf" for s in out)
    assert calls == [("ncaaf", TODAY)]                                       # one cached payload, no extra requests per date
    assert sorted(s["days_ahead"] for s in la.lookahead_snapshots("nfl", TODAY)) == [2, 4, 6]   # NFL horizon is 7 dates (days 0-6)


def test_non_football_snapshots_one_request_per_extra_date(monkeypatch):
    import betting_model.markets as mk
    asked = []
    monkeypatch.setattr(mk, "day_snapshots", lambda sport, d, today: asked.append(d) or [_snap(len(asked), sport, (d - TODAY).days)])
    out = la.lookahead_snapshots("ncaab", TODAY)
    assert [(d - TODAY).days for d in asked] == [2, 3, 4]
    assert len(out) == 3 and all(s["lookahead"] for s in out)
    asked.clear()
    assert [(d - TODAY).days for d in asked] == [] and la.lookahead_snapshots("nhl", TODAY) and [(d - TODAY).days for d in asked] == [2, 3]
    assert la.lookahead_snapshots("nba", TODAY, base_days=5) == []           # nothing beyond the horizon


def test_has_lines():
    assert not la.has_lines({"an_id": 1})
    assert la.has_lines({"spread_home": -2.0})
    assert la.has_lines({"open_total": 40.5})


# ------------------------------------------------------------------ UFC
def test_ufc_move_uses_the_15_percent_relative_rule():
    assert la.detect_ufc(0.60, 0.60 * 1.14 if False else 0.68) is None            # +13% relative: no
    mv = la.detect_ufc(0.50, 0.60)                                                  # +20% relative toward A
    assert mv["toward"] == "home" and mv["market"] == "moneyline" and mv["change"] == pytest.approx(0.2)
    mv = la.detect_ufc(0.60, 0.50)                                                  # B went 40% -> 50%: +25% toward B
    assert mv["toward"] == "away" and mv["change"] == pytest.approx(0.25)
    assert la.detect_ufc(None, 0.5) is None and la.detect_ufc(0.5, 0) is None


def test_ufc_rows_have_model_view_or_say_none():
    s = {"sport": "ufc", "home": "A Fighter", "away": "B Fighter", "start_utc": _utc(3), "event": "UFC 999", "p_home": 0.55,
         "open_p_home": 0.50, "ml_home": -120, "ml_away": 100, "open_ml_home": 100, "open_ml_away": -120, "n_books": 5,
         "days_ahead": 3, "p_model_a": 0.65}
    r = la.ufc_row(s, [])
    assert list(r) == la.UFC_KEYS and r["lookahead"] == "yes" and "locksAI A Fighter 65%" in r["model_view"]
    s["p_model_a"] = None
    assert "no locksAI rating" in la.ufc_row(s, [])["model_view"]


# ------------------------------------------------------------------ feed validation
def _doc(**over):
    base = {"updated_at": "2026-12-09T10:00:00Z", "note": "n", "horizon_days": {"NFL": "7"}, "games_by_sport": {"NFL": "1"},
            "games": [], "moves": [], "opening_value": [], "ufc": [], "ufc_moves": []}
    base.update(over)
    return base


def test_validate_lookahead_ok_and_rejects_bad_rows():
    s = _snap(1, "nfl", 4)
    row = la.game_row(s, {"proj_margin": 1.0, "proj_total": 40.0, "p_home_win": 0.5}, None, [])
    assert list(row)[:len(la.GAME_KEYS)] == la.GAME_KEYS and row["lookahead"] == "yes"   # optional trailing notes allowed (Dec 14 2026)
    assert list(row)[len(la.GAME_KEYS):] in ([], la.NOTE_KEYS)
    assert feed.validate_extra("lookahead", _doc(games=[row])) == []
    bad = dict(row, lookahead="no")
    assert feed.validate_extra("lookahead", _doc(games=[bad]))
    assert feed.validate_extra("lookahead", _doc(games=[{"sport": "NFL"}]))
    assert feed.validate_extra("lookahead", {"updated_at": "x"})
    assert feed.validate_extra("lookahead", _doc(note="<b>x</b>"))


def test_game_row_hides_implausible_football_total_and_marks_missing_model():
    s = _snap(1, "ncaaf", 5, total=37.5)
    row = la.game_row(s, {"proj_margin": 1.0, "proj_total": 55.0, "p_home_win": 0.5}, None, [])
    assert row["locksai_total"] == "not shown"
    row = la.game_row(s, None, None, [])
    assert row["locksai_margin"] == row["locksai_total"] == row["locksai_win_prob_home"] == "not available"
    assert row["opener_source"] == "Action Network opener"
    row = la.game_row(_snap(2, "nba", 2, open_spread_home=None, open_total=None, open_p_home=None), None, None, [])
    assert row["opener_source"] == "first line we saw"


# ------------------------------------------------------------------ monitor integration
class _Args:
    def __init__(self, tmp, lookahead=True):
        self.sports, self.days, self.out, self.lookahead, self.no_feed = "nba,nfl", 2, str(tmp), lookahead, True


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(linehistory, "DB", tmp_path / "lines.sqlite")
    monkeypatch.setattr(monitor, "STATE", tmp_path / "sent_state.json")
    monkeypatch.setattr(monitor, "ALERTS", tmp_path)
    from betting_model import first_half_leans
    # Keep live first-half games out of these isolated monitor tests.
    monkeypatch.setattr(first_half_leans, "_games", lambda d, today: [])
    tracked = []
    monkeypatch.setattr(monitor.tracking, "add", lambda row: tracked.append(row))
    monkeypatch.setattr(monitor, "load_projections", lambda dates: pd.DataFrame())
    monkeypatch.setattr(monitor, "load_injury_tilts", lambda dates: [])
    monkeypatch.setattr(la, "load_lookahead_projections", lambda today: [
        {"sport": "nfl", "home_name": "Home7", "away_name": "Away7", "proj_margin": 3.0, "proj_total": 36.0, "p_home_win": 0.6}])
    monkeypatch.setattr(la, "load_ufc_fights", lambda today: [])
    monkeypatch.setattr(monitor, "day_snapshots", lambda sport, d, today: [])
    state = {"la_snaps": [], "ufc": []}
    monkeypatch.setattr(la, "lookahead_snapshots", lambda sport, today, base_days=2: [s for s in state["la_snaps"] if s["sport"] == sport])
    monkeypatch.setattr(la, "ufc_snapshots", lambda today, fights: state["ufc"])
    return state, tracked, tmp_path


def _ids(items):
    return [a["id"] for a in items]


def test_lookahead_game_first_sight_baseline_then_new_move_alerts(env):
    state, tracked, tmp = env
    g = _snap(7, "nfl", 4, total=39.5, open_total=43.5, lookahead=True, days_ahead=4)       # already moved 4 before we looked
    state["la_snaps"] = [g]
    moves_doc, public_doc, snaps, _ = monitor.run(_Args(tmp))
    assert monitor.LOOKAHEAD_DOC is not None
    # first sight: listed for information, no alert, no tracking row, nothing in the site feeds
    alerts = json.loads((tmp / "new_alerts.json").read_text())["alerts"]
    assert alerts == [] and tracked == []
    assert moves_doc["moves"] == [] and moves_doc["opening_value"] == [] and public_doc["games"] == [] and snaps == []
    doc = monitor.LOOKAHEAD_DOC
    assert feed.validate_extra("lookahead", doc) == []
    assert [m["market"] for m in doc["moves"]] == ["total"] and doc["moves"][0]["days_ahead"] == "4"
    assert "locksAI total 36.0" in doc["moves"][0]["model_view"]
    row = doc["games"][0]
    assert row["lookahead"] == "yes" and row["open_total"] == "43.5" and row["market_total"] == "39.5" and row["locksai_total"] == "36.0"
    assert "total 43.5 to 39.5" in row["moved"]
    # earlier snapshot exists -> a later bigger move (ratio 2) is a new alert and is tracked
    linehistory.store("2026-12-01T00:00:00Z", [dict(g, total=43.5)])
    g2 = dict(g, total=37.5)
    state["la_snaps"] = [g2]
    monitor.run(_Args(tmp))
    alerts = json.loads((tmp / "new_alerts.json").read_text())["alerts"]
    assert len(alerts) == 1 and "week-ahead game" in alerts[0]["text"] and "total moved 43.5 to 37.5" in alerts[0]["text"]
    assert [t["source"] for t in tracked] == ["big_move"]
    # the same move does not alert twice
    monitor.run(_Args(tmp))
    assert json.loads((tmp / "new_alerts.json").read_text())["alerts"] == []


def test_lookahead_state_entries_live_25_days_and_normal_ones_4(env):
    state, tracked, tmp = env
    state["la_snaps"] = [_snap(7, "nfl", 4, total=37.5, open_total=43.5, lookahead=True, days_ahead=4)]
    monitor.run(_Args(tmp))
    st = json.loads((tmp / "sent_state.json").read_text())
    assert st and all(v.get("la") for v in st.values())
    old = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
    st["999|move|total|over|1"] = {"first": "x", "ts": old}
    st["998|move|total|over|1"] = {"first": "x", "ts": old, "la": True}
    (tmp / "sent_state.json").write_text(json.dumps(st))
    monitor.run(_Args(tmp))
    st = json.loads((tmp / "sent_state.json").read_text())
    assert "999|move|total|over|1" not in st and "998|move|total|over|1" in st


def test_lookahead_opening_value_is_listed_but_never_alerts_or_tracks(env, monkeypatch):
    state, tracked, tmp = env
    monkeypatch.setattr(la, "load_lookahead_projections", lambda today: [
        {"sport": "nfl", "home_name": "Home7", "away_name": "Away7", "proj_margin": 8.0, "proj_total": 40.0, "p_home_win": 0.75}])
    g = _snap(7, "nfl", 4, spread_home=-3.0, open_spread_home=-3.0, lookahead=True, days_ahead=4,
              spread_odds_home=-110, spread_odds_away=-110)
    state["la_snaps"] = [g]
    linehistory.store("2026-12-01T00:00:00Z", [g])
    monitor.run(_Args(tmp))
    assert json.loads((tmp / "new_alerts.json").read_text())["alerts"] == [] and tracked == []
    ov = monitor.LOOKAHEAD_DOC["opening_value"]
    assert ov and "Football opening gaps have not been backtested" in ov[0]["note"]


def test_normal_today_tomorrow_game_unchanged(env, monkeypatch):
    state, tracked, tmp = env
    g = _snap(5, "nba", 0, total=224.5, open_total=218.5, spread_home=-2.0, open_spread_home=-2.0)
    monkeypatch.setattr(monitor, "day_snapshots", lambda sport, d, today: [g] if (sport == "nba" and d == dt.datetime.now(monitor.TZ).date()) else [])
    moves_doc, public_doc, snaps, _ = monitor.run(_Args(tmp))
    alerts = json.loads((tmp / "new_alerts.json").read_text())["alerts"]
    assert len(alerts) == 1 and "week-ahead" not in alerts[0]["text"]          # alerts at first sight exactly as before
    assert snaps and not snaps[0].get("lookahead")
    st = json.loads((tmp / "sent_state.json").read_text())
    assert not any(v.get("la") for v in st.values())


def test_no_lookahead_flag_skips_everything(env):
    state, tracked, tmp = env
    state["la_snaps"] = [_snap(7, "nfl", 4, total=37.5, open_total=43.5, lookahead=True, days_ahead=4)]
    monitor.run(_Args(tmp, lookahead=False))
    assert json.loads((tmp / "sent_state.json").read_text()) == {}


def test_ufc_move_baseline_then_alert_and_never_tracked(env):
    state, tracked, tmp = env
    u = {"sport": "ufc", "an_id": 9001, "start_utc": _utc(3), "status": "scheduled", "home": "Fighter A", "away": "Fighter B",
         "books": {}, "n_books": 5, "p_home": 0.60, "open_p_home": 0.50, "ml_home": -150, "ml_away": 125, "lookahead": True,
         "event": "UFC 999", "p_model_a": 0.70, "days_ahead": 3}
    state["ufc"] = [u]
    monitor.run(_Args(tmp))
    assert json.loads((tmp / "new_alerts.json").read_text())["alerts"] == []         # moved before we looked: baseline
    assert [m["market"] for m in monitor.LOOKAHEAD_DOC["ufc_moves"]] == ["moneyline"]
    assert "locksAI Fighter A 70%" in monitor.LOOKAHEAD_DOC["ufc_moves"][0]["model_view"]
    assert "moneyline" in monitor.LOOKAHEAD_DOC["ufc"][0]["moved"]
    linehistory.store("2026-12-01T00:00:00Z", [dict(u, p_home=0.50)])
    state["ufc"] = [dict(u, p_home=0.70)]                                              # 0.5 -> 0.7: ratio 2.67 -> new key
    monitor.run(_Args(tmp))
    alerts = json.loads((tmp / "new_alerts.json").read_text())["alerts"]
    assert len(alerts) == 1 and alerts[0]["sport"] == "UFC" and "week-ahead fight" in alerts[0]["text"]
    assert tracked == []                                                                # UFC has its own paper tracking


# ------------------------------------------------------------------ export_slate_games helpers
def test_football_week_and_lookahead_filter_one_frame(monkeypatch):
    import export_slate_games as ex

    def no_network(*a, **k):
        raise RuntimeError("offline in tests")
    monkeypatch.setattr(ex, "load_sport", no_network)     # NBA / NHL / NCAAB loads fail soft: only the football frame is used
    rows = []
    for i, (sport, days) in enumerate([("nfl", 0), ("nfl", 1), ("nfl", 3), ("nfl", 6), ("ncaaf", 5), ("ncaaf", 9), ("ncaaf", 20)]):
        rows.append({"sport": sport, "game_id": str(i), "start_utc": _utc(days)})
    frame = pd.DataFrame(rows)
    fw = ex.football_week("2026-12-09", frame)
    assert sorted(fw.game_id) == ["0", "1", "2", "3", "4"]                  # site football week: 7 Pacific dates, unchanged
    la_g = ex.lookahead_games("2026-12-09", frame)
    la_football = la_g[la_g.sport.isin(["nfl", "ncaaf"])]
    assert sorted(la_football.game_id) == ["2", "3", "4", "5", "6"]         # beyond tomorrow, through the football horizon


def test_week_ahead_projections_use_the_real_today_for_weather(monkeypatch):
    import betting_model.football as fb
    seen = {}
    monkeypatch.setattr(fb, "espn_injuries", lambda sport: {})
    monkeypatch.setattr(fb, "football_factors", lambda sport, games, today, live_qb=None: seen.setdefault("today", today) and pd.DataFrame({"game_id": []}))
    comp = pd.DataFrame({"game_id": ["1"], "home_name": ["H"], "away_name": ["A"], "home_id": ["1"], "away_id": ["2"], "adj_home": [0.0], "adj_notes": [""]})
    try:
        fb.apply_live("ncaaf", pd.DataFrame(), comp, "2026-12-25", {}, weather_date="2026-12-09")
    except Exception:
        pass
    assert seen["today"] == dt.date(2026, 12, 9)


def test_feeds_registered_for_push_guard_and_manifest():
    root = Path(__file__).resolve().parent.parent
    assert "lookahead.json" in (root / "ci" / "box_push.sh").read_text()
    assert "lookahead.json" in (root / "ci" / "actions_commit.sh").read_text()
    assert "lookahead" in (root / "ci" / "guard_feeds.py").read_text()
    assert "lookahead.json" in (root / "manifest.py").read_text()
