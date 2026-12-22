"""Odds API sweep timing (2026-12-22): PT windows, off-day sport skip, pre-tip reserve, pace-guarded daily cap.

No test here touches the network or the real data_cache: fake getters, temp budget/latest/status files."""
import datetime as dt
import json

import pytest

from betting_model import odds_api

PT = odds_api.PT
EVENT = {"id": "e1", "home_team": "Washington Wizards", "away_team": "Toronto Raptors",
         "commence_time": "2026-12-23T00:10:00Z",
         "bookmakers": [{"key": "pinnacle", "markets": [
             {"key": "spreads", "outcomes": [{"name": "Washington Wizards", "price": -105, "point": -1.0},
                                             {"name": "Toronto Raptors", "price": -107, "point": 1.0}]}]}]}


class Resp:
    def __init__(self, remaining):
        self.status_code, self._rem = 200, remaining
        self.headers = {"x-requests-remaining": str(remaining), "x-requests-used": str(500 - remaining),
                        "x-requests-last": "3"}

    def json(self):
        return [EVENT]


class Api:
    def __init__(self, remaining=476):
        self.calls, self.remaining = [], remaining

    def __call__(self, url, params=None, timeout=None):
        assert "the-odds-api.com" in url
        self.calls.append(url.split("/sports/")[1].split("/")[0])
        self.remaining -= 3
        return Resp(self.remaining)


def at(h, m=0, day=22):
    return dt.datetime(2026, 12, day, h, m, tzinfo=PT)


TUE, SAT = 22, 26   # Dec 22 2026 = Tuesday, Dec 26 = Saturday


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setattr(odds_api, "api_key", lambda: "k")
    monkeypatch.delenv("ODDS_API_FORCE", raising=False)
    budget = {"date": odds_api._today_pt(), "daily_used": 0, "daily_requests": 0, "sports": {}, "remaining": 476}
    (tmp_path / "b.json").write_text(json.dumps(budget))
    (tmp_path / "l.json").write_text(json.dumps({sp: {"fetched_at": "2026-12-22T09:29:44Z", "events": [
        odds_api.parse_event(EVENT)]} for sp in odds_api.SPORTS}))
    return {"budget_path": tmp_path / "b.json", "latest_path": tmp_path / "l.json",
            "status_path": tmp_path / "s.json", "db": tmp_path / "db.sqlite"}


def run(env, api, now, games, force=False, **kw):
    sched = lambda sp: (games.get(sp, 0), "test")
    return odds_api.refresh(now=now, getter=api, schedule=sched, force=force, **env, **kw)


def used(env):
    return json.loads(env["budget_path"].read_text())["daily_used"]


ALL = {"nba": 8, "ncaab": 40, "nhl": 10, "nfl": 0}      # Tuesday: no NFL
NFL_DAY = {"nba": 8, "ncaab": 40, "nhl": 10, "nfl": 14}


def test_windows():
    assert odds_api.window_of(at(0, 6)) is None
    assert odds_api.window_of(at(7, 59)) is None
    assert odds_api.window_of(at(8, 0)) == "morning"
    assert odds_api.window_of(at(8, 30)) == "morning"
    assert odds_api.window_of(at(9, 0)) == "morning"
    assert odds_api.window_of(at(11, 29)) == "morning"
    assert odds_api.window_of(at(11, 30)) is None
    assert odds_api.window_of(at(12, 30)) is None
    assert odds_api.window_of(at(15, 0)) == "pre_tip"
    assert odds_api.window_of(at(15, 30)) == "pre_tip"
    assert odds_api.window_of(at(17, 29)) == "pre_tip"
    assert odds_api.window_of(at(17, 30)) is None
    assert odds_api.window_of(at(20, 0)) is None
    # UTC input converts to PT
    assert odds_api.window_of(dt.datetime(2026, 12, 22, 16, 30, tzinfo=dt.timezone.utc)) == "morning"


def test_midnight_run_uses_cache_zero_credits(env):
    api = Api()
    out = run(env, api, at(0, 6), ALL)
    assert api.calls == [] and out["live"] == 0 and used(env) == 0
    assert out["sweep_plan"]["window"] == "outside"
    for sp in odds_api.SPORTS:
        assert out["sports"][sp]["source"] == "cache" and out["sports"][sp]["events"] == 1
        assert "outside sweep windows" in out["sports"][sp]["note"]
    st = json.loads(env["status_path"].read_text())
    assert st["sweep_plan"]["window"] == "outside" and st["remaining"] == 476


def test_evening_and_midday_checks_use_cache(env):
    api = Api()
    for t in (at(12, 30), at(20, 0), at(1, 29)):
        run(env, api, t, NFL_DAY)
    assert api.calls == [] and used(env) == 0


def test_tuesday_nfl_skipped_no_games_today(env):
    api = Api()
    out = run(env, api, at(15, 30, TUE), ALL)
    assert "americanfootball_nfl" not in api.calls
    assert sorted(api.calls) == ["basketball_nba", "basketball_ncaab", "icehockey_nhl"]
    assert out["sports"]["nfl"]["note"] == "skipped: no games today"
    assert out["sports"]["nfl"]["source"] == "cache" and out["sports"]["nfl"]["events"] == 1
    assert used(env) == 9 and out["live"] == 3
    st = json.loads(env["status_path"].read_text())
    assert st["sports"]["nfl"]["note"] == "skipped: no games today"


def test_saturday_nfl_skipped(env):
    api = Api()
    out = run(env, api, at(15, 30, SAT), ALL)
    assert "americanfootball_nfl" not in api.calls and out["sports"]["nfl"]["note"] == "skipped: no games today"


def test_morning_keeps_pretip_reserve_then_pretip_full_sweep(env):
    api = Api()
    # Tuesday morning: 3 active sports -> pre-tip reserve 9, cap 15 -> morning may spend 6 = NCAAB + NBA
    m = run(env, api, at(8, 30, TUE), ALL)
    assert api.calls == ["basketball_ncaab", "basketball_nba"], api.calls
    assert m["sweep_plan"]["pre_tip_reserve"] == 9 and m["sweep_plan"]["daily_cap"] == 15
    assert "morning reserve" in m["sports"]["nhl"]["note"]
    assert m["sports"]["nfl"]["note"] == "skipped: no games today"
    assert used(env) == 6
    # 9 AM morning card: NCAAB/NBA still fresh (TTL 60) -> no spend; NHL still held for pre-tip
    api.calls.clear()
    run(env, api, at(9, 0, TUE), ALL)
    assert api.calls == [] and used(env) == 6
    # 3:30 PM pre-tip: full sweep of the 3 active sports (TTL expired)
    b = json.loads(env["budget_path"].read_text())
    for sp in b["sports"].values():
        sp["fetched_epoch"] -= 7 * 3600
    env["budget_path"].write_text(json.dumps(b))
    api.calls.clear()
    p = run(env, api, at(15, 30, TUE), ALL)
    assert sorted(api.calls) == ["basketball_nba", "basketball_ncaab", "icehockey_nhl"]
    assert p["live"] == 3 and used(env) == 15


def test_nfl_day_morning_gets_one_sport(env):
    api = Api()
    m = run(env, api, at(8, 30), NFL_DAY)
    assert api.calls == ["basketball_ncaab"]          # reserve 12 of cap 15 -> 3 morning credits
    assert m["sweep_plan"]["pre_tip_reserve"] == 12


def test_force_override_outside_windows(env, monkeypatch):
    api = Api()
    out = run(env, api, at(0, 6), ALL, force=True)
    assert len(api.calls) == 3 and out["live"] == 3 and out["sweep_plan"]["forced"] is True
    assert out["sports"]["nfl"]["note"] == "skipped: no games today"   # force never buys an empty slate


def test_env_force_override(env, monkeypatch):
    monkeypatch.setenv("ODDS_API_FORCE", "1")
    api = Api()
    run(env, api, at(20, 0), NFL_DAY)
    assert len(api.calls) == 4


def test_force_still_respects_daily_cap_and_floor(env):
    b = json.loads(env["budget_path"].read_text())
    b["daily_used"] = 15
    env["budget_path"].write_text(json.dumps(b))
    api = Api()
    out = run(env, api, at(0, 6), NFL_DAY, force=True)
    assert api.calls == [] and all("daily cap" in v["note"] for v in out["sports"].values())
    b["daily_used"], b["remaining"] = 0, 42      # pace cap drops to 1 -> blocked before spending
    env["budget_path"].write_text(json.dumps(b))
    out = run(env, api, at(15, 30), NFL_DAY)
    assert api.calls == [] and all("daily cap" in v["note"] for v in out["sports"].values())
    ok, why = odds_api.can_spend({"daily_used": 0, "remaining": 42}, cap=15)
    assert not ok and "reserve floor" in why          # floor itself still enforced
    assert odds_api.can_spend({"daily_used": 0, "remaining": 43}, cap=15)[0]


def test_pace_guard_math():
    assert odds_api.days_left_in_month(at(9, 0, 22)) == 10
    assert odds_api.days_left_in_month(at(9, 0, 31)) == 1
    assert odds_api.daily_cap({"remaining": 476}, at(9, 0, 22)) == 15
    assert odds_api.daily_cap({"remaining": 500}, at(9, 0, 1)) == 15
    assert odds_api.daily_cap({"remaining": 100}, at(9, 0, 22)) == 6
    assert odds_api.daily_cap({"remaining": 60}, at(9, 0, 22)) == 2
    assert odds_api.daily_cap({"remaining": 40}, at(9, 0, 22)) == 0
    assert odds_api.daily_cap({}, at(9, 0, 22)) == 15
    # a whole month at the pace cap never drops below the 40-credit reserve, even if every day is a 4-sport day
    for start_day in (1,):
        rem = 500
        for d in range(start_day, 32):
            cap = odds_api.daily_cap({"remaining": rem}, at(9, 0, d))
            rem -= min(cap, 15) // 3 * 3
            assert rem >= 40


def test_low_remaining_lowers_daily_cap_in_refresh(env):
    b = json.loads(env["budget_path"].read_text())
    b["remaining"] = 60          # (60-40)=20 over 10 days -> cap 2 -> no 3-credit call
    env["budget_path"].write_text(json.dumps(b))
    api = Api(remaining=60)
    out = run(env, api, at(15, 30), NFL_DAY)
    assert api.calls == [] and out["sweep_plan"]["daily_cap"] == 2


def test_unknown_schedule_assumes_games(env):
    api = Api()
    out = odds_api.refresh(now=at(15, 30), getter=api, schedule=lambda sp: (None, "unknown"), **env)
    assert len(api.calls) == 4 and out["live"] == 4


def test_schedule_exception_assumes_games(env):
    def boom(sp):
        raise RuntimeError("espn down")
    api = Api()
    odds_api.refresh(now=at(15, 30), getter=api, schedule=boom, **env)
    assert len(api.calls) == 4


def test_games_left_today_espn_and_fallbacks(tmp_path):
    now = at(15, 30, TUE)

    def espn(url):
        if "football/nfl" in url:
            if "20261222" in url:
                return {"events": []}                   # Tuesday: no NFL
            return {"events": [{"date": "2026-12-25T01:15Z"}]}   # Thursday night
        if "20261222" in url:
            return {"events": [{"date": "2026-12-23T00:10Z"},      # 4:10 PM PT today, upcoming
                               {"date": "2026-12-22T18:00Z"}]}     # 10 AM PT today, already started
        return {"events": [{"date": "2026-12-24T00:10Z"}]}
    assert odds_api.games_left_today("nfl", now, latest_path=tmp_path / "none.json", espn_getter=espn) == (0, "espn")
    assert odds_api.games_left_today("nba", now, latest_path=tmp_path / "none.json", espn_getter=espn) == (1, "espn")

    def down(url):
        raise OSError("offline")
    # saved Odds API rows pulled today decide when ESPN is unavailable
    latest = tmp_path / "l.json"
    latest.write_text(json.dumps({
        "nfl": {"fetched_at": "2026-12-22T17:00:00Z", "events": [{"start": "2026-12-25T01:15:00Z"}]},
        "nba": {"fetched_at": "2026-12-22T17:00:00Z", "events": [{"start": "2026-12-23T00:10:00Z"}]}}))
    assert odds_api.games_left_today("nfl", now, latest_path=latest, espn_getter=down) == (0, "saved_odds_api_rows")
    assert odds_api.games_left_today("nba", now, latest_path=latest, espn_getter=down) == (1, "saved_odds_api_rows")
    # stale saved rows -> unknown
    assert odds_api.games_left_today("nhl", now, latest_path=latest, espn_getter=down) == (None, "unknown")
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"nba": {"fetched_at": "2026-12-20T17:00:00Z", "events": []}}))
    assert odds_api.games_left_today("nba", now, latest_path=old, espn_getter=down) == (None, "unknown")


def test_not_configured_is_noop(env, monkeypatch):
    monkeypatch.setattr(odds_api, "api_key", lambda: None)
    api = Api()
    out = run(env, api, at(15, 30), NFL_DAY)
    assert api.calls == [] and out["configured"] is False
