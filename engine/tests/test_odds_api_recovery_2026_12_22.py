"""Odds API 0-credits fallback and automatic quota recovery tests (2026-12-22).

All tests use isolated temp directories and mocked getters: ZERO live HTTP calls and ZERO edits to real data_cache.
"""
import datetime as dt
import json

import pytest

from betting_model import odds_api, odds_api_lines

PT = odds_api.PT
EVENT = {
    "id": "e1",
    "home_team": "Washington Wizards",
    "away_team": "Toronto Raptors",
    "commence_time": "2026-12-23T00:10:00Z",
    "bookmakers": [
        {
            "key": "pinnacle",
            "markets": [
                {
                    "key": "spreads",
                    "outcomes": [
                        {"name": "Washington Wizards", "price": -105, "point": -1.0},
                        {"name": "Toronto Raptors", "price": -107, "point": 1.0},
                    ],
                }
            ],
        }
    ],
}
ALL_GAMES = {"nba": 8, "ncaab": 40, "nhl": 10, "nfl": 0}


class FakeResp:
    def __init__(self, body, status_code=200, headers=None):
        self._body = body
        self.status_code = status_code
        self.headers = headers or {}

    def json(self):
        return self._body


class RecoveringApi:
    """Mock Odds API server that serves /v4/sports/ (0 cost) and /v4/sports/<sp>/odds/ (3 cost)."""

    def __init__(self, remaining=500, sports_has_headers=True, sports_status=200):
        self.remaining = remaining
        self.sports_has_headers = sports_has_headers
        self.sports_status = sports_status
        self.calls = []

    def __call__(self, url, params=None, timeout=None):
        self.calls.append((url, params or {}))
        if url.rstrip("/").endswith("/v4/sports"):
            hdrs = {}
            if self.sports_has_headers:
                hdrs = {"x-requests-remaining": str(self.remaining), "x-requests-used": str(max(0, 500 - self.remaining))}
            return FakeResp([{"key": "basketball_nba"}], status_code=self.sports_status, headers=hdrs)
        # odds endpoint
        if self.remaining <= 0:
            return FakeResp({"message": "Out of usage credits"}, status_code=401,
                            headers={"x-requests-remaining": "0", "x-requests-used": "500"})
        markets = (params or {}).get("markets", "h2h,spreads,totals")
        cost = len([m for m in markets.split(",") if m])
        self.remaining = max(0, self.remaining - cost)
        return FakeResp(
            [EVENT],
            status_code=200,
            headers={
                "x-requests-remaining": str(self.remaining),
                "x-requests-used": str(max(0, 500 - self.remaining)),
                "x-requests-last": str(cost),
            },
        )


def _setup_env(monkeypatch, tmp_path, remaining, last_fetch, with_cache=True, last_probe=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(odds_api, "api_key", lambda: "test-key")
    monkeypatch.delenv("ODDS_API_FORCE", raising=False)
    b = {
        "date": "2026-12-22",
        "daily_used": 0,
        "daily_requests": 0,
        "sports": {},
        "remaining": remaining,
        "used": max(0, 500 - remaining),
        "last_fetch": last_fetch,
    }
    if last_probe:
        b["last_probe"] = last_probe
    bp = tmp_path / "b.json"
    lp = tmp_path / "l.json"
    sp = tmp_path / "s.json"
    db = tmp_path / "db.sqlite"
    bp.write_text(json.dumps(b))
    if with_cache:
        lp.write_text(json.dumps({
            k: {"fetched_at": last_fetch, "events": [odds_api.parse_event(EVENT)]}
            for k in odds_api.SPORTS
        }))
    else:
        lp.write_text("{}")
    return {"budget_path": bp, "latest_path": lp, "status_path": sp, "db": db}


def test_zero_credits_fallback_with_cache_and_empty_cache(monkeypatch, tmp_path):
    now = dt.datetime(2026, 12, 22, 15, 30, tzinfo=PT)
    # 1. With cached rows, remaining == 0 (same day -> no probe, smooth cache fallback)
    env_cached = _setup_env(monkeypatch, tmp_path / "cached", remaining=0, last_fetch="2026-12-22T16:30:00Z", with_cache=True)
    api = RecoveringApi(remaining=0)
    out = odds_api.refresh(now=now, getter=api, schedule=lambda sp: (ALL_GAMES[sp], "test"), **env_cached)
    assert api.calls == []
    assert out["live"] == 0
    assert out["sports"]["nba"]["source"] == "cache" and out["sports"]["nba"]["events"] == 1
    assert out["sports"]["nfl"]["note"] == "skipped: no games today"

    # 2. With EMPTY cache, remaining == 0 (never crashes, returns source='none', events=0)
    env_empty = _setup_env(monkeypatch, tmp_path / "empty", remaining=0, last_fetch="2026-12-22T16:30:00Z", with_cache=False)
    api2 = RecoveringApi(remaining=0)
    out2 = odds_api.refresh(now=now, getter=api2, schedule=lambda sp: (ALL_GAMES[sp], "test"), **env_empty)
    assert api2.calls == []
    assert out2["live"] == 0
    for sp in ("nba", "ncaab", "nhl"):
        assert out2["sports"][sp]["source"] == "none" and out2["sports"][sp]["events"] == 0

    # 3. With remaining == 38 (below RESERVE_FLOOR=40)
    env_floor = _setup_env(monkeypatch, tmp_path / "floor", remaining=38, last_fetch="2026-12-22T16:30:00Z", with_cache=False)
    api3 = RecoveringApi(remaining=38)
    out3 = odds_api.refresh(now=now, getter=api3, schedule=lambda sp: (ALL_GAMES[sp], "test"), **env_floor)
    assert api3.calls == [] and out3["live"] == 0

    # 4. Downstream enrichment (odds_api_lines) handles empty latest_quotes cleanly
    monkeypatch.setattr(odds_api, "LATEST", env_empty["latest_path"])
    assert odds_api.latest_quotes("nba") == []
    assert odds_api_lines.load_latest(db=env_empty["db"]) == {}
    enriched, stats = odds_api_lines.enrich_copy({"games": []}, db=env_empty["db"])
    assert enriched == {"games": []}


def test_auto_recovery_on_new_calendar_month(monkeypatch, tmp_path):
    # Stuck at remaining=0 on Dec 28 -> Jan 1 8:30 AM PT automatically probes (0-cost /v4/sports) and resumes!
    env = _setup_env(monkeypatch, tmp_path, remaining=0, last_fetch="2026-12-28T23:30:00Z", with_cache=True)
    api = RecoveringApi(remaining=500, sports_has_headers=True)
    jan1_pretip = dt.datetime(2027, 1, 1, 15, 30, tzinfo=PT)
    out = odds_api.refresh(now=jan1_pretip, getter=api, schedule=lambda sp: (ALL_GAMES[sp], "test"), **env)
    assert out["sweep_plan"]["recovery_probe"]["probed"] is True
    assert out["sweep_plan"]["recovery_probe"]["recovered"] is True
    assert out["sweep_plan"]["daily_cap"] == 15
    assert out["live"] == 3  # ncaab, nba, nhl swept immediately in the same run!
    assert out["remaining"] == 491
    assert api.calls[0][0].rstrip("/").endswith("/v4/sports")
    b = json.loads(env["budget_path"].read_text())
    assert b["remaining"] == 491 and "last_recovery" in b


def test_auto_recovery_on_mid_month_topup_after_24h(monkeypatch, tmp_path):
    # Stuck at remaining=38 on Dec 22 -> Dec 24 (48h later) user upgraded to 20,000 credits
    env = _setup_env(monkeypatch, tmp_path, remaining=38, last_fetch="2026-12-22T16:30:00Z", with_cache=True)
    api = RecoveringApi(remaining=20000, sports_has_headers=True)
    dec24 = dt.datetime(2026, 12, 24, 15, 30, tzinfo=PT)
    out = odds_api.refresh(now=dec24, getter=api, schedule=lambda sp: (ALL_GAMES[sp], "test"), **env)
    assert out["sweep_plan"]["recovery_probe"]["recovered"] is True
    assert out["live"] == 3
    assert out["remaining"] == 19991


def test_probe_when_still_out_of_credits_respects_24h_cooldown(monkeypatch, tmp_path):
    env = _setup_env(monkeypatch, tmp_path, remaining=0, last_fetch="2026-12-22T16:30:00Z", with_cache=False)
    api = RecoveringApi(remaining=0, sports_has_headers=True)
    # 25h later: runs 1 free probe, sees still 0, makes NO odds calls
    t1 = dt.datetime(2026, 12, 23, 15, 30, tzinfo=PT)
    out1 = odds_api.refresh(now=t1, getter=api, schedule=lambda sp: (ALL_GAMES[sp], "test"), **env)
    assert len(api.calls) == 1 and api.calls[0][0].rstrip("/").endswith("/v4/sports")
    assert out1["sweep_plan"]["recovery_probe"]["recovered"] is False
    assert out1["live"] == 0 and out1["remaining"] == 0

    # 2h later: cooldown active -> 0 calls
    t2 = dt.datetime(2026, 12, 23, 17, 0, tzinfo=PT)
    out2 = odds_api.refresh(now=t2, getter=api, schedule=lambda sp: (ALL_GAMES[sp], "test"), **env)
    assert len(api.calls) == 1
    assert "recovery_probe" not in out2["sweep_plan"]


def test_probe_fallback_when_sports_omits_quota_headers(monkeypatch, tmp_path):
    # /v4/sports returns 200 without x-requests-remaining -> falls back to 1-market h2h/pinnacle probe
    env = _setup_env(monkeypatch, tmp_path, remaining=0, last_fetch="2026-12-28T23:30:00Z", with_cache=False)
    api = RecoveringApi(remaining=500, sports_has_headers=False)
    jan1 = dt.datetime(2027, 1, 1, 15, 30, tzinfo=PT)
    out = odds_api.refresh(now=jan1, getter=api, schedule=lambda sp: (ALL_GAMES[sp], "test"), **env)
    assert out["sweep_plan"]["recovery_probe"]["recovered"] is True
    assert out["live"] == 3
    # 1 free /v4/sports + 1 minimal h2h probe (1 credit) + 3 sport sweeps (9 credits) = 10 credits -> 490 left
    assert out["remaining"] == 490


def test_direct_fetch_sport_recovers_after_cooldown(monkeypatch, tmp_path):
    env = _setup_env(monkeypatch, tmp_path, remaining=0, last_fetch="2026-11-20T16:30:00Z", with_cache=False)
    api = RecoveringApi(remaining=500, sports_has_headers=True)
    res = odds_api.fetch_sport("nba", budget_path=env["budget_path"], latest_path=env["latest_path"], getter=api)
    assert res["source"] == "live" and len(res["events"]) == 1
    b = json.loads(env["budget_path"].read_text())
    assert b["remaining"] == 497


def test_health_row_clean_at_zero_credits_and_empty_cache(monkeypatch, tmp_path):
    from betting_model import health
    env = _setup_env(monkeypatch, tmp_path, remaining=0, last_fetch="2026-12-22T16:30:00Z", with_cache=False)
    monkeypatch.setattr(odds_api, "BUDGET", env["budget_path"])
    monkeypatch.setattr(odds_api, "LATEST", env["latest_path"])
    monkeypatch.setattr(odds_api, "status", lambda: {"sports": {}, "remaining": 0, "last_fetch": "2026-12-22T16:30:00Z"})
    rows = health._paid_source_rows()
    oa = [r for r in rows if r["name"] == health.ODDS_API_NAME]
    assert len(oa) == 1
    assert "0 of 500" in oa[0]["note"]
