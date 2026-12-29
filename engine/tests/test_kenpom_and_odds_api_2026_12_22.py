"""KenPom ratings + The Odds API integration (2026-12-22)."""
import json
import sqlite3

import pandas as pd
import pytest

from betting_model import kenpom, ncaab_backup, odds_api

KP_HTML = """<table id='ratings-table'><thead><tr><th>Rk</th></tr></thead><tbody>
<tr class='thead2'><th>Rk</th><th>Team</th></tr>
<tr><td class="hard_left">1</td><td class="next_left"><a href="team.php?team=Illinois">Illinois</a></td><td class='conf'><a href="conf.php?c=B10">B10</a></td><td class="wl">11-1</td><td>+38.39</td><td class="td-left divide">133.4</td><td class="td-right"><span class="seed">1</span></td><td class="td-left">95.0</td><td class="td-right"><span class="seed">19</span></td><td class="td-left divide">75.8</td><td class="td-right"><span class="seed">4</span></td><td class="td-left divide">+.000</td><td class="td-right"><span class="seed">188</span></td><td class="td-left divide">+6.35</td><td class="td-right"><span class="seed">40</span></td></tr>
<tr><td class="hard_left">2</td><td class="next_left"><a href="team.php?team=Houston">Houston</a></td><td class='conf'><a href="conf.php?c=B12">B12</a></td><td class="wl">12-1</td><td>+34.46</td><td class="td-left divide">124.5</td><td class="td-right"><span class="seed">4</span></td><td class="td-left">90.0</td><td class="td-right"><span class="seed">3</span></td><td class="td-left divide">65.9</td><td class="td-right"><span class="seed">300</span></td><td class="td-left divide">+.044</td><td class="td-right"><span class="seed">110</span></td><td class="td-left divide">+9.43</td><td class="td-right"><span class="seed">27</span></td></tr>
</tbody></table>"""


def test_kenpom_parse_ratings_table():
    t = kenpom.parse_ratings(KP_HTML)
    assert set(t) == {"Illinois", "Houston"}
    il = t["Illinois"]
    assert il["rank"] == 1 and il["conf"] == "B10" and il["wins"] == 11 and il["losses"] == 1
    assert il["adj_em"] == 38.39 and il["adj_o"] == 133.4 and il["adj_d"] == 95.0 and il["adj_t"] == 75.8
    assert il["luck"] == 0.0 and il["sos"] == 6.35
    assert kenpom.parse_ratings("<html>no table</html>") == {}


def test_kenpom_margin_projection():
    h = {"adj_o": 120.0, "adj_d": 95.0, "adj_t": 70.0}
    a = {"adj_o": 110.0, "adj_d": 100.0, "adj_t": 70.0}
    lg = {"adj_o": 108.0}
    # eh = 120 + 100 - 108 = 112; ea = 110 + 95 - 108 = 97; 70 * 15 / 100 = 10.5; + 3.2 HCA
    assert kenpom.project_margin(h, a, lg) == pytest.approx(13.7)
    assert kenpom.project_margin(h, a, lg, neutral=True) == pytest.approx(10.5)
    assert kenpom.project_margin(a, h, lg, neutral=True) == pytest.approx(-10.5)


def _games():
    return pd.DataFrame([
        {"game_id": "1", "home_id": "10", "away_id": "20", "home": "Duke", "away": "UNC",
         "home_name": "Duke Blue Devils", "away_name": "North Carolina Tar Heels", "neutral": False,
         "trank_margin_home": 6.0},
        {"game_id": "2", "home_id": "99", "away_id": "98", "home": "UnknownA", "away": "UnknownB",
         "home_name": "UnknownA", "away_name": "UnknownB", "neutral": False, "trank_margin_home": 4.0},
    ])


BPI = {"10": 15.0, "20": 10.0}
HM = {"teams": {"duke": {"oe": 120.0, "de": 95.0, "u": 70.0}, "unc": {"oe": 112.0, "de": 98.0, "u": 70.0}},
      "lg_e": 108.0, "lg_u": 67.5, "ha": 3.5}
KP = {"Duke": {"adj_o": 125.0, "adj_d": 92.0, "adj_t": 68.0},
      "Houston": {"adj_o": 124.0, "adj_d": 90.0, "adj_t": 66.0},
      "North Carolina": {"adj_o": 112.0, "adj_d": 98.0, "adj_t": 70.0}}


def test_blend_without_kenpom_keeps_three_source_weights():
    res = ncaab_backup.three_source_margins(_games(), bpi=BPI, hm=HM, kenpom={})
    mb = (15.0 - 10.0) * 67.5 / 70.0 + 3.0
    mh = 70.0 * ((120.0 + 98.0 - 108.0) - (112.0 + 95.0 - 108.0)) / 100 + 3.5
    assert res.iloc[0]["blend_sources"] == "BartTorvik + ESPN BPI + Haslametrics"
    assert res.iloc[0]["blend_margin_home"] == pytest.approx(round(0.5 * 6.0 + 0.25 * mb + 0.25 * mh, 3))
    assert res.iloc[1]["blend_delta"] == 0.0


def test_blend_with_kenpom_uses_four_source_weights_and_normalizes():
    res = ncaab_backup.three_source_margins(_games(), bpi=BPI, hm=HM, kenpom=KP)
    mb = (15.0 - 10.0) * 67.5 / 70.0 + 3.0
    mh = 70.0 * ((120.0 + 98.0 - 108.0) - (112.0 + 95.0 - 108.0)) / 100 + 3.5
    lg = kenpom.league_averages(KP)
    mk = kenpom.project_margin(KP["Duke"], KP["North Carolina"], lg, False, ncaab_backup.KP_HCA)
    want = (0.35 * mk + 0.35 * 6.0 + 0.15 * mb + 0.15 * mh) / 1.0
    assert res.iloc[0]["blend_sources"] == "KenPom + BartTorvik + ESPN BPI + Haslametrics"
    assert res.iloc[0]["blend_margin_home"] == pytest.approx(round(want, 3), abs=1e-3)
    # row 1: no source covers UnknownA/B -> NaN blend, delta 0
    assert res.iloc[1]["blend_delta"] == 0.0


def test_blend_kenpom_partial_sources_normalized():
    g = _games().iloc[:1]
    res = ncaab_backup.three_source_margins(g, bpi={}, hm={}, kenpom=KP)
    lg = kenpom.league_averages(KP)
    mk = kenpom.project_margin(KP["Duke"], KP["North Carolina"], lg, False, ncaab_backup.KP_HCA)
    assert res.iloc[0]["blend_sources"] == "KenPom + BartTorvik"
    assert res.iloc[0]["blend_margin_home"] == pytest.approx(round((0.35 * mk + 0.35 * 6.0) / 0.7, 3), abs=1e-3)


def test_kenpom_alias_matching():
    K = ncaab_backup.kenpom_index({"Connecticut": {"adj_o": 1}, "Miami FL": {"adj_o": 2}, "Ole Miss".replace("Ole Miss", "Mississippi"): {"adj_o": 3}})
    assert ncaab_backup._kp_team(K, ["UConn", "UConn Huskies"]) == {"adj_o": 1}
    assert ncaab_backup._kp_team(K, ["Miami", "Miami Hurricanes"]) == {"adj_o": 2}
    assert ncaab_backup._kp_team(K, ["Nowhere State"]) is None


def test_kenpom_missing_credentials_falls_back(monkeypatch, tmp_path):
    monkeypatch.setattr(kenpom, "RATINGS", tmp_path / "r.json")
    monkeypatch.setattr(kenpom, "STATUS", tmp_path / "s.json")
    monkeypatch.setattr(kenpom, "credentials", lambda: (None, None))
    monkeypatch.delenv("KENPOM_PUBLIC_OK", raising=False)
    monkeypatch.setattr(kenpom, "fetch_live", lambda: (_ for _ in ()).throw(AssertionError("no network")))
    assert kenpom.load_ratings() == {}
    assert kenpom.status()["state"] == "not_configured"
    # stale saved copy is returned when the live fetch fails
    (tmp_path / "r.json").write_text(json.dumps({"updated_at_epoch": 0, "teams": {"Duke": {"adj_em": 30.0}}}))
    monkeypatch.setattr(kenpom, "fetch_live", lambda: ({}, {"error": "HTTP 403", "logged_in": False}))
    assert kenpom.load_ratings() == {"Duke": {"adj_em": 30.0}}
    assert kenpom.status()["state"] == "cached"


def test_kenpom_failed_login_does_not_leak_password(monkeypatch, tmp_path):
    monkeypatch.setattr(kenpom, "RATINGS", tmp_path / "r.json")
    monkeypatch.setattr(kenpom, "STATUS", tmp_path / "s.json")
    monkeypatch.setattr(kenpom, "fetch_live", lambda: ({}, {"error": "HTTP 403", "logged_in": False, "http": 403}))
    monkeypatch.setattr(kenpom, "configured", lambda: True)
    kenpom.load_ratings(force=True)
    txt = (tmp_path / "s.json").read_text()
    import os
    pw = os.environ.get("KENPOM_PASSWORD")
    if pw:
        assert pw not in txt


# ------------------------------------------------------------------------------------------ Odds API
EVENT = {"id": "abc", "sport_key": "basketball_nba", "commence_time": "2026-12-23T00:10:00Z",
         "home_team": "Washington Wizards", "away_team": "Toronto Raptors",
         "bookmakers": [
             {"key": "pinnacle", "markets": [
                 {"key": "h2h", "outcomes": [{"name": "Toronto Raptors", "price": -101}, {"name": "Washington Wizards", "price": -112}]},
                 {"key": "spreads", "outcomes": [{"name": "Toronto Raptors", "price": -107, "point": 1.0},
                                                 {"name": "Washington Wizards", "price": -105, "point": -1.0}]},
                 {"key": "totals", "outcomes": [{"name": "Over", "price": -111, "point": 220.5},
                                                {"name": "Under", "price": -104, "point": 220.5}]}]},
             {"key": "fanduel", "markets": [
                 {"key": "spreads", "outcomes": [{"name": "Washington Wizards", "price": -105, "point": -1.5},
                                                 {"name": "Toronto Raptors", "price": -115, "point": 1.5}]}]}]}


class Resp:
    def __init__(self, data, status=200, headers=None):
        self._d, self.status_code, self.headers = data, status, headers or {}

    def json(self):
        return self._d


def test_odds_api_parse_and_store(tmp_path):
    ev = odds_api.parse_response([EVENT])
    assert len(ev) == 1
    pin = ev[0]["books"]["pinnacle"]
    assert pin["spread_home"] == -1.0 and pin["spread_odds"] == "-105" and pin["spread_other_odds"] == "-107"
    assert pin["total"] == 220.5 and pin["ml_home"] == "-112" and pin["ml_away"] == "-101"
    assert ev[0]["books"]["fanduel"]["spread_home"] == -1.5
    db = tmp_path / "sharp.sqlite"
    n = odds_api.store({"nba": ev}, db=db, ts="2026-12-22T08:00:00Z")
    assert n == {"pinnacle_rows": 1, "book_rows": 2}
    con = sqlite3.connect(db)
    assert con.execute("select home, away, book, spread_home, start from ref").fetchall() == [
        ("Washington Wizards", "Toronto Raptors", "Pinnacle", -1.0, "2026-12-23T00:10:00Z")]
    assert sorted(r[0] for r in con.execute("select book from odds_api")) == ["FanDuel", "Pinnacle"]


def _paths(tmp_path):
    return {"budget_path": tmp_path / "b.json", "latest_path": tmp_path / "l.json"}


def test_odds_api_budget_daily_cap_and_reserve(monkeypatch, tmp_path):
    monkeypatch.setattr(odds_api, "api_key", lambda: "k")
    calls = []

    def getter(url, params=None, timeout=None):
        calls.append(url)
        return Resp([EVENT], 200, {"x-requests-remaining": "480", "x-requests-used": "20", "x-requests-last": "3"})
    p = _paths(tmp_path)
    r = odds_api.fetch_sport("nba", getter=getter, **p)
    assert r["source"] == "live" and len(calls) == 1
    b = json.loads(p["budget_path"].read_text())
    assert b["daily_used"] == 3 and b["remaining"] == 480
    # cached within TTL: no new request
    r = odds_api.fetch_sport("nba", getter=getter, **p)
    assert r["source"] == "cache" and len(calls) == 1
    # daily cap: 5 calls x 3 = 15 credits (raised from 12 on 2026-12-22; pace guard can lower it)
    for sp in ("ncaab", "nhl", "nfl"):
        assert odds_api.fetch_sport(sp, getter=getter, **p)["source"] == "live"
    assert odds_api.fetch_sport("nba", getter=getter, force=True, **p)["source"] == "live"
    r = odds_api.fetch_sport("ncaab", getter=getter, force=True, **p)
    assert r["source"] == "cache" and "daily cap" in r["note"] and len(calls) == 5
    # reserve floor
    ok, why = odds_api.can_spend({"daily_used": 0, "remaining": 42})
    assert not ok and "reserve" in why
    assert odds_api.can_spend({"daily_used": 0, "remaining": 44})[0]
    ok, why = odds_api.can_spend({"daily_used": 0, "remaining": 5})
    assert not ok


def test_odds_api_missing_key_is_noop(monkeypatch, tmp_path):
    monkeypatch.setattr(odds_api, "api_key", lambda: None)

    def getter(*a, **k):
        raise AssertionError("must not call the API without a key")
    r = odds_api.fetch_sport("nhl", getter=getter, **_paths(tmp_path))
    assert r["source"] == "none" and r["note"] == "not_configured" and r["events"] == []


def test_health_rows_for_new_sources():
    from betting_model import health
    rows = {r["name"]: r for r in health._paid_source_rows()}
    assert "KenPom" in rows and odds_api_name() in rows
    assert rows["KenPom"]["status"] in {"ok", "degraded", "unavailable", "Using saved data"}
    assert rows[odds_api_name()]["status"] in {"ok", "degraded", "down", "not_configured"}


def odds_api_name():
    from betting_model import health
    return health.ODDS_API_NAME
