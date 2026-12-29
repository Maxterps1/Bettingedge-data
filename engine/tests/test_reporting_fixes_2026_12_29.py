import datetime as dt
import json
import time

import pytest

from betting_model import health, kenpom, odds_api_tracking as oat, pinnacle_anchor as pa, staking


def test_mixed_clv_is_separate_and_ties_are_excluded():
    rows = []
    def add(market, values):
        for v in values:
            rows.append({"sport": "nba", "market": market, "result": "W", "pin": v, "cons": None})
    add("spread", [1.0] * 30)
    add("total", [0.0, 0.0] + [-1.0] * 28)
    add("moneyline", [10.0] * 15 + [-2.0] * 15)
    # Mixed units must remain separate.
    sc = staking._block(rows, "overall")
    for k in ("avg_clv_vs_pinnacle_close", "avg_consensus_clv_fallback", "avg_clv_pts_or_prob"):
        assert k in sc and sc[k] is None
    assert sc["status"] == "mixed"
    assert sc["by_market"]["spread"]["pinnacle"]["average"] == 1.0
    assert sc["by_market"]["moneyline"]["unit"] == "%"
    total = staking._block([r for r in rows if r["market"] == "total"], "market")
    assert total["clv_unit"] == "points"
    assert total["median_clv_vs_pinnacle_close"] == -1.0
    assert total["beat_pinnacle_close_pct_excluding_ties"] == 0.0
    spread = staking._block(
        [{"sport": "nba", "market": "spread", "result": "W", "pin": v, "cons": None} for v in (2.0, 0.0, -1.0, 1.0)],
        "market")
    assert spread["median_clv_vs_pinnacle_close"] == 0.5
    assert spread["beat_close_pct_excluding_ties"] == pytest.approx(66.7)
    even = staking._block(
        [{"sport": "nba", "market": "total", "result": "W", "pin": v, "cons": None} for v in (0.0, 0.0, -1.0)], "market")
    assert even["median_clv_vs_pinnacle_close"] == 0.0
    assert even["beat_pinnacle_close_pct_excluding_ties"] == 0.0
    ties = staking._block(
        [{"sport": "nba", "market": "spread", "result": "W", "pin": 0.0, "cons": None}], "market")
    assert ties["beat_close_pct_excluding_ties"] is None


def test_one_market_cannot_declare_a_mixed_positive_edge(monkeypatch):
    rows = ([{"sport": "nba", "market": "spread", "result": "W", "pin": 1.0, "cons": None}] * 30 +
            [{"sport": "nba", "market": "moneyline", "result": "W", "pin": 5.0, "cons": None}])
    monkeypatch.setattr(staking, "clv_rows", lambda p=None, g=None: rows)
    sc = staking.clv_scorecard(plays=[], gs=[])
    assert sc["overall"]["status"] == "building sample"
    assert sc["by_sport"]["nba"]["by_market"]["spread"]["status"] == "positive edge"
    assert "spreads +1.00 pts" in staking.summary_text(sc)


def _game(start, home_ml, away_ml, home="Boston Bruins", away="New York Islanders"):
    return {"sport": "nhl", "home": home, "away": away, "start": start,
            "pinnacle_close": {"ml_home": home_ml, "ml_away": away_ml, "spread_home": -1.5, "total": 6}}


def test_pinnacle_clv_matches_only_the_same_pacific_day():
    row = {"date": "2026-12-26", "sport": "nhl", "game": "New York Islanders at Boston Bruins",
           "market": "moneyline", "toward": "away", "price": 160}
    # 02:00 UTC on Dec 27 is still Dec 26 in Pacific time.
    right = _game("2026-12-27T02:00:00Z", -150, 130)
    other = _game("2026-12-29T02:00:00Z", 300, -400)
    assert oat.play_clv(row, [other]) is None
    assert oat.play_clv(row, [other, right]) == oat.play_clv(row, [right])
    assert oat.play_clv(row, [right]) < 10
    reversed_game = _game("2026-12-27T02:00:00Z", 130, -150, home="New York Islanders", away="Boston Bruins")
    assert oat.play_clv(row, [reversed_game]) == oat.play_clv(row, [right])
    for market, toward, line in (("spread", "home", -1.5), ("total", "over", 6)):
        assert oat.play_clv(dict(row, market=market, toward=toward, line=line), [other]) is None
    assert oat.play_clv(dict(row, date="not a date"), [right]) is None


def _kp(ts, n=365):
    return {"updated_at": dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "updated_at_epoch": ts, "season": kenpom._season(), "teams_n": n, "logged_in": True,
            "teams": {f"Team {i}": {"team": f"Team {i}", "rank": i + 1, "adj_em": 1.0, "adj_o": 110.0, "adj_d": 109.0}
                      for i in range(n)}}


@pytest.fixture
def kp(tmp_path, monkeypatch):
    monkeypatch.setattr(kenpom, "RATINGS", tmp_path / "ratings.json")
    monkeypatch.setattr(kenpom, "STATUS", tmp_path / "status.json")
    monkeypatch.setattr(kenpom, "credentials", lambda: ("test@example.com", "test-password"))
    monkeypatch.setattr(kenpom, "fetch_live", lambda: (_ for _ in ()).throw(AssertionError("no KenPom request")))
    return tmp_path / "repo"


def test_kenpom_uses_newest_shared_copy_without_exposing_it(kp):
    now = time.time()
    old, new = _kp(now - 14 * 3600), _kp(now - 3600)
    kenpom._write(kenpom.RATINGS, new)
    assert kenpom.export_shared(kp)
    shared = kp / "engine" / kenpom.SHARED_REL
    text = shared.read_text()
    assert "Team 0" not in text and "test-password" not in text and "test@example.com" not in text

    kenpom._write(kenpom.RATINGS, old)
    kenpom._write(kenpom.STATUS, {"state": "cached", "last_fail": kenpom._now(), "error": "HTTP 403"})
    assert kenpom.import_shared(repo=kp)
    got = json.loads(kenpom.RATINGS.read_text())
    assert got["updated_at_epoch"] == new["updated_at_epoch"]
    assert got["copied_from"] == "shared backup"
    row = next(r for r in health._paid_source_rows() if r["name"] == "KenPom")
    health.public_status([row])
    assert row["status"] == "degraded" and row["status_label"] == "Using saved data"
    assert row["note"].startswith("Using saved data:")
    assert "refused the request" in row["note"] and "backup" in row["note"]

    newest = _kp(now - 60)
    kenpom._write(kenpom.RATINGS, newest)
    assert not kenpom.import_shared(repo=kp)
    assert kenpom.export_shared(kp)
    kenpom._write(kenpom.RATINGS, old)
    env = json.loads(shared.read_text())
    env["updated_at_epoch"] += 1
    shared.write_text(json.dumps(env))
    assert not kenpom.import_shared(repo=kp)
    assert json.loads(kenpom.RATINGS.read_text())["updated_at_epoch"] == old["updated_at_epoch"]


def test_health_distinguishes_saved_data_after_failure(kp):
    failed = dt.datetime.now(dt.timezone.utc)
    st = {"last_ok": (failed - dt.timedelta(hours=2)).isoformat(), "last_fail": failed.isoformat(),
          "last_error": "HTTP 403"}
    status, note = health._status(st, "ESPN scoreboards and scores")
    assert status == "Using saved data" and "using the last saved copy" in note
    ok = dict(st, last_ok=(failed + dt.timedelta(seconds=1)).isoformat())
    assert health._status(ok, "ESPN scoreboards and scores")[0] == "ok"
    kenpom._write(kenpom.RATINGS, _kp(time.time() - 3600))
    kenpom._write(kenpom.STATUS, {"state": "ok"})
    row = next(r for r in health._paid_source_rows() if r["name"] == "KenPom")
    assert row["status"] == "ok"


def test_pinnacle_summary_refreshes_and_preserves_better_history(tmp_path, monkeypatch):
    out = tmp_path / "pinnacle.json"
    monkeypatch.setattr(pa, "OUT", out)
    old = {"updated_at": "2026-12-27T13:37:14Z", "days_so_far": 8, "games_with_close": 257,
           "needed_days": 14, "status": "pending", "note": "Pending"}
    out.write_text(json.dumps(old))
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "results.json").write_text(json.dumps({"updated_at": old["updated_at"], "record": {"wins": 3},
                                                  "pinnacle_anchor": old}))
    calls = []
    fresh = dict(old, updated_at=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                 days_so_far=10, games_with_close=337)
    def run(**kw):
        calls.append(kw)
        return dict(fresh)
    monkeypatch.setattr(pa, "run", run)
    assert pa.publish(repo)
    got = json.loads((repo / "results.json").read_text())
    assert got["pinnacle_anchor"]["days_so_far"] == 10 and got["record"] == {"wins": 3}
    assert not pa.publish(repo) and len(calls) == 1
    fresh.update(days_so_far=0, games_with_close=0)
    assert pa.refresh_if_needed(force=True)["days_so_far"] == 10


def test_manifest_freshness_matches_target(tmp_path):
    import manifest
    now = dt.datetime.now(dt.timezone.utc)
    for name, age in (("moves", 60), ("public", 150), ("health", 151)):
        ua = (now - dt.timedelta(minutes=age)).strftime("%Y-%m-%dT%H:%M:%SZ")
        (tmp_path / f"{name}.json").write_text(json.dumps({"updated_at": ua}))
    got = {f["file"]: f for f in manifest.build(tmp_path, now=now)["feeds"]}
    assert got["moves.json"]["status"] == "fresh"
    assert got["public.json"]["status"] == "fresh"
    assert "delayed" in got["public.json"]["freshness_note"]
    assert got["health.json"]["status"] == "stale"
    assert got["health.json"]["expected_refresh_minutes"] == 60
    assert got["health.json"]["stale_after_minutes"] == 150


def test_moneypuck_audit_uses_all_teams(tmp_path, monkeypatch):
    import gzip
    import source_audit
    from betting_model import moneypuck

    def path(url, namespace):
        team = url.rsplit("/", 1)[-1]
        return tmp_path / (team + ".json")
    import betting_model.fetch as fetch
    monkeypatch.setattr(fetch, "_cache_path", path)
    boston = "team,gameDate" + chr(10) + "BOS,20261227" + chr(10)
    vgk = "team,gameDate" + chr(10) + "VGK,20261228" + chr(10)
    with gzip.open(path(moneypuck.URL.format(kind="regular", team="VGK"), "moneypuck").with_suffix(".txt.gz"), "wt") as f:
        f.write(vgk)
    detail = source_audit.moneypuck_detail(boston)
    assert "latest game across teams 20261228" in detail
    assert "Boston's latest game 20261227" in detail
