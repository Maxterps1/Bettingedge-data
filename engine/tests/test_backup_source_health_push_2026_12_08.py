"""GitHub Actions backup: ntfy phone push when a data source breaks or watchdog finds a CRITICAL item
(ci/ntfy.py health). No-op without NTFY_TOPIC; once per problem; one recovered push; max 3 pushes per run."""
import datetime as dt
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ci"))

import ntfy  # noqa: E402

PT = ntfy.PT
NOW = dt.datetime(2026, 12, 9, 4, 0, tzinfo=dt.timezone.utc)      # 8:00 PM PT Dec 8
TOPIC = "bettingedge-TESTTOPIC0123456789abcd"
ESPN = "ESPN scoreboards and scores"
AN = "Action Network odds, openers and public splits"


class FakeHTTP:
    def __init__(self, codes=None):
        self.calls, self.codes = [], list(codes or [])

    def __call__(self, url, data, headers):
        self.calls.append((url, data.decode(), dict(headers)))
        return self.codes.pop(0) if self.codes else 200


def _iso(t):
    return t.isoformat(timespec="seconds")


def _git(repo: Path, commits):
    import os
    import subprocess
    if not (repo / ".git").exists():
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "control.json").write_text(json.dumps({"actions_mode": "auto"}))
    n = len(subprocess.run(["git", "-C", str(repo), "log", "--format=%h"], capture_output=True, text=True).stdout.split())
    for j, (author, t) in enumerate(commits):
        i = n + j
        (repo / f"c{i}.txt").write_text(str(i))
        subprocess.run(["git", "-C", str(repo), "add", f"c{i}.txt", "control.json"], check=True)
        env = dict(os.environ, GIT_AUTHOR_NAME=author, GIT_AUTHOR_EMAIL="a@b.c", GIT_COMMITTER_NAME=author,
                   GIT_COMMITTER_EMAIL="a@b.c", GIT_AUTHOR_DATE=t.isoformat(), GIT_COMMITTER_DATE=t.isoformat())
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", f"c{i}"], check=True, env=env)


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A data-repo layout (repo/engine/...) with fresh sources and fresh feeds."""
    repo = tmp_path / "repo"
    eng = repo / "engine"
    (eng / "history").mkdir(parents=True)
    _git(repo, [("Grok Bot", NOW - dt.timedelta(hours=3))])          # box quiet for 3 h: pushes allowed
    alerts = eng / "alerts"
    alerts.mkdir()
    monkeypatch.setattr(ntfy, "ALERTS", alerts)
    monkeypatch.setattr(ntfy, "HEALTH_STATE", alerts / "source_health_state.json")
    from betting_model import health
    st = {name: {"last_ok": _iso(NOW - dt.timedelta(minutes=20))} for name in health.SOURCES}
    (eng / "history" / "source_status.json").write_text(json.dumps(st))
    stamp = _iso(NOW - dt.timedelta(minutes=10)).replace("+00:00", "Z")
    for f in ("games.json", "football_week.json", "odds_check.json", "injuries.json", "player_props.json",
              "model.json", "ufc.json", "results.json", "moves.json", "public.json", "health.json"):
        (repo / f).write_text(json.dumps({"updated_at": stamp, "games": []}))
    return repo, eng, alerts


def _set_source(eng: Path, name: str, last_ok: dt.datetime | None):
    p = eng / "history" / "source_status.json"
    st = json.loads(p.read_text())
    st[name] = {} if last_ok is None else {"last_ok": _iso(last_ok)}
    p.write_text(json.dumps(st))


def _state(alerts: Path) -> dict:
    p = alerts / "source_health_state.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _run(repo, now=NOW, topic=TOPIC, http=None, dry=False, fresh_git=True):
    if fresh_git:
        _git(repo, [("locksAI bot", now - dt.timedelta(minutes=5))])   # a refresh just committed: no git CRITICAL
    return ntfy.run_health(repo, now, topic, dry, http=http or FakeHTTP(), sleep=lambda s: None)


def test_healthy_sources_no_push_no_state(env):
    repo, eng, alerts = env
    http = FakeHTTP()
    res = _run(repo, http=http)
    assert res["pushed"] == 0 and http.calls == []
    assert not (alerts / "source_health_state.json").exists()


def test_missing_topic_does_nothing(env, monkeypatch, capsys):
    repo, eng, alerts = env
    _set_source(eng, ESPN, NOW - dt.timedelta(hours=9))
    res = _run(repo, topic=None)
    assert res["pushed"] == 0 and res["skipped"] == "NTFY_TOPIC not set"
    assert not (alerts / "source_health_state.json").exists()
    monkeypatch.delenv("NTFY_TOPIC", raising=False)
    out = alerts / "gh_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    assert ntfy.main(["health", "--repo", str(repo)]) == 0
    assert "NTFY_TOPIC not set" in capsys.readouterr().out
    assert not (alerts / "source_health_state.json").exists()


def test_source_past_age_limit_pushes_once_with_plain_text(env):
    repo, eng, alerts = env
    _set_source(eng, ESPN, NOW - dt.timedelta(hours=7))       # limit max(4, 6) = 6 h
    http = FakeHTTP()
    res = _run(repo, http=http)
    assert res["pushed"] == 1
    url, body, h = http.calls[0]
    assert url == "https://ntfy.sh/" + TOPIC and h["Title"] == "Betting Edge: data problem"
    assert body == ("Betting Edge: ESPN scoreboards and scores has failed since 1:00 PM PT. "
                    "The site is using the last good data. locksAI will fix it when back online.")
    assert _state(alerts)[f"source|{ESPN}"]["alerted"] is True
    assert TOPIC not in json.dumps(_state(alerts))
    # next runs: still failing, no repeat
    for k in (1, 2, 5):
        http2 = FakeHTTP()
        assert _run(repo, NOW + dt.timedelta(hours=k), http=http2)["pushed"] == 0
        assert http2.calls == []


def test_short_gap_under_six_hours_is_not_a_problem(env):
    repo, eng, alerts = env
    _set_source(eng, AN, NOW - dt.timedelta(hours=5))         # watchdog limit 4 h, phone floor 6 h
    assert _run(repo)["pushed"] == 0


def test_recovered_push_once_after_grace(env):
    repo, eng, alerts = env
    _set_source(eng, ESPN, NOW - dt.timedelta(hours=7))
    assert _run(repo)["pushed"] == 1
    _set_source(eng, ESPN, NOW + dt.timedelta(minutes=50))    # fixed
    http = FakeHTTP()
    assert _run(repo, NOW + dt.timedelta(hours=1), http=http)["pushed"] == 0      # just cleared: wait
    assert _state(alerts)[f"source|{ESPN}"]["cleared_since"]
    res = _run(repo, NOW + dt.timedelta(hours=3, minutes=5), http=http)
    assert res["pushed"] == 1
    body = http.calls[0][1]
    assert body == "Betting Edge: ESPN scoreboards and scores is working again."
    assert http.calls[0][2]["Title"] == "Betting Edge: data problem recovered"
    assert f"source|{ESPN}" not in _state(alerts)
    assert _run(repo, NOW + dt.timedelta(hours=4), http=FakeHTTP())["pushed"] == 0


def test_flap_within_grace_does_not_realert(env):
    repo, eng, alerts = env
    _set_source(eng, ESPN, NOW - dt.timedelta(hours=7))
    assert _run(repo)["pushed"] == 1
    _set_source(eng, ESPN, NOW + dt.timedelta(minutes=30))
    assert _run(repo, NOW + dt.timedelta(hours=1))["pushed"] == 0                 # cleared
    _set_source(eng, ESPN, NOW - dt.timedelta(hours=7))
    assert _run(repo, NOW + dt.timedelta(hours=2))["pushed"] == 0                 # failing again: same problem
    assert _state(alerts)[f"source|{ESPN}"]["alerted"] is True
    assert "cleared_since" not in _state(alerts)[f"source|{ESPN}"]


def test_cap_three_pushes_per_run_rest_next_run(env):
    repo, eng, alerts = env
    from betting_model import health
    names = list(health.SOURCES)[:5]
    for n in names:
        _set_source(eng, n, NOW - dt.timedelta(hours=60))
    http = FakeHTTP()
    res = _run(repo, http=http)
    assert res["pushed"] == 3 and len(http.calls) == 3 and res["pending"] == 2
    http2 = FakeHTTP()
    res2 = _run(repo, NOW + dt.timedelta(hours=1), http=http2)
    assert res2["pushed"] == 2 and len(http2.calls) == 2 and res2["pending"] == 0
    assert _run(repo, NOW + dt.timedelta(hours=2))["pushed"] == 0


def test_failed_send_is_retried_next_run(env):
    repo, eng, alerts = env
    _set_source(eng, ESPN, NOW - dt.timedelta(hours=7))
    res = _run(repo, http=FakeHTTP([500, 500, 500]))
    assert res["pushed"] == 0
    assert not _state(alerts).get(f"source|{ESPN}", {}).get("alerted")
    assert _run(repo, NOW + dt.timedelta(hours=1), http=FakeHTTP())["pushed"] == 1


def test_dry_run_prints_and_writes_nothing(env, capsys):
    repo, eng, alerts = env
    _set_source(eng, ESPN, NOW - dt.timedelta(hours=7))
    res = _run(repo, topic=None, dry=True)
    assert "would push" in capsys.readouterr().out and res["pushed"] == 1
    assert not (alerts / "source_health_state.json").exists()


def test_watchdog_critical_item_pushes_once_and_recovers(env):
    repo, eng, alerts = env
    (repo / "games.json").unlink()
    http = FakeHTTP()
    res = _run(repo, http=http)
    assert res["pushed"] == 1
    assert "watchdog critical: games.json missing" in http.calls[0][1]
    assert _run(repo, NOW + dt.timedelta(hours=1))["pushed"] == 0
    stamp = _iso(NOW + dt.timedelta(hours=2)).replace("+00:00", "Z")
    (repo / "games.json").write_text(json.dumps({"updated_at": stamp, "games": []}))
    assert _run(repo, NOW + dt.timedelta(hours=2))["pushed"] == 0                 # grace
    http3 = FakeHTTP()
    res3 = _run(repo, NOW + dt.timedelta(hours=4, minutes=5), http=http3)
    assert res3["pushed"] == 1 and "watchdog critical cleared: games.json missing" in http3.calls[0][1]


def test_health_json_fallback_when_source_status_missing(env):
    repo, eng, alerts = env
    (eng / "history" / "source_status.json").unlink()
    old = (NOW - dt.timedelta(hours=8)).astimezone(PT).strftime("%b %-d, %-I:%M %p PT")
    (repo / "health.json").write_text(json.dumps({"updated_at": "2026-12-09T03:50:00Z", "sources": [
        {"name": ESPN, "status": "ok", "last_ok": old},
        {"name": AN, "status": "ok", "last_ok": NOW.astimezone(PT).strftime("%b %-d, %-I:%M %p PT")},
        {"name": "KenPom", "status": "unavailable", "last_ok": ""}]}))
    src, ok = ntfy.source_problems(repo, NOW)
    assert ok and list(src) == [f"source|{ESPN}"]
    assert "failed since 12:00 PM PT" in src[f"source|{ESPN}"]["text"]


def test_no_health_push_while_box_is_active(env):
    repo, eng, alerts = env
    _git(repo, [("Grok Bot", NOW - dt.timedelta(minutes=30))])
    _set_source(eng, ESPN, NOW - dt.timedelta(hours=9))
    http = FakeHTTP()
    res = _run(repo, http=http, fresh_git=False)
    assert res["pushed"] == 0 and http.calls == [] and "active" in res["skipped"]
    assert not (alerts / "source_health_state.json").exists()
    # box goes quiet: the still-failing source is pushed then
    _git(repo, [("locksAI bot", NOW + dt.timedelta(hours=2))])
    assert _run(repo, NOW + dt.timedelta(hours=3), http=FakeHTTP())["pushed"] == 1
