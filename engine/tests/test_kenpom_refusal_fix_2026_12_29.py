"""KenPom refusal fix (Dec 29 2026): public ratings table first, no login when it is readable, session reuse,
about one visit a day, and honest health text."""
import json
import time

import pytest

from betting_model import health, kenpom


def _html(n=365, logged_in=False):
    rows = "".join(
        f"<tr><td class='hard_left'>{i+1}</td><td><a href='team.php?team=T{i}'>Team {chr(65+i % 26)}{chr(65 + (i // 26) % 26)}{chr(97 + i // 676)}</a></td><td>ACC</td><td>5-2</td>"
        f"<td>+10.0</td><td>110.0</td><td>1</td><td>100.0</td><td>1</td><td>68.0</td><td>1</td><td>0</td><td>1</td><td>0</td><td>1</td></tr>"
        for i in range(n))
    head = "<div>Logged in as someone</div>" if logged_in else "<div>Login</div>"
    return f"<html>{head}<table id='ratings-table'><tbody>{rows}</tbody></table></html>"


class Resp:
    def __init__(self, code=200, text=""):
        self.status_code = code
        self.text = text


class Jar(dict):
    def set(self, k, v, domain=None):
        self[k] = v


class FakeSession:
    def __init__(self, pages, login_code=200):
        self.pages = pages
        self.calls = []
        self.cookies = Jar()
        self.login_code = login_code

    def get(self, url, **kw):
        self.calls.append(("GET", url))
        return self.pages.get(url, Resp(404, ""))

    def post(self, url, **kw):
        self.calls.append(("POST", url))
        return Resp(self.login_code, "")


@pytest.fixture
def kp(tmp_path, monkeypatch):
    monkeypatch.setattr(kenpom, "RATINGS", tmp_path / "ratings.json")
    monkeypatch.setattr(kenpom, "STATUS", tmp_path / "status.json")
    monkeypatch.setattr(kenpom, "SESSION", tmp_path / "session.json")
    monkeypatch.setattr(kenpom, "credentials", lambda: ("test@example.com", "test-password"))
    monkeypatch.setattr(kenpom, "import_shared", lambda *a, **k: False)
    monkeypatch.delenv("KENPOM_DAILY_JOB", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    return tmp_path


def _use(monkeypatch, sess):
    monkeypatch.setattr(kenpom, "_session", lambda: (sess, "fake"))


def test_public_table_is_used_without_logging_in(kp, monkeypatch):
    s = FakeSession({kenpom.BASE: Resp(200, _html())})
    _use(monkeypatch, s)
    teams, info = kenpom.fetch_live()
    assert len(teams) == 365
    assert info["login_attempted"] is False and info["source"] == "public ratings table"
    assert not any(c[0] == "POST" for c in s.calls)
    assert len(s.calls) == 1


def test_login_only_when_table_missing_and_paused_after_refusal(kp, monkeypatch):
    s = FakeSession({kenpom.BASE: Resp(200, "<html>no table</html>"),
                     kenpom.BASE + "index.php": Resp(403, "")}, login_code=403)
    _use(monkeypatch, s)
    teams, info = kenpom.fetch_live()
    assert teams == {} and info["login_attempted"] is True and info["login_refused"] is True
    kenpom._write(kenpom.STATUS, {"login_refused_epoch": time.time()})
    s2 = FakeSession({kenpom.BASE: Resp(200, "<html>no table</html>")})
    _use(monkeypatch, s2)
    teams, info = kenpom.fetch_live()
    assert info["login_attempted"] is False
    assert not any(c[0] == "POST" for c in s2.calls)


def test_saved_session_is_reused(kp, monkeypatch):
    kenpom._write(kenpom.SESSION, {"cookies": {"PHPSESSID": "abc"}})
    s = FakeSession({kenpom.BASE: Resp(200, _html(logged_in=True))})
    _use(monkeypatch, s)
    teams, info = kenpom.fetch_live()
    assert info["logged_in"] is True and info["source"] == "saved session"
    assert s.cookies.get("PHPSESSID") == "abc"
    assert json.loads(kenpom.SESSION.read_text())["cookies"].get("PHPSESSID") == "abc"


def _doc(age_h):
    ts = time.time() - age_h * 3600
    return {"updated_at": "x", "updated_at_epoch": ts, "season": kenpom._season(), "teams_n": 365,
            "teams": {f"T{i}": {"adj_em": 1.0} for i in range(365)}}


def test_other_runners_wait_until_saved_ratings_are_a_day_old(kp, monkeypatch):
    kenpom._write(kenpom.RATINGS, _doc(20))
    kenpom._write(kenpom.STATUS, {"state": "ok"})
    monkeypatch.setattr(kenpom, "fetch_live", lambda: (_ for _ in ()).throw(AssertionError("contacted KenPom")))
    assert len(kenpom.load_ratings()) == 365


def test_daily_backup_refreshes_and_is_not_repeated_within_hours(kp, monkeypatch):
    monkeypatch.setenv("KENPOM_DAILY_JOB", "1")
    kenpom._write(kenpom.RATINGS, _doc(20))
    kenpom._write(kenpom.STATUS, {"state": "cached"})
    calls = []
    teams = {f"T{i}": {"rank": i + 1, "team": f"T{i}", "adj_em": 2.0, "adj_o": 1.0, "adj_d": 1.0} for i in range(365)}

    def fake():
        calls.append(1)
        return teams, {"logged_in": False, "client": "fake", "http": 200, "login_attempted": False,
                       "source": "public ratings table", "login_refused": False, "error": None}
    monkeypatch.setattr(kenpom, "fetch_live", fake)
    kenpom.load_ratings(force=True)
    assert len(calls) == 1
    assert kenpom.status()["state"] == "ok" and kenpom.status()["source"] == "public ratings table"
    kenpom.load_ratings(force=True)
    assert len(calls) == 1


def test_fallback_runner_contacts_kenpom_at_most_once_a_day(kp, monkeypatch):
    kenpom._write(kenpom.RATINGS, _doc(30))
    kenpom._write(kenpom.STATUS, {"state": "cached", "last_attempt_epoch": time.time() - 3600})
    monkeypatch.setattr(kenpom, "fetch_live", lambda: (_ for _ in ()).throw(AssertionError("contacted KenPom")))
    assert len(kenpom.load_ratings()) == 365


def test_health_text_does_not_promise_retry_on_next_run(kp, monkeypatch):
    kenpom._write(kenpom.RATINGS, _doc(18))
    kenpom._write(kenpom.STATUS, {"state": "cached", "error": "HTTP 403", "login_attempted": True,
                                  "last_fail": kenpom._now(), "last_refused_epoch": time.time()})
    row = next(r for r in health._paid_source_rows() if r["name"] == "KenPom")
    assert "next run will try" not in row["note"]
    assert "at most about once a day" in row["note"] and "no earlier than" in row["note"]
