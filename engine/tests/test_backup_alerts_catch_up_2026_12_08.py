"""GitHub Actions backup: phone pushes (ntfy), backup picks card house rules, model-agreement alerts, origin tracking,
and the box catch-up after an offline period."""
import datetime as dt
import gzip
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ci"))

import catch_up  # noqa: E402
import early_picks  # noqa: E402
import gate  # noqa: E402
import lines_backup  # noqa: E402
import ntfy  # noqa: E402
import bet_alerts  # noqa: E402
from betting_model import linehistory, tracking  # noqa: E402

PT = ntfy.PT
NOW = dt.datetime(2026, 12, 8, 19, 0, tzinfo=dt.timezone.utc)      # 11:00 AM PT
TOPIC = "bettingedge-TESTTOPIC0123456789abcd"


def _git_repo(tmp: Path, commits: list[tuple[str, dt.datetime, str]], mode: str = "auto") -> Path:
    """commits: (author, time, message), oldest first."""
    repo = tmp / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "control.json").write_text(json.dumps({"actions_mode": mode, "reason": "test"}))
    for i, (author, t, msg) in enumerate(commits):
        (repo / f"f{i}.txt").write_text(str(i))
        subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
        env = dict(os.environ, GIT_AUTHOR_NAME=author, GIT_AUTHOR_EMAIL="a@b.c", GIT_COMMITTER_NAME=author,
                   GIT_COMMITTER_EMAIL="a@b.c", GIT_AUTHOR_DATE=t.isoformat(), GIT_COMMITTER_DATE=t.isoformat())
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", msg], check=True, env=env)
    return repo


class FakeHTTP:
    def __init__(self, codes=None):
        self.calls, self.codes = [], list(codes or [])

    def __call__(self, url, data, headers):
        self.calls.append((url, data.decode(), dict(headers)))
        return self.codes.pop(0) if self.codes else 200


def _alert(aid="2026-12-08|NCAAB|a at b|spread", origin="github-backup", tip="2026-12-08T16:00-08:00",
           at="2026-12-08T10:55-08:00"):
    return {"game": "Morgan State Bears at George Mason Patriots", "sport": "NCAAB", "tip_time_pt": tip,
            "bet": "Morgan State Bears +28.5", "line": 28.5, "price": "-108", "book": "FanDuel",
            "reason": "Spread moved and locksAI agrees.", "kind": "playbook", "confidence": "Low-medium",
            "alerted_at": at, "origin": origin, "id": aid}


@pytest.fixture
def alerts_dir(tmp_path, monkeypatch):
    d = tmp_path / "alerts"
    d.mkdir()
    monkeypatch.setattr(ntfy, "ALERTS", d)
    monkeypatch.setattr(ntfy, "PUSH_LOG", d / "push_log.json")
    return d


def _write_new(d: Path, alerts, gen=NOW):
    (d / "new_bet_alerts.json").write_text(json.dumps({"generated_at": gen.strftime("%Y-%m-%dT%H:%M:%SZ"), "alerts": alerts}))
    (d / "bet_alerts_state.json").write_text(json.dumps({a["id"]: a["alerted_at"] for a in alerts}))


# ------------------------------------------------------------------------------------------------ gate
def test_no_push_while_box_is_active(tmp_path, alerts_dir):
    repo = _git_repo(tmp_path, [("Grok Bot", NOW - dt.timedelta(minutes=30), "box refresh")])
    _write_new(alerts_dir, [_alert()])
    http = FakeHTTP()
    res = ntfy.run("alerts", repo, NOW, TOPIC, http=http, sleep=lambda s: None)
    assert res["pushed"] == 0 and http.calls == [] and "active" in res["skipped"]


def test_no_push_in_on_mode_while_box_still_commits_and_never_when_off(tmp_path, alerts_dir):
    repo = _git_repo(tmp_path, [("Grok Bot", NOW - dt.timedelta(minutes=20), "box")], mode="on")
    _write_new(alerts_dir, [_alert()])
    http = FakeHTTP()
    assert ntfy.run("alerts", repo, NOW, TOPIC, http=http)["pushed"] == 0
    repo2 = _git_repo(tmp_path / "x", [("Grok Bot", NOW - dt.timedelta(hours=5), "box")], mode="off") if (tmp_path / "x").mkdir() is None else None
    assert ntfy.run("alerts", repo2, NOW, TOPIC, http=http, force=True)["pushed"] == 0
    assert http.calls == []


def test_push_when_box_quiet_payload_format(tmp_path, alerts_dir):
    repo = _git_repo(tmp_path, [("Grok Bot", NOW - dt.timedelta(hours=3), "box"),
                                ("locksAI bot", NOW - dt.timedelta(minutes=5), "backup")])
    _write_new(alerts_dir, [_alert()])
    http = FakeHTTP()
    res = ntfy.run("alerts", repo, NOW, TOPIC, http=http, sleep=lambda s: None)
    assert res["pushed"] == 1
    url, body, h = http.calls[0]
    assert url == "https://ntfy.sh/" + TOPIC
    assert h["Title"].startswith("BET ALERT") and h["Priority"] == "high" and h["Click"] == "https://locksai.app"
    for part in ("Morgan State Bears at George Mason Patriots", "Tip: Tue Dec 8, 4:00 PM PT", "Morgan State Bears +28.5",
                 "-108", "FanDuel", "Why:", "Confidence: Low-medium", "no guarantee"):
        assert part in body
    log = json.loads((alerts_dir / "push_log.json").read_text())
    assert _alert()["id"] in log and TOPIC not in json.dumps(log)


def test_missing_topic_skips_quietly(tmp_path, alerts_dir, capsys):
    repo = _git_repo(tmp_path, [("Grok Bot", NOW - dt.timedelta(hours=3), "box")])
    _write_new(alerts_dir, [_alert()])
    res = ntfy.run("alerts", repo, NOW, None)
    assert res["pushed"] == 0 and res["skipped"] == "NTFY_TOPIC not set"


# ------------------------------------------------------------------------------------------------ dedupe
def test_dedupe_push_log_box_alerts_started_games_and_stale_file():
    state = {}
    a_new = _alert("id-new")
    a_logged = _alert("id-logged")
    a_box = _alert("id-box", origin="locksai-box")
    a_earlier = _alert("id-earlier")
    a_started = _alert("id-started", tip="2026-12-08T10:00-08:00")
    for a in (a_new, a_logged, a_box, a_started):
        state[a["id"]] = a["alerted_at"]
    state["id-earlier"] = "2026-12-08T08:05-08:00"          # raised by an earlier run (the box messaged it)
    doc = {"generated_at": "2026-12-08T18:58:00Z", "alerts": [a_new, a_logged, a_box, a_earlier, a_started]}
    got = ntfy.pending_alerts(doc, state, {"id-logged": {"at": "x"}}, NOW)
    assert [a["id"] for a in got] == ["id-new"]
    doc["generated_at"] = "2026-12-08T12:00:00Z"            # file left over from an old run
    assert ntfy.pending_alerts(doc, state, {}, NOW) == []


def test_retry_then_give_up_never_raises_never_prints_topic(capsys):
    calls = []

    def boom(url, data, headers):
        calls.append(1)
        raise OSError(f"network down for {url}")
    assert ntfy.push(TOPIC, "t", "b", http=boom, sleep=lambda s: None) is False
    assert len(calls) == 3
    assert TOPIC not in capsys.readouterr().out
    assert ntfy.push(TOPIC, "t", "b", http=FakeHTTP([500, 200]), sleep=lambda s: None) is True


def test_picks_and_results_messages(tmp_path, alerts_dir):
    repo = _git_repo(tmp_path, [("Grok Bot", NOW - dt.timedelta(hours=4), "box")])
    pick = {"sport": "NCAAB", "game": "A at B", "tip_time": "2026-12-08T16:00-08:00", "pick": "A +43.5", "line": "+43.5",
            "price": "-110", "book": "FanDuel", "checked_at": "10:35 AM PT", "confidence": "Low",
            "edge": "model 55% vs no-vig 50%", "reasoning": "r", "risk": "x"}
    (repo / "picks.json").write_text(json.dumps({"date": "2026-12-08", "updated_at": "2026-12-08T18:35:00Z",
                                                 "picks": [pick], "source": "github-backup", "card": "10am"}))
    http = FakeHTTP()
    assert ntfy.run("picks", repo, NOW, TOPIC, http=http)["pushed"] == 1
    assert ntfy.run("picks", repo, NOW, TOPIC, http=http)["pushed"] == 0         # once per card
    url, body, h = http.calls[0]
    assert h["Title"] == "Betting Edge picks: Tue Dec 8" and "A +43.5 -110 at FanDuel" in body and "no guarantee" in body
    # box card: no push
    (repo / "picks.json").write_text(json.dumps({"date": "2026-12-08", "updated_at": "2026-12-08T18:30:00Z", "picks": [pick]}))
    assert ntfy.run("picks", repo, NOW, TOPIC, http=FakeHTTP())["pushed"] == 0
    # results: only when the backup wrote the latest results
    (repo / "results.json").write_text(json.dumps({"records": {"daily_picks": {"label": "10 AM daily picks (ATS)", "wins": 1,
                                       "losses": 0, "pushes": 0, "units": "+0.91"}}, "record": {"wins": 3, "losses": 8,
                                       "pushes": 0, "units": "-4.2"}, "recent": [{"date": "2026-12-07", "sport": "NCAAB",
                                       "pick": "A +3 (daily pick)", "result": "Win", "units": "+0.91"}]}))
    (repo / "status.json").write_text(json.dumps({"source": "locksai-box"}))
    assert ntfy.run("results", repo, NOW, TOPIC, http=FakeHTTP())["pushed"] == 0
    (repo / "status.json").write_text(json.dumps({"source": "github-actions"}))
    http = FakeHTTP()
    assert ntfy.run("results", repo, NOW, TOPIC, http=http)["pushed"] == 1
    assert "W NCAAB A +3 (daily pick)" in http.calls[0][1] and "10 AM daily picks: 1-0-0" in http.calls[0][1]


# ------------------------------------------------------------------------------------------------ picks card
def _picks_repo(tmp_path, doc):
    repo = tmp_path / "pr"
    repo.mkdir(exist_ok=True)
    if doc is not None:
        (repo / "picks.json").write_text(json.dumps(doc))
    return repo


def test_backup_picks_never_overwrite_a_box_card(tmp_path):
    box = {"date": "2026-12-08", "updated_at": "x", "picks": []}
    assert "box already posted" in early_picks.box_card_today(_picks_repo(tmp_path, box), NOW, "10am")
    assert "box already posted" in early_picks.box_card_today(_picks_repo(tmp_path, dict(box, source="10am")), NOW, "10am")
    mid = dict(box, source="github-backup", card="midnight")
    assert early_picks.box_card_today(_picks_repo(tmp_path, mid), NOW, "10am") is None      # backup midnight is replaced
    assert early_picks.box_card_today(_picks_repo(tmp_path, dict(mid, card="10am")), NOW, "10am")
    assert early_picks.box_card_today(_picks_repo(tmp_path, dict(box, date="2026-12-07")), NOW, "10am") is None


def test_gate_picks_window_and_box_card(tmp_path):
    repo = _git_repo(tmp_path, [("Grok Bot", NOW - dt.timedelta(hours=4), "box")])
    t = dt.datetime(2026, 12, 8, 17, 36, tzinfo=dt.timezone.utc)                            # 9:36 AM PT
    assert gate.decide("picks", repo, t)[0] is True
    assert gate.decide("picks", repo, t - dt.timedelta(hours=1))[0] is False                  # 8:36 AM PT
    (repo / "picks.json").write_text(json.dumps({"date": "2026-12-08", "picks": [], "updated_at": "x"}))
    run, why = gate.decide("picks", repo, t)
    assert run is False and "box already posted" in why
    (repo / "picks.json").write_text(json.dumps({"date": "2026-12-08", "picks": [], "source": "github-backup", "card": "midnight"}))
    assert gate.decide("picks", repo, t)[0] is True


def _cand(**kw):
    r = {"market": "spread", "price": -110.0, "line": 4.5, "line_value": 4.5, "side": "A Team", "matchup": "A Team at B Team",
         "sport_up": "NCAAB", "tip": NOW + dt.timedelta(hours=5), "warnings": ""}
    r.update(kw)
    return r


def test_house_rule_filters():
    odds = {"game": "A Team at B Team", "consensus_spread": "B Team -4.5", "consensus_total": "141.5", "spread_range": "0.5",
            "total_range": "0.5", "status": "agree"}
    hr = early_picks.house_rule_reason
    assert hr(_cand(), odds, NOW) is None
    assert hr(_cand(tip=NOW - dt.timedelta(minutes=1)), odds, NOW) == "game started"
    assert hr(_cand(warnings="books split on spread"), odds, NOW) == "books split"
    assert hr(_cand(), dict(odds, status="books split"), NOW) == "books split"
    assert "books split" in hr(_cand(), dict(odds, spread_range="1.5"), NOW)
    assert "off the consensus" in hr(_cand(line=7.5, line_value=7.5), odds, NOW)
    assert "absurd total" in hr(_cand(market="total", side="Over", line=260, line_value=260), dict(odds, consensus_total="260"), NOW)
    assert hr(_cand(sport_up="NHL", line=-1.5, line_value=-1.5, side="B Team"),
              dict(odds, consensus_spread="B Team -1.5", spread_range="0"), NOW) == "no -1.5 puck lines"
    assert hr(_cand(sport_up="NHL", line=1.5, line_value=1.5), dict(odds, consensus_spread="B Team -1.5", spread_range="0"), NOW) is None
    assert hr(_cand(price=-160.0), odds, NOW) == "price worse than -150"
    assert hr(_cand(market="moneyline", price=-110.0), odds, NOW) is None
    assert hr(_cand(market="moneyline", price=-600.0), odds, NOW) == "moneyline favorite heavier than -500"
    assert hr(_cand(market="moneyline", price=350.0), odds, NOW) == "moneyline longshot worse than +300"


def test_card_caps_at_four_totals_low_and_one_per_game(monkeypatch):
    odds_games = []
    cands = []
    for i in range(7):
        g = f"A{i} at B{i}"
        odds_games.append({"game": g, "consensus_spread": f"B{i} -4.5", "consensus_total": "141.5", "spread_range": "0",
                           "total_range": "0", "status": "agree"})
        cands.append(_cand(matchup=g, side=f"A{i}", model_margin_home=8.0, p_model_raw=0.6, p_blended=0.55,
                           p_market_fair=0.5, ev_best=0.05, book="FanDuel", confidence="medium", risks=""))
    cands.insert(1, dict(cands[0], market="total", side="Over", line=141.5, line_value=141.5, model_total=150.0))
    cands[2] = dict(cands[2], market="total", side="Under", line=141.5, line_value=141.5, model_total=135.0, matchup="A1 at B1")
    monkeypatch.setattr(early_picks.bb, "build_candidates", lambda docs, run, now, s, d: (cands, [], []))
    doc = early_picks.build(Path("."), NOW, 4, "10am", docs={"odds_check": {"games": odds_games}}, run=object())
    assert len(doc["picks"]) == 4 and doc["source"] == "github-backup" and doc["card"] == "10am"
    assert len({p["game"] for p in doc["picks"]}) == 4
    tot = [p for p in doc["picks"] if p["pick"].startswith(("Over", "Under"))]
    assert tot and all(p["confidence"] == "Low" for p in tot)
    from betting_model.feed import validate
    assert validate("picks", doc) == []


# ------------------------------------------------------------------------------------------------ alerts: model agreement
def test_playbook_alert_needs_model_agreement():
    sk = []
    keep = bet_alerts.agreeing_only([{"game": "g1", "model_prob": 0.56, "market_prob": 0.5},
                                     {"game": "g2", "model_prob": 0.43, "market_prob": 0.5},
                                     {"game": "g3", "model_prob": None, "market_prob": 0.5}], sk)
    assert [a["game"] for a in keep] == ["g1"]
    assert any("disagrees" in w for _, w in sk) and any("no locksAI projection" in w for _, w in sk)


def test_alert_origin_marks_backup(monkeypatch):
    monkeypatch.setattr(bet_alerts, "ORIGIN", "github-backup")
    a = bet_alerts._mk("NCAAB", "A at B", "2026-12-08T16:00-08:00", "A +3", "spread", "away", 3.0, -110.0, "FanDuel",
                       "r", "Low", NOW, kind="value", playbook=None, model_prob=0.55, market_prob=0.5)
    assert a["origin"] == "github-backup" and bet_alerts.public_view(a)["id"] == a["id"]


# ------------------------------------------------------------------------------------------------ tracking origin
@pytest.fixture
def tdb(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, "DB", tmp_path / "tracking.sqlite")
    picks = tmp_path / "picks-log"
    picks.mkdir()
    monkeypatch.setattr(tracking, "PICKS_LOG", picks)
    monkeypatch.setattr(tracking, "FEED_PICKS", tmp_path / "none.json")
    snap = {"an_id": 7, "home": "B Team", "away": "A Team", "game": "A Team at B Team", "sport": "ncaab"}
    monkeypatch.setattr(tracking, "day_snapshots", lambda s, d, t: [snap])
    monkeypatch.setattr(tracking, "find_game", lambda snaps, g, s=None: snaps[0] if snaps else None)
    monkeypatch.setattr(tracking, "parse_pick", lambda text, g: {"market": "spread", "toward": "away", "line": 4.5})
    return picks


def _card(date, source=None, game="A Team at B Team", pick="A Team +4.5"):
    d = {"date": date, "picks": [{"sport": "NCAAB", "game": game, "pick": pick, "line": "+4.5", "price": "-110"}]}
    if source:
        d["source"] = source
    return d


def test_import_picks_origin_and_box_card_wins(tdb):
    (tdb / "2026-12-07.auto.json").write_text(json.dumps(_card("2026-12-07", "github-backup")))
    (tdb / "2026-12-08.auto.json").write_text(json.dumps(_card("2026-12-08", "github-backup", pick="A Team +5")))
    (tdb / "2026-12-08.json").write_text(json.dumps(_card("2026-12-08")))
    tracking.import_picks(dt.date(2026, 12, 9))
    df = tracking.load()
    assert set(zip(df.date, df.origin)) == {("2026-12-07", "github-backup"), ("2026-12-08", "locksai-box")}


def test_old_tracking_db_gets_origin_column_and_merge_is_column_safe(tmp_path, monkeypatch):
    old = tmp_path / "old.sqlite"
    con = sqlite3.connect(old)
    cols = [c for c in tracking.COLS if c != "origin"]
    con.execute(f"CREATE TABLE tracked ({', '.join(cols)}, PRIMARY KEY (key))")
    con.execute(f"INSERT INTO tracked (key, source, date) VALUES ('box-only', 'daily_pick', '2026-12-07')")
    con.commit()
    con.close()
    monkeypatch.setattr(tracking, "DB", tmp_path / "new.sqlite")
    tracking.add({"key": "backup-row", "source": "bet_alert", "date": "2026-12-08", "origin": "github-backup"})
    import engine_sync
    assert engine_sync._merge_tracking(old, tmp_path / "new.sqlite") == 1
    df = tracking.load()
    assert set(df.key) == {"box-only", "backup-row"}
    monkeypatch.setattr(tracking, "DB", old)
    tracking.connect().close()                     # migration adds the column to an old DB
    assert "origin" in tracking.load().columns


# ------------------------------------------------------------------------------------------------ line snapshots
def _lines_db(path: Path, times):
    linehistory.DB = path
    for t in times:
        linehistory.store(t, [{"sport": "ncaab", "an_id": 7, "home": "B", "away": "A", "spread_home": -4.5, "total": 141.5,
                               "books": {"15": {"spread_home": -4.5, "total": 141.5}}}])


def test_lines_export_import_roundtrip(tmp_path, monkeypatch):
    orig = linehistory.DB
    try:
        repo = _git_repo(tmp_path, [("Grok Bot", NOW - dt.timedelta(hours=6), "box")])
        src = tmp_path / "actions_lines.sqlite"
        _lines_db(src, ["2026-12-08T10:00:00Z", "2026-12-08T14:10:00Z", "2026-12-08T18:10:00Z"])
        out = tmp_path / "backup_lines.json.gz"
        r = lines_backup.export(repo, db=src, out=out, now=NOW)
        assert r["cons"] == 2 and r["snaps"] == 2                       # only rows since the box commit minus 2 h
        b1 = out.read_bytes()
        lines_backup.export(repo, db=src, out=out, now=NOW)
        assert out.read_bytes() == b1                                   # deterministic: no churn commits
        box = tmp_path / "box_lines.sqlite"
        _lines_db(box, ["2026-12-08T10:00:00Z"])
        got = lines_backup.import_rows(out, db=box)
        assert got["cons"] == 2 and got["snaps"] == 2
        assert lines_backup.import_rows(out, db=box)["cons"] == 0       # idempotent
    finally:
        linehistory.DB = orig


# ------------------------------------------------------------------------------------------------ catch-up
def test_catch_up_merges_grades_and_writes_summary(tmp_path, monkeypatch, tdb):
    orig_db = linehistory.DB
    try:
        t0 = NOW - dt.timedelta(hours=9)
        repo = _git_repo(tmp_path, [("Grok Bot", t0 - dt.timedelta(hours=1), "older box"), ("Grok Bot", t0, "box refresh"),
                                    ("locksAI bot", t0 + dt.timedelta(hours=1), "Automatic backup refresh"),
                                    ("locksAI bot", t0 + dt.timedelta(hours=5), "Automatic backup refresh"),
                                    ("locksAI bot", t0 + dt.timedelta(hours=6), "Automatic backup refresh")])
        eng_hist = repo / "engine" / "history"
        eng_hist.mkdir(parents=True)
        src = tmp_path / "actions_lines.sqlite"
        _lines_db(src, [(t0 + dt.timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%SZ") for h in (1, 5, 6)])
        lines_backup.export(repo, db=src, out=eng_hist / "backup_lines.json.gz", now=NOW)
        box_lines = tmp_path / "box_lines.sqlite"
        _lines_db(box_lines, ["2026-12-01T00:00:00Z"])
        monkeypatch.setattr(lines_backup, "FILE", eng_hist / "backup_lines.json.gz")

        a_dir, h_dir = tmp_path / "alerts", tmp_path / "history"
        a_dir.mkdir()
        h_dir.mkdir()
        monkeypatch.setattr(catch_up, "ALERTS_DIR", a_dir)
        monkeypatch.setattr(catch_up, "HIST_DIR", h_dir)
        monkeypatch.setattr(catch_up, "SUMMARY", a_dir / "catch_up_summary.json")
        monkeypatch.setattr(catch_up, "STATE", h_dir / "catch_up_state.json")
        from betting_model import totals_leans
        monkeypatch.setattr(totals_leans, "LOG_FILE", tmp_path / "no_leans.json")
        monkeypatch.setattr(tracking, "import_flags", lambda: 0)
        open_alert = dict(_alert("2026-12-08|NCAAB|a team at b team|spread", at="2026-12-08T08:10-08:00"),
                          tip_time="2026-12-08T19:00-08:00", date="2026-12-08", market="spread", toward="away",
                          line=4.5, price=-108.0)
        done_alert = dict(open_alert, id="2026-12-07|NCAAB|c at d|spread", game="C at D", date="2026-12-08",
                          tip_time="2026-12-08T09:00-08:00", alerted_at="2026-12-08T06:30-08:00")
        box_alert = dict(done_alert, id="2026-12-06|NCAAB|e at f|spread", origin="locksai-box", game="E at F",
                         alerted_at="2026-12-06T08:00-08:00")
        (a_dir / "bet_alerts_log.json").write_text(json.dumps({a["id"]: a for a in (open_alert, done_alert, box_alert)}))
        (a_dir / "push_log.json").write_text(json.dumps({open_alert["id"]: {"kind": "alerts", "title": "BET ALERT",
                                                                            "at": "2026-12-08T08:11-08:00"}}))
        (h_dir / "source_status.json").write_text(json.dumps({
            "ESPN scoreboards and scores": {"last_ok": (NOW - dt.timedelta(hours=3)).isoformat(), "last_ok_pt": "ok"},
            "BartTorvik": {"last_ok": "2026-12-07T10:00:00+00:00", "last_ok_pt": "Dec 7, 2:00 AM PT"}}))
        (tdb / "2026-12-08.auto.json").write_text(json.dumps(dict(_card("2026-12-08", "github-backup"), card="10am",
                                                                  picks=[dict(_card("2026-12-08")["picks"][0],
                                                                              tip_time="2026-12-08T19:30-08:00", book="FanDuel")])))

        def fake_settle(today):
            con = tracking.connect()
            n = con.execute("UPDATE tracked SET result='W', units=0.91, settled_at='now' WHERE game='C at D'").rowcount
            con.commit()
            con.close()
            return n
        monkeypatch.setattr(tracking, "settle", fake_settle)
        linehistory.DB = box_lines
        doc = catch_up.run(repo, now=NOW)
        assert doc is not None
        w = doc["offline_window"]
        assert w["backup_runs"] == 3 and w["hours"] == 6.0
        assert {a["id"] for a in doc["backup_alerts"]} == {open_alert["id"], done_alert["id"]}
        assert [p["key"] for p in doc["phone_pushes_sent"]] == [open_alert["id"]]
        assert len(doc["backup_picks"]) == 1 and doc["backup_picks"][0]["origin"] == "github-backup"
        assert {o["type"] for o in doc["open_to_recheck"]} == {"bet_alert", "backup_pick"}
        assert doc["results_graded"]["count"] == 1 and doc["results_graded"]["rows"][0]["origin"] == "github-backup"
        assert doc["results_graded"]["backup_record_all_time"]["wins"] == 1
        assert any("no backup refresh for 4.0 h" in g for g in doc["data_gaps"])
        assert any("BartTorvik" in g for g in doc["data_gaps"])
        assert doc["training_data"]["line_rows_imported"]["cons"] == 3
        # merged plays are what the playbook / recalibration read (tracking.load), lines are in the box's store
        df = tracking.load()
        assert (df.origin == "github-backup").sum() >= 2
        con = sqlite3.connect(box_lines)
        assert con.execute("SELECT count(*) FROM cons").fetchone()[0] == 4
        con.close()
        assert json.loads((a_dir / "catch_up_summary.json").read_text())["offline_window"]["backup_runs"] == 3
        assert catch_up.run(repo, now=NOW) is None                          # same window: handled once
    finally:
        linehistory.DB = orig_db


def test_catch_up_nothing_when_box_committed_last(tmp_path):
    repo = _git_repo(tmp_path, [("locksAI bot", NOW - dt.timedelta(hours=3), "backup"), ("Grok Bot", NOW, "box")])
    assert catch_up.offline_window(repo) is None

import pytest as _pytest_tot
from betting_model import trials as _trials_tot


@_pytest_tot.fixture(autouse=True)
def _allow_totals_legacy(monkeypatch):
    _orig = _trials_tot.is_live
    monkeypatch.setattr(_trials_tot, "is_live", lambda k: False if k == "totals_tracking_only" else _orig(k))
