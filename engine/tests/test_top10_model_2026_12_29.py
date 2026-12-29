import datetime as dt
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import best_bets as bb
from betting_model import top10, top10_shared

NOW = dt.datetime(2026, 12, 29, 8, 30, tzinfo=dt.timezone.utc)


def candidate(game, side, ok, ev=0.04, cal=0.02, market="spread", line="+3.5"):
    return {
        "sport": "ncaab", "sport_up": "NCAAB", "matchup": game, "side": side, "market": market,
        "line": line, "line_value": float(line) if market != "moneyline" else float("nan"),
        "price": -110, "book": "DraftKings", "p_model_raw": 0.7, "p_market_fair": 0.5,
        "p_blended": 0.54, "p_calibrated": 0.52 if cal > 0 else 0.5038,
        "ev_best": ev, "ev_calibrated": cal, "confidence": "low", "row_source": "model run",
        "gates": {"books": {"status": "pass" if ok else "fail", "why": "" if ok else "books differ"}},
        "gates_ok": ok,
        "gates_trial": {"books": {"status": "pass" if ok else "fail", "why": "" if ok else "books differ"}},
        "gates_trial_ok": ok, "risks": "none listed",
    }


def setup_repo(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "engine" / "history").mkdir(parents=True)
    games = []
    for i, away in enumerate(["First Team", "Second Team", "Third Team"]):
        games.append({"sport": "NCAAB", "game": f"{away} at Home {i}", "tip_time": "2026-12-29T17:00-08:00",
                      "edge_rank": i + 1, "edge_score": 100 - i, "edge_side": f"{away} +3.5",
                      "edge_market": "spread", "edge_points": 3.0, "edge_note": "Existing note."})
    stamp = "2026-12-29T08:20:00Z"
    (repo / "games.json").write_text(json.dumps({"updated_at": stamp, "games": games}))
    for name in ("model", "odds_check", "injuries"):
        (repo / f"{name}.json").write_text(json.dumps({"updated_at": stamp, "games": []}))
    cs = [
        candidate(games[2]["game"], "Third Team", False),
        candidate(games[0]["game"], "First Team", True),
        candidate(games[1]["game"], "Second Team", True, cal=-0.0254),
    ]
    for i, c in enumerate(cs, 1):
        c["rank_trial"] = i
        c["rank_control"] = 4 - i
    calls = []

    def fake(docs, run, now, *args, **kwargs):
        calls.append(kwargs)
        return [dict(c) for c in cs], [], []

    monkeypatch.setattr(bb, "build_candidates", fake)
    from betting_model import kenpom, odds_api_lines, ncaab_tiers
    monkeypatch.setattr(kenpom, "cached", lambda: {})
    monkeypatch.setattr(odds_api_lines, "enrich_copy", lambda doc, **kw: (doc, {}))
    monkeypatch.setattr(ncaab_tiers, "conference_map", lambda *a, **kw: {})
    return repo, games, calls


def test_publishes_model_order_and_gates_without_changing_legacy_games(tmp_path, monkeypatch):
    repo, games, calls = setup_repo(tmp_path, monkeypatch)
    # Avoid reading or publishing the machine's real reports in this isolated test.
    original = top10_shared.save
    monkeypatch.setattr(top10_shared, "save", lambda r, n: original(r, n, reports=repo.parent / "no-reports"))
    monkeypatch.setattr(bb, "load_model_run", lambda *a, **kw: pd.DataFrame())
    stats = top10.refresh(repo, NOW)
    assert stats == {"status": "ok", "plays": 3, "qualified": 2}
    doc = json.loads((repo / "games.json").read_text())
    assert doc["games"] == games
    assert doc["updated_at"] == "2026-12-29T08:20:00Z"
    plays = doc["top10"]["plays"]
    # Plays that cleared every check come first, highest value (after adjusting for past results) first.
    assert [p["game"] for p in plays] == [games[0]["game"], games[1]["game"], games[2]["game"]]
    assert [p["model_order"] for p in plays] == [1, 2, 3]
    assert plays[2]["label"] == "Skip" and plays[2]["score"] is None
    assert plays[0]["qualified"] and plays[0]["value_label"] == "+2.0% value" and not plays[0]["thin"]
    assert plays[1]["qualified"] and plays[1]["negative_value"] and plays[1]["thin"]
    assert plays[1]["value_label"] == "-2.5% value"
    assert plays[1]["summary"].startswith("Passed every check, but the value turns negative")
    assert plays[2]["control_order"] == 3
    assert plays[1]["calibrated_probability"] == 0.5038
    assert calls == [{"record": False, "include_staking": False, "repo": repo}]
    from betting_model import feed
    assert not any("top10" in e for e in feed.validate("games", doc))


def test_shared_model_output_is_used_when_backup_has_no_reports(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "engine").mkdir(parents=True)
    reports = tmp_path / "reports"
    f = reports / "2026-12-29" / "all_markets_2026-12-29.csv"
    f.parent.mkdir(parents=True)
    f.write_text("sport,matchup,market,ev_best\nncaab,A at B,spread,0.04\n")
    os.utime(f, (1000, 1000))
    from betting_model import ncaab_tiers
    monkeypatch.setattr(ncaab_tiers, "conference_map", lambda *a, **kw: {"duke": "ACC"})
    top10_shared.save(repo, NOW, reports=reports)
    path = repo / top10_shared.REL
    before = path.read_bytes()
    top10_shared.save(repo, NOW, reports=reports)
    assert path.read_bytes() == before

    cold = tmp_path / "cold"
    cold.mkdir()
    loaded = bb.load_model_run(NOW, reports=cold, repo=repo)
    assert loaded["matchup"].tolist() == ["A at B"]

    newer = cold / "2026-12-29" / f.name
    newer.parent.mkdir()
    newer.write_text("sport,matchup,market,ev_best\nncaab,C at D,spread,0.05\n")
    os.utime(newer, (2000, 2000))
    assert bb.load_model_run(NOW, reports=cold, repo=repo)["matchup"].tolist() == ["C at D"]
    top10_shared.save(repo, NOW, reports=cold)
    assert bb.load_model_run(NOW, reports=reports, repo=repo)["matchup"].tolist() == ["C at D"]


def test_failure_clears_old_recommendations_and_keeps_board(tmp_path, monkeypatch):
    repo, games, _ = setup_repo(tmp_path, monkeypatch)
    monkeypatch.setattr(top10_shared, "save", lambda *a, **kw: {})

    def fail(*a, **kw):
        raise RuntimeError("test failure")

    monkeypatch.setattr(top10, "build", fail)
    assert top10.refresh(repo, NOW)["status"] == "unavailable"
    doc = json.loads((repo / "games.json").read_text())
    assert doc["games"] == games
    assert doc["top10"]["plays"] == []


def test_actions_can_use_public_kenpom_without_login(tmp_path, monkeypatch):
    from betting_model import kenpom
    monkeypatch.setattr(kenpom, "RATINGS", tmp_path / "ratings.json")
    monkeypatch.setattr(kenpom, "STATUS", tmp_path / "status.json")
    monkeypatch.setattr(kenpom, "configured", lambda: False)
    monkeypatch.delenv("KENPOM_PUBLIC_OK", raising=False)
    teams = {str(i): {"rank": i + 1, "team": str(i), "adj_em": 1.0} for i in range(kenpom.MIN_TEAMS)}
    calls = []

    def fetch():
        calls.append(1)
        return teams, {"logged_in": False, "login_attempted": False, "client": "test", "http": 200}

    monkeypatch.setattr(kenpom, "fetch_live", fetch)
    monkeypatch.setenv("GITHUB_ACTIONS", "false")
    assert kenpom.load_ratings() == {}
    assert not calls
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    assert len(kenpom.load_ratings()) == kenpom.MIN_TEAMS
    assert len(calls) == 1
    assert len(kenpom.load_ratings()) == kenpom.MIN_TEAMS
    assert len(calls) == 1


def test_plain_english_details_drop_jargon_and_duplicates():
    assert top10.plain_detail("Sportsbook agreement: books differ by 1 on the spread (limit under 1)") == [
        "Sportsbooks disagree on the spread by 1 point."]
    assert top10.plain_detail("Starting goalies: goalies not both confirmed") == ["Starting goalies are not both confirmed yet."]
    assert top10.plain_detail("goalie: check the confirmed starter before betting") == ["Starting goalies are not both confirmed yet."]
    weather = top10.plain_detail(
        "tz shift +0.44 pts (margin); kickoff weather 56F, wind 7 mph, precip 0.0 mm; "
        "Weather: 7 mph wind (gusts 15), 56°F (outdoor, no total adjustment)")
    assert weather == ["Kickoff weather: 56°F, wind 7 mph, no rain.",
                       "Travel across time zones shifts the projection by 0.4 points."]
    assert top10.plain_detail("Past results: ncaab spread fav has lost on our own record (learned 2026-12-14, probation)") == [
        "College basketball favorites on spreads have lost money on our own record."]
    joined = top10.plain_detail("Flames questionable: Zayne Parekh; goalies not both confirmed; situational factors +0.14 (home view)")
    assert joined[0] == "Flames has a questionable player: Zayne Parekh."
    assert not any("home view" in x for x in joined)
    assert top10.dedupe(["Starting goalies are not both confirmed yet.", "starting goalies are not both confirmed yet"]) == [
        "Starting goalies are not both confirmed yet."]
