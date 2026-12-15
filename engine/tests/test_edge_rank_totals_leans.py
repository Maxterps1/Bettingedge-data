"""edge_rank.py (games.json edge_* fields), totals_leans.py (model.json totals_leans), the totals_leans results category
and totals_backtest.grade()."""
import datetime as dt
import json
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from betting_model import edge_rank as er  # noqa: E402
from betting_model import feed, totals_leans as tl, tracking  # noqa: E402
import totals_backtest as tb  # noqa: E402

PT = ZoneInfo("America/Los_Angeles")
NOW = dt.datetime(2026, 12, 8, 9, 0, tzinfo=PT)


def game(away="Aaa Wolves", home="Bbb Tigers", sport="NCAAB", margin=-5.0, mtotal=140.0, spread="-5.0", total="140.0",
         tip="2026-12-08T16:00-08:00"):
    h = f"{home} {margin:+.1f}"          # spread notation for the named team: negative = favored
    return {"sport": sport, "game": f"{away} at {home}", "tip_time": tip, "locksai_margin": h, "locksai_total": f"{mtotal:.1f}",
            "locksai_win_prob_home": "70%", "market_spread": spread, "market_total": total, "agreement": "agree"}


def odds_for(g, status="agree", books="6", rng="0", trange="0"):
    away, home = g["game"].split(" at ")
    return {"sport": g["sport"], "game": g["game"], "tip_time": g["tip_time"], "consensus_spread": f"{home} {g['market_spread']}",
            "consensus_total": g["market_total"], "spread_range": rng, "total_range": trange, "books_quoted": books,
            "status": status, "lines": []}


def inj_for(g, notes=()):
    return {"sport": g["sport"], "game": g["game"], "notes": list(notes)}


def doc(*games):
    return {"updated_at": "2026-12-08T16:00:00Z", "games": list(games)}


def run(g, odds=True, inj=True, **kw):
    d = doc(g)
    od = {"updated_at": "2026-12-08T16:30:00Z", "games": [odds_for(g, **kw)]} if odds else {"updated_at": "2026-12-08T16:30:00Z", "games": []}
    ij = {"updated_at": "x", "games": [inj_for(g)]} if inj else {"updated_at": "x", "games": []}
    er.rank_doc(d, od, ij, now=dt.datetime(2026, 12, 8, 17, 0, tzinfo=dt.timezone.utc))
    return d["games"][0]


# ---------------------------------------------------------------------------------------------- edge_rank
def test_fields_added_and_existing_keys_untouched():
    g = game(margin=-8.0)   # model likes the home team by 8 vs market -5: spread edge on the home side
    before = dict(g)
    out = run(g)
    for k, v in before.items():
        assert out[k] == v
    assert list(out)[:9] == feed.GAME_KEYS and list(out)[9:] == feed.EDGE_KEYS
    assert out["edge_rank"] == 1 and isinstance(out["edge_score"], int) and 0 <= out["edge_score"] <= 100
    assert out["edge_market"] in ("spread", "total") and isinstance(out["edge_points"], float)
    assert feed.validate("games", {"updated_at": "2026-12-08T00:00:00Z", "games": [out]}) == []


def test_no_market_gets_no_rank_and_validates():
    g = game(spread="", total="")
    out = run(g)
    assert not any(k in out for k in feed.EDGE_KEYS)
    assert feed.validate("games", {"updated_at": "2026-12-08T00:00:00Z", "games": [out]}) == []


def test_huge_spread_is_shrunk_versus_same_gap_on_a_normal_spread():
    small = run(game(margin=-8.0, spread="-5.0", total="", mtotal=140.0))
    # same 3-point model-vs-market gap on a 44.5-point spread
    huge = run(game(margin=-47.5, spread="-44.5", total="", mtotal=140.0))
    assert small["edge_score"] > huge["edge_score"] * 3
    assert "huge" in huge["edge_note"] and huge["edge_market"] == "spread"
    assert er.size_factor("ncaab", "spread", -44.5) == pytest.approx(0.2, abs=0.06)
    assert er.size_factor("ncaab", "spread", -5.0) == 1.0 and er.size_factor("ncaab", "total", -44.5) == 1.0


def test_gap_factor_shrinks_oversized_gaps_but_not_normal_ones():
    assert er.gap_factor("ncaab", "spread", 4) == 1.0 and er.gap_factor("ncaab", "spread", 12) == pytest.approx(0.5)
    assert er.gap_factor("nba", "total", 16) < er.gap_factor("nba", "total", 9) < 1.0


def test_split_stale_and_missing_lines_lower_the_score():
    g = game(margin=-8.0, total="")
    base = run(g)["edge_score"]
    assert run(g, status="books split")["edge_score"] < base * 0.6
    assert run(g, books="2")["edge_score"] < base
    assert run(g, rng="1.5")["edge_score"] < base
    assert run(g, odds=False)["edge_score"] < base
    # odds feed disagrees with games.json by 2 points: stale number
    d = doc(g)
    o = odds_for(g)
    o["consensus_spread"] = f"Bbb Tigers {-3.0}"
    er.rank_doc(d, {"updated_at": "2026-12-08T16:30:00Z", "games": [o]}, {"games": [inj_for(g)]}, now=dt.datetime(2026, 12, 8, 17, tzinfo=dt.timezone.utc))
    assert d["games"][0]["edge_score"] < base * 0.7 or "disagree" in d["games"][0]["edge_note"]


def test_injury_and_goalie_uncertainty_lower_the_score():
    g = game(margin=-8.0, total="")
    d = doc(g)
    notes = [{"team": "Bbb Tigers", "player": "P", "status": "GTD", "play_prob": "50%", "impact": "-2.0 pts"}]
    er.rank_doc(d, {"updated_at": "x", "games": [odds_for(g)]}, {"games": [inj_for(g, notes)]}, now=NOW)
    assert d["games"][0]["edge_score"] < run(g)["edge_score"]
    assert er.injury_factor("nba", None)[0] == 0.92 and er.injury_factor("nhl", None)[0] == 0.95
    # an 'estimate' of a bench player missing a game with no impact is not counted
    est = [{"team": "T", "player": "P", "status": "Not on report, missed last 1 game (estimate)", "play_prob": "47%", "impact": "-0.0 pts"}]
    assert er.injury_factor("nba", {"notes": est})[0] == 1.0


def test_rank_orders_by_score_per_pacific_date_across_sports():
    a = game("A1 X", "H1 Y", margin=-9.0, spread="-5.0", total="")
    b = game("A2 X", "H2 Y", margin=-6.0, spread="-5.0", total="")
    c = game("A3 X", "H3 Y", sport="NBA", margin=-10.0, spread="-5.0", total="")
    nxt = game("A4 X", "H4 Y", margin=-9.0, spread="-5.0", total="", tip="2026-12-09T16:00-08:00")
    d = doc(a, b, c, nxt)
    odds = {"updated_at": "2026-12-08T16:30:00Z", "games": [odds_for(x) for x in (a, b, c, nxt)]}
    er.rank_doc(d, odds, {"games": [inj_for(x) for x in (a, b, c, nxt)]}, now=dt.datetime(2026, 12, 8, 17, tzinfo=dt.timezone.utc))
    today = sorted([g for g in d["games"] if g["tip_time"].startswith("2026-12-08")], key=lambda g: g["edge_rank"])
    assert [g["edge_rank"] for g in today] == [1, 2, 3]
    assert [g["edge_score"] for g in today] == sorted([g["edge_score"] for g in today], reverse=True)
    assert [g["edge_rank"] for g in d["games"] if g["tip_time"].startswith("2026-12-09")] == [1]   # rank restarts each day


def test_nba_total_overs_are_discounted_unders_are_not():
    assert er.side_factor("ncaab", "total", "Over") == 0.85 and er.side_factor("ncaab", "total", "Under") == 1.0
    assert er.side_factor("nhl", "total", "Over") == 1.0 and er.side_factor("nba", "spread", "Over") == 1.0


def test_short_names():
    assert er.short_name("UMBC Retrievers", "ncaab") == "UMBC"
    assert er.short_name("Cornell Big Red", "ncaab") == "Cornell"
    assert er.short_name("Mississippi Valley State Delta Devils", "ncaab") == "Mississippi Valley State"
    assert er.short_name("Atlanta Hawks", "nba") == "Hawks" and er.short_name("Portland Trail Blazers", "nba") == "Trail Blazers"


def test_rank_feed_writes_once_and_is_idempotent(tmp_path):
    g = game(margin=-8.0)
    (tmp_path / "games.json").write_text(json.dumps(doc(g)))
    (tmp_path / "odds_check.json").write_text(json.dumps({"updated_at": "2026-12-08T16:30:00Z", "games": [odds_for(g)]}))
    (tmp_path / "injuries.json").write_text(json.dumps({"updated_at": "x", "games": [inj_for(g)]}))
    now = dt.datetime(2026, 12, 8, 17, tzinfo=dt.timezone.utc)
    assert er.rank_feed(tmp_path, now)["changed"] is True
    assert er.rank_feed(tmp_path, now)["changed"] is False
    saved = json.loads((tmp_path / "games.json").read_text())
    assert saved["updated_at"] == "2026-12-08T16:00:00Z" and "edge_rank" in saved["games"][0]
    assert feed.validate("games", saved) == []


def test_validation_rejects_partial_or_bad_edge_fields():
    out = run(game(margin=-8.0))
    bad = dict(out)
    del bad["edge_note"]
    assert feed.validate("games", {"updated_at": "2026-12-08T00:00:00Z", "games": [bad]})
    bad2 = dict(out, edge_score=140)
    assert any("edge_score" in e for e in feed.validate("games", {"updated_at": "2026-12-08T00:00:00Z", "games": [bad2]}))
    bad3 = dict(out, edge_market="moneyline")
    assert any("edge_market" in e for e in feed.validate("games", {"updated_at": "2026-12-08T00:00:00Z", "games": [bad3]}))


def test_finalize_feeds_runs_the_ranking(tmp_path):
    g = game(margin=-8.0, tip="2099-01-01T16:00-08:00")
    (tmp_path / "games.json").write_text(json.dumps(doc(g)))
    (tmp_path / "odds_check.json").write_text(json.dumps({"updated_at": "2026-12-08T16:30:00Z", "games": [odds_for(g)]}))
    (tmp_path / "model.json").write_text(json.dumps({"updated_at": "2026-12-08T16:00:00Z", "model": "locksAI",
                                                     "record": {"wins": 0, "losses": 0, "pushes": 0, "last7": {"wins": 0, "losses": 0, "pushes": 0}}, "flags": []}))
    st = feed.finalize_feeds(tmp_path)
    assert st["edge_rank"]["ranked"] == 1 and st["totals_leans"]["leans"] == 0
    assert "edge_rank" in json.loads((tmp_path / "games.json").read_text())["games"][0]
    assert json.loads((tmp_path / "model.json").read_text())["totals_leans"] == []


# ---------------------------------------------------------------------------------------------- totals leans
def lean_game(mt="130.0", market="140.0", sport="NCAAB", tip="2026-12-08T16:00-08:00"):
    return game(sport=sport, mtotal=float(mt), total=market, tip=tip)


def leans(g, now=NOW, **kw):
    return tl.build_leans(doc(g), {"games": [odds_for(g, **kw)]}, now)


def test_rule_selects_ncaab_unders_4_to_10_below_market():
    out = leans(lean_game("134.0", "140.0"))
    assert len(out) == 1
    r = out[0]
    assert list(r) == feed.LEAN_KEYS
    assert (r["side"], r["line"], r["price"], r["model_total"], r["market_total"], r["gap"]) == ("Under", "140", "-110", "134.0", "140", "6.0")
    assert r["confidence"] == "low" and r["status"] == "unproven, tracking only"
    assert leans(lean_game("136.5", "140.0")) == []          # gap 3.5: below the rule
    assert leans(lean_game("134.0", "140.0"))                # gap 6
    assert leans(lean_game("129.0", "140.0")) == []          # gap 11: treated as a data problem
    assert leans(lean_game("146.0", "140.0")) == []          # Over side: no rule for it
    # since 2026-12-15 every major sport is tracked with its own gap (NBA 6 to 15)
    assert leans(lean_game("134.0", "140.0", sport="NBA"))[0]["sport"] == "NBA"
    assert leans(lean_game("135.0", "140.0", sport="NBA")) == []
    assert leans(lean_game("134.0", "140.0", sport="UFC")) == []


def test_rule_excludes_split_thin_wide_started_and_unpriced():
    g = lean_game("134.0", "140.0")
    assert leans(g, status="books split") == []
    assert leans(g, books="2") == []
    assert leans(g, trange="2") == []
    assert leans(g, now=dt.datetime(2026, 12, 8, 17, 0, tzinfo=PT)) == []           # tip passed
    assert tl.build_leans(doc(g), {"games": []}, NOW) == []                           # no odds row


def test_refresh_writes_model_json_and_validates(tmp_path):
    g = lean_game("134.0", "140.0")
    (tmp_path / "games.json").write_text(json.dumps(doc(g)))
    (tmp_path / "odds_check.json").write_text(json.dumps({"updated_at": "x", "games": [odds_for(g)]}))
    (tmp_path / "model.json").write_text(json.dumps({"updated_at": "2026-12-08T16:00:00Z", "model": "locksAI",
                                                     "record": {"wins": 2, "losses": 8, "pushes": 0, "last7": {"wins": 2, "losses": 8, "pushes": 0}}, "flags": []}))
    log = tmp_path / "log.json"
    r = tl.refresh_totals_leans(tmp_path, log, NOW)
    assert r == {"leans": 1, "logged": 1, "changed": True}
    m = json.loads((tmp_path / "model.json").read_text())
    assert m["updated_at"] == "2026-12-08T16:00:00Z" and len(m["totals_leans"]) == 1 and "unproven" in m["totals_leans_note"]
    assert feed.validate("model", m) == []
    again = tl.refresh_totals_leans(tmp_path, log, NOW)
    assert again == {"leans": 1, "logged": 0, "changed": False}                         # idempotent, logged once per game and day
    assert len(json.loads(log.read_text())) == 1


def test_tracking_imports_and_grades_totals_leans_as_their_own_category(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, "DB", tmp_path / "t.sqlite")
    log = tmp_path / "log.json"
    tl.log_leans(leans(lean_game("134.0", "140.0")), log, NOW)
    assert tracking.import_totals_leans(log) == 1 and tracking.import_totals_leans(log) == 0
    r = tracking.load().iloc[0]
    assert r.source == "totals_lean" and r.market == "total" and r.toward == "under" and r.line == 140.0 and r.price == -110
    s = tracking.settle_row(r, {"home_score": 65, "away_score": 70, "total": 138.5})      # 135 total: Under 140 wins
    assert s["result"] == "W" and s["units"] == pytest.approx(0.909) and s["clv"] == pytest.approx(1.5)
    tracking.connect().execute("UPDATE tracked SET result='W', units=0.909, clv_text='+1.5 pts' WHERE key=?", (r.key,)).connection.commit()
    summ = tracking.summary(dt.date(2026, 12, 9))
    assert summ["by_category"]["totals_leans"]["wins"] == 1 and summ["by_category"]["totals_leans"]["plays"] == 1
    assert summ["recent_all"][0]["category"] == "totals_leans" and "unproven" in summ["recent_all"][0]["pick"]
    assert summ["record"]["wins"] == 0                                                   # not in the main record
    from betting_model import results_feed
    rec = results_feed.build_records(summ)
    assert list(rec) == list(feed.RECORD_CATEGORIES) and rec["totals_leans"]["label"].startswith("Totals leans")


# --------------------------------------------------------------------------------------------- totals_backtest
def test_backtest_grade_buckets_units_and_pushes():
    df = pd.DataFrame({"proj_total": [145.0, 130.0, 140.0, 150.0], "total": [140.0, 140.0, 140.0, 140.0],
                       "home_score": [75, 70, 70, 60], "away_score": [70, 65, 70, 70]})
    g = tb.grade(df)
    # row0: over (gap +5), actual 145 > 140 W; row1: under (gap -10), 135 < 140 W; row2: gap 0 -> under, actual 140 push; row3: over, 130 < 140 L
    assert list(g.outcome) == ["W", "W", "P", "L"]
    assert list(g.side) == ["over", "under", "under", "over"]
    s = tb.summarize(g)
    assert (s["wins"], s["losses"], s["pushes"]) == (2, 1, 1) and s["units"] == pytest.approx(2 * 100 / 110 - 1, abs=0.01)
    rows = tb.bucket_table(g)
    assert [r["bucket"] for r in rows] == ["0-2", "2-4", "4-6", "6+"] and rows[2]["n"] == 1 and rows[3]["n"] == 2
    assert tb.BREAKEVEN == pytest.approx(0.5238, abs=1e-4)
