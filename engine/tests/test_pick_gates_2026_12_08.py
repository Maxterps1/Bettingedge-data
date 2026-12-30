"""pick_gates.py: one fixture per gate, the one-pick-per-game rule, and the gates wired into best_bets.py, the backup picks
card (ci/early_picks.py) and bet alerts (bet_alerts.py). Gates never change a probability."""
import datetime as dt
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ci"))

import bet_alerts as ba  # noqa: E402
import best_bets as bb  # noqa: E402
import early_picks as ep  # noqa: E402
from betting_model import pick_gates as pg  # noqa: E402
from betting_model.feed import validate  # noqa: E402
from betting_model.source_merge import CONFLICT  # noqa: E402

PT = ZoneInfo("America/Los_Angeles")
NOW = dt.datetime(2026, 12, 8, 17, 0, tzinfo=dt.timezone.utc)      # 9:00 AM PT
TIP = dt.datetime(2026, 12, 8, 16, 0, tzinfo=PT)
FRESH = "2026-12-08T16:00:00Z"


def lines(n=4, spread="Home U -4.5", total="143.5", price="-110"):
    return [{"book": f"B{i}", "via": "x", "spread": spread, "spread_odds": price, "total": total, "over_odds": "-110",
             "moneyline_home": "-190", "moneyline_away": "+160"} for i in range(n)]


def odds(sport="NCAAB", status="agree", books=4, spread_range="0", total_range="0", ls=None):
    return {"sport": sport, "game": "Away U at Home U", "tip_time": "2026-12-08T16:00-08:00", "consensus_spread": "Home U -4.5",
            "consensus_total": "143.5", "spread_range": spread_range, "total_range": total_range, "books_quoted": str(books),
            "lines": ls if ls is not None else lines(), "status": status}


def note(player, status, pp, impact, team="Home U"):
    return {"team": team, "player": player, "status": status, "play_prob": pp, "impact": impact}


def inj(*notes):
    return {"sport": "NBA", "game": "Away U at Home U", "notes": list(notes)}


def cand(**kw):
    base = dict(matchup="Away U at Home U", sport_up="NBA", market="spread", side="Away U", line_value=4.5, price=-110.0,
                tip=TIP, p_model_raw=0.60, p_blended=0.55, p_market_fair=0.50, row_source="model run", external_check="",
                warnings="")
    base.update(kw)
    return base


def gates(r=None, o="default", i="default", age=1.0):
    r = r or cand()
    o = odds() if o == "default" else o
    i = inj(note("Star Guy", "Out", "0%", "-2.5 pts")) if i == "default" else i
    return pg.candidate_gates(r, o, i, NOW, age)


def st(g, name):
    return g[name]["status"]


# ------------------------------------------------------------------------------------------------ one fixture per gate
def test_all_clear():
    g = gates(i=inj(note("Bench Guy", "Not on report, missed last 1 game (estimate)", "47%", "-0.0 pts")))
    assert pg.all_pass(g), g
    assert st(g, "goalie") == "na"


def test_gate_started():
    assert st(gates(cand(tip=NOW - dt.timedelta(minutes=1))), "started") == "fail"
    assert st(gates(), "started") == "pass"


def test_gate_books_status_and_range():
    for status in ("books split", "source conflict"):
        assert st(gates(o=odds(status=status)), "books") == "fail"
    thr = CONFLICT["nba"]
    assert st(gates(o=odds(sport="NBA", spread_range=str(thr))), "books") == "fail"        # at the CONFLICT threshold
    assert st(gates(o=odds(sport="NBA", spread_range=str(thr - 0.5))), "books") == "pass"
    # the total range matters only for totals; NHL uses its tighter 0.5 threshold
    t = cand(market="total", side="Over", line_value=143.5, sport_up="NHL")
    assert st(gates(t, o=odds(sport="NHL", total_range="0.5")), "books") == "fail"
    assert st(gates(cand(sport_up="NHL"), o=odds(sport="NHL", total_range="0.5")), "books") == "pass"
    assert st(gates(o=None), "books") == "fail"


def test_gate_agreement_books_number_and_probability():
    assert st(gates(o=odds(books=2)), "agreement") == "fail"                       # fewer than 3 books
    assert st(gates(o=odds(ls=lines(1))), "agreement") == "fail"                   # only one book at the number
    assert st(gates(o=odds(ls=lines(4, spread="Home U -5.5"))), "agreement") == "fail"   # nobody at this number
    assert st(gates(cand(p_model_raw=0.49)), "agreement") == "fail"                # model does not beat no-vig market
    assert st(gates(cand(p_blended=0.49)), "agreement") == "fail"
    assert st(gates(cand(row_source="feed screen")), "agreement") == "fail"        # market assumed 50%
    g = gates()
    assert st(g, "agreement") == "pass" and "4 of 4 books" in g["agreement"]["why"]


def test_gate_agreement_totals_and_moneyline_count_books():
    t = cand(market="total", side="Over", line_value=143.5)
    assert st(gates(t), "agreement") == "pass"
    assert st(gates(cand(market="total", side="Over", line_value=144.5)), "agreement") == "fail"
    ml = cand(market="moneyline", side="Away U", line_value=float("nan"))
    assert st(gates(ml), "agreement") == "pass"


def test_gate_other_models():
    assert st(gates(cand(external_check="T-Rank sides with market")), "other_models") == "fail"
    assert st(gates(cand(external_check="T-Rank agrees; ESPN BPI sides with market")), "other_models") == "fail"
    assert st(gates(cand(external_check="T-Rank agrees")), "other_models") == "pass"
    assert st(gates(cand(external_check="")), "other_models") == "pass"            # no data is neutral


def test_gate_injury_open_question_and_missing_data():
    q = inj(note("Star Guy", "Questionable", "50%", "-2.5 pts"))
    assert st(gates(i=q), "injury") == "fail"
    assert st(gates(i=inj(note("Star Guy", "GTD", "60%", "-0.4 pts"))), "injury") == "fail"          # rotation player
    assert st(gates(i=inj(note("Role Guy", "Doubtful", "20%", "n/a"))), "injury") == "fail"          # model has no value for him
    assert st(gates(i=inj(note("Deep Bench", "GTD", "60%", "-0.1 pts"))), "injury") == "pass"       # below the impact threshold
    assert st(gates(i=inj(note("Star Guy", "Out", "0%", "-2.5 pts"))), "injury") == "warn"           # reflected, but large
    assert st(gates(i=inj(note("Star Guy", "Out", "0%", "-0.4 pts"))), "injury") == "pass"
    assert st(gates(i=inj(note("Guy", "Day-To-Day", "3%", "-0.6 pts"))), "injury") == "pass"         # model treats as out
    assert st(gates(i=None), "injury") == "fail"                                                     # NBA needs injury data
    assert st(gates(cand(sport_up="NCAAB"), i=None), "injury") == "warn"                             # college: no reports exist
    g = gates(cand(sport_up="NCAAB"), i=inj(note("X", "Not on report, missed last 3 games (estimate)", "10%", "-0.0 pts")))
    assert st(g, "injury") == "warn"
    assert st(gates(i=q, age=13.0), "injury") == "fail"
    assert st(gates(i=inj(), age=13.0), "injury") == "fail"                                          # stale feed


def test_gate_goalie_nhl():
    hock = cand(sport_up="NHL", market="total", side="Under", line_value=6.0)
    o = odds(sport="NHL", ls=lines(4, total="6"))
    both = inj(note("G One (G)", "Starter Confirmed", "97%", "+0.2 goals", "Home U"),
               note("G Two (G)", "Starter Confirmed", "97%", "-0.1 goals", "Away U"))
    assert st(gates(hock, o, both), "goalie") == "pass"
    unconf = inj(note("G One (G)", "Starter Confirmed", "97%", "+0.2 goals", "Home U"),
                 note("G Two (G)", "Starter Unconfirmed", "60%", "-0.1 goals", "Away U"))
    assert st(gates(hock, o, unconf), "goalie") == "fail"
    one = inj(note("G One (G)", "Starter Confirmed", "97%", "+0.2 goals", "Home U"))
    assert st(gates(hock, o, one), "goalie") == "fail"                          # other team's goalie not listed
    assert st(gates(hock, o, inj(note("Skater", "Out", "0%", "-0.04 goals"))), "goalie") == "fail"   # no goalie data
    assert st(gates(cand(sport_up="NHL", warnings="goalies not both confirmed"), o, both), "goalie") == "fail"
    assert st(gates(), "goalie") == "na"


def test_gate_price_near_minus_110():
    assert st(gates(cand(price=-120.0)), "price") == "pass"
    assert st(gates(cand(price=-121.0)), "price") == "fail"
    assert st(gates(cand(price=-150.0)), "price") == "fail"
    assert st(gates(cand(price=130.0)), "price") == "pass"


def test_one_pick_per_game_no_correlated_pair():
    a = cand(market="spread")
    b = cand(market="total", side="Over", line_value=143.5)
    c = cand(matchup="Other U at Another U")
    kept, dropped = pg.select_one_per_game([a, b, c], 4)
    assert kept == [a, c] and len(dropped) == 1 and "one pick per game" in dropped[0][1]
    kept, _ = pg.select_one_per_game([a, c], 1)
    assert kept == [a]


def test_gates_do_not_touch_probabilities():
    r = cand()
    before = {k: r[k] for k in ("p_model_raw", "p_blended", "p_market_fair", "price")}
    gates(r)
    assert {k: r[k] for k in before} == before


# ------------------------------------------------------------------------------------------- wired into best_bets.py
def _docs(injuries=None, status="agree"):
    game = "Away U at Home U"
    return {
        "games": {"updated_at": FRESH, "games": [{"sport": "NCAAB", "game": game, "tip_time": "2026-12-08T15:00-08:00",
                                                   "locksai_margin": "Home U -12.0", "locksai_total": "150.0",
                                                   "locksai_win_prob_home": "80%", "market_spread": "-4.5",
                                                   "market_total": "143.5", "agreement": "disagree"}]},
        "odds_check": {"updated_at": FRESH, "games": [odds(status=status)]},
        "model": {"updated_at": FRESH, "flags": []},
        "picks": {"date": "2026-12-03", "updated_at": "2026-12-03T18:00:00Z", "picks": []},
        "moves": {"updated_at": FRESH, "moves": []},
        "injuries": {"updated_at": FRESH, "games": injuries or []},
    }


def test_best_bets_reports_gates_per_candidate():
    c, _, _ = bb.build_candidates(_docs(), pd.DataFrame(), NOW, min_ev=0.0)
    assert c and "gates" in c[0] and set(c[0]["gates"]) == set(pg.GATES)
    assert c[0]["gates_ok"] is False                          # feed screen: market probability only assumed
    assert st(c[0]["gates"], "agreement") == "fail"
    out = bb.render(c, [], [], 5, NOW)
    assert "Gates:" in out and "FAIL" in out


# --------------------------------------------------------------------------------------------- backup picks card
def _run_row(matchup="Away U at Home U", sport="NBA", **kw):
    away, _, home = matchup.partition(" at ")
    r = cand(sport_up=sport, sport=sport.lower(), matchup=matchup, side=away, model_total=150.0, model_margin_home=-9.0,
             book="B1", confidence="low", ev_best=0.04, line="+4.5", warnings="", risks="", flagged=True)
    r.update(kw)
    return r


def _odds_for(matchup, sport="NBA"):
    away, _, home = matchup.partition(" at ")
    return odds(sport=sport, ls=lines(4, spread=f"{home} -4.5")) | {"game": matchup}


BENCH = inj(note("Bench", "Not on report (estimate)", "10%", "-0.0 pts"))


def _gated(matchup, injuries, **kw):
    r = _run_row(matchup, **kw)
    r["gates"] = pg.candidate_gates(r, _odds_for(matchup, r["sport_up"]), injuries, NOW, 1)
    r["gates_ok"] = pg.all_pass(r["gates"])
    r["tip"] = TIP
    return r


def test_early_picks_skips_failed_gates_and_publishes_fewer(monkeypatch):
    good = _gated("Good A at Good B", BENCH)
    bad = _gated("Bad A at Bad B", inj(note("Star", "Questionable", "50%", "-3 pts")))
    assert good["gates_ok"] and not bad["gates_ok"]
    monkeypatch.setattr(bb, "build_candidates", lambda *a, **k: ([bad, good], [], []))
    docs = {"odds_check": {"games": [_odds_for("Good A at Good B"), _odds_for("Bad A at Bad B")]}}
    sk, rep = [], {}
    doc = ep.build(Path("."), NOW, 4, "10am", docs=docs, run=pd.DataFrame(), skipped=sk, report=rep)
    assert [p["game"] for p in doc["picks"]] == ["Good A at Good B"], sk
    assert any("Bad A" in g and "injury" in w for g, w in sk)
    p = doc["picks"][0]
    assert "short on purpose" in p["risk"] and "Cleared the cross-checks" in p["reasoning"]
    assert validate("picks", doc) == []
    assert rep["kept"] == 1 and "short on purpose" in rep["note"]
    # without the gates (the old behaviour) both plays would go out
    old = ep.build(Path("."), NOW, 4, "10am", docs=docs, run=pd.DataFrame(), skipped=[], use_gates=False)
    assert len(old["picks"]) == 2


def test_early_picks_empty_card_when_nothing_passes(monkeypatch):
    bad = _gated("Away U at Home U", None, price=-140.0)
    assert not bad["gates_ok"]
    monkeypatch.setattr(bb, "build_candidates", lambda *a, **k: ([bad], [], []))
    rep = {}
    doc = ep.build(Path("."), NOW, 4, "10am", docs={"odds_check": {"games": [_odds_for("Away U at Home U")]}},
                   run=pd.DataFrame(), skipped=[], report=rep)
    assert doc["picks"] == [] and "empty on purpose" in rep["note"]


def test_early_picks_one_pick_per_game(monkeypatch):
    from betting_model import trials as _trials
    _orig = _trials.is_live
    monkeypatch.setattr(_trials, "is_live", lambda k: False if k == "totals_tracking_only" else _orig(k))
    a = _gated("Away U at Home U", BENCH, sport="NCAAB")
    b = _gated("Away U at Home U", BENCH, sport="NCAAB", market="total", side="Over", line_value=143.5, line="143.5")
    monkeypatch.setattr(bb, "build_candidates", lambda *a_, **k: ([a, b], [], []))
    sk = []
    doc = ep.build(Path("."), NOW, 4, "10am", docs={"odds_check": {"games": [_odds_for("Away U at Home U")]}},
                   run=pd.DataFrame(), skipped=sk)
    assert len(doc["picks"]) == 1 and any("one pick per game" in w for _, w in sk), sk


def test_early_picks_confidence_never_above_low_medium_and_low_on_warning():
    good = _gated("Away U at Home U", BENCH, confidence="medium")
    assert good["gates_ok"] and ep.to_pick(good, NOW)["confidence"] == "Low-medium"
    warn = _gated("Away U at Home U", None, sport="NCAAB", confidence="medium")     # NCAAB, no injury data: warn
    p = ep.to_pick(warn, NOW)
    assert p["confidence"] == "Low" and "injury" in p["risk"].lower()


# ----------------------------------------------------------------------------------------------------- bet alerts
def qgame(total=None, spread_home=-4.5, odds_home=-110, odds_away=-110, books=(68, 69, 71)):
    return {"books": {b: {"spread_home": spread_home, "spread_odds_home": odds_home, "spread_odds_away": odds_away,
                           "total": total, "over_odds": -110, "under_odds": -110} for b in books}}


def test_value_alert_gates():
    base = {"matchup": "Away U at Home U", "market": "spread", "side": "Away U", "line_value": 4.5, "p_blended": 0.58,
            "p_model_raw": 0.62, "p_market_fair": 0.5, "p_push": 0.0, "confidence": "medium", "row_source": "model run",
            "tip": TIP, "sport_up": "NBA", "price": -110.0, "external_check": "", "warnings": ""}
    qf = lambda sport, d, home, away: qgame()                           # noqa: E731
    ob = {ba._norm("Away U at Home U"): odds(sport="NBA")}
    ok_gd = {"injuries_by": {ba._norm("Away U at Home U"): inj(note("Bench", "Not on report (estimate)", "10%", "-0.0 pts"))},
             "inj_age_h": 1.0}
    s = []
    assert len(ba.value_alerts([base], qf, NOW, s, ob, ok_gd)) == 1, s
    # no gate data: old behaviour (unchanged)
    assert len(ba.value_alerts([base], qf, NOW, [], ob)) == 1
    for bad_gd, why in [({"injuries_by": {}, "inj_age_h": 1.0}, "injury"),
                        ({"injuries_by": ok_gd["injuries_by"], "inj_age_h": 20.0}, "injury"),
                        ({"injuries_by": {ba._norm("Away U at Home U"): inj(note("Star", "GTD", "60%", "-1 pts"))}, "inj_age_h": 1}, "injury")]:
        s = []
        assert ba.value_alerts([base], qf, NOW, s, ob, bad_gd) == [] and why in s[0][1], (bad_gd, s)
    # fresh price worse than -120 (but better than the old -150 limit)
    s = []
    assert ba.value_alerts([base | {"p_blended": 0.70}], lambda *a: qgame(odds_away=-130), NOW, s, ob, ok_gd) == []
    assert "price" in s[0][1]
    # books split status
    s = []
    ob2 = {ba._norm("Away U at Home U"): odds(sport="NBA", status="source conflict")}
    assert ba.value_alerts([base], qf, NOW, s, ob2, ok_gd) == [] and "books" in s[0][1]


def test_playbook_alert_gates(monkeypatch):
    from betting_model import trials as _trials
    _orig = _trials.is_live
    monkeypatch.setattr(_trials, "is_live", lambda k: False if k == "totals_tracking_only" else _orig(k))
    mv = {"sport": "NBA", "game": "Away U at Home U", "market": "total", "from": "143.5", "to": "143", "change": "-0.5 points toward the under",
          "why": "sharp money", "tip_time": "2026-12-08T16:00-08:00", "detected_at": ""}
    rows = [{"sport": "NBA", "type": "total move, all", "samples": 400, "follow_win_pct": "40%"},]
    qg = {"books": {b: {"spread_home": None, "total": 143.0, "over_odds": -110, "under_odds": -110} for b in (68, 69, 71)}}
    o = {ba._norm("Away U at Home U"): odds(sport="NBA", ls=lines(4, total="143"))}
    ok = {"injuries_by": {ba._norm("Away U at Home U"): inj(note("Bench", "Not on report (estimate)", "10%", "-0.0 pts"))}, "inj_age_h": 1}
    model_fn = lambda mv_, toward, line: 0.58                            # noqa: E731
    s = []
    out = ba.playbook_alerts([mv], rows, o, lambda *a: qg, NOW, s, model_fn, ok)
    assert len(out) == 1, s
    s = []
    assert ba.playbook_alerts([mv], rows, o, lambda *a: qg, NOW, s, model_fn, {"injuries_by": {}, "inj_age_h": 1}) == []
    assert "injury" in s[0][1]
