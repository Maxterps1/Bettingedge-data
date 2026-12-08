"""UFC picks list, prop labels / prices, NFL NCAAF UFC model flags."""
import datetime as dt
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from betting_model import fanduel, feed, props, ufc  # noqa: E402
from betting_model.results_feed import build_props_doc  # noqa: E402

NOW = pd.Timestamp("2026-12-08T09:00:00Z")


def _fight(a="Alex Pereira", b="Sergei Pavlovich", t="2026-12-13T02:00:00Z"):
    return SimpleNamespace(a_name=a, b_name=b, event="UFC 335: Oliveira vs. Lopes", card="Main card", weight_class="Heavyweight",
                           t=pd.Timestamp(t))


def _row(side="a", p_model=0.61, p_mkt=0.36, ev=0.082, price=180, book="DraftKings", t="2026-12-13T02:00:00Z"):
    p = 0.1 * p_model + 0.9 * p_mkt
    return {"fight": _fight(t=t), "pick": {"side": side, "price": price, "book": book, "p": p, "ev": ev,
                                           "p_model": p_model, "p_mkt": p_mkt}}


def test_ufc_picks_fields_and_honest_confidence():
    picks, note = ufc.build_picks([_row()], {"model_weight": 0.1}, now=NOW)
    assert len(picks) == 1 and list(picks[0]) == ufc.PICK_KEYS
    p = picks[0]
    assert p["fighter"] == "Alex Pereira" and p["opponent"] == "Sergei Pavlovich" and p["price"] == "+180"
    assert p["fight_time"] == "2026-12-12T18:00-08:00" and p["market"] == "Moneyline"
    assert p["model_prob"] == "61%" and p["market_prob"] == "36%"
    assert p["confidence"] == "Low"  # 25 point raw gap is never above Low
    assert "missing information" in p["risk"]
    assert "paper pick" in note
    p2 = ufc.build_picks([_row(p_model=0.45, p_mkt=0.36, ev=0.07)], {"model_weight": 0.1}, now=NOW)[0][0]
    assert p2["confidence"] == "Low-medium"
    doc = {"updated_at": "2026-12-08T09:00:00Z", "events": [], "record": {"wins": "0", "losses": "0", "pushes": "0", "units": "+0.00", "roi": "-"},
           "recent": [], "picks": [p, p2], "picks_note": note}
    assert ufc.validate(doc) == []


def test_ufc_picks_empty_and_started():
    assert ufc.build_picks([], {"model_weight": 0.1}, now=NOW) == ([], "No UFC pick: no upcoming fight passes the edge, price and rating checks right now.")
    started = _row(t="2026-12-08T02:00:00Z")
    assert ufc.build_picks([started], {"model_weight": 0.1}, now=NOW)[0] == []
    nopick = {"fight": _fight(), "pick": None}
    assert ufc.build_picks([nopick], {"model_weight": 0.1}, now=NOW)[0] == []


def test_ufc_validate_accepts_old_layout():
    old = {"updated_at": "2026-12-08T09:00:00Z", "events": [], "record": {"wins": "0", "losses": "0", "pushes": "0", "units": "+0.00", "roi": "-"},
           "recent": []}
    assert ufc.validate(old) == []


@pytest.fixture()
def quotes(monkeypatch):
    monkeypatch.setattr(fanduel, "LAST_QUOTES", {("nba", "pts"): {"Jayson Tatum": {"line": 24.5, "over_odds": -115, "under_odds": -105}}})
    monkeypatch.setattr(props, "AN_QUOTES", {("nba", "pts"): {"Jayson Tatum": [
        {"book": "Caesars", "line": 24.5, "over": -110, "under": -110},
        {"book": "DraftKings", "line": 25.5, "over": +100, "under": -125},
        {"book": "BetMGM", "line": 24.5, "over": -120, "under": -102}]}})


def test_prop_fields_over_uses_best_price_at_same_line(quotes):
    f = props.prop_fields("nba", "pts", "Jayson Tatum", 27.4, 24.5)
    assert f["side"] == "Over" and f["line"] == 24.5 and f["model_projection"] == 27.4
    assert (f["price"], f["book"]) == ("-110", "Caesars")  # DraftKings +100 is a different line, not used
    assert f["edge"] == "Model 27.4 points vs line 24.5, Over by 2.9"
    assert f["label"] == "Jayson Tatum Over 24.5 points, -110 Caesars"


def test_prop_fields_under_and_missing(quotes):
    f = props.prop_fields("nba", "pts", "Jayson Tatum", 22.0, 24.5)
    assert f["side"] == "Under" and (f["price"], f["book"]) == ("-102", "BetMGM")
    n = props.prop_fields("nba", "pts", "Nobody", 20.0, 19.5)
    assert n["side"] == "Over" and n["price"] == "" and n["label"].endswith("price not posted")
    nl = props.prop_fields("nhl", "sog", "Leon Draisaitl", 3.4, None)
    assert nl["line"] is None and nl["side"] == "" and "no market line posted" in nl["edge"]
    assert nl["label"] == "Leon Draisaitl projected 3.4 shots on goal (no line posted yet)"


def test_props_doc_valid_and_old_layout_still_valid(quotes):
    ent = []
    for line in (24.5, None):
        e = {"sport": "NBA", "game": "A at B", "player": "Jayson Tatum", "stat": "Points", "projection": "27.4",
             "market_line": f"{line:g}" if line is not None else "", **props.prop_fields("nba", "pts", "Jayson Tatum", 27.4, line),
             "note": "Estimate only."}
        ent.append(e)
    doc = build_props_doc(ent)
    assert feed.validate_extra("player_props", doc) == []
    assert doc["props"][0]["line"] == 24.5 and isinstance(doc["props"][0]["model_projection"], float)
    assert list(doc["props"][0]) == feed.PROP_KEYS
    bad = json.loads(json.dumps(doc))
    bad["props"][0]["side"] = "Maybe"
    assert feed.validate_extra("player_props", bad)
    old = {"updated_at": doc["updated_at"], "props": [{k: "1.0" if k == "projection" else "x" for k in feed.PROP_KEYS_OLD}]}
    assert feed.validate_extra("player_props", old) == []


FW = {"updated_at": "x", "window": "w", "games": [
    {"sport": "NFL", "game": "Minnesota Vikings at New England Patriots", "tip_time": "2026-12-10T17:15-08:00",
     "locksai_margin": "New England Patriots -0.9", "locksai_total": "37.5", "market_spread": "+5.5", "market_total": "39.5"},
    {"sport": "NCAAF", "game": "Navy Midshipmen at Army Black Knights", "tip_time": "2026-12-12T12:00-08:00",
     "locksai_margin": "Army Black Knights -1.2", "locksai_total": "40.0", "market_spread": "-1.5", "market_total": "37.5"}]}
UFC_DOC = {"events": [{"fights": [
    {"fighter_a": "Alex Pereira", "fighter_b": "Sergei Pavlovich", "a_win_prob": "61%", "market_a": "+165", "market_b": "-200"},
    {"fighter_a": "A One", "fighter_b": "B Two", "a_win_prob": "52%", "market_a": "-110", "market_b": "-110"}]}],
    "picks": [{"fighter": "Alex Pereira", "opponent": "Sergei Pavlovich"}]}


def test_football_and_ufc_flags():
    ff = feed.football_flags(FW)
    assert [(f["sport"], f["game"]) for f in ff] == [("NFL", "Minnesota Vikings @ New England Patriots")]
    assert ff[0]["model_line"] == "-0.9" and ff[0]["market_line"] == "+5.5" and ff[0]["gap"] == 6.4
    uf = feed.ufc_flags(UFC_DOC)
    assert len(uf) == 1 and uf[0]["sport"] == "UFC" and "paper pick" in uf[0]["note"] and uf[0]["gap"] > 20


def test_refresh_extra_flags_and_prune_keeps_them(tmp_path):
    model = {"updated_at": "2026-12-08T05:00:00Z", "model": "locksAI",
             "record": {"wins": 0, "losses": 0, "pushes": 0, "last7": {"wins": 0, "losses": 0, "pushes": 0}},
             "flags": [{"sport": "NBA", "game": "A @ B", "model_line": 1.0, "market_line": 2.0, "gap": 1.0, "note": "n"},
                       {"sport": "NFL", "game": "Old Game @ Gone", "model_line": 1.0, "market_line": 2.0, "gap": 1.0, "note": "n"}]}
    games = {"updated_at": "x", "games": [{"sport": "NBA", "game": "A at B", "tip_time": "2026-12-09T16:00-08:00"}]}
    for n, d in (("model", model), ("football_week", FW), ("ufc", UFC_DOC), ("games", games)):
        (tmp_path / f"{n}.json").write_text(json.dumps(d))
    now = dt.datetime(2026, 12, 8, 9, 0, tzinfo=dt.timezone.utc)
    st = feed.finalize_feeds(tmp_path, now=now)
    assert st["extra_flags"] == {"NFL": 1, "NCAAF": 0, "UFC": 1}
    flags = json.loads((tmp_path / "model.json").read_text())["flags"]
    assert [f["sport"] for f in flags] == ["NBA", "NFL", "UFC"]  # NBA kept, stale NFL replaced
    assert feed.finalize_feeds(tmp_path, now=now)["extra_flags"] == {"NFL": 1, "NCAAF": 0, "UFC": 1}
    assert len(json.loads((tmp_path / "model.json").read_text())["flags"]) == 3  # second run: no duplicates
