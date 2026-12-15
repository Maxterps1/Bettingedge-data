"""2026-12-15: probability calibration trial, near-close snapshots + closing feed, Pinnacle anchor test, new feed fields, freshness."""
import datetime as dt
import gzip
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from betting_model import closing, feed, linehistory, pick_signals, pinnacle_anchor, prob_calibration as pc, scorecard, trials
from ci import near_close, normalize_picks, validate_feeds

NOW = dt.datetime(2026, 12, 16, 1, 0, tzinfo=dt.timezone.utc)


# ---------------------------------------------------------------------------------------------- calibration
def _rows(seed=0, n=1500):
    rng = np.random.default_rng(seed)
    out = []
    for season in ("2025-26", "2026-27"):
        pm = rng.uniform(0.35, 0.65, n)
        # raw model is overconfident: truth is the market (0.5 +/- small) and the model adds noise
        p_mkt = np.clip(0.5 + rng.normal(0, 0.03, n), 0.4, 0.6)
        p_model = np.clip(p_mkt + (pm - 0.5) * 0.8, 0.02, 0.98)
        p_blend = 0.9 * p_mkt + 0.1 * p_model
        y = (rng.uniform(size=n) < p_mkt).astype(int)
        out.append(pd.DataFrame({"sport": "nba", "season": season, "date": "2026-01-01", "game_id": range(n), "market": "spread",
                                 "p_model": p_model, "p_blend": p_blend, "p_mkt": p_mkt, "model_weight": 0.1, "y": y}))
    return pd.concat(out, ignore_index=True)


def test_metrics_and_buckets():
    p, y = np.array([0.5, 0.5, 0.9, 0.1]), np.array([1, 0, 1, 0])
    assert abs(pc.brier(p, y) - ((0.25 + 0.25 + 0.01 + 0.01) / 4)) < 1e-9
    assert pc.log_loss(p, y) > 0
    b = pc.buckets(p, y)
    assert sum(x["n"] for x in b) == 4 and all(set(x) == {"bin", "predicted", "actual", "n"} for x in b)
    assert pc.ece(np.array([0.7] * 10), np.array([1] * 7 + [0] * 3)) < 1e-9


def test_platt_isotonic_and_shrink_recover_overconfidence():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.1, 0.9, 4000)
    y = (rng.uniform(size=4000) < 0.5 + 0.3 * (p - 0.5)).astype(int)    # true slope 0.3 of the stated edge
    a, b = pc.fit_platt(p, y)
    assert 0.1 < b < 0.6
    iso = pc.fit_isotonic(p, y)
    assert iso([0.1])[0] < iso([0.9])[0]
    k = pc.fit_k(p, np.full(len(p), 0.5), y)
    assert 0.15 <= k <= 0.5


def test_fit_all_adopts_only_when_not_worse_out_of_sample(tmp_path):
    df = _rows()
    fit = pc.fit_all(df)
    g = fit["nba"]["spread_total"]
    assert g["fit_games"] == 1500 and g["test_games"] == 1500
    assert g["k"] <= 1.0
    if g["adopted"]:
        assert g["test_logloss_calibrated"] <= g["test_logloss_raw"] + pc.TOL
    # too few fit games: left alone
    small = pc.fit_all(df[df.season == "2026-27"])
    assert small["nba"]["spread_total"]["k"] == 1.0 and not small["nba"]["spread_total"]["adopted"]


def test_build_block_shape_and_fit_file(tmp_path, monkeypatch):
    rows = tmp_path / "rows.csv"
    _rows().to_csv(rows, index=False)
    monkeypatch.setattr(pc, "FIT", tmp_path / "fit.json")
    monkeypatch.setattr(pc, "BLOCK", tmp_path / "block.json")
    monkeypatch.setattr(pc, "BETS_DB", tmp_path / "none.sqlite")
    b = pc.build(rows)
    assert {"note", "summary", "method", "sports", "trial", "gap_buckets_all", "updated_at"} <= set(b)
    s = b["sports"]["NBA"]
    assert set(s["markets"]["spread"]) == {"model_raw", "pick_probability", "market"}
    assert s["markets"]["spread"]["model_raw"]["test_season"]["ece"] > s["markets"]["spread"]["pick_probability"]["test_season"]["ece"]
    assert (tmp_path / "fit.json").exists() and (tmp_path / "block.json").exists()
    doc = {"updated_at": "2026-12-16T00:00:00Z", "calibration": b}
    base = json.loads(json.dumps(doc))
    assert feed._is_plain(b["note"]) and feed._is_plain(b["summary"]["verdict"]) and feed._is_plain(s["summary"])


def test_k_for_and_rollback(tmp_path, monkeypatch):
    fit = tmp_path / "fit.json"
    fit.write_text(json.dumps({"status": "trial", "fit": {"nba": {"spread_total": {"k": 0.3}, "moneyline": {"k": 1.0}}}}))
    monkeypatch.setattr(pc, "FIT", fit)
    pc._cache.clear()
    assert pc.k_for("nba", "spread") == 0.3 and pc.k_for("nba", "total") == 0.3 and pc.k_for("nba", "moneyline") == 1.0
    assert pc.k_for("nhl", "puck line") == 1.0
    assert abs(pc.calibrated("nba", "spread", 0.56, 0.50) - 0.518) < 1e-9
    # rollback: calibration worse than raw on the newest games -> status rolled back, k back to 1
    rng = np.random.default_rng(3)
    n = 900
    p_mkt = np.full(n, 0.5)
    p_blend = np.where(rng.uniform(size=n) < 0.5, 0.56, 0.44)
    y = (rng.uniform(size=n) < p_blend).astype(int)     # the blend was right: shrinking hurts
    df = pd.DataFrame({"sport": "nba", "season": pc.TEST_SEASON, "date": [f"2026-12-{1 + i % 28:02d}" for i in range(n)], "market": "spread",
                       "p_blend": p_blend, "p_mkt": p_mkt, "y": y})
    monkeypatch.setattr(pc, "ROOT", tmp_path)
    (tmp_path / "history").mkdir()
    r = pc.check_rollback(df, dt.date(2026, 12, 29))
    assert r and "calibrated log loss" in r["why"]
    assert pc.k_for("nba", "spread") == 1.0
    assert json.loads((tmp_path / "history" / "trials_state.json").read_text())["prob_calibration"]["status"] == "rolled back"


def test_pick_signals_calibration_ranking_and_tags(tmp_path, monkeypatch):
    fit = tmp_path / "fit.json"
    fit.write_text(json.dumps({"status": "trial", "fit": {"nba": {"spread_total": {"k": 0.3}}}}))
    monkeypatch.setattr(pc, "FIT", fit)
    pc._cache.clear()
    r = {"sport": "nba", "market": "spread", "p_blended": 0.54, "p_market_fair": 0.50, "price": -110, "p_push": 0.0, "ev_best": 0.031}
    out = pick_signals.calibrate_candidate(r, {})
    assert out["signals"] == ["cal_drop"] and out["ev"] < 0 and r["cal_k"] == 0.3 and abs(r["p_calibrated"] - 0.512) < 1e-3
    r2 = {"sport": "nba", "market": "spread", "p_blended": 0.70, "p_market_fair": 0.50, "price": -110, "p_push": 0.0}
    assert pick_signals.calibrate_candidate(r2, {})["signals"] == ["cal_keep"]
    assert pick_signals.calibrate_candidate(dict(r), {"prob_calibration": {"status": "rolled back"}})["signals"] == []
    nhl = {"sport": "nhl", "market": "puck line", "p_blended": 0.54, "p_market_fair": 0.5, "price": -110}
    assert pick_signals.calibrate_candidate(nhl, {})["signals"] == [] and nhl["cal_k"] == 1.0


# ---------------------------------------------------------------------------------------------- picks fields
def test_bet_timing_and_no_bet_note(tmp_path):
    doc = feed.build_picks(pd.DataFrame(), "2026-12-16")
    assert doc["picks"] == [] and doc["no_bet_note"] == feed.NO_BET_NOTE
    assert feed.validate("picks", doc) == []
    p = {"sport": "NBA", "game": "A at B", "tip_time": "2026-12-16T19:00-08:00", "pick": "B -3.5", "line": "-3.5", "price": "-110",
         "book": "FanDuel", "checked_at": "Dec 15, 10:00 AM PT", "confidence": "Low", "edge": "x", "reasoning": "y", "risk": "z",
         "units": "0.75", "bet_timing": "now"}
    ok = {"date": "2026-12-16", "updated_at": "2026-12-16T00:00:00Z", "picks": [p]}
    assert feed.validate("picks", ok) == []
    bad = json.loads(json.dumps(ok))
    bad["picks"][0]["bet_timing"] = "maybe"
    assert any("bet_timing" in e for e in feed.validate("picks", bad))
    (tmp_path / "picks.json").write_text(json.dumps({"date": "2026-12-16", "updated_at": "2026-12-16T00:00:00Z", "picks": [], "source": "x"}))
    assert normalize_picks.normalize(tmp_path) is True and normalize_picks.normalize(tmp_path) is False
    assert json.loads((tmp_path / "picks.json").read_text())["no_bet_note"] == feed.NO_BET_NOTE
    (tmp_path / "picks.json").write_text(json.dumps({"date": "d", "picks": [p]}))
    assert normalize_picks.normalize(tmp_path) is False


def test_scorecard_always_has_props_spotlight_unders(tmp_path):
    db = tmp_path / "t.sqlite"
    sqlite3.connect(db).executescript("""CREATE TABLE tracked (key TEXT PRIMARY KEY, source TEXT, date TEXT, sport TEXT, an_id INTEGER, game TEXT,
        market TEXT, toward TEXT, side_text TEXT, line REAL, price REAL, detected_at TEXT, tags TEXT, close_line REAL, close_price REAL, close_p REAL,
        clv REAL, clv_text TEXT, result TEXT, units REAL, settled_at TEXT, note TEXT, origin TEXT);""")
    cats = scorecard.build(db)["categories"]
    assert "props_spotlight_unders" in cats and cats["props_spotlight_unders"]["combined"]["plays"] == 0
    assert {"daily_picks", "bet_alerts", "totals_leans", "props_unders", "spotlight_unders", "props_spotlight_unders"} <= set(cats)


def test_results_recent_close_fields_validate():
    row = {"date": "2026-12-15", "sport": "NBA", "game": "A at B", "pick": "B -3.5 (Daily picks)", "result": "Win", "clv": "+0.5 pts",
           "category": "daily_picks", "units": "+0.91", "close_line": "-4", "close_price": "-112"}
    errs = []
    base = {k: v for k, v in row.items() if k not in feed.RECENT_OPTIONAL}
    feed._strs(base, feed.RECENT_KEYS, "r", errs)
    assert errs == [] and {"close_line", "close_price"} <= set(feed.RECENT_OPTIONAL)


# ---------------------------------------------------------------------------------------------- snapshots + closing feed
def _snap(an_id, start, spread=-3.5, home="Home Team", away="Away Team", sport="nba"):
    return {"sport": sport, "an_id": an_id, "start_utc": start, "home": home, "away": away, "status": "scheduled", "n_books": 2,
            "spread_home": spread, "spread_odds_home": -110, "spread_odds_away": -110, "total": 220.5, "p_home": 0.6, "ml_home": -150, "ml_away": 130,
            "books": {"68": {"spread_home": spread, "total": 220.5, "over_odds": -108, "under_odds": -112},
                      "69": {"spread_home": spread, "total": 220.5, "over_odds": -110, "under_odds": -110}}}


def test_near_close_due_window():
    start_in = lambda m: (NOW + dt.timedelta(minutes=m)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    resp = {"nba": {"games": [{"start_time": start_in(120), "status": "scheduled"}]},
            "nhl": {"games": [{"start_time": start_in(400), "status": "scheduled"}]},
            "ncaab": {"games": [{"start_time": start_in(60), "status": "inprogress"}]}}
    fetch = lambda url: resp.get(url.split("/scoreboard/")[1].split("?")[0], {"games": []})
    assert near_close.due_sports(NOW, 190, fetch) == ["nba"]


def test_closing_feed_from_near_close_files(tmp_path):
    start = NOW - dt.timedelta(hours=1)
    start_s = start.strftime("%Y-%m-%dT%H:%M:%S.000Z")
    folder = tmp_path / "engine" / "history" / "near_close"
    snaps_early = _snap(7, start_s, spread=-3.0)
    snaps_late = _snap(7, start_s, spread=-4.0)
    for ts, s in (((start - dt.timedelta(minutes=45)), snaps_early), ((start - dt.timedelta(minutes=10)), snaps_late)):
        c, b = linehistory.rows_for(ts.strftime("%Y-%m-%dT%H:%M:%SZ"), [s])
        near_close._merge(folder / "2026-12-15.json.gz", c, b, linehistory.CONS_COLS, linehistory.BOOK_COLS)
    after = linehistory.rows_for((start + dt.timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ"), [_snap(7, start_s, spread=-9)])
    near_close._merge(folder / "2026-12-15.json.gz", after[0], after[1], linehistory.CONS_COLS, linehistory.BOOK_COLS)   # after the start: ignored
    doc = closing.build(tmp_path, None, NOW)
    assert list(doc) == ["updated_at", "note", "games"] and len(doc["games"]) == 1
    g = doc["games"][0]
    assert list(g) == feed.CLOSING_KEYS and g["close_spread_home"] == -4.0 and g["minutes_before_start"] == 10
    assert g["close_over_odds"] == -109 and g["close_ml_home"] == -150
    assert feed.validate_extra("closing", doc) == []
    # file merge is idempotent and compact
    with gzip.open(folder / "2026-12-15.json.gz", "rt") as f:
        assert len(json.load(f)["cons"]) == 3


def test_import_near_close_into_lines_db(tmp_path):
    from ci import lines_backup
    start_s = (NOW + dt.timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    c, b = linehistory.rows_for("2026-12-16T00:30:00Z", [_snap(9, start_s)])
    near_close._merge(tmp_path / "engine" / "history" / "near_close" / "2026-12-15.json.gz", c, b, linehistory.CONS_COLS, linehistory.BOOK_COLS)
    db = tmp_path / "lines.sqlite"
    first = lines_backup.import_near_close(tmp_path, db)
    again = lines_backup.import_near_close(tmp_path, db)
    assert first["cons"] == 1 and first["snaps"] == 2 and again["cons"] == 0 and again["snaps"] == 0


# ---------------------------------------------------------------------------------------------- pinnacle anchor
def _anchor_dbs(tmp_path, days):
    sd, ld = tmp_path / "sharp.sqlite", tmp_path / "lines.sqlite"
    s = sqlite3.connect(sd)
    s.execute("CREATE TABLE ref (ts TEXT, sport TEXT, home TEXT, away TEXT, start TEXT, book TEXT, spread_home REAL, spread_odds TEXT, spread_other_odds TEXT, total REAL, over_odds TEXT, under_odds TEXT, ml_home TEXT, ml_away TEXT, PRIMARY KEY (ts, sport, home, away, book))")
    l = sqlite3.connect(ld)
    l.execute(f"CREATE TABLE cons ({', '.join(linehistory.CONS_COLS)})")
    for d in range(days):
        start = dt.datetime(2026, 12, 1, 3, 0, tzinfo=dt.timezone.utc) + dt.timedelta(days=d)
        st = start.strftime("%Y-%m-%dT%H:%M:%S.000Z")
        for hrs, sp, ml in ((4.5, -3.0, -150), (2.0, -3.5, -160), (0.2, -4.0, -170)):
            ts = (start - dt.timedelta(hours=hrs)).strftime("%Y-%m-%dT%H:%M:%SZ")
            s.execute("INSERT INTO ref VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (ts, "nba", f"H{d}", f"A{d}", "", "Pinnacle", sp, "-105", "-105", 220.0, "-110", "-110", str(ml), str(130 - (ml + 150) * -1)))
            l.execute(f"INSERT INTO cons ({','.join(linehistory.CONS_COLS)}) VALUES ({','.join('?' * len(linehistory.CONS_COLS))})",
                      [ts, "nba", d + 1, st, f"H{d}", f"A{d}", "scheduled", 5, sp + 0.5, -110, -110, 221.0, 0.58] + [None] * 13)
    s.commit(); l.commit(); s.close(); l.close()
    return sd, ld


def test_pinnacle_anchor_pending_then_tested(tmp_path):
    sd, ld = _anchor_dbs(tmp_path, 5)
    doc = pinnacle_anchor.run(dt.date(2026, 12, 15), write=False, sharp_db=sd, lines_db=ld)
    assert doc["status"] == "pending" and doc["days_so_far"] == 5 and doc["needed_days"] == 14 and "result" not in doc
    sd, ld = _anchor_dbs(tmp_path / "b" if (tmp_path / "b").mkdir() is None else tmp_path, 16)
    res = lambda sports, dates: pd.DataFrame([{"home_name": f"H{d}", "away_name": f"A{d}", "home_score": 110, "away_score": 100,
                                               "date": (dt.date(2026, 11, 30) + dt.timedelta(days=d)).isoformat()} for d in range(17)])
    doc = pinnacle_anchor.run(dt.date(2026, 12, 20), write=False, sharp_db=sd, lines_db=ld, results_fn=res)
    assert doc["status"] == "tested" and doc["result"]["closing_prediction"]["games"] == 16
    assert "verdict" in doc["result"]


# ---------------------------------------------------------------------------------------------- freshness, freeze
def test_every_feed_needs_updated_at(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"generated_at": "2026-12-16T00:00:00Z", "feeds": []}))
    assert validate_feeds.check(tmp_path)["manifest.json"] != []
    (tmp_path / "manifest.json").write_text(json.dumps({"generated_at": "x", "updated_at": "2026-12-16T00:00:00Z", "feeds": []}))
    assert validate_feeds.check(tmp_path)["manifest.json"] == []
    import manifest
    assert "closing.json" in manifest.CADENCE


def test_trial_freeze_note():
    t, _ = trials.build(dt.date(2026, 12, 20), write_state=False)
    assert t["freeze"]["until"] == "2026-12-29" and "freeze" in t["note"].lower()
    t2, _ = trials.build(dt.date(2026, 12, 30), write_state=False)
    assert "freeze" not in t2
    assert any(i["key"] == "prob_calibration" for i in t["items"])
