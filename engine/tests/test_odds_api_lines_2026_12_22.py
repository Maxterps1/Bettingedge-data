"""Odds API rows (history/sharp_lines.sqlite, table odds_api) wired into Pinnacle signals and US price shopping (2026-12-22)."""
import datetime as dt
import sqlite3

import pytest

import best_bets
from betting_model import odds_api, odds_api_lines as oal, pick_signals

NOW = dt.datetime(2026, 12, 22, 8, 0, tzinfo=dt.timezone.utc)
TS = "2026-12-22T07:30:00Z"


def make_db(tmp_path, rows, with_table=True):
    db = tmp_path / "sharp.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE ref (ts TEXT, sport TEXT, home TEXT, away TEXT, start TEXT, book TEXT)")
    if with_table:
        con.execute("CREATE TABLE odds_api (ts TEXT, sport TEXT, event_id TEXT, start TEXT, home TEXT, away TEXT, book TEXT, "
                    "spread_home REAL, spread_odds TEXT, spread_other_odds TEXT, total REAL, over_odds TEXT, under_odds TEXT, "
                    "ml_home TEXT, ml_away TEXT)")
        for r in rows:
            con.execute("INSERT INTO odds_api VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", r)
    con.commit()
    con.close()
    return db


def row(book, sh=-3.5, so="-110", sao="-110", tot=140.5, oo="-110", uo="-110", mh="-160", ma="+140",
        home="New Hampshire Wildcats", away="Fairfield Stags", start="2026-12-22T18:00:00Z", ts=TS, eid="e1", sport="ncaab"):
    return (ts, sport, eid, start, home, away, book, sh, so, sao, tot, oo, uo, mh, ma)


def game(**kw):
    g = {"sport": "NCAAB", "game": "Fairfield Stags at New Hampshire Wildcats", "tip_time": "2026-12-22T10:00-08:00",
         "consensus_spread": "New Hampshire Wildcats -3.5", "consensus_total": "140.5", "books_quoted": "1",
         "lines": [{"book": "BetMGM", "via": "Action Network", "spread": "New Hampshire Wildcats -3.5", "spread_odds": "-112",
                    "total": "140.5", "over_odds": "-108", "moneyline_home": "-165", "moneyline_away": "+140"}],
         "status": "agree", "reference_lines": [], "pinnacle_no_vig_home": ""}
    g.update(kw)
    return g


def doc(*games, updated="2026-12-22T02:25:47Z"):
    return {"updated_at": updated, "games": list(games)}


def test_pinnacle_reference_added_from_odds_api(tmp_path):
    db = make_db(tmp_path, [row("Pinnacle", mh="-170", ma="+150"), row("DraftKings")])
    d = doc(game())
    st = oal.enrich_odds_doc(d, db=db, now=NOW)
    refs = d["games"][0]["reference_lines"]
    assert st["matched"] == 1 and st["pinnacle_added"] == 1
    assert refs[0]["book"] == "Pinnacle" and refs[0]["spread"] == "New Hampshire Wildcats -3.5"
    assert refs[0]["spread_other_odds"] == "-110" and refs[0]["under_odds"] == "-110"
    assert d["games"][0]["pinnacle_no_vig_home"]
    # pick signal sees it
    cand = {"sport": "NCAAB", "matchup": "Fairfield Stags at New Hampshire Wildcats", "market": "moneyline",
            "side": "New Hampshire Wildcats", "price": -150}
    p, _ = pick_signals.pinnacle_prob(cand, d["games"][0])
    assert p is not None and 0.55 < p < 0.65


def test_existing_pinnacle_reference_kept(tmp_path):
    db = make_db(tmp_path, [row("Pinnacle", sh=-5.5)])
    old = {"book": "Pinnacle", "spread": "New Hampshire Wildcats -3.5", "spread_odds": "-110", "spread_other_odds": "-110"}
    d = doc(game(reference_lines=[old]))
    oal.enrich_odds_doc(d, db=db, now=NOW)
    # 2026-12-29: The Odds API is the primary Pinnacle source; a fresh Odds API quote (30 min old) replaces the free one
    refs = d["games"][0]["reference_lines"]
    assert len(refs) == 1 and refs[0]["via"] == "The Odds API (Pinnacle, reference only)"
    assert refs[0]["spread"] == "New Hampshire Wildcats -5.5"


def test_stale_odds_api_does_not_replace_fresher_free_pinnacle(tmp_path):
    db = make_db(tmp_path, [row("Pinnacle", sh=-5.5)])
    old = {"book": "Pinnacle", "spread": "New Hampshire Wildcats -3.5", "spread_odds": "-110", "spread_other_odds": "-110"}
    d = doc(game(reference_lines=[old]), updated="2026-12-22T11:00:00Z")   # free quote fetched at 11:00Z
    oal.enrich_odds_doc(d, db=db, now=NOW + dt.timedelta(hours=3))   # Odds API snapshot is 3.5 h older than this run
    assert d["games"][0]["reference_lines"] == [old]


def test_neutral_site_reversed_home_away_is_flipped(tmp_path):
    db = make_db(tmp_path, [row("Pinnacle", sh=3.5, so="-115", sao="-105", mh="+140", ma="-160",
                                home="Fairfield Stags", away="New Hampshire Wildcats")])
    d = doc(game())
    oal.enrich_odds_doc(d, db=db, now=NOW)
    ref = d["games"][0]["reference_lines"][0]
    # Odds API home Fairfield is +3.5, so feed home New Hampshire is -3.5 (same as the consensus)
    assert ref["spread"] == "New Hampshire Wildcats -3.5"
    assert ref["spread_odds"] == "-105" and ref["moneyline_home"] == "-160"   # feed home = Odds API away


def test_us_book_added_and_missing_prices_filled(tmp_path):
    db = make_db(tmp_path, [row("FanDuel", so="-108", sao="-112", uo="-106"),
                            row("BetMGM", sao="-104", uo="-109")])
    d = doc(game())
    st = oal.enrich_odds_doc(d, db=db, now=NOW)
    lines = {l["book"]: l for l in d["games"][0]["lines"]}
    assert lines["FanDuel"]["via"] == "The Odds API" and lines["FanDuel"]["spread_other_odds"] == "-112"
    assert lines["BetMGM"]["spread_odds"] == "-112"          # existing quote never overwritten
    assert lines["BetMGM"]["spread_other_odds"] == "-104" and lines["BetMGM"]["under_odds"] == "-109"
    assert st["us_books_added"] == 1 and st["us_prices_filled"] >= 2


def test_price_shopping_uses_other_side_and_under_prices():
    odds = {"lines": [
        {"book": "BetMGM", "spread": "New Hampshire Wildcats -3.5", "spread_odds": "-112", "total": "140.5", "over_odds": "-108"},
        {"book": "FanDuel", "spread": "New Hampshire Wildcats -3.5", "spread_odds": "-115", "spread_other_odds": "-102",
         "total": "140.5", "over_odds": "-110", "under_odds": "+101"}]}
    away_spread = {"matchup": "Fairfield Stags at New Hampshire Wildcats", "market": "spread", "side": "Fairfield Stags",
                   "line_value": 3.5}
    assert best_bets.current_quote(odds, away_spread) == (True, -102.0, "FanDuel")
    under = {"matchup": "Fairfield Stags at New Hampshire Wildcats", "market": "total", "side": "Under", "line_value": 140.5}
    assert best_bets.current_quote(odds, under) == (True, 101.0, "FanDuel")
    g = {"game": "Fairfield Stags at New Hampshire Wildcats", "locksai_margin": "New Hampshire Wildcats +3.0",
         "locksai_total": "141.0"}
    from betting_model.model import load_params
    rows, _ = best_bets.feed_rows("ncaab", dict(g, consensus_spread=""), dict(odds, consensus_spread="New Hampshire Wildcats -3.5",
                                                                              consensus_total="140.5"), load_params("ncaab"))
    by = {(r["market"], r["side"]): r for r in rows}
    if ("spread", "Fairfield Stags") in by:
        assert by[("spread", "Fairfield Stags")]["price"] == -102.0
    if ("total", "Under") in by:
        assert by[("total", "Under")]["price"] == 101.0


def test_bad_line_from_odds_api_is_skipped(tmp_path):
    db = make_db(tmp_path, [row("DraftKings", sh=-12.5), row("Pinnacle", tot=170.5)])
    d = doc(game())
    st = oal.enrich_odds_doc(d, db=db, now=NOW)
    assert [l["book"] for l in d["games"][0]["lines"]] == ["BetMGM"]
    assert d["games"][0]["reference_lines"] == []
    assert st["bad_skipped"] == 2


def test_books_split_status_preserved(tmp_path):
    db = make_db(tmp_path, [row("FanDuel"), row("Pinnacle")])
    d = doc(game(status="books split"))
    oal.enrich_odds_doc(d, db=db, now=NOW)
    assert d["games"][0]["status"] == "books split"


def test_missing_table_or_file_is_noop(tmp_path):
    d = doc(game())
    before = doc(game())
    assert oal.enrich_odds_doc(d, db=tmp_path / "nope.sqlite", now=NOW)["matched"] == 0
    assert d == before
    db = make_db(tmp_path, [], with_table=False)
    assert oal.enrich_odds_doc(d, db=db, now=NOW)["matched"] == 0
    assert d == before


def test_stale_snapshot_ignored_and_older_snapshot_not_used_for_shopping(tmp_path):
    db = make_db(tmp_path, [row("FanDuel", ts="2026-12-21T12:00:00Z"), row("Pinnacle", ts="2026-12-21T12:00:00Z")])
    d = doc(game())
    assert oal.enrich_odds_doc(d, db=db, now=NOW)["matched"] == 0      # > 12 h old
    db2 = make_db(tmp_path / "b", [row("FanDuel"), row("Pinnacle")]) if (tmp_path / "b").mkdir() is None else None
    d2 = doc(game(), updated="2026-12-22T07:50:00Z")                   # odds_check newer than the snapshot
    st = oal.enrich_odds_doc(d2, db=db2, now=NOW)
    assert st["pinnacle_added"] == 1
    assert [l["book"] for l in d2["games"][0]["lines"]] == ["BetMGM"]


def test_start_time_window(tmp_path):
    db = make_db(tmp_path, [row("Pinnacle", start="2026-12-24T18:00:00Z")])
    d = doc(game())
    assert oal.enrich_odds_doc(d, db=db, now=NOW)["matched"] == 0


def test_odds_api_store_roundtrip_read_by_enrichment(tmp_path):
    db = tmp_path / "s.sqlite"
    ev = odds_api.parse_response([{"id": "x", "home_team": "New Hampshire Wildcats", "away_team": "Fairfield Stags",
                                   "commence_time": "2026-12-22T18:00:00Z",
                                   "bookmakers": [{"key": "pinnacle", "markets": [
                                       {"key": "h2h", "outcomes": [{"name": "New Hampshire Wildcats", "price": -170},
                                                                   {"name": "Fairfield Stags", "price": 150}]}]}]}])
    odds_api.store({"ncaab": ev}, db=db, ts=TS)
    d = doc(game())
    oal.enrich_odds_doc(d, db=db, now=NOW)
    assert d["games"][0]["reference_lines"][0]["moneyline_home"] == "-170"
