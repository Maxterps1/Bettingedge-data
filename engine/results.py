#!/usr/bin/env python3
"""Results tracking CLI.

  python results.py settle [--date 2026-12-03]   # import picks + flags, settle finished games, write results.json,
                                                 # reports/results_<date>.md, health.json and ufc.json
                                                 # (grades UFC paper picks first; no git)
  python results.py report                       # print the current summary

Picks are read from /workspace/betting-picks-log/*.json or *.csv (same fields as picks.json: date, picks[{sport, game,
pick, line, price}]) and from the data repo's picks.json (read-only; this tool never writes picks.json).
"""
import argparse
import datetime as dt
import json
import logging
from pathlib import Path
from zoneinfo import ZoneInfo

from betting_model import health, tracking
from betting_model.config import REPORTS
from betting_model.feed import DEFAULT_DIR, write_extra
from betting_model.results_feed import build_results, daily_report, next_improvements

TZ = ZoneInfo("America/Los_Angeles")


def settle(date: dt.date, out: Path, write_feed: bool = True) -> dict:
    imported = {"files": 0, "picks": 0, "new": 0, "unparsed": 0}
    try:  # a bad picks file must not stop settlement, results.json or health.json
        imported = tracking.import_picks(date)
        imported["flags_new"] = tracking.import_flags()
        imported["bet_alerts_new"] = tracking.import_bet_alerts()
        imported["totals_leans_new"] = tracking.import_totals_leans()
        from betting_model import props_under
        imported["props_under_new"] = props_under.import_rows()
        from betting_model import spotlight_leans
        imported["spotlight_new"] = spotlight_leans.import_rows()
    except Exception as e:
        print(f"pick import failed (settlement continues): {e!r}")
        imported["import_error"] = repr(e)[:120]
    n = tracking.settle(date)
    try:  # player-prop Unders: graded from ESPN box scores; a failure here must not stop results.json
        from betting_model import props_under
        n += props_under.settle(date)
    except Exception as e:
        print(f"props under settle skipped: {e!r}")
    try:  # NCAAB first-half total leans (tracking only): grade finished games
        from betting_model import first_half_leans
        n += first_half_leans.settle(date)
    except Exception as e:
        print(f"first-half leans settle skipped: {e!r}")
    try:  # spotlight Unders trial vs the broad totals leans (control): auto-rollback per sport if it trails
        from betting_model import spotlight_leans
        spotlight_leans.check_rollback()
    except Exception as e:
        print(f"spotlight trial check skipped: {e!r}")
    try:  # refresh Pinnacle-close tracking before results.json so clv_scorecard uses today's saved rows (no API call)
        from betting_model import odds_api_tracking
        odds_api_tracking.record()
    except Exception as e:
        print(f"odds_api tracking pre-refresh skipped: {e!r}")
    doc, extra = build_results(date)
    REPORTS.mkdir(exist_ok=True)
    rp = REPORTS / f"results_{date}.md"
    rp.write_text(daily_report(date, doc, extra, n, imported))
    try:  # 2026-12-22: Pinnacle closes / US book moves from saved Odds API rows + CLV vs Pinnacle close (no API call)
        from betting_model import odds_api_tracking
        _oa = odds_api_tracking.record()   # history/odds_api_tracking.json (results.json top-level keys are fixed)
        print("odds_api tracking:", {k: v for k, v in _oa.items() if k not in ("plays", "game_rows", "note")})
    except Exception as e:
        print(f"odds_api tracking skipped: {e!r}")
    out_docs = {"results": doc}
    try:  # closing line per game (beat the close for user-logged bets): near-close snapshot files + history/lines.sqlite
        from betting_model import closing, linehistory
        out_docs["closing"] = closing.build(out, linehistory.DB)
    except Exception as e:
        print(f"closing feed skipped: {e!r}")
    ufc_path = None
    try:  # UFC paper picks: grade finished fights, then rebuild ufc.json so its record/recent are current
        from betting_model import ufc
        print(f"ufc settled {ufc.settle_paper(date)}")
        if write_feed:
            ufc_path, _ = ufc.export(out, date)
    except Exception as e:
        print(f"ufc settle skipped: {e!r}")
    health.update_status()
    cov_file = Path(__file__).resolve().parent / "history" / "last_coverage.json"
    cov = json.loads(cov_file.read_text()) if cov_file.exists() else {}
    out_docs["health"] = health.build(cov, extra["summary"], next_improvements())
    paths = write_extra(out, out_docs) if write_feed else {}
    if write_feed:  # keep model.json's Season / Last 7 days equal to the results record
        try:
            from betting_model.feed import sync_model_record
            if sync_model_record(out, tracking.model_record(date)):
                paths["model"] = out / "model.json"
        except Exception as e:
            print(f"model record sync skipped: {e!r}")
    if ufc_path:
        paths["ufc"] = ufc_path
    print(f"settled {n}; imported {imported}; report {rp}")
    for p in paths.values():
        print("wrote", p)
    return doc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("settle")
    s.add_argument("--date", default=dt.datetime.now(TZ).date().isoformat())
    s.add_argument("--out", default=str(DEFAULT_DIR))
    s.add_argument("--no-feed", action="store_true")
    sub.add_parser("report")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    if a.cmd == "settle":
        settle(dt.date.fromisoformat(a.date), Path(a.out), not a.no_feed)
    else:
        print(json.dumps(tracking.summary(dt.datetime.now(TZ).date()), indent=1))
