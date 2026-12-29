"""Totals leans: a tracking-only list of totals (all major sports since 2026-12-15) where locksAI is under the market.

THIS IS NOT A PROVEN EDGE. totals_backtest.py (reports/totals_backtest_2026-12-08.*) walk-forward tested the locksAI
total against closing totals: no NBA bucket beats the 52.4% break-even at -110, and NCAAB model Overs lose. The only
tilt is NCAAB Unders, which win about 52% (gap 2+), still under break-even, so the lean is listed and tracked as its
own results category ("totals_leans") to learn whether it holds up. Nothing is sent to the user.

Rule (RULE below): NCAAB, side Under, locksAI total 4 to 10 points under the consensus total, game not started, at
least 3 books quoting, books not split, and the books within 1.5 points of each other on the total. Gaps above 10 are
treated as a data problem, not an edge (nothing in the backtest supports them either). Price is assumed -110 because
odds_check.json carries Over prices only.

Output goes to model.json: "totals_leans" (list, may be empty) and "totals_leans_note" (plain text rule + evidence).
Every lean is also logged once per game and day in alerts/totals_leans_log.json, imported by tracking.py, graded
like the move signals (1 unit at -110) and shown in results.json records.totals_leans.
"""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

from .config import ROOT

PT = ZoneInfo("America/Los_Angeles")
LOG_FILE = ROOT / "alerts" / "totals_leans_log.json"
STATUS = "unproven, tracking only"
RULE = {"sport": "NCAAB", "side": "Under", "min_gap": 4.0, "max_gap": 10.0, "min_books": 3, "max_book_range": 1.5}
# Since 2026-12-15 every major sport is tracked, each as its own category (results.json lean_records). Gaps: the
# minimum chosen on 2025-26 by totals_under_backtest.py where it chose one (NBA 6, NCAAB 4, NCAAF 5), else a modest
# floor (NHL 0.5 goals, NFL 3 points). NONE of these passed the out-of-sample bar (reports/totals_under_backtest_*.json):
# NHL, NFL and NCAAF model unders LOST in 2026-27. They are tracked only because the owner wants each sport's live record.
RULES = {
    "NCAAB": RULE,
    "NBA": {"sport": "NBA", "side": "Under", "min_gap": 6.0, "max_gap": 15.0, "min_books": 3, "max_book_range": 1.5},
    "NHL": {"sport": "NHL", "side": "Under", "min_gap": 0.5, "max_gap": 1.5, "min_books": 3, "max_book_range": 0.5},
    "NFL": {"sport": "NFL", "side": "Under", "min_gap": 3.0, "max_gap": 10.0, "min_books": 3, "max_book_range": 1.5},
    "NCAAF": {"sport": "NCAAF", "side": "Under", "min_gap": 5.0, "max_gap": 14.0, "min_books": 3, "max_book_range": 2.0},
}
MAX_LEANS = 40
EVIDENCE = ("Backtest 2025-26 and 2026-27, closing totals, -110: NCAAB Unders with a model gap of 4+ points won 51.9% "
            "(635-588, n=1223); out of sample in 2026-27 they won 51.4% (197-186, n=383). Break-even is 52.4%, so no "
            "proven edge. NBA showed no usable pattern and NCAAB model Overs lost.")
NOTE = (f"Totals leans are {STATUS}. Rule: NCAAB, Under, locksAI total 4 to 10 points below the market total. "
        + EVIDENCE + " Not a bet recommendation; results are tracked as their own category."
        + " Rows marked 'trial: spotlight Under' are a separate low-confidence trial (NBA and NCAAB for now): the Under only"
        + " in select games where the public tends to bet the Over (popular teams, national TV, primetime, heavy public"
        + " over tickets, a total that rose from the open). Small held-out samples (NBA 37 games, NCAAB 55) looked better"
        + " than every Under but are not proven; the trial is compared with the broad leans and switched off automatically"
        + " if it does clearly worse.")


def _f(x) -> float | None:
    try:
        return float(str(x).strip())
    except (TypeError, ValueError):
        return None


def _norm(g: str) -> str:
    return " ".join(str(g).replace(" @ ", " at ").lower().split())


def _tip(s):
    try:
        t = dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return t if t.tzinfo else t.replace(tzinfo=PT)


def build_leans(games_doc: dict, odds_doc: dict | None, now: dt.datetime | None = None,
                football_doc: dict | None = None) -> list[dict]:
    """Current leans from games.json (+ football_week.json) and odds_check.json, earliest tip first. Plain strings."""
    now = now or dt.datetime.now(dt.timezone.utc)
    odds_by = {_norm(g.get("game", "")): g for g in (odds_doc or {}).get("games", [])}
    out, seen = [], set()
    for g in list((games_doc or {}).get("games", [])) + list((football_doc or {}).get("games", [])):
        sport = str(g.get("sport", "")).upper()
        rule = RULES.get(sport)
        if rule is None or (sport, _norm(g.get("game", ""))) in seen:
            continue
        seen.add((sport, _norm(g.get("game", ""))))
        tip = _tip(g.get("tip_time"))
        mt, ml = _f(g.get("market_total")), _f(g.get("locksai_total"))
        if tip is None or tip <= now or mt is None or ml is None:
            continue
        gap = mt - ml          # positive = locksAI total is below the market: Under side
        if not (rule["min_gap"] <= gap <= rule["max_gap"]):
            continue
        o = odds_by.get(_norm(g.get("game", "")))
        if not o:
            if sport not in ("NFL", "NCAAF"):     # football_week.json market totals are already a consensus line
                continue
        else:
            from .source_merge import books_split_blocks_market
            if books_split_blocks_market(o, "total", sport):
                continue
            nb, rng = _f(o.get("books_quoted")), _f(o.get("total_range"))
            if nb is None or nb < rule["min_books"] or (rng is not None and rng > rule["max_book_range"]):
                continue
        out.append({"sport": sport, "game": g["game"], "tip_time": g["tip_time"], "side": "Under",
                    "line": f"{mt:g}", "price": "-110", "book": "assumed -110 (under price not in feed)",
                    "model_total": f"{ml:.1f}", "market_total": f"{mt:g}", "gap": f"{gap:.1f}",
                    "confidence": "low", "status": STATUS})
    out.sort(key=lambda r: (str(_tip(r["tip_time"])), r["game"]))
    return out[:MAX_LEANS]


def log_leans(leans: list[dict], path: Path | None = LOG_FILE, now: dt.datetime | None = None) -> int:
    """Append leans not logged yet (one per game and Pacific date; the first line seen is kept). Returns new count."""
    if path is None or not leans:
        return 0
    now = now or dt.datetime.now(dt.timezone.utc)
    try:
        log = json.loads(Path(path).read_text())
    except Exception:
        log = {}
    n = 0
    for l in leans:
        tip = _tip(l["tip_time"])
        day = tip.astimezone(PT).date().isoformat() if tip else str(l["tip_time"])[:10]
        key = f"{day}|{_norm(l['game'])}|under"
        if key in log:
            continue
        log[key] = {"date": day, "sport": str(l.get("sport", "NCAAB")).lower(), "game": l["game"], "market": "total", "toward": "under",
                    "line": float(l["line"]), "price": -110.0, "bet": f"Under {l['line']}",
                    "model_total": float(l["model_total"]), "gap": float(l["gap"]),
                    "logged_at": now.astimezone(PT).isoformat(timespec="seconds")}
        n += 1
    if n:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(path) + ".tmp")
        tmp.write_text(json.dumps(log, indent=1))
        os.replace(tmp, path)
    return n


def refresh_totals_leans(out_dir: Path | str, log_path: Path | None = None, now: dt.datetime | None = None) -> dict:
    """Rewrite model.json totals_leans / totals_leans_note from games.json + odds_check.json in out_dir. Idempotent;
    writes only when changed. Returns {"leans": n, "logged": n, "changed": bool}."""
    out_dir = Path(out_dir)
    mp, gp = out_dir / "model.json", out_dir / "games.json"
    if not mp.exists() or not gp.exists():
        return {"leans": 0, "logged": 0, "changed": False}

    def load(p):
        try:
            return json.loads(p.read_text()) if p.exists() else None
        except Exception:
            return None

    leans = build_leans(load(gp) or {}, load(out_dir / "odds_check.json"), now, load(out_dir / "football_week.json"))
    logged = log_leans(leans, log_path, now)      # every candidate is tracked (so the learned rule can be re-checked)
    try:  # an ADOPTED per-sport minimum-gap rule from the weekly self-learning step only trims what is shown
        from .learn import lean_allowed
        leans = [l for l in leans if lean_allowed("totals_lean", l["sport"], _f(l["gap"]))[0]]
    except Exception:
        pass
    try:  # spotlight Under leans (trial): every candidate logged; shown only for sports whose trial is live
        from . import spotlight_leans
        real = log_path is not None and Path(log_path) == LOG_FILE
        spot = spotlight_leans.build(load(gp) or {}, load(out_dir / "football_week.json"), now or dt.datetime.now(dt.timezone.utc),
                                     None if real else {}, None if real else {})
        spot_log = spotlight_leans.LOG_FILE if real else (Path(log_path).parent / "totals_spotlight_log.json" if log_path else None)
        logged += spotlight_leans.log(spot, spot_log, now)
        have = {(l["sport"], l["game"]): l for l in leans}
        for s in spot:
            if not s["_meta"].get("live"):
                continue
            row = {k: v for k, v in s.items() if k != "_meta"}
            if (s["sport"], s["game"]) in have:
                have[(s["sport"], s["game"])]["status"] += "; also a spotlight trial game"
            elif len(leans) < MAX_LEANS:
                leans.append(row)
    except Exception:
        pass
    doc = json.loads(mp.read_text())
    if doc.get("totals_leans") == leans and doc.get("totals_leans_note") == NOTE:
        return {"leans": len(leans), "logged": logged, "changed": False}
    doc["totals_leans"], doc["totals_leans_note"] = leans, NOTE
    from .feed import _write_json, validate
    problems = validate("model", doc)
    if problems:
        raise ValueError("model.json failed validation: " + "; ".join(problems))
    _write_json(mp, doc)
    return {"leans": len(leans), "logged": logged, "changed": True}
