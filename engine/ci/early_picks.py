#!/usr/bin/env python3
"""Automatic early picks card (fallback when the locksAI box is offline). Writes picks.json in the PICKS_FORMAT.md
layout plus a top-level "source" marker, and saves a copy to the picks log so nightly grading tracks it.

  python ci/early_picks.py [--repo DATA_REPO] [--picks-log DIR] [--max 4] [--dry-run]

Rules (best_bets.py, unchanged): unstarted games tipping today (PT), books not split, line still quoted, EV >= 2.5% at the
best price, edge-finder flag rules. Extra rules for an unattended card: spreads and totals only (ATS card), price no
worse than -150, no "books split" model warning, at most --max plays ranked by EV then confidence. An empty card is valid.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import best_bets as bb  # noqa: E402
from betting_model.feed import PICK_KEYS, cap_text, checked_at_text, plain, validate  # noqa: E402

PT = ZoneInfo("America/Los_Angeles")
SOURCE = "auto (github-actions)"
CONF = {"medium": "Medium", "lean": "Low-medium", "low": "Low"}


def _num_text(v, signed: bool) -> str:
    try:
        f = float(str(v).replace("+", ""))
    except ValueError:
        return ""
    s = f"{f:g}"
    return (f"+{s}" if f > 0 else s) if signed else s


def to_pick(r: dict, now: dt.datetime) -> dict | None:
    total = r["market"] == "total"
    line = _num_text(r["line"], signed=not total)
    if not line:
        return None
    side = str(r["side"]).strip()
    pick = f"{side.title() if total else side} {line}"
    price = f"{int(round(float(r['price']))):+d}"
    home_margin = r.get("model_margin_home")
    sport = r["sport_up"]
    tip = r["tip"].astimezone(PT).isoformat(timespec="minutes")
    game = str(r["matchup"])
    away, _, home = game.partition(" at ")
    if total:
        proj = f"locksAI total {float(r['model_total']):.1f}" if r.get("model_total") == r.get("model_total") and r.get("model_total") is not None else "locksAI total"
    else:
        try:
            hm = float(home_margin)
            proj = f"locksAI {home if hm >= 0 else away} by {abs(hm):.1f}"
        except (TypeError, ValueError):
            proj = "locksAI projection"
    edge = (f"{proj}; model {100 * r['p_model_raw']:.0f}% raw, {100 * r['p_blended']:.1f}% after blending vs no-vig market "
            f"{100 * r['p_market_fair']:.1f}%; EV about {100 * r['ev_best']:+.1f}% at {r['book']} {price}. Estimate only.")
    reasoning = ("Automatic early card while locksAI is offline: the model number differs from the market by enough to pass "
                 "the standard edge rules. No human review.")
    risk = (f"{r.get('risks') or 'none listed'}. Closing lines beat locksAI in backtests; check injuries and the line "
            f"before betting.")
    if sport == "NHL":
        risk = "Confirm starting goalies. " + risk
    p = {"sport": sport, "game": plain(game), "tip_time": tip, "pick": plain(pick), "line": line, "price": price,
         "book": plain(r["book"]), "checked_at": checked_at_text(now.astimezone(PT)),
         "confidence": CONF.get(str(r.get("confidence")), "Low"), "edge": cap_text(edge), "reasoning": cap_text(reasoning),
         "risk": cap_text(risk)}
    return {k: p[k] for k in PICK_KEYS}


def build(repo: Path, now: dt.datetime, max_n: int = 4) -> dict:
    docs, where = bb.load_feeds(offline=True, repo=repo)
    run = bb.load_model_run(now)
    today = now.astimezone(PT).date().isoformat()
    cands, _excl, warns = bb.build_candidates(docs, run, now, None, today)
    picks, seen = [], set()
    for r in cands:
        if r["market"] not in ("spread", "total") or float(r["price"]) < -150:
            continue
        if "books split" in str(r.get("warnings", "")):
            continue
        if r["matchup"] in seen:
            continue
        p = to_pick(r, now)
        if p:
            picks.append(p)
            seen.add(r["matchup"])
        if len(picks) >= max_n:
            break
    for w in warns:
        print("warning:", w)
    return {"date": today, "updated_at": now.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "picks": picks, "source": SOURCE}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get("BE_DATA_REPO", "/workspace/bettingedge-data-repo"))
    ap.add_argument("--picks-log", default=os.environ.get("BE_PICKS_LOG", ""))
    ap.add_argument("--max", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    now = dt.datetime.now(dt.timezone.utc)
    doc = build(Path(a.repo), now, a.max)
    errs = validate("picks", doc)
    if errs:
        print("picks.json failed validation, not written:", errs)
        return 1
    txt = json.dumps(doc, indent=1, ensure_ascii=False) + "\n"
    print(f"{len(doc['picks'])} auto picks for {doc['date']}")
    for p in doc["picks"]:
        print(f"  {p['sport']} {p['game']}: {p['pick']} {p['price']} {p['book']} [{p['confidence']}]")
    if a.dry_run:
        return 0
    out = Path(a.repo) / "picks.json"
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(txt)
    os.replace(tmp, out)
    if a.picks_log:
        d = Path(a.picks_log)
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{doc['date']}.auto.json").write_text(txt)   # dict-shaped like the box picks log; never overwrites a box card
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
