#!/usr/bin/env python3
"""Nightly locksAI parlay (added 2026-12-15). Rules:
  * legs = spreads and totals that pass every pick gate (pick_gates.py) and the unattended-card house rules
    (ci/early_picks.house_rule_reason), unstarted, tipping on the card's Pacific date
  * no two legs from the same game (pick_gates.select_one_per_game), 2 to 4 legs, ranked by EV
  * one book when 2+ legs share their best-price book; otherwise the best price per leg, said plainly
  * honest combined hit chance = product of each leg's blended (market-weighted) win chance; legs from different
    games are treated as independent. Parlays multiply the house edge: no guarantees, small stakes only.
Writes <picks log>/<date>_locksai_parlay.json (same layout as before plus ev, rules) and prints a chat-ready summary.
  python parlay.py [--repo DATA_REPO] [--date today|YYYY-MM-DD] [--max-legs 4] [--dry-run]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from collections import Counter
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ci"))
import best_bets as bb  # noqa: E402
from betting_model import pick_gates, sizing  # noqa: E402

PT = ZoneInfo("America/Los_Angeles")
MIN_LEGS, MAX_LEGS = 2, 4


def _amer(dec: float) -> str:
    return f"+{round((dec - 1) * 100)}" if dec >= 2 else f"{round(-100 / (dec - 1))}"


def build(cands: list[dict], now: dt.datetime, house_rule=None, odds_by: dict | None = None, max_legs: int = MAX_LEGS) -> dict:
    max_legs = max(MIN_LEGS, min(MAX_LEGS, max_legs))
    try:
        from betting_model import trials as _tr
        totals_off = _tr.is_live("totals_tracking_only")
    except Exception:
        totals_off = False
    allowed_markets = ("spread",) if totals_off else ("spread", "total")
    ok = []
    for r in cands:
        if r.get("market") not in allowed_markets or not r.get("gates_ok"):
            continue
        if house_rule and house_rule(r, (odds_by or {}).get(" ".join(str(r["matchup"]).lower().split())), now):
            continue
        ok.append(r)
    ok.sort(key=lambda r: -float(r["ev_best"]))
    ok, _ = pick_gates.select_one_per_game(ok)                    # never two legs from one game
    books = Counter(str(r["book"]) for r in ok)
    book, n = (books.most_common(1)[0] if books else ("", 0))
    if n >= MIN_LEGS:
        legs, mixed = [r for r in ok if str(r["book"]) == book][:max_legs], False
    else:
        legs, mixed = ok[:max_legs], True
    mkt_label = "spreads only (game totals are tracking only)" if totals_off else "spreads/totals"
    doc = {"book": None, "stake_example": 10, "combined_price": None, "model_hit_prob": None, "ev": None, "legs": [],
           "rules": f"2-4 legs, {mkt_label} that pass every check, one per game, one book when possible",
           "note": ""}
    if len(legs) < MIN_LEGS:
        pick_word = "spread pick" if totals_off else "spread or total pick"
        doc["note"] = (f"No parlay tonight: only {len(legs)} {pick_word} passed every check. "
                       f"A parlay needs at least {MIN_LEGS} qualifying picks from different games.")
        return doc
    dec, hit = 1.0, 1.0
    for r in legs:
        d = sizing.decimal_odds(r["price"])
        dec *= d
        hit *= float(r["p_blended"])
        doc["legs"].append({"sport": r["sport_up"], "game": r["matchup"],
                            "tip_time": r["tip"].astimezone(PT).isoformat(timespec="minutes"),
                            "bet": f"{str(r['side']).title() if r['market'] == 'total' else r['side']} {r['line']}",
                            "market": r["market"], "price": f"{int(round(float(r['price']))):+d}", "book": str(r["book"]),
                            "hit_prob": f"{100 * float(r['p_blended']):.1f}%", "ev": f"{100 * float(r['ev_best']):+.1f}%"})
    doc.update(book=("mixed (best price per leg)" if mixed else book), combined_price=_amer(dec),
               model_hit_prob=f"{100 * hit:.1f}%", ev=f"{100 * (hit * dec - 1):+.1f}%")
    doc["note"] = (f"Honest hit chance about {100 * hit:.0f}% (1 in {1 / hit:.1f}); legs treated as independent. "
                   + ("No single book had 2+ legs at its best price, so each leg shows its own book. " if mixed else "")
                   + "Parlays multiply the house edge: small stake only, no guarantees.")
    return doc


def text(doc: dict, date: str) -> str:
    if not doc["legs"]:
        return f"locksAI parlay {date}: {doc['note']}"
    lines = [f"locksAI parlay {date} ({len(doc['legs'])} legs, {doc['book']}): {doc['combined_price']}, "
             f"hit chance {doc['model_hit_prob']}, model EV {doc['ev']}"]
    lines += [f"  {i}. {l['sport']} {l['game']}: {l['bet']} {l['price']} ({l['book']}, {l['hit_prob']})"
              for i, l in enumerate(doc["legs"], 1)]
    lines.append(doc["note"])
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get("BE_DATA_REPO", "/workspace/bettingedge-data-repo"))
    ap.add_argument("--picks-log", default=os.environ.get("BE_PICKS_LOG", "/workspace/betting-picks-log"))
    ap.add_argument("--date", default="today")
    ap.add_argument("--max-legs", type=int, default=MAX_LEGS)
    ap.add_argument("--source", default="midnight")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    now = dt.datetime.now(dt.timezone.utc)
    date = bb.resolve_date(a.date, now) or now.astimezone(PT).date().isoformat()
    docs, _ = bb.load_feeds(offline=True, repo=Path(a.repo))
    cands, _excl, _w = bb.build_candidates(docs, bb.load_model_run(now), now, None, date)
    import early_picks as ep
    odds_by = {" ".join(str(g["game"]).replace(" @ ", " at ").lower().split()): g
               for g in (docs.get("odds_check") or {}).get("games", [])}
    doc = {"date": date, "source": a.source, **build(cands, now, ep.house_rule_reason, odds_by, a.max_legs)}
    print(text(doc, date))
    if not a.dry_run:
        d = Path(a.picks_log)
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{date}_locksai_parlay.json").write_text(json.dumps(doc, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
