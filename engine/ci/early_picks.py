#!/usr/bin/env python3
"""Automatic picks card (fallback when the locksAI box is offline): the 00:40 PT early card and the ~10:35 AM PT daily
card. Writes picks.json in the PICKS_FORMAT.md layout plus top-level "source": "github-backup" and "card"
("midnight"|"10am"), and saves a copy to the picks log (<date>.auto.json) so nightly grading tracks it.
Never replaces a card the locksAI box posted for the same day (picks.json date = today and source not a backup source).

  python ci/early_picks.py [--repo DATA_REPO] [--picks-log DIR] [--max 4] [--card midnight|10am] [--dry-run]

Cross-check gates (betting_model/pick_gates.py, shared with best_bets.py and bet_alerts.py; added 2026-12-08): every play must
also pass agreement (3+ books, 2+ at the number, model beats the no-vig market, status not "books split" or "source conflict",
book range under CONFLICT[sport]), other models (T-Rank / BPI do not side with the market), injury (no key GTD / questionable
player, injuries.json present and fresh), goalie (NHL: both starters Confirmed) and price (-120 or better). One play per game.
A play that fails a gate is skipped, never forced: fewer than --max picks is normal and the risk text says so.

Rules (best_bets.py, unchanged): unstarted games tipping today (PT), books not split, line still quoted, EV >= 2.5% at the
best price, edge-finder flag rules. Extra rules for an unattended card: spreads and totals only (ATS card), price no
worse than -150, no "books split" model warning, at most --max plays ranked by EV then confidence. An empty card is valid.
House rules (owner, 2026-12-08): no started games; skip book splits (odds_check status or a wide book range on that
market); skip absurd lines (outside the sport's plausible range or off the consensus number); totals at most Low
confidence; no -1.5 puck lines (NHL favorite side); one play per game.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import best_bets as bb  # noqa: E402
from betting_model import market_rules, pick_gates, sharp, sizing  # noqa: E402
from betting_model.feed import PICK_KEYS, cap_text, checked_at_text, clamp_checked_at, plain, validate  # noqa: E402

PT = ZoneInfo("America/Los_Angeles")
SOURCE = "github-backup"
BACKUP_SOURCES = ("github-backup", "auto (github-actions)")
# plausible line ranges (absolute spread max, total min..max) per sport; outside = bad data, skipped
SPREAD_MAX = {"NBA": 25, "NCAAB": 50, "NFL": 25, "NCAAF": 50, "NHL": 2.5}
TOTAL_RANGE = {"NBA": (150, 320), "NCAAB": (100, 200), "NFL": (25, 70), "NCAAF": (30, 90), "NHL": (4, 9)}
CONSENSUS_GAP = {"spread": 1.5, "total": 2.0}     # pick number vs odds_check consensus; NHL uses 0.5 / 0.5
CONF = {"medium": "Medium", "lean": "Low-medium", "low": "Low"}


def _num_text(v, signed: bool) -> str:
    try:
        f = float(str(v).replace("+", ""))
    except ValueError:
        return ""
    s = f"{f:g}"
    return (f"+{s}" if f > 0 else s) if signed else s


def to_pick(r: dict, now: dt.datetime, note: str = "", public_row: dict | None = None) -> dict | None:
    total = r["market"] == "total"
    ml = r["market"] == "moneyline"
    line = "ML" if ml else _num_text(r["line"], signed=not total)
    if not line:
        return None
    side = str(r["side"]).strip()
    pick = f"{side} ML" if ml else f"{side.title() if total else side} {line}"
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
    gates = r.get("gates") or {}
    reasoning = "Automatic card while locksAI is offline, no human review."
    if gates:
        ag = gates.get("agreement", {}).get("why", "")
        om = gates.get("other_models", {}).get("why", "")
        reasoning += " Cleared the cross-checks: " + "; ".join(x for x in (ag, om if "no external" not in om else "", "price ok") if x) + "."
        if sport == "NHL" and gates.get("goalie", {}).get("status") == "pass":
            reasoning += " Both goalies confirmed."
    else:
        reasoning += " The model number differs from the market by enough to pass the standard edge rules."
    warns = [f"{w}" for _, w in pick_gates.warned(gates)] if gates else []
    mkt_note = market_rules.flag_text(r.get("mkt_flags"))                 # market-behavior trial rules (market_rules.py)
    risk = " ".join(x for x in (("; ".join(warns) + ".") if warns else "", note, (mkt_note + ".") if mkt_note else "",
                                "Closing lines beat locksAI in backtests; recheck injuries" + (", goalies" if sport == "NHL" else "")
                                + " and the line before betting.") if x)
    conf = CONF.get(str(r.get("confidence")), "Low")
    if conf == "Medium":
        conf = "Low-medium"          # unattended card, no human review: never above Low-medium
    if warns:
        conf = "Low"                 # a gate warning (for example no injury reports) means Low
    p = {"sport": sport, "game": plain(game), "tip_time": tip, "pick": plain(pick), "line": line, "price": price,
         "book": plain(r["book"]), "checked_at": checked_at_text(now.astimezone(PT)),
         "confidence": conf, "edge": cap_text(edge), "reasoning": cap_text(reasoning),
         "risk": cap_text(risk)}
    out = {k: p[k] for k in PICK_KEYS}
    u = market_rules.adjust_units(sizing.units_for(r.get("ev_best"), r.get("price")), r.get("mkt_flags"))   # bet size by edge (sizing.py), trimmed by caution rules
    out["units"] = sizing.units_text(u) if u is not None else ""
    sig = sharp.sharp_signal(public_row, r["market"], side.lower() == "over" if total else side == home.strip())
    if sig:
        out["sharp_signal"] = plain(sig)                          # information only (sharp.py VALIDATED = False)
    out["bet_timing"] = r.get("bet_timing") or ""                 # "now" | "wait" | "" (line-move predictor, pick_signals.py)
    # trial model tags for the site (Dec 16 prompt: "Trial model" tag + collapsed "Model notes"); omitted when the pick has none
    feat_list = [x for x in str(r.get("trial_signals") or "").split(",") if re.fullmatch(r"[a-z0-9_]+", x)]
    raw_notes = str(r.get("signal_notes") or "")
    if ml:
        try:
            from betting_model import trials as _tr
            if _tr.is_live("daily_card_moneylines"):
                if "daily_card_moneylines" not in feat_list:
                    feat_list.append("daily_card_moneylines")
                if "moneyline daily card trial" not in raw_notes.lower():
                    raw_notes = (raw_notes + " | " if raw_notes else "") + "Moneyline daily card trial (tracked against spreads/totals control)"
        except Exception:
            pass
    feats = ",".join(feat_list)
    if feats:
        out["trial_features"] = feats
    notes = cap_text(plain(raw_notes).replace("...", ""))
    if notes and feats:
        out["signal_notes"] = notes
    try:   # 2026-12-22 Part 3: conservative quarter-Kelly stake (additive optional keys)
        from betting_model import staking
        sport = str(r.get("sport") or r.get("sport_up") or "").lower()
        k = staking.kelly_units(r.get("p_blended"), r.get("price"), confidence=r.get("confidence"),
                                risk_flag=staking.risk_flagged(r), sample_verified=staking.sport_sample_verified(sport))
        out["recommended_units"] = f"{k['units']:.2f}"
        out["staking_note"] = plain(k["note"])[:280]
    except Exception:
        pass
    return out


def _f(v):
    try:
        f = float(str(v).replace("+", ""))
        return f if f == f else None
    except (TypeError, ValueError):
        return None


def _consensus(odds_row: dict | None, market: str, side: str, home: str):
    """odds_check consensus number for this market, in the pick's own view (spread: the picked team's number)."""
    if not odds_row:
        return None
    if market == "total":
        return _f(odds_row.get("consensus_total") or odds_row.get("total"))
    txt = str(odds_row.get("consensus_spread") or "").strip()      # e.g. "UMBC Retrievers -3.5"
    team, _, num = txt.rpartition(" ")
    v = 0.0 if num.upper() in ("PK", "PICK") else _f(num)
    if v is None or not team:
        return None
    if team == side:
        return v
    away, _, h = str(odds_row.get("game", "")).partition(" at ")
    return -v if side in (away, h) else None


def house_rule_reason(r: dict, odds_row: dict | None, now: dt.datetime) -> str | None:
    """Why this candidate breaks a house rule, or None when it may go on the card."""
    from bet_alerts import range_split_reason
    sport = str(r.get("sport_up", "")).upper()
    market = "spread" if r["market"] == "puck line" else r["market"]
    price = _f(r.get("price"))
    allow_ml = False
    if market == "moneyline":
        try:
            from betting_model import trials as _tr
            ml_trial = _tr.is_live("daily_card_moneylines")
        except Exception:
            ml_trial = False
        if not ml_trial:
            return "not a spread or total (ATS card)"
        if price is None:
            return "no price"
        if price < -500:
            return "moneyline favorite heavier than -500"
        if price > 300:
            return "moneyline longshot worse than +300"
        allow_ml = True
    if market == "total":
        try:
            from betting_model import trials as _tr
            if _tr.is_live("totals_tracking_only"):
                return "game totals are tracking only (live trial)"
        except Exception:
            pass
    if market not in ("spread", "total") and not allow_ml:
        return "not a spread or total (ATS card)"
    tip = r.get("tip")
    if tip is None or tip <= now:
        return "game started"
    if market != "moneyline" and (price is None or price < -150):
        return "price worse than -150"
    warnings = [w.strip() for w in str(r.get("warnings", "") or "").split(";")]
    blocked_warning = False
    for w in warnings:
        if "books split" not in w:
            continue
        warned_market = next((m for m in ("spread", "total") if f"books split on {m}" in w), None)
        candidate_market = "spread" if market in ("spread", "puck line", "moneyline") else market
        if warned_market is None or warned_market == candidate_market:
            blocked_warning = True
    from betting_model.source_merge import books_split_blocks_market
    if blocked_warning or books_split_blocks_market(odds_row, market, sport):
        return "books split"
    why = range_split_reason(odds_row, sport, market)
    if why:
        return why
    if market == "moneyline":
        return None
    line = _f(r.get("line_value", r.get("line")))
    if line is None:
        return "no line"
    if market == "spread":
        if sport == "NHL" and line < 0:
            return "no -1.5 puck lines"
        if abs(line) > SPREAD_MAX.get(sport, 50):
            return f"absurd spread {line:+g}"
    else:
        lo, hi = TOTAL_RANGE.get(sport, (0, 1000))
        if not lo <= line <= hi:
            return f"absurd total {line:g}"
    away, _, home = str(r["matchup"]).partition(" at ")
    cons = _consensus(odds_row, market, str(r.get("side", "")), home)
    gap = 0.5 if sport == "NHL" else CONSENSUS_GAP[market]
    if cons is not None and abs(cons - line) > gap + 1e-9:
        return f"line {line:g} is off the consensus {cons:g} (outlier book)"
    return None


MAX_ML_PICKS = 2   # separate daily-card cap for moneylines (trial) so they never take spread/total slots


def build(repo: Path, now: dt.datetime, max_n: int = 4, card: str = "midnight", docs: dict | None = None,
          run=None, skipped: list | None = None, use_gates: bool = True, report: dict | None = None,
          max_ml: int = MAX_ML_PICKS) -> dict:
    """use_gates=False reproduces the card before the 2026-12-08 cross-check gates (kept for before/after comparisons).
    report (optional dict) is filled with the candidates, why each skipped play was skipped, and an honest note."""
    if docs is None:
        docs, _where = bb.load_feeds(offline=True, repo=repo)
    if run is None:
        run = bb.load_model_run(now)
    today = now.astimezone(PT).date().isoformat()
    cands, _excl, warns = bb.build_candidates(docs, run, now, None, today)
    odds_by = {" ".join(str(g["game"]).replace(" @ ", " at ").lower().split()): g
               for g in (docs.get("odds_check") or {}).get("games", [])}
    skipped = skipped if skipped is not None else []
    try:
        from betting_model import trials as _tr
        smg_live = _tr.is_live("sport_market_gates")
        ml_live = _tr.is_live("daily_card_moneylines")
    except Exception:
        smg_live, ml_live = False, False
    passed, control_passed_n = [], 0
    for r in cands:
        why = house_rule_reason(r, odds_by.get(" ".join(str(r["matchup"]).lower().split())), now)
        if why:
            skipped.append((r["matchup"], why))
            continue
        if r.get("market") != "moneyline" and (not use_gates or not r.get("gates") or r.get("gates_ok")):
            control_passed_n += 1
        use_trial = smg_live or (ml_live and r.get("market") == "moneyline")
        active_gates = (r.get("gates_trial") or r.get("gates")) if use_trial else r.get("gates")
        active_ok = r.get("gates_trial_ok", r.get("gates_ok")) if use_trial else r.get("gates_ok")
        if use_gates and active_gates and not active_ok:
            skipped.append((r["matchup"], pick_gates.short_fail(active_gates)))
            continue
        passed.append(r)
    # Separate spreads/totals (up to max_n) from moneylines (up to max_ml) so moneylines never take spread/total slots
    # and k=0.1 spread shrinkage never distorts cross-market ranking. Each group is ranked by EV within its own group.
    passed_st = [r for r in passed if r.get("market") != "moneyline"]
    passed_ml = [r for r in passed if r.get("market") == "moneyline"]
    kept_st, dropped_st = pick_gates.select_one_per_game(passed_st, max_n)
    st_games = {" ".join(str(r["matchup"]).lower().split()) for r in kept_st}
    ml_eligible = []
    for r in passed_ml:
        if " ".join(str(r["matchup"]).lower().split()) in st_games:
            skipped.append((r["matchup"], "already on spread/total card (one pick per game)"))
        else:
            ml_eligible.append(r)
    kept_ml, dropped_ml = pick_gates.select_one_per_game(ml_eligible, max_ml)
    skipped.extend(dropped_st)
    skipped.extend(dropped_ml)
    kept = kept_st + kept_ml
    note_st = ""
    if use_gates and len(kept_st) < max_n:
        note_st = (f"Only {len(kept_st)} of up to {max_n} spread/total plays passed every cross-check today, so this card is short on purpose."
                   if kept_st else "")
    note_ml = ""
    if use_gates and ml_live and len(kept_ml) < max_ml and kept_ml:
        note_ml = f"Only {len(kept_ml)} of up to {max_ml} moneyline plays passed every cross-check today."
    pub_by = {" ".join(str(g.get("game", "")).replace(" @ ", " at ").lower().split()): g
              for g in (docs.get("public") or {}).get("games", [])}
    picks, moneylines = [], []
    for r in kept_st:
        p = to_pick(r, now, note_st, pub_by.get(" ".join(str(r["matchup"]).lower().split())))
        if p:
            if r["market"] == "total" and p["confidence"] != "Low":
                p["confidence"] = "Low"          # totals and overs: Low confidence at most
            picks.append(p)
    for r in kept_ml:
        p = to_pick(r, now, note_ml, pub_by.get(" ".join(str(r["matchup"]).lower().split())))
        if p:
            moneylines.append(p)
    for w in warns:
        print("warning:", w)
    if report is not None:
        report.update({"date": today, "card": card, "candidates": len(cands), "kept": len(picks) + len(moneylines),
                       "kept_spreads_totals": len(picks), "kept_moneylines": len(moneylines),
                       "control_passed": control_passed_n, "trial_passed": len(passed),
                       "skipped": [{"game": g, "why": w} for g, w in skipped],
                       "note": note_st or note_ml or (f"No play passed every cross-check; the card is empty on purpose (nothing forced)."
                                                      if use_gates and not picks and not moneylines else ""),
                       "gates": {r["matchup"]: {k: v["status"] for k, v in (r.get("gates") or {}).items()} for r in kept}})
    doc = {"date": today, "updated_at": now.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "picks": picks, "moneylines": moneylines, "source": SOURCE, "card": card}
    if not picks and not moneylines:    # 2026-12-15: clean "nothing worth betting" card (PICKS_FORMAT.md no_bet_note)
        doc["no_bet_note"] = ("Nothing worth betting on this card: no play cleared every check. "
                              "locksAI does not force picks; passing is a normal, good result.")
    return doc


def box_card_today(repo: Path, now: dt.datetime, card: str) -> str | None:
    """Reason not to write: the box already posted today's card, or this backup card already exists."""
    try:
        cur = json.loads((repo / "picks.json").read_text())
    except Exception:
        return None
    today = now.astimezone(PT).date().isoformat()
    if str(cur.get("date")) != today:
        return None
    src = str(cur.get("source", "locksai-box"))
    if src not in BACKUP_SOURCES:
        return f"the locksAI box already posted today's card (source {src})"
    if card == "midnight" or cur.get("card") == card or (card in ("9am", "10am") and cur.get("card") in ("9am", "10am")):
        return f"today's backup {cur.get('card') or 'early'} card is already posted"
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get("BE_DATA_REPO", "/workspace/bettingedge-data-repo"))
    ap.add_argument("--picks-log", default=os.environ.get("BE_PICKS_LOG", ""))
    ap.add_argument("--max", type=int, default=4)
    ap.add_argument("--card", choices=["midnight", "9am", "10am"], default="midnight")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    now = dt.datetime.now(dt.timezone.utc)
    stop = box_card_today(Path(a.repo), now, a.card)
    if stop:
        print(f"no backup card written: {stop}")
        return 0
    report: dict = {}
    doc = build(Path(a.repo), now, a.max, a.card, report=report)
    doc = clamp_checked_at(doc)
    errs = validate("picks", doc)
    if errs:
        print("picks.json failed validation, not written:", errs)
        return 1
    txt = json.dumps(doc, indent=1, ensure_ascii=False) + "\n"
    mls = doc.get("moneylines") or []
    print(f"{len(doc['picks'])} spreads/totals + {len(mls)} moneylines auto picks for {doc['date']}")
    for p in list(doc["picks"]) + list(mls):
        print(f"  {p['sport']} {p['game']}: {p['pick']} {p['price']} {p['book']} [{p['confidence']}]")
    print(f"gates: {report.get('candidates', 0)} candidates, {len(report.get('skipped', []))} skipped. {report.get('note', '')}")
    for x in report.get("skipped", [])[:12]:
        print(f"  skip {x['game']}: {x['why']}")
    if a.dry_run:
        return 0
    try:                      # why plays were skipped (not a feed; staged by actions_commit.sh)
        hist = ROOT / "history"
        hist.mkdir(exist_ok=True)
        (hist / "pick_gates_last.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    except OSError as e:
        print("could not write pick_gates_last.json:", e)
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
