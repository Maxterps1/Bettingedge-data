#!/usr/bin/env python3
"""Actionable bet alerts from line moves and opening-line value. Information, not advice; nothing places a bet.

Cross-check gates (betting_model/pick_gates.py, same rules as the backup picks card and best_bets.py): an alert must ALSO
pass agreement (3+ books, 2+ at the number, model beats the real no-vig market, status not books split or source conflict,
book range under CONFLICT[sport]), injury (no key GTD / questionable player; injuries.json present and fresh), goalie (NHL:
both starters Confirmed) and price (-120 or better). A failed gate skips the alert with the reason in the skipped list.

An alert fires only when ONE of these holds:
  (a) playbook: a live move matches a move_playbook row with >= 100 samples and a follow or fade win rate >= 55%
      (and above the break-even of the price still available now, +2 points of margin), at a number and price that
      are still quoted now (not the closing number);
  (b) value: locksAI EV >= 3% at the best current price, from a real model run (not the 50% feed screen), with
      edge-finder confidence "medium" or better.
Always excluded: book splits, puck-line side flips, started games, prices worse than -150, moneyline moves for
rule (a) (a straight-up win rate is not comparable to the price), and moves whose matching playbook rows point in
opposite directions.

Files (all under alerts/, relative to this folder):
  new_bet_alerts.json   alerts raised in THIS run only (the hourly routine messages the owner from this file)
  bet_alerts_state.json dedupe state: one alert per game and market per day
  bet_alerts_log.json   dict log of every alert ever raised, keyed by alert id, with the alert time
Open alerts for the site go to results.json key "open_bet_alerts" (see write_open_to_results).

Usage: python3 bet_alerts.py [--repo /workspace/bettingedge-data-repo] [--dry-run] [--offline] [--no-results]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import statistics
import sys
from pathlib import Path


def _atomic_write(path, text):
    """Write via a temp file and rename, so a crash or a concurrent reader never sees a half-written feed."""
    import os as _os
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(text)
    _os.replace(tmp, path)
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from betting_model import market_rules, pick_gates  # noqa: E402
from betting_model.config import MOVE_THRESHOLDS  # noqa: E402
from betting_model.odds import no_vig  # noqa: E402

PT = ZoneInfo("America/Los_Angeles")
ALERTS = ROOT / "alerts"
NEW_FILE = ALERTS / "new_bet_alerts.json"
STATE_FILE = ALERTS / "bet_alerts_state.json"
LOG_FILE = ALERTS / "bet_alerts_log.json"
REPO = Path(__import__("os").environ.get("BE_DATA_REPO", "/workspace/bettingedge-data-repo"))
MIN_SAMPLES = 100
MIN_RATE = 55.0
RATE_MARGIN = 2.0          # win rate must beat the price's break-even by this many points
MIN_EV = 0.03
WORST_PRICE = -150.0
OPEN_CAP = 8
# who raised the alert: the GitHub Actions backup or the locksAI box (records can be split by origin)
ORIGIN = "github-backup" if __import__("os").environ.get("GITHUB_ACTIONS") == "true" else "locksai-box"
OPEN_KEYS = ["sport", "game", "tip_time", "bet", "line", "price", "book", "reason", "confidence", "alerted_at"]
CAUSES = {"sharp money": "sharp-money signal", "reverse line movement": "reverse line movement",
          "public side": "public side", "injury news": "injury or goalie news", "no clear cause": ""}
WHY_TAGS = [("sharp-money signal", "sharp money"), ("reverse line movement", "reverse line movement"),
            ("public side", "public side"), ("injury or goalie news", "injury news")]


# ------------------------------------------------------------------------------------------------ helpers
def _norm(s: str) -> str:
    return " ".join(str(s).replace(" @ ", " at ").lower().split())


def _teams(game: str):
    g = str(game).replace(" @ ", " at ")
    if " at " not in g:
        return None
    a, h = g.split(" at ", 1)
    return a.strip(), h.strip()


def _num(s):
    m = re.search(r"[+-]?\d+(?:\.\d+)?", str(s))
    return float(m.group()) if m else None


def _price_txt(p) -> str:
    return "" if p is None else f"{int(round(p)):+d}"


def _breakeven_pct(price: float) -> float:
    return 100 * (-price / (-price + 100) if price < 0 else 100 / (price + 100))


def _tip(s):
    try:
        t = dt.datetime.fromisoformat(str(s))
        return t if t.tzinfo else t.replace(tzinfo=PT)
    except ValueError:
        return None


def _plain(s: str) -> str:
    from betting_model.feed import plain
    return plain(s)


def _load(p: Path, default):
    try:
        return json.loads(p.read_text())
    except Exception:
        return default


# ----------------------------------------------------------------------------------------------------------------
# Books-split by range. odds_check "status" only says "books split" when a book is far from the consensus, so a game
# can be "agree" while books are a full goal apart on the total (NHL 5.5 / 6 / 6.5 -> total_range "1"). The owner's rule
# is to skip book-split lines, so check the range of the market being alerted. spread_range is already canonicalized
# (NHL puck-line side flips count as 0; those moves are excluded separately).
TOTAL_SPLIT_RANGE = {"nhl": 1.0, "nba": 1.5, "ncaab": 1.5, "nfl": 1.5, "ncaaf": 1.5}
SPREAD_SPLIT_RANGE = 1.0


def range_split_reason(odds_row: dict | None, sport: str, market: str) -> str | None:
    """Skip reason when the alerted market's book range in odds_check is too wide, else None."""
    if not odds_row:
        return None
    market = "spread" if market == "puck line" else market
    if market == "total":
        key, thr = "total_range", TOTAL_SPLIT_RANGE.get(str(sport).lower(), 1.5)
    elif market == "spread":
        from betting_model.source_merge import market_split_limit
        sp_mag = _num(str(odds_row.get("consensus_spread") or "").rpartition(" ")[2])
        key, thr = "spread_range", max(SPREAD_SPLIT_RANGE, market_split_limit(sport, "spread", sp_mag))
    else:
        return None
    rng = _num(odds_row.get(key))
    if rng is None or rng + 1e-9 < thr:
        return None
    return f"books split on the {market} (range {rng:g})"


# ------------------------------------------------------------------------------------------------ (a) parse a move
def parse_move(m: dict) -> dict | None:
    """moves.json row -> {sport, game, away, home, market, toward (home|away|over|under), frm, to (home-view numbers),
    change, tags}. None when the row cannot be read safely."""
    t = _teams(m.get("game", ""))
    if not t:
        return None
    away, home = t
    market = m.get("market")
    if market not in ("spread", "total", "moneyline"):
        return None
    ch = str(m.get("change", ""))
    mt = re.search(r"toward (?:the )?(.+)$", ch)
    if not mt:
        return None
    who = mt.group(1).strip()
    if market == "total":
        toward = "over" if who.lower() == "over" else "under" if who.lower() == "under" else None
        frm, to = _num(m.get("from")), _num(m.get("to"))
    elif market == "spread":
        toward = "home" if who == home else "away" if who == away else None

        def hv(txt):
            team = str(txt).rsplit(" ", 1)[0].strip()
            n = _num(str(txt).rsplit(" ", 1)[-1])
            if n is None:
                return None
            return n if team == home else -n if team == away else None
        frm, to = hv(m.get("from")), hv(m.get("to"))
    else:
        return {"market": "moneyline"}
    size = abs(_num(ch) or 0.0)
    if toward is None or frm is None or to is None:
        return None
    why = str(m.get("why", "")).lower()
    tags = [tag for key, tag in WHY_TAGS if key in why] or ["no clear cause"]
    kt = re.search(r"crossed key numbers? [0-9.]+(?: and [0-9.]+)?", why)   # NFL spread crossing 3 or 7
    return {"sport": str(m.get("sport", "")).upper(), "game": m["game"], "away": away, "home": home, "market": market,
            "toward": toward, "frm": frm, "to": to, "size": size, "tags": tags, "key_tag": kt.group(0) if kt else "",
            "tip_time": m.get("tip_time", ""),
            "detected_at": m.get("detected_at", "")}


def match_playbook(mv: dict, rows: list[dict]) -> tuple[dict | None, str]:
    """Best qualifying playbook row for a parsed spread or total move. Returns (hit, why_not). hit = {row, action
    ('follow'|'fade'), rate, samples, pattern}. Conflicting qualifying rows -> (None, 'conflict')."""
    sport = mv["sport"].lower()
    thr = MOVE_THRESHOLDS.get(sport, {}).get(mv["market"])
    labels = list(mv["tags"]) + ["all"]
    if thr and mv["size"] >= 1.5 * thr:
        labels.append("big (1.5x threshold+)")
    hits = []
    for lab in labels:
        r = next((x for x in rows if x["sport"] == mv["sport"] and x["type"] == f"{mv['market']} move, {lab}"), None)
        if not r or r["samples"] < MIN_SAMPLES or not str(r["follow_win_pct"]).endswith("%"):
            continue
        fw = float(str(r["follow_win_pct"]).rstrip("%"))
        action, rate = ("follow", fw) if fw >= 100 - fw else ("fade", 100 - fw)
        if rate >= MIN_RATE:
            hits.append({"row": r, "action": action, "rate": rate, "samples": r["samples"], "pattern": r["type"]})
    if not hits:
        return None, "no playbook row with 100+ samples and a 55%+ follow or fade rate"
    if len({h["action"] for h in hits}) > 1:
        return None, "matching playbook rows point in opposite directions"
    hits.sort(key=lambda h: (-h["rate"], -h["samples"]))
    return hits[0], ""


# ------------------------------------------------------------------------------------------------ fresh prices
def an_quotes(sport: str, d: dt.date, today: dt.date) -> list[dict]:
    """Action Network per-book quotes (both sides) for one calendar date; the same fetch odds_check uses."""
    from betting_model import source_merge as sm
    return sm._an_day(sport.lower(), d, today)


def find_quote_game(quotes: list[dict], home: str, away: str) -> dict | None:
    from betting_model.source_merge import _same_team
    return next((g for g in quotes if _same_team(g["home"], home, g.get("home_abbr", ""), "") and
                 _same_team(g["away"], away, g.get("away_abbr", ""), "")), None)


def side_prices(qg: dict, market: str, toward: str, line: float | None) -> list[tuple[float, str, float | None]]:
    """[(price, book, other_side_price)] for books that quote exactly this side and number now."""
    from betting_model import actionnetwork as an
    out = []
    for bid in an.REAL_BOOKS:
        b = (qg.get("books") or {}).get(bid)
        if not b:
            continue
        try:
            if market == "spread":
                if b.get("spread_home") is None:
                    continue
                home_line = float(b["spread_home"])
                mine = home_line if toward == "home" else -home_line
                if line is None or abs(mine - line) > 1e-9:
                    continue
                p, o = ((b.get("spread_odds_home"), b.get("spread_odds_away")) if toward == "home"
                        else (b.get("spread_odds_away"), b.get("spread_odds_home")))
            elif market == "total":
                if b.get("total") is None or line is None or abs(float(b["total"]) - line) > 1e-9:
                    continue
                p, o = ((b.get("over_odds"), b.get("under_odds")) if toward == "over"
                        else (b.get("under_odds"), b.get("over_odds")))
            else:
                p, o = ((b.get("ml_home"), b.get("ml_away")) if toward == "home" else (b.get("ml_away"), b.get("ml_home")))
            if p is None or p != p:
                continue
            o = None if (o is None or o != o) else float(o)
            out.append((float(p), an.BOOKS[bid], o))
        except (TypeError, ValueError):
            continue
    return out


def best_now(qg: dict | None, market: str, toward: str, line: float | None):
    """(price, book, no-vig market prob of this side or None) at the best current price, or None if unquoted."""
    if not qg:
        return None
    q = side_prices(qg, market, toward, line)
    if not q:
        return None
    price, book, _ = max(q, key=lambda x: x[0])
    probs = [no_vig(p, o)[0] for p, _, o in q if o is not None]
    return price, book, (statistics.median(probs) if probs else None)


def consensus_number(qg: dict, market: str) -> float | None:
    from betting_model import actionnetwork as an
    vals = [b.get("spread_home" if market == "spread" else "total") for bid in an.REAL_BOOKS
            for b in [(qg.get("books") or {}).get(bid)] if b]
    vals = [float(v) for v in vals if v is not None and v == v]
    if not vals:
        return None
    return an.mode_spread(vals) if market == "spread" else an._mode_line(vals)


# ------------------------------------------------------------------------------------------------ build alerts
def _alert_id(a: dict) -> str:
    return f"{a['date']}|{a['sport']}|{_norm(a['game'])}|{a['market']}"


def _bet_text(market: str, toward: str, home: str, away: str, line):
    if market == "total":
        return f"{'Over' if toward == 'over' else 'Under'} {line:g}"
    name = home if toward == "home" else away
    return f"{name} {line:+g}" if market == "spread" else f"{name} ML"


def playbook_alerts(moves: list[dict], rows: list[dict], odds_by: dict, quote_fn, now: dt.datetime, skipped: list,
                    model_fn=None, gate_data: dict | None = None) -> list[dict]:
    """gate_data = {"injuries_by": {norm game: injuries.json row}, "inj_age_h": hours} turns the pick_gates checks on."""
    out = []
    for m in moves:
        mv = parse_move(m)
        label = m.get("game", "?")
        if mv is None:
            skipped.append((label, "move row not readable"))
            continue
        if mv["market"] == "moneyline":
            skipped.append((label, "moneyline moves are not alert-eligible under rule (a)"))
            continue
        tip = _tip(mv["tip_time"])
        if tip is None or tip <= now:
            skipped.append((label, "game started or no tip time"))
            continue
        if mv["sport"] == "NHL" and mv["market"] == "spread" and (mv["frm"] * mv["to"] < 0 or abs(mv["frm"] - mv["to"]) >= 2):
            skipped.append((label, "puck-line side flip"))
            continue
        from betting_model.source_merge import books_split_blocks_market
        if books_split_blocks_market(odds_by.get(_norm(label)), mv["market"], mv["sport"]):
            skipped.append((label, "books are split"))
            continue
        why_rng = range_split_reason(odds_by.get(_norm(label)), mv["sport"], mv["market"])
        if why_rng:
            skipped.append((label, why_rng))
            continue
        hit, why = match_playbook(mv, rows)
        if not hit:
            skipped.append((label, why))
            continue
        qg = quote_fn(mv["sport"], tip.astimezone(PT).date(), mv["home"], mv["away"])
        if not qg:
            skipped.append((label, "no fresh book quotes"))
            continue
        cur = consensus_number(qg, mv["market"])
        if cur is None or abs(cur - mv["to"]) > 1e-9:
            skipped.append((label, f"line is no longer at the moved number (now {cur})"))
            continue
        if hit["action"] == "follow":
            toward = mv["toward"]
        else:
            toward = {"home": "away", "away": "home", "over": "under", "under": "over"}[mv["toward"]]
        line = (mv["to"] if toward == "home" else -mv["to"]) if mv["market"] == "spread" else mv["to"]
        b = best_now(qg, mv["market"], toward, line)
        if not b:
            skipped.append((label, "that side and number is not quoted now"))
            continue
        price, book, mkt_p = b
        if price < WORST_PRICE:
            skipped.append((label, f"best price {price:+.0f} is worse than {WORST_PRICE:+.0f}"))
            continue
        if hit["rate"] < max(MIN_RATE, _breakeven_pct(price) + RATE_MARGIN):
            skipped.append((label, f"{hit['rate']:.1f}% does not beat the break-even of {price:+.0f} by {RATE_MARGIN:g} points"))
            continue
        bet = _bet_text(mv["market"], toward, mv["home"], mv["away"], line)
        cause = ", ".join(t for t in mv["tags"] if CAUSES.get(t)) or "no single clear cause"
        toward_txt = ("the " + mv["toward"]) if mv["market"] == "total" else (mv["home"] if mv["toward"] == "home" else mv["away"])
        if mv["market"] == "total":
            moved = f"Total moved {mv['frm']:g} to {mv['to']:g}"
        else:
            moved = f"Spread moved {mv['frm']:+g} to {mv['to']:+g} (home view)"
        verb = "Following" if hit["action"] == "follow" else "Fading"
        key_txt = f"{mv['key_tag'].capitalize()}. " if mv.get("key_tag") else ""
        reason = (f"{moved} toward {toward_txt} ({cause}). {key_txt}{verb} at the new number won {hit['rate']:.1f}% "
                  f"(n={hit['samples']}, {hit['pattern']}). Past rate, not a promise."
                  + (" Check the confirmed goalies." if mv["sport"] == "NHL" else ""))
        mp = model_fn(mv, toward, line) if model_fn else None
        if gate_data is not None:
            side_txt = (toward.capitalize() if mv["market"] == "total" else (mv["home"] if toward == "home" else mv["away"]))
            gates = pick_gates.evaluate(
                sport=mv["sport"].lower(), market=mv["market"], side=side_txt, line=line, price=price, tip=tip, now=now,
                away=mv["away"], home=mv["home"], odds_row=odds_by.get(_norm(label)),
                inj_row=gate_data["injuries_by"].get(_norm(label)), p_model=mp, p_market=mkt_p, market_real=mkt_p is not None,
                injuries_age_h=gate_data.get("inj_age_h"))
            if not pick_gates.all_pass(gates):
                skipped.append((label, pick_gates.short_fail(gates)))
                continue
        conf = "Low-medium" if hit["samples"] >= 300 and hit["rate"] >= 56 else "Low"
        out.append(_mk(mv["sport"], mv["game"], mv["tip_time"], bet, mv["market"], toward, line, price, book, reason, conf, now,
                       kind="playbook", playbook={"pattern": hit["pattern"], "samples": hit["samples"],
                                                  "rate": f"{hit['rate']:.1f}%", "action": hit["action"]},
                       model_prob=mp, market_prob=mkt_p))
    return out


def agreeing_only(alerts: list[dict], skipped: list) -> list[dict]:
    """Owner rule (2026-12-08): only alert on moves locksAI agrees with. A playbook alert needs a locksAI model
    probability for that exact side and number that beats the no-vig market probability; no model view = no alert."""
    out = []
    for a in alerts:
        mp, mk = a.get("model_prob"), a.get("market_prob")
        if mp is None:
            skipped.append((a["game"], "no locksAI projection for that side and number (model agreement required)"))
        elif mk is not None and mp <= mk:
            skipped.append((a["game"], f"locksAI disagrees with the move ({100 * mp:.1f}% vs {100 * mk:.1f}% no-vig market)"))
        else:
            out.append(a)
    return out


def value_alerts(cands: list[dict], quote_fn, now: dt.datetime, skipped: list, odds_by: dict | None = None,
                 gate_data: dict | None = None) -> list[dict]:
    """cands = best_bets.build_candidates output (already excludes book splits, stale lines, started games).
    odds_by (odds_check rows by normalized game) adds the per-market range check: status can say "agree" while the
    books are split on the alerted market's number."""
    out = []
    odds_by = odds_by or {}
    for r in cands:
        label = r["matchup"]
        if r.get("row_source") != "model run":
            skipped.append((label, "feed screen, not a real model projection"))
            continue
        if str(r.get("confidence")) != "medium":
            skipped.append((label, f"confidence {r.get('confidence')} is below medium"))
            continue
        t = _teams(label)
        away, home = t
        mk = r["market"] if r["market"] != "puck line" else "spread"
        why_rng = range_split_reason(odds_by.get(_norm(label)), r.get("sport_up", ""), mk)
        if why_rng:
            skipped.append((label, why_rng))
            continue
        if mk == "total":
            toward = "over" if str(r["side"]).lower() == "over" else "under"
            line = float(r["line_value"])
        elif mk == "spread":
            toward = "home" if r["side"] == home else "away"
            line = float(r["line_value"])
        else:
            toward, line = ("home" if r["side"] == home else "away"), None
        tip = r["tip"]
        qg = quote_fn(r["sport_up"], tip.astimezone(PT).date(), home, away)
        b = best_now(qg, mk, toward, line)
        if not b:
            skipped.append((label, "no fresh quote for that side and number"))
            continue
        price, book, mkt_p = b
        from betting_model.odds import expected_value
        ev = expected_value(float(r["p_blended"]), price, float(r.get("p_push") or 0.0))
        if ev < MIN_EV:
            skipped.append((label, f"EV at the best current price ({price:+.0f}) is {100 * ev:.1f}%, below {100 * MIN_EV:g}%"))
            continue
        if price < WORST_PRICE:
            skipped.append((label, f"best price {price:+.0f} is worse than {WORST_PRICE:+.0f}"))
            continue
        if gate_data is not None:
            gates = dict(r.get("gates") or pick_gates.candidate_gates(
                r, odds_by.get(_norm(label)), gate_data["injuries_by"].get(_norm(label)), now, gate_data.get("inj_age_h")))
            gates["price"] = pick_gates.gate_price(price)          # the fresh best price, not the feed's
            if not pick_gates.all_pass(gates):
                skipped.append((label, pick_gates.short_fail(gates)))
                continue
        bet = _bet_text(mk, toward, home, away, line)
        _mr = market_rules.flag_text(r.get("mkt_flags"))
        reason = (f"locksAI model run: {100 * float(r['p_model_raw']):.1f}% raw, {100 * float(r['p_blended']):.1f}% after blending with "
                  f"the market, vs {100 * (mkt_p if mkt_p is not None else float(r['p_market_fair'])):.1f}% no-vig market; "
                  f"EV {100 * ev:+.1f}% at {price:+.0f}. Historically the closing market has beaten locksAI, so treat this as a lean."
                  + (f" Market rules: {_mr}." if _mr else ""))
        if r.get("signal_notes"):     # 2026-12-15 trial signals (pick_signals.py)
            reason += " Trial signals: " + str(r["signal_notes"])[:160]
        out.append(_mk(r["sport_up"], label, tip.isoformat(timespec="minutes"), bet, mk, toward, line, price, book, reason,
                       "Medium", now, kind="value", playbook=None, model_prob=float(r["p_blended"]),
                       market_prob=mkt_p if mkt_p is not None else float(r["p_market_fair"]), ev=ev))
    return out


def _mk(sport, game, tip_time, bet, market, toward, line, price, book, reason, conf, now, kind, playbook, model_prob,
        market_prob, ev=None) -> dict:
    t = _tip(tip_time)
    a = {"date": t.astimezone(PT).date().isoformat() if t else now.astimezone(PT).date().isoformat(),
         "sport": sport, "game": game, "tip_time": tip_time, "bet": bet, "market": market, "toward": toward,
         "line": line, "price": price, "book": book, "reason": _plain(reason), "kind": kind, "playbook": playbook,
         "model_prob": None if model_prob is None else round(float(model_prob), 4),
         "market_prob": None if market_prob is None else round(float(market_prob), 4),
         "ev": None if ev is None else round(float(ev), 4), "confidence": conf,
         "alerted_at": now.astimezone(PT).isoformat(timespec="minutes"), "origin": ORIGIN}
    a["id"] = _alert_id(a)
    return a


# ------------------------------------------------------------------------------------------------ state, log, feed
def dedupe(alerts: list[dict], state: dict, log: dict) -> list[dict]:
    """Keep alerts not yet raised (one per game and market per day). Updates state and log in place."""
    new = []
    for a in alerts:
        if a["id"] in state:
            continue
        state[a["id"]] = a["alerted_at"]
        log[a["id"]] = a
        new.append(a)
    return new


def public_view(a: dict) -> dict:
    return {"game": a["game"], "sport": a["sport"], "tip_time_pt": a["tip_time"], "bet": a["bet"], "line": a["line"],
            "price": _price_txt(a["price"]), "book": a["book"], "reason": a["reason"], "kind": a["kind"],
            "playbook_sample": (a["playbook"] or {}).get("samples"), "playbook_rate": (a["playbook"] or {}).get("rate"),
            "playbook_pattern": (a["playbook"] or {}).get("pattern"), "model_prob": a["model_prob"],
            "market_prob": a["market_prob"], "ev": a["ev"], "confidence": a["confidence"],
            "alerted_at": a["alerted_at"], "origin": a.get("origin", ORIGIN), "id": a["id"]}


def open_alerts(log: dict, now: dt.datetime) -> list[dict]:
    """Alerts for games that have not started (today or tomorrow, Pacific), newest first, as results.json rows
    (OPEN_KEYS, all plain strings)."""
    out = []
    horizon = now.astimezone(PT).date() + dt.timedelta(days=1)
    for a in log.values():
        t = _tip(a["tip_time"])
        if t is None or t <= now or t.astimezone(PT).date() > horizon:
            continue
        line = "" if a["line"] is None else (f"{a['line']:g}" if a["market"] == "total" else f"{a['line']:+g}")
        out.append({"sport": a["sport"], "game": a["game"], "tip_time": a["tip_time"], "bet": a["bet"], "line": line,
                    "price": _price_txt(a["price"]), "book": a["book"], "reason": _plain(a["reason"])[:280],
                    "confidence": a["confidence"], "alerted_at": a["alerted_at"]})
    out.sort(key=lambda r: r["alerted_at"], reverse=True)
    return [{k: str(r[k]) for k in OPEN_KEYS} for r in out[:OPEN_CAP]]


def write_open_to_results(repo: Path, rows: list[dict]) -> bool:
    """Set results.json 'open_bet_alerts' without touching any other key or its updated_at."""
    p = repo / "results.json"
    doc = _load(p, None)
    if not isinstance(doc, dict) or "records" not in doc:
        return False
    if doc.get("open_bet_alerts") == rows and list(doc)[-1] == "open_bet_alerts":
        return False
    doc.pop("open_bet_alerts", None)
    doc["open_bet_alerts"] = rows
    from betting_model.feed import validate_extra as validate
    errs = validate("results", doc)
    if errs:
        print("results.json not updated, validation failed:", errs[:3])
        return False
    _atomic_write(p, json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    return True


# ------------------------------------------------------------------------------------------------ run
def run(repo: Path = REPO, now: dt.datetime | None = None, dry: bool = False, offline: bool = False,
        quote_fn=None, docs: dict | None = None, model_run=None, results: bool = True) -> dict:
    now = (now or dt.datetime.now(PT)).astimezone(PT)
    import best_bets
    if docs is None:
        docs, _ = best_bets.load_feeds(offline=True, repo=repo)
    odds_by = {_norm(g["game"]): g for g in (docs.get("odds_check") or {}).get("games", [])}
    games_by = {_norm(g["game"]): g for g in (docs.get("games") or {}).get("games", [])}
    pb = _load(ROOT / "history" / "playbook.json", {}).get("rows") or (docs.get("results") or {}).get("move_playbook", [])
    cache = {}

    def default_quotes(sport, d, home, away):
        k = (sport.lower(), d)
        if k not in cache:
            try:
                cache[k] = an_quotes(sport, d, now.date()) if not offline else []
            except Exception as e:
                print(f"quotes failed {k}: {e!r}")
                cache[k] = []
        return find_quote_game(cache[k], home, away)

    qf = quote_fn or default_quotes

    def model_fn(mv, toward, line):
        g = games_by.get(_norm(mv["game"]))
        odds = odds_by.get(_norm(mv["game"]))
        if not g or not odds or mv["market"] == "moneyline":
            return None
        try:
            from betting_model.model import load_params
            rows, _ = best_bets.feed_rows(mv["sport"].lower(), g, odds, load_params(mv["sport"].lower()))
        except Exception:
            return None
        side = mv["home"] if toward == "home" else mv["away"] if toward in ("home", "away") else toward.capitalize()
        r = next((x for x in rows if x["market"] in (mv["market"], "puck line") and str(x["side"]) == side
                  and abs(float(x["line_value"]) - line) < 1e-9), None)
        return float(r["p_model_raw"]) if r is not None else None

    skipped: list = []
    moves = (docs.get("moves") or {}).get("moves", [])
    gate_data = {"injuries_by": {_norm(g["game"]): g for g in (docs.get("injuries") or {}).get("games", [])},
                 "inj_age_h": pick_gates.injuries_age_hours(docs, now.astimezone(dt.timezone.utc))}
    alerts = agreeing_only(playbook_alerts(moves, pb, odds_by, qf, now, skipped, model_fn, gate_data), skipped)
    if model_run is None:
        model_run = best_bets.load_model_run(now)
    cands, _, _ = best_bets.build_candidates(docs, model_run, now, min_ev=MIN_EV)
    alerts += value_alerts(cands, qf, now, skipped, odds_by, gate_data)
    # one bet per game and market: keep the first (playbook rows come first), then dedupe against state
    seen, uniq = set(), []
    for a in alerts:
        if a["id"] not in seen:
            seen.add(a["id"])
            uniq.append(a)
    state, log = _load(STATE_FILE, {}), _load(LOG_FILE, {})
    state = {k: v for k, v in state.items() if k[:10] >= (now.date() - dt.timedelta(days=3)).isoformat()}
    new = dedupe(uniq, state, log)
    rows = open_alerts(log, now)
    doc = {"generated_at": now.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "alerts": [public_view(a) for a in new]}
    if not dry:
        ALERTS.mkdir(exist_ok=True)
        NEW_FILE.write_text(json.dumps(doc, indent=2) + "\n")
        STATE_FILE.write_text(json.dumps(state, indent=2) + "\n")
        LOG_FILE.write_text(json.dumps(log, indent=2) + "\n")
        if results:
            write_open_to_results(repo, rows)
    return {"new": new, "open": rows, "skipped": skipped, "doc": doc}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", default=str(REPO))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--no-results", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    res = run(Path(a.repo), dry=a.dry_run, offline=a.offline, results=not a.no_results)
    print(f"bet alerts: {len(res['new'])} new, {len(res['open'])} open, {len(res['skipped'])} candidates skipped")
    for x in res["new"]:
        print(f"  NEW {x['sport']} {x['game']}: {x['bet']} {_price_txt(x['price'])} {x['book']} [{x['confidence']}] {x['reason']}")
    if a.verbose:
        for g, why in res["skipped"]:
            print(f"  skip {g}: {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
