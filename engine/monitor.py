#!/usr/bin/env python3
"""locksAI line-move monitor. Designed to run about every 60 minutes.

  python monitor.py [--sports nba,nhl,ncaab,nfl,ncaaf] [--days 2] [--out /workspace/bettingedge-data-repo] [--no-feed]

Each run:
  1. Snapshots every book's spread / total / moneyline plus Action Network's public tickets % and money % for today's
     and tomorrow's (Pacific) games into history/lines.sqlite.
  2. Detects BIG MOVES vs the opener (or the first snapshot if no opener): thresholds in config.MOVE_THRESHOLDS.
  3. Explains each move with evidence where it exists: injury / goalie news (today's injury model output), sharp vs
     public (money % vs tickets %), reverse line movement, steam (3+ books moving together between two snapshots).
     No evidence = "No clear cause found (no injury or public-money explanation)".
  4. Finds OPENING-LINE VALUE: locksAI's number differs from the opener by config.OPEN_VALUE.
  5. Writes moves.json, public.json and health.json to the data repo (validated, plain text; never git),
     alerts/latest.md, and alerts/new_alerts.json with ONLY alerts not sent before (state: alerts/sent_state.json).
  6. Logs every new big-move and opening-value signal to history/tracking.sqlite for nightly settlement.
Exit code is always 0 (errors are reported in the output and in health.json).
"""
import argparse
import datetime as dt
import json
import logging
import sys
import traceback
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from betting_model import linehistory, lookahead as la_mod, tracking
from betting_model.display_copy import plain_move
from betting_model.actionnetwork import _n
from betting_model.config import (MOVE_THRESHOLDS, OPEN_VALUE, OPEN_VALUE_MIN_PRICE, REPORTS, ROOT, STEAM_MIN_BOOKS,
                                  STEAM_MIN_STEP)
from betting_model.actionnetwork import is_side_flip
from betting_model.feed import DEFAULT_DIR, MOVE_KEYS, plain, tip_time, write_extra
from betting_model.markets import SPORT_LABEL, day_snapshots, game_label, pt_text
from betting_model.movebook import TAG_LABEL, causes, detect, key_number_tag

TZ = ZoneInfo("America/Los_Angeles")
ALERTS = ROOT / "alerts"
STATE = ALERTS / "sent_state.json"
INJ_UNIT = {"nba": 1.5, "ncaab": 1.5, "nhl": 0.15, "nfl": 1.5, "ncaaf": 2.0}
CAUSE_TEXT = {"sharp_money": "sharp-money signal (money % well above tickets % on that side)",
              "reverse_line_move": "reverse line movement (line moved against the side most tickets are on)",
              "public_side": "public side (most tickets are on the side the line moved toward)",
              "injury_news": "injury or goalie news", "steam": "steam (3 or more books moved together within an hour)"}
# playbook type labels come from movebook.TAG_LABEL (plain words, not raw keys)


def _sim(a, b):
    import difflib
    return difflib.SequenceMatcher(None, _n(a), _n(b)).ratio()


def load_projections(dates):
    frames = []
    for d in dates:
        p = REPORTS / d / f"projections_{d}.csv"
        if p.exists() and p.stat().st_size > 1:
            try:
                frames.append(pd.read_csv(p))
            except Exception:
                pass
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_injury_tilts(dates):
    out = []
    for d in dates:
        p = REPORTS / d / f"injuries_{d}.json"
        if p.exists():
            try:
                out += json.loads(p.read_text())
            except Exception:
                pass
    return out


def match_row(rows, sport, home, away):
    best, bs = None, 0.0
    for r in rows:
        if r["sport"] != sport:
            continue
        s = _sim(home, r["home_name"]) + _sim(away, r["away_name"])
        if s > bs:
            best, bs = r, s
    return best if bs >= 1.5 else None


def line_txt(sport, market, snap, v):
    if v is None:
        return ""
    if market == "spread":
        return f"{snap['home']} {v:+g}"
    if market == "total":
        return f"{v:g}"
    return f"{snap['home']} {100 * v:.0f}% win chance (no-vig)"


def pct(v):
    return "" if v is None or pd.isna(v) else f"{int(round(float(v)))}%"


UNKNOWN_REASON = "No clear cause found (no injury or public-money explanation)"


def public_text(snap, market="spread"):
    """Public tickets / money split for the market that moved. Total moves use the over/under split; moneyline moves use
    the moneyline split; spread (puck line) moves use the spread split. Missing split: a plain 'no public split' line."""
    if market == "total":
        t, m = snap.get("total_over_tickets"), snap.get("total_over_money")
        if t is None or m is None or (t == 0 and m == 0):
            return "No public split for the total"
        s = f"Total: {t}% of tickets and {m if m is not None else t}% of money on the over"
        if m is not None and m - t >= 10:
            s += " (money heavier than tickets: bigger bettors lean the over)"
        elif m is not None and t - m >= 10:
            s += " (tickets heavier than money: bigger bettors lean the under)"
        return s
    key, label = ("ml", "Moneyline") if market == "moneyline" else ("spread", "Spread")
    t, m = snap.get(f"{key}_tickets_home"), snap.get(f"{key}_money_home")
    if t is None or m is None or (t == 0 and m == 0):
        return "Public split not available" if market != "moneyline" else "No public split for the moneyline"
    fav = snap["home"] if t >= 50 else snap["away"]
    tt = t if t >= 50 else 100 - t
    mm = m if t >= 50 else 100 - m
    s = f"{label}: {tt}% of tickets and {mm}% of money on {fav}"
    if mm - tt >= 10:
        s += " (money heavier than tickets: bigger bettors agree)"
    elif tt - mm >= 10:
        s += f" (tickets heavier than money: bigger bettors lean {snap['away'] if fav == snap['home'] else snap['home']})"
    return s


def model_view(sport, market, snap, proj, toward):
    if proj is None:
        return "No locksAI projection for this game yet"
    if market == "total":
        mt = float(proj["proj_total"])
        cur = snap.get("total")
        side = "over" if cur is not None and mt > cur else "under"
        agree = "agrees with" if side == toward else "is against"
        return f"locksAI total {mt:.1f}; it {agree} the move ({side} side)"
    if market == "moneyline" or sport == "nhl":
        p = float(proj["p_home_win"])
        cur = snap.get("p_home")
        if cur is None:
            return f"locksAI {snap['home']} {100 * p:.0f}%"
        side = "home" if p > cur else "away"
        agree = "agrees with" if side == toward else "is against"
        return f"locksAI {snap['home']} {100 * p:.0f}% vs market {100 * cur:.0f}%; locksAI {agree} the move"
    m = float(proj["proj_margin"])
    cur = snap.get("spread_home")
    if cur is None:
        return f"locksAI {snap['home']} by {m:+.1f}"
    gap = m + cur
    side = "home" if gap > 0 else "away"
    agree = "agrees with" if side == toward else "is against"
    return f"locksAI has {snap['home']} {(-m):+.1f} (market {cur:+g}); locksAI {agree} the move"


def playbook_note(rows, sport, market, tags):
    def find(tag):
        label = TAG_LABEL.get(tag, tag)
        return next((r for r in rows if r["sport"] == sport.upper() and r["type"] == f"{market} move, {label}"), None)
    r = None
    for t in tags:
        r = find(t)
        if r and r["samples"] >= 30:
            break
        r = None
    r = r or find("all")
    if not r:
        return "No playbook history for this kind of move yet. Treat it as information only."
    if r["samples"] < 30:
        return f"Playbook: {r['type']} has only {r['samples']} past cases, insufficient data. Information only."
    fw = float(r["follow_win_pct"].rstrip("%"))
    if market == "moneyline":
        verdict = f"won {fw:.1f}% straight up; {r['note']}"
    elif fw >= 52.4:
        verdict = f"following at the new number won {fw:.1f}% (n={r['samples']}), a small historical lean to follow"
    elif 100 - fw >= 52.4:
        verdict = f"fading at the new number won {100 - fw:.1f}% (n={r['samples']}), a small historical lean to fade"
    else:
        verdict = (f"following won {fw:.1f}% and fading {100 - fw:.1f}% (n={r['samples']}); neither beats the 52.4% "
                   "needed at -110, so the edge was in betting before the move")
    return f"Playbook ({r['type']}): {verdict}. Not a guarantee."


def change_phrase(sport, market, change):
    """'+2 pts toward ...' / '-1 goal toward ...' — singular when the absolute size is 1."""
    if market == "moneyline":
        return f"{100 * change:+.0f}% relative"
    singular, plural = ("goal", "goals") if sport == "nhl" else ("pt", "pts")
    unit = singular if abs(change) == 1 else plural
    return f"{change:+g} {unit}"


def steam_check(sport, an_id, ts, snap):
    prev = linehistory.previous_books(sport, an_id, ts)
    out = {}
    for col in ("spread_home", "total"):
        up = down = 0
        for bk, b in snap.get("books", {}).items():
            p = prev.get(int(bk))
            if not p or p.get(col) is None or b.get(col) is None:
                continue
            if col == "spread_home" and is_side_flip(p[col], b[col]):
                continue
            d = float(b[col]) - float(p[col])
            if d == 0:
                continue
            if d >= STEAM_MIN_STEP[sport]:
                up += 1
            elif d <= -STEAM_MIN_STEP[sport]:
                down += 1
        if max(up, down) >= STEAM_MIN_BOOKS:
            out[col] = "up" if up > down else "down"
    return out


def _valid_price(v):
    """American odds are at least 100 away from zero. Dec 12-13: a spread-odds field held -2.5 / -2.0 (a line, not a price), the
    rows could not be settled ('invalid American odds') and sat open for days. Anything else is treated as not posted."""
    try:
        return v if v is not None and abs(float(v)) >= 100 else None
    except (TypeError, ValueError):
        return None


def side_price(snap, market, toward):
    if market == "spread":
        return _valid_price(snap.get("spread_odds_home") if toward == "home" else snap.get("spread_odds_away"))
    if market == "moneyline":
        return _valid_price(snap.get("ml_home") if toward == "home" else snap.get("ml_away"))
    return -110


LOOKAHEAD_DOC = None     # lookahead.json content built by the last run() (None when disabled or failed)


def run(args):
    now = dt.datetime.now(TZ)
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    today = now.date()
    dates = [today + dt.timedelta(days=i) for i in range(args.days)]
    dstr = [d.isoformat() for d in dates]
    snaps = []
    for sport in args.sports.split(","):
        for d in dates:
            snaps += [s for s in day_snapshots(sport, d, today) if s.get("status") in ("scheduled", None)]
    # week-ahead tracking: games beyond today+tomorrow within each sport's horizon (config.LOOKAHEAD_DAYS) and the upcoming
    # UFC cards. They go to lookahead.json and the alert state only, never to moves.json / public.json / the site boards.
    ufc_snaps = []
    if getattr(args, "lookahead", True):
        for sport in args.sports.split(","):
            try:
                snaps += la_mod.lookahead_snapshots(sport, today, args.days)
            except Exception as e:
                print(f"lookahead snapshots skipped for {sport}: {e!r}")
        try:
            ufc_snaps = la_mod.ufc_snapshots(today, la_mod.load_ufc_fights(today))
        except Exception as e:
            print(f"lookahead UFC snapshots skipped: {e!r}")
    snaps = [s for s in snaps if not s.get("lookahead") or la_mod.has_lines(s)]   # nothing to track before a line exists
    linehistory.store(ts, snaps + ufc_snaps)
    try:   # NCAAB first-half total leans (tracking only, weak-market check 2026-12-15)
        from betting_model import first_half_leans
        first_half_leans.log_today()
    except Exception as e:
        print(f"first-half leans log skipped: {e!r}")
    proj = load_projections(dstr)
    proj_rows = proj.to_dict("records") if len(proj) else []
    proj_rows += la_mod.load_lookahead_projections(today)
    tilts = load_injury_tilts(dstr)
    pb_file = ROOT / "history" / "playbook.json"
    pb_rows = json.loads(pb_file.read_text())["rows"] if pb_file.exists() else []
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    moves, openv, alerts_all, new_alerts = [], [], [], []
    detected_text = now.strftime("%b %-d, %-I:%M %p PT")
    board = _load_board(Path(getattr(args, "out", DEFAULT_DIR)))
    if board:
        from betting_model.results_feed import _on_board
        snaps = [s for s in snaps if s.get("lookahead") or _on_board(s.get("sport", ""), s.get("home", ""), s.get("away", ""), board)]
    la_notes, la_first = {}, {}
    for s in snaps:
        sport = s["sport"]
        la = bool(s.get("lookahead"))
        game = game_label(s["away"], s["home"])
        base = {"spread_home": s.get("open_spread_home"), "total": s.get("open_total"), "p_home": s.get("open_p_home")}
        first = linehistory.first_cons(sport, s["an_id"])
        la_first[s["an_id"]] = first
        # a week-ahead game seen for the first time now: any move since its opener happened before we were watching, so it is
        # listed in lookahead.json but does not fire a new alert (later moves do)
        first_seen_now = la and (first is None or first.get("ts") == ts)
        for k in base:
            if base[k] is None and first and first.get(k) is not None and not pd.isna(first.get(k)):
                base[k] = first[k]
        p = match_row(proj_rows, sport, s["home"], s["away"])
        it = match_row(tilts, sport, s["home"], s["away"])
        steam = steam_check(sport, s["an_id"], ts, s)
        for mv in detect(sport, base, s):
            st = (mv["market"] == "spread" and "spread_home" in steam) or (mv["market"] == "total" and "total" in steam)
            tags = causes(mv, s, it.get("tilt_home") if it else None, INJ_UNIT[sport], steam=st)
            why = [CAUSE_TEXT[t] for t in tags]
            if "injury_news" in tags and it and it.get("top_note"):
                why[tags.index("injury_news")] = f"injury or goalie news: {it['top_note']}"
            why_txt = "; ".join(why) if why else UNKNOWN_REASON
            key_txt = key_number_tag(mv.get("key_numbers") or [])   # NFL spread crossing 3 or 7
            if key_txt:
                why_txt = f"{key_txt}; {why_txt}"
            th = MOVE_THRESHOLDS[sport]
            ratio = abs(mv["change"]) / (th["ml_rel"] if mv["market"] == "moneyline" else th[mv["market"]])
            ch = change_phrase(sport, mv["market"], mv["change"])
            mkt = "puck line" if (mv["market"] == "spread" and sport == "nhl") else mv["market"]
            tow_name = {"home": s["home"], "away": s["away"], "over": "the over", "under": "the under"}[mv["toward"]]
            fr = line_txt(sport, mv["market"], s, mv["from"] if mv["market"] != "moneyline" else base["p_home"])
            to = line_txt(sport, mv["market"], s, mv["to"] if mv["market"] != "moneyline" else s.get("p_home"))
            if fr == to or mv["change"] == 0:
                continue
            item = {"sport": SPORT_LABEL[sport], "game": game, "detected_at": detected_text,
                    "tip_time": tip_time(s.get("start_utc")) or "", "market": mkt,
                    "from": fr, "to": to, "change": plain_move({"from": fr, "to": to, "change": f"{ch} toward {tow_name}"}), "why": why_txt,
                    "public_vs_sharp": public_text(s, mv["market"]), "model_view": model_view(sport, mv["market"], s, p, mv["toward"]),
                    "play_note": playbook_note(pb_rows, sport, mv["market"], tags)}
            if la:
                item["_la"] = True
                item["days_ahead"] = "" if s.get("days_ahead") is None else str(s["days_ahead"])
                la_notes.setdefault(s["an_id"], []).append(f"{mkt} {fr} to {to}")
            key = f"{s['an_id']}|move|{mv['market']}|{mv['toward']}|{int(ratio)}"
            if key in state:
                item["detected_at"] = state[key]["first"]
            elif first_seen_now:
                state[key] = {"first": detected_text, "ts": ts, "la": True}    # baseline only: no alert, no tracking row
            else:
                state[key] = {"first": detected_text, "ts": ts, **({"la": True} if la else {})}
                when = f" ({pt_text(s['start_utc'])}, week-ahead game)" if la else ""
                new_alerts.append({"id": key, "kind": "big move", "sport": item["sport"], "game": game,
                                   "text": f"{item['sport']} {game}{when}: {mkt} moved {item['from']} to {item['to']} ({item['change']}). "
                                           f"Why: {why_txt}. {item['model_view']}. {item['play_note']}"})
                line = mv["to"] if mv["market"] == "total" else (
                    (mv["to"] if mv["toward"] == "home" else -mv["to"]) if mv["market"] == "spread" else None)
                tracking.add({"key": f"move|{key}", "source": "big_move", "date": pd.Timestamp(s["start_utc"]).tz_convert(TZ).date().isoformat(), "sport": sport,
                              "an_id": s["an_id"], "game": game, "market": mv["market"], "toward": mv["toward"],
                              "side_text": f"follow {tow_name} {mkt}", "line": line,
                              "price": side_price(s, mv["market"], mv["toward"]) or -110, "detected_at": ts,
                              "tags": json.dumps({"tags": tags, "size_ratio": round(ratio, 2), "from": mv["from"]})})
            moves.append((ratio, item))
            alerts_all.append(item)
        # ---- opening-line value
        if p is not None:
            ov = OPEN_VALUE[sport]
            if sport == "nhl":
                p0, pm = s.get("open_p_home"), float(p["p_home_win"])
                if p0:
                    gap = pm - p0
                    if abs(gap) >= ov["prob"]:
                        tow = "home" if gap > 0 else "away"
                        price = s.get("ml_home") if tow == "home" else s.get("ml_away")
                        cur = s.get("p_home")
                        still = cur is not None and ((pm - cur) if tow == "home" else (cur - pm)) >= ov["prob"]
                        if price is not None and -200 <= price <= 200:
                            openv.append((abs(gap) / ov["prob"], s, tow, {
                                "sport": "NHL", "game": game, "tip_time": pt_text(s["start_utc"]),
                                "side": f"{s[tow]} moneyline", "open_line": f"{s['home']} {100 * p0:.0f}% (no-vig)",
                                "current_line": f"{s['home']} {100 * cur:.0f}%" if cur else "",
                                "locksai_line": f"{s['home']} {100 * pm:.0f}%", "gap": f"{100 * abs(gap):.1f} pct pts",
                                "price": f"{price:+.0f}", "still_available": "yes" if still else "no, the market has moved toward locksAI",
                                "note": "NHL opening-value signal is untested in the backtest. Estimate only."}, None))
            else:
                s0, m = s.get("open_spread_home"), float(p["proj_margin"])
                if s0 is not None:
                    gap = m + s0
                    if abs(gap) >= ov["points"]:
                        tow = "home" if gap > 0 else "away"
                        cur = s.get("spread_home")
                        price = side_price(s, "spread", tow)
                        cur_gap = (m + cur) if cur is not None else None
                        still = cur_gap is not None and (cur_gap if tow == "home" else -cur_gap) >= ov["points"]
                        side_line = (cur if tow == "home" else -cur) if cur is not None else None
                        if price is None or price >= OPEN_VALUE_MIN_PRICE:
                            hit = "52.9% ATS (n=104) in NBA" if sport == "nba" else "56.5% ATS (n=170, 95% CI 49-64%) in NCAAB"
                            openv.append((abs(gap) / ov["points"], s, tow, {
                                "sport": SPORT_LABEL[sport], "game": game, "tip_time": pt_text(s["start_utc"]),
                                "side": f"{s[tow]} {side_line:+g}" if side_line is not None else s[tow],
                                "open_line": f"{s['home']} {s0:+g}", "current_line": f"{s['home']} {cur:+g}" if cur is not None else "",
                                "locksai_line": f"{s['home']} {-m:+.1f}", "gap": f"{abs(gap):.1f} pts at the open",
                                "price": f"{price:+.0f}" if price is not None else "",
                                "still_available": "yes" if still else "no, the line has moved toward locksAI",
                                "note": ("Football opening gaps have not been backtested and the football model has no injury model. "
                                         "Estimate only." if sport in ("nfl", "ncaaf") else
                                         f"Backtest at openers with a 4+ pt gap: {hit}; the line moved toward locksAI "
                                         "58-77% of the time. Small edge at best, estimate only.")}, side_line))
    moves.sort(key=lambda x: -x[0])
    openv.sort(key=lambda x: -x[0])
    for ratio, s, tow, item, side_line in openv:
        key = f"{s['an_id']}|open|{tow}"
        if s.get("lookahead"):      # week-ahead opening gaps are listed in lookahead.json only: no chat alert, no tracking row
            continue
        if key not in state and item["still_available"] == "yes":
            state[key] = {"first": detected_text, "ts": ts, **({"la": True} if s.get("lookahead") else {})}
            when = f" ({item['tip_time']}, week-ahead game)" if s.get("lookahead") else ""
            new_alerts.append({"id": key, "kind": "opening value", "sport": item["sport"], "game": item["game"],
                               "text": f"{item['sport']} {item['game']}{when}: locksAI likes {item['side']} ({item['price']}). "
                                       f"Opened {item['open_line']}, now {item['current_line']}, locksAI {item['locksai_line']}. {item['note']}"})
            sport = {"NBA": "nba", "NHL": "nhl", "NCAAB": "ncaab", "NFL": "nfl", "NCAAF": "ncaaf"}[item["sport"]]
            tracking.add({"key": f"open|{key}", "source": "opening_value",
                          "date": pd.Timestamp(s["start_utc"]).tz_convert(TZ).date().isoformat(), "sport": sport,
                          "an_id": s["an_id"], "game": item["game"], "market": "moneyline" if sport == "nhl" else "spread",
                          "toward": tow, "side_text": item["side"], "line": side_line,
                          "price": float(item["price"]) if item["price"] else -110, "detected_at": ts, "tags": "{}"})
    # ---- UFC (week-ahead cards): moneyline only, the 15% implied-probability rule vs the opener / first-seen line
    ufc_items, ufc_notes = [], {}
    for s in ufc_snaps:
        first = linehistory.first_cons("ufc", s["an_id"])
        first_seen_now = first is None or first.get("ts") == ts
        base_p = s.get("open_p_home")
        if not base_p and first and first.get("p_home") is not None and not pd.isna(first.get("p_home")):
            base_p = first["p_home"]
        mv = la_mod.detect_ufc(base_p, s.get("p_home"))
        if not mv:
            continue
        game = f"{s['home']} vs {s['away']}"
        tow_name = s["home"] if mv["toward"] == "home" else s["away"]
        fr, to = line_txt("ufc", "moneyline", s, base_p), line_txt("ufc", "moneyline", s, s.get("p_home"))
        if fr == to:
            continue
        proj = {"p_home_win": s["p_model_a"]} if s.get("p_model_a") is not None else None
        item = {"sport": "UFC", "game": game, "detected_at": detected_text, "tip_time": tip_time(s.get("start_utc")) or "",
                "market": "moneyline", "from": fr, "to": to,
                "change": plain_move({"from": fr, "to": to, "change": f"{change_phrase('ufc', 'moneyline', mv['change'])} toward {tow_name}"}),
                "why": "No clear cause found (no public split for UFC; check weigh-in, injury or opponent news)",
                "public_vs_sharp": "No public split for UFC", "model_view": model_view("ufc", "moneyline", s, proj, mv["toward"]),
                "play_note": "UFC line moves are not in the playbook. Information only."}
        key = f"ufc|{s['an_id']}|move|{mv['toward']}|{int(mv['change'] / MOVE_THRESHOLDS['nba']['ml_rel'])}"
        if key in state:
            item["detected_at"] = state[key]["first"]
        elif first_seen_now:
            state[key] = {"first": detected_text, "ts": ts, "la": True}
        else:
            state[key] = {"first": detected_text, "ts": ts, "la": True}
            new_alerts.append({"id": key, "kind": "big move", "sport": "UFC", "game": game,
                               "text": f"UFC {game} ({pt_text(s['start_utc'])}, week-ahead fight): moneyline moved {fr} to {to} "
                                       f"({item['change']}). {item['model_view']}. {item['play_note']}"})
        ufc_items.append(item)
        ufc_notes.setdefault(s["an_id"], []).append(f"moneyline {fr} to {to}")
    STATE.parent.mkdir(parents=True, exist_ok=True)
    now_utc = dt.datetime.now(dt.timezone.utc)
    cutoff = (now_utc - dt.timedelta(days=4)).strftime("%Y-%m-%dT%H:%M:%SZ")
    la_cutoff = (now_utc - dt.timedelta(days=la_mod.STATE_KEEP_DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
    state = {k: v for k, v in state.items() if v.get("ts", ts) >= (la_cutoff if v.get("la") else cutoff)}
    STATE.write_text(json.dumps(state, indent=1))
    (ALERTS / "new_alerts.json").write_text(json.dumps({"generated_at": ts, "alerts": new_alerts}, indent=1))
    # ---- markdown
    L = [f"# locksAI line monitor: {detected_text}", "",
         f"{len(snaps)} upcoming games checked; {len(moves)} big moves; {len(openv)} opening-value spots; "
         f"{len(new_alerts)} new alerts.", "",
         "Thresholds: spread 2+ pts (NBA/NCAAB) or 1+ (NHL puck line), total 3+ pts (NBA/NCAAB) or 0.5 goal (NHL), "
         "moneyline win chance up 15%+ relative. NFL: spread 2+ pts (or any spread move that crosses 3 or 7), "
         "total 3+ pts. Nothing here is a guaranteed edge.", ""]
    L += ["## Big moves", ""] + ([f"- {m['sport']} {m['game']}: {m['market']} {m['from']} to {m['to']} ({m['change']}). "
                                  f"Why: {m['why']}. {m['public_vs_sharp']}. {m['model_view']}. {m['play_note']}"
                                  for _, m in moves] or ["- None right now."])
    L += ["", "## Opening-line value", ""] + ([f"- {o['sport']} {o['game']} ({o['tip_time']}): {o['side']} {o['price']}; "
                                               f"open {o['open_line']}, now {o['current_line']}, locksAI {o['locksai_line']}; "
                                               f"still available: {o['still_available']}. {o['note']}"
                                               for _, _, _, o, _ in openv] or ["- None right now."])
    (ALERTS / "latest.md").write_text("\n".join(L) + "\n")
    print(f"locksAI monitor {detected_text}: {len(snaps)} games, {len(moves)} big moves, {len(openv)} opening-value, "
          f"{len(new_alerts)} NEW alerts")
    for a in new_alerts[:15]:
        print(" NEW:", a["text"][:300])
    # ---- slate hygiene: today+tomorrow Pacific only, newest alert per game and market
    # week-ahead rows stay out of moves.json / public.json (site: today+tomorrow only): they go to lookahead.json
    la_moves = _newest_per_market([(r, m) for r, m in moves if m.get("_la")])
    moves = [(r, m) for r, m in moves if not m.get("_la")]
    board = _load_board(Path(getattr(args, "out", DEFAULT_DIR)))
    if board:
        moves = [(ratio, m) for ratio, m in moves if _move_on_board(m, board)]
    moves = _newest_per_market(moves)
    la_open = [o for o in openv if o[1].get("lookahead")]
    openv = [o for o in openv if not o[1].get("lookahead")]
    _now_utc = pd.Timestamp.now(tz="UTC")   # a game that has started or finished is not a bet any more (Dec 9: Spurs at Memphis stayed listed)
    def _not_started(o):
        try:
            return pd.Timestamp(o[1]["start_utc"]) > _now_utc
        except Exception:
            return True
    openv = [o for o in openv if _not_started(o)]
    base_snaps = [s for s in snaps if not s.get("lookahead")]
    # ---- feeds
    upd = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    moves_doc = {"updated_at": upd, "moves": [_clean_item(m, MOVE_KEYS) for _, m in moves[:40]],
                 "opening_value": [_clean_item(o) for _, _, _, o, _ in openv[:20]]}
    public_doc = {"updated_at": upd, "games": public_games(base_snaps)}
    global LOOKAHEAD_DOC
    try:
        la_snaps = sorted([s for s in snaps if s.get("lookahead")], key=lambda x: x.get("start_utc") or "")
        counts = {}
        for s in la_snaps:
            counts[SPORT_LABEL[s["sport"]]] = counts.get(SPORT_LABEL[s["sport"]], 0) + 1
        if ufc_snaps:
            counts["UFC"] = len(ufc_snaps)
        rows = [la_mod.game_row(s, match_row(proj_rows, s["sport"], s["home"], s["away"]), la_first.get(s["an_id"]),
                                la_notes.get(s["an_id"], [])) for s in la_snaps]
        urows = [la_mod.ufc_row(s, ufc_notes.get(s["an_id"], [])) for s in sorted(ufc_snaps, key=lambda x: x.get("start_utc") or "")]
        LOOKAHEAD_DOC = la_mod.build_doc(
            upd, rows, [_clean_item(m, MOVE_KEYS + ["days_ahead"]) for _, m in la_moves],
            [_clean_item(o) for _, _, _, o, _ in la_open], urows, [_clean_item(m, MOVE_KEYS) for m in ufc_items], counts)
    except Exception as e:     # the week-ahead feed never breaks the normal monitor feeds
        LOOKAHEAD_DOC = None
        print(f"lookahead feed skipped: {e!r}")
    return moves_doc, public_doc, base_snaps, tilts


def _clean_item(d, keys=None):
    src = d if not keys else {k: d.get(k, "") for k in keys}
    return {k: plain(str(v).replace("->", "to").replace(">=", "at least ")) for k, v in src.items()}


def _load_board(out_dir: Path) -> list[dict]:
    p = Path(out_dir) / "games.json"
    if not p.exists():
        return []
    try:
        return json.loads(p.read_text()).get("games") or []
    except Exception:
        return []


def _move_on_board(item: dict, board: list[dict]) -> bool:
    from betting_model.results_feed import _on_board, _board_names
    sport, game = item.get("sport", ""), item.get("game", "")
    away, home = _board_names(game)
    if not away or not home:
        return False
    # tip_time, if present, must also be today or tomorrow Pacific
    tip = item.get("tip_time") or ""
    if tip:
        today = dt.datetime.now(TZ).date()
        try:
            from betting_model.source_merge import in_slate_window
            if not in_slate_window(tip, today, 2):
                return False
        except Exception:
            pass
    return _on_board(sport, home, away, board)


def _parse_detected(text: str):
    try:
        return dt.datetime.strptime((text or "").replace(" PT", "").strip(), "%b %d, %I:%M %p")
    except ValueError:
        return dt.datetime.min


def _newest_per_market(moves: list) -> list:
    """Keep only the newest alert per sport + game + market (later detected_at wins; ties keep the larger move)."""
    best = {}
    for ratio, item in moves:
        key = (item.get("sport"), (item.get("game") or "").replace(" @ ", " at ").lower(), item.get("market"))
        prev = best.get(key)
        if prev is None:
            best[key] = (ratio, item)
            continue
        t_new, t_old = _parse_detected(item.get("detected_at") or ""), _parse_detected(prev[1].get("detected_at") or "")
        if t_new > t_old or (t_new == t_old and ratio >= prev[0]):
            best[key] = (ratio, item)
    return list(best.values())


def public_games(snaps):
    out = []
    for s in sorted(snaps, key=lambda x: x["start_utc"] or ""):
        f = {k: s.get(k) for k in ("spread_tickets_home", "spread_money_home", "ml_tickets_home", "ml_money_home",
                                   "total_over_tickets", "total_over_money")}
        for a_, b_ in (("spread_tickets_home", "spread_money_home"), ("ml_tickets_home", "ml_money_home"),
                       ("total_over_tickets", "total_over_money")):
            if f[a_] == 0 and f[b_] == 0:  # 0% of tickets and 0% of money is a missing split, not a 100% public side
                f[a_] = f[b_] = None
        have = any(v not in (None, 0) for v in f.values())
        note = []
        if not have:
            # Dec 8 2026: leave out games with no public split at all (the site showed them as empty rows). The game
            # comes back on its own once Action Network posts any split. Rows with only some splits stay.
            continue
        t, m = f["spread_tickets_home"], f["spread_money_home"]
        if t is not None and m is not None:
            side, tt, mm = (s["home"], t, m) if t >= 50 else (s["away"], 100 - t, 100 - m)
            note.append(f"Public heavy on {side} ({tt}% of spread tickets)" if tt >= 65 else f"Spread tickets fairly split ({tt}% {side})")
            if mm - tt >= 10:
                note.append("money even heavier, bigger bettors agree")
            elif tt - mm >= 10:
                note.append(f"money only {mm}%, bigger bettors lean the other way")
        ot, om = f["total_over_tickets"], f["total_over_money"]
        if ot is not None and om is not None and abs(om - ot) >= 10:
            note.append(f"total: {ot}% of tickets but {om}% of money on the over")
        if not note:
            note.append("Only part of the public split is posted")
        out.append({"sport": SPORT_LABEL[s["sport"]], "game": game_label(s["away"], s["home"]),
                    "tip_time": pt_text(s["start_utc"]),
                    "spread_tickets_home": pct(f["spread_tickets_home"]), "spread_money_home": pct(f["spread_money_home"]),
                    "ml_tickets_home": pct(f["ml_tickets_home"]), "ml_money_home": pct(f["ml_money_home"]),
                    "total_over_tickets": pct(f["total_over_tickets"]), "total_over_money": pct(f["total_over_money"]),
                    "note": plain("; ".join(note) + ". Source: Action Network public consensus. Empty means not available.")})
    return out[:400]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sports", default="nba,nhl,ncaab,nfl,ncaaf")
    ap.add_argument("--days", type=int, default=2, help="today plus N-1 following days (Pacific)")
    ap.add_argument("--out", default=str(DEFAULT_DIR))
    ap.add_argument("--no-feed", action="store_true")
    ap.add_argument("--no-lookahead", dest="lookahead", action="store_false",
                    help="today+tomorrow only (skip the week-ahead games, UFC cards and lookahead.json)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        moves_doc, public_doc, snaps, tilts = run(args)
        from betting_model import health
        from betting_model.results_feed import coverage_from, next_improvements
        try:  # Dec 22 2026: KenPom ratings (12 h cache) and The Odds API Pinnacle + US books (budget-guarded)
            from betting_model import kenpom, odds_api
            kenpom.load_ratings()
            odds_api.refresh()
        except Exception as e:
            print(f"KenPom / Odds API refresh skipped: {type(e).__name__}")
        health.update_status()
        summ = tracking.summary(dt.datetime.now(TZ).date())
        board = _load_board(Path(args.out))
        cov = coverage_from(snaps, tilts, board)
        (ROOT / "history" / "last_coverage.json").write_text(json.dumps(cov))
        if not args.no_feed:
            try:
                from betting_model.results_feed import save_coverage_inputs
                save_coverage_inputs(snaps, tilts, Path(args.out))
            except Exception as e:
                print(f"coverage inputs not saved: {type(e).__name__}")
        hdoc = health.build(cov, summ, next_improvements())
        if not args.no_feed:
            paths = write_extra(Path(args.out), {"moves": moves_doc, "public": public_doc, "health": hdoc})
            print("feed written (not committed): " + ", ".join(str(p) for p in paths.values()))
            if LOOKAHEAD_DOC is not None:
                try:
                    lp = write_extra(Path(args.out), {"lookahead": LOOKAHEAD_DOC})
                    print("week-ahead feed written (not committed): " + ", ".join(str(p) for p in lp.values()))
                except Exception as e:
                    print(f"lookahead.json NOT written: {e!r}")
            try:  # hourly: started games leave games.json / football_week.json / model flags between model runs
                from betting_model.feed import finalize_feeds, sync_model_record
                from betting_model.market_join import orient_to_board
                print("pruned started games:", finalize_feeds(Path(args.out)),
                      "| oriented to board:", orient_to_board(Path(args.out)))
                from betting_model.feed import refresh_edge_and_leans   # after orient: names match odds_check
                print("edge rank + totals leans:", refresh_edge_and_leans(Path(args.out)))
                sync_model_record(Path(args.out), tracking.model_record(dt.datetime.now(TZ).date()))
            except Exception as e:
                print(f"prune/sync skipped: {e!r}")
    except Exception as e:  # never crash the schedule; report instead
        print(f"monitor error: {e!r}")
        traceback.print_exc(file=sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
