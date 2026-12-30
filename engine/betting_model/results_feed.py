"""Builders for results.json and injuries.json, the daily results report, coverage counts for health.json."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from .config import REPORTS, ROOT
from .feed import now_utc_iso, plain
from .movebook import build_playbook
from . import tracking
from .display_copy import injury_status, last7_text

PLAYBOOK = ROOT / "history" / "playbook.json"
RECENT_CAP = 120  # balanced across all categories so high-volume flags never crowd out other tabs


def _clean(s: str) -> str:
    return plain(str(s).replace("->", "to").replace(">=", "at least ").replace("<", "under ").replace(">", "over "))


def playbook_rows() -> tuple[list[dict], int]:
    """Backfill samples + settled live monitor signals, rebuilt into one table."""
    samples = []
    f = ROOT / "history" / "move_samples_backfill.jsonl"
    if f.exists():
        samples = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    live = tracking.live_move_samples()
    rows = build_playbook(samples + live)
    rows = sorted(rows, key=lambda r: (r["sport"], r["type"].split(",")[0], -r["samples"]))
    return [{k: (_clean(v) if isinstance(v, str) else v) for k, v in r.items()} for r in rows], len(live)


def pinnacle_lesson(sc: dict) -> str:
    """Separate Pinnacle averages in a field both websites already display."""
    o = sc.get("overall") or {}
    markets = sc.get("by_market") or {}
    parts = []
    for m, label in (("spread", "spreads"), ("total", "totals"), ("moneyline", "moneylines")):
        b = markets.get(m) or {}
        p = b.get("pinnacle_clv") or {}
        if p.get("plays") and p.get("average") is not None:
            unit = "%" if m == "moneyline" else " pts"
            parts.append(f"{label} {p['average']:+.2f}{unit} ({p['plays']})")
    if not parts:
        return ""
    return _clean(f"Closing line value against Pinnacle by bet type, including bet alerts: {'; '.join(parts)}. "
                  f"{o.get('graded_with_pinnacle_close', 0)} graded plays have a Pinnacle close; "
                  "differing bet types are not averaged together.")


def lessons(summ: dict, pb: list[dict], recal: dict, inj: dict) -> list[str]:
    L = []
    r = summ["record"]
    n = r["wins"] + r["losses"] + r["pushes"]
    if n == 0:
        L.append("No settled picks yet. Tracking started Dec 3, 2026; judge nothing until a few hundred plays.")
    else:
        L.append(f"Settled daily picks + flagged plays {r['wins']}-{r['losses']}-{r['pushes']}, {r['units']} units. Under 300 plays this is mostly noise.")
    if summ.get("clv_avg"):
        _ev = summ.get("clv_ev_pct") or {}
        _ev_txt = f" Unified EV vs no-vig close: {_ev['average']:+.2f}% ({_ev['plays']} plays; unchanged -110 is -4.55%)." if _ev.get("average") is not None else ""
        L.append(f"Average closing line value by bet type: {summ['clv_avg']}, over {summ['clv_samples']} daily picks and flagged plays.{_ev_txt} " + (summ.get("clv_rate_note", "") + " " if summ.get("clv_rate_note") else "") + "Getting a better number than the close is the best early sign of an edge.")
    if "over 0 months" not in str(recal.get("text", "")):
        L.append(recal.get("text", ""))
    try:  # weekly walk-forward self-learning (betting_model/learn.py): adopted / probation / rejected rules
        from . import learn
        L.extend(str(x) for x in (learn.load_rules().get("lessons") or [])[:4])
    except Exception:
        pass
    for sport, v in inj.items():
        if not v:
            continue
        L.append(f"{sport.upper()} injury model: {'used' if v.get('adopted') else 'shown for information only, not used in numbers'} "
                 f"(2026-27 test log loss {v['test']['without']['logloss']} without vs {v['test']['with']['logloss']} with).")
    good = [x for x in pb if x["samples"] >= 30 and x["follow_win_pct"] and "moneyline" not in x["type"]]
    best = sorted(good, key=lambda x: -abs(float(x["follow_win_pct"].rstrip("%")) - 50))[:2]
    for b in best:
        fw = float(b["follow_win_pct"].rstrip("%"))
        side = "following" if fw >= 50 else "fading"
        L.append(f"{b['sport']} {b['type']}: {side} at the closing number won {max(fw, 100 - fw):.1f}% (n={b['samples']}).")
    try:                                   # 2026-12-15 market study: why books set lines this way (market_rules.py)
        from . import market_rules
        L.extend(market_rules.lessons_for_feed(4))
    except Exception:
        pass
    L.append("Big moves mostly happen for a reason the closing line already prices; the value is in getting the number before it moves.")
    return [_clean(x) for x in L if x][:16]


RECORD_LABELS = {
    "daily_picks": "9 AM daily picks (spreads, totals, and trial moneylines)",
    "flagged_plays": "locksAI flagged plays (paper bets)",
    "move_signals": "Big-move signals (alerts, not bets)",
    "opening_value_signals": "Opening-line value signals (alerts, not bets)",
    "bet_alerts": "Bet alerts (actionable line-move and value alerts, 1 unit each)",
    "totals_leans": "Totals leans (Unders, all sports combined, unproven, tracking only, 1 unit each at -110)",
}


def _since(summ: dict, recent_all: list[dict]) -> str:
    dates = sorted({r["date"] for r in recent_all})
    return dates[0] if dates else ""


def build_records(summ: dict) -> dict:
    """results.json 'records': one W-L-P / units / ROI block per category, each with a plain label, play count and
    last-7 line. 'record' (top level) is daily_picks + flagged_plays combined, as before."""
    out = {}
    for key, r in summ["by_category"].items():
        out[key] = {"label": RECORD_LABELS[key], "plays": r["plays"],
                    **{k: r[k] for k in ("wins", "losses", "pushes", "units", "roi")},
                    "last7": last7_text(r['last7'])}
    return out


def record_label(summ: dict) -> str:
    r = summ["record"]
    n = r["wins"] + r["losses"] + r["pushes"]
    txt = f"Daily picks + flagged plays only: {n} settled plays since tracking began Dec 3, 2026."
    if summ.get("overlap_plays"):
        n_ov = int(summ["overlap_plays"])
        txt += f" {n_ov} flagged {'play bets' if n_ov == 1 else 'plays bet'} the same side as a daily pick, so {'it appears' if n_ov == 1 else 'they appear'} in both lists."
    txt += " Move and opening-line signals are alerts, not bets. Bet alerts have their own record, and neither is part of this one. Totals leans are unproven and tracked on their own too."
    return _clean(txt)


def open_bet_alerts() -> list[dict]:
    """Today's open bet alerts (games not started) for the homepage strip; empty when none or the log is missing."""
    try:
        import sys
        sys.path.insert(0, str(ROOT))
        import bet_alerts
        return bet_alerts.open_alerts(bet_alerts._load(bet_alerts.LOG_FILE, {}), dt.datetime.now(bet_alerts.PT))
    except Exception:
        return []


def _select_recent(rows: list[dict], cap: int = RECENT_CAP) -> list[dict]:
    """Select up to `cap` settled rows with balanced coverage across every category present, newest date first."""
    if len(rows) <= cap:
        return sorted(rows, key=lambda r: r.get("date", ""), reverse=True)
    buckets: dict[str, list[dict]] = {}
    for r in rows:
        buckets.setdefault(r.get("category", "other"), []).append(r)
    chosen: list[dict] = []
    idx = {k: 0 for k in buckets}
    while len(chosen) < cap:
        progressed = False
        for k, grp in buckets.items():
            if idx[k] < len(grp) and len(chosen) < cap:
                chosen.append(grp[idx[k]])
                idx[k] += 1
                progressed = True
        if not progressed:
            break
    chosen.sort(key=lambda r: r.get("date", ""), reverse=True)
    return chosen


def build_props_under_split() -> dict:
    """Split settled props_under_lean results by real posted price vs assumed -110 price."""
    import sqlite3
    db = ROOT / "history" / "tracking.sqlite"
    empty = {"plays": 0, "wins": 0, "losses": 0, "pushes": 0, "units": "+0.00", "roi": "+0.0%"}
    out = {"real_price": dict(empty), "assumed_minus110": dict(empty),
           "note": "Player props Unders split by real posted Under price vs assumed -110 price (tracking only)."}
    if not db.exists():
        return out
    try:
        con = sqlite3.connect(db)
        rows = con.execute(
            "SELECT result, units, tags FROM tracked WHERE source='props_under_lean' AND result IN ('W', 'L', 'P')"
        ).fetchall()
        con.close()
    except Exception:
        return out
    buckets = {"real_price": [], "assumed_minus110": []}
    for res, u, tg in rows:
        try:
            pa = bool(json.loads(tg or "{}").get("price_assumed"))
        except Exception:
            pa = False
        buckets["assumed_minus110" if pa else "real_price"].append((res, float(u or 0.0)))
    for k, items in buckets.items():
        w = sum(1 for r, _ in items if r == "W")
        l = sum(1 for r, _ in items if r == "L")
        p = sum(1 for r, _ in items if r == "P")
        n = w + l + p
        u = sum(val for _, val in items)
        out[k] = {"plays": n, "wins": w, "losses": l, "pushes": p,
                  "units": f"{u:+.2f}", "roi": f"{100.0 * u / n:+.1f}%" if n else "+0.0%"}
    return out


def build_market_groups() -> dict:
    """Separate settled records (W-L-P, units, ROI, beat-the-close CLV) for Spreads & Totals vs Moneylines."""
    import sqlite3
    db = ROOT / "history" / "tracking.sqlite"
    empty = lambda label: {"label": label, "plays": 0, "wins": 0, "losses": 0, "pushes": 0,
                           "units": "+0.00", "roi": "+0.0%", "clv_pct": "", "clv_plays": 0}
    out = {
        "daily_picks": {"spreads_totals": empty("Daily picks — spreads & totals"),
                        "moneylines": empty("Daily picks — moneylines (trial)")},
        "flagged_plays": {"spreads_totals": empty("Flagged plays — spreads & totals"),
                          "moneylines": empty("Flagged plays — moneylines")},
    }
    if not db.exists():
        return out
    try:
        con = sqlite3.connect(db)
        con.row_factory = sqlite3.Row
        rows = [dict(x) for x in con.execute(
            "SELECT * FROM tracked "
            "WHERE source IN ('daily_pick', 'locksai_flag') AND result IN ('W', 'L', 'P')"
        ).fetchall()]
        con.close()
    except Exception:
        return out
    from .clv import row_clv_ev_pct
    import statistics as _st
    buckets: dict[tuple[str, str], list] = {}
    for row in rows:
        src, mkt, res, u, clv = row.get("source"), row.get("market"), row.get("result"), row.get("units"), row.get("clv")
        cat = "daily_picks" if src == "daily_pick" else "flagged_plays"
        grp = "moneylines" if str(mkt or "").lower() == "moneyline" else "spreads_totals"
        buckets.setdefault((cat, grp), []).append((res, float(u or 0.0), clv, row))
    for (cat, grp), items in buckets.items():
        w = sum(1 for r, _, _, _ in items if r == "W")
        l = sum(1 for r, _, _, _ in items if r == "L")
        p = sum(1 for r, _, _, _ in items if r == "P")
        n = w + l + p
        units = sum(u for _, u, _, _ in items)
        clvs = [c for _, _, c, _ in items if c is not None]
        clv_pos = sum(1 for c in clvs if c > 0)
        beat = sum(1 for c in clvs if c > 0)
        worse = sum(1 for c in clvs if c < 0)
        ties = sum(1 for c in clvs if c == 0)
        pcts = [v for v in (row_clv_ev_pct(row) for _, _, _, row in items) if v is not None]
        out[cat][grp].update({
            "plays": n, "wins": w, "losses": l, "pushes": p,
            "units": f"{units:+.2f}",
            "roi": f"{100.0 * units / n:+.1f}%" if n else "+0.0%",
            "clv_pct": f"{100.0 * clv_pos / len(clvs):.0f}%" if clvs else "",
            "clv_plays": len(clvs),
            "clv_pct_excl_ties": f"{100.0 * beat / (beat + worse):.0f}%" if beat + worse else "",
            "clv_unchanged": ties,
            "avg_clv_ev_pct": round(sum(pcts) / len(pcts), 2) if pcts else None,
            "median_clv_ev_pct": round(float(_st.median(pcts)), 2) if pcts else None,
            "clv_ev_plays": len(pcts),
        })
    return out



def unified_clv_disagreements(doc: dict) -> list[str]:
    """Headline unified CLV must be the same number on Results and on the Lab scorecard."""
    top = doc.get("clv_ev_pct") or {}
    overall = (((doc.get("clv_scorecard") or {}).get("overall") or {}).get("unified_clv_pct") or {}).get("including_fallback") or {}
    problems = []
    for field in ("average", "median", "plays"):
        if top.get(field) != overall.get(field):
            problems.append(f"overall {field}: results.clv_ev_pct {top.get(field)} vs scorecard {overall.get(field)}")
    score_markets = (doc.get("clv_scorecard") or {}).get("by_market") or {}
    for market, row in (top.get("by_market") or {}).items():
        other = ((score_markets.get(market) or {}).get("unified_clv_pct") or {}).get("including_fallback") or {}
        for field in ("average", "median", "plays"):
            if row.get(field) != other.get(field):
                problems.append(f"{market} {field}: results.clv_ev_pct {row.get(field)} vs scorecard {other.get(field)}")
    pin = (((doc.get("clv_scorecard") or {}).get("overall") or {}).get("unified_clv_pct") or {}).get("pinnacle") or {}
    oa = (doc.get("clv_scorecard") or {}).get("odds_api_tracking") or {}
    if "avg_clv_ev_pct_vs_pinnacle_close" in oa and oa.get("avg_clv_ev_pct_vs_pinnacle_close") != pin.get("average"):
        problems.append("odds_api_tracking Pinnacle average does not match the Pinnacle-only unified breakdown")
    return problems


def build_results(today: dt.date) -> tuple[dict, dict]:
    summ = tracking.summary(today)
    pb, n_live = playbook_rows()
    recal = tracking.recalibrate(today)
    calib = json.loads((ROOT / "calibration.json").read_text()) if (ROOT / "calibration.json").exists() else {}
    inj = {s: v.get("injury") for s, v in calib.items() if isinstance(v, dict)}
    recent = _select_recent([{k: _clean(v) for k, v in r.items()} for r in summ["recent_all"]], RECENT_CAP)
    doc = {"updated_at": now_utc_iso(), "record": summ["record"], "last7": summ["last7"], "by_sport": summ["by_sport"],
           "clv_avg": summ["clv_avg"], "recent": recent,
           "lessons": lessons(summ, pb, recal, inj), "move_playbook": pb[:80],
           "record_label": record_label(summ), "records": build_records(summ),
           "market_groups": build_market_groups(),
           "open_bet_alerts": open_bet_alerts()}
    try:                                   # 2026-12-15: per-sport + combined records, CLV %, sized units, status
        from . import scorecard
        doc["scorecard"] = scorecard.build()
        from . import trials                # trial changes + new-vs-old model head-to-head (2026-12-15)
        doc["trials"], doc["model_compare"] = trials.build(today)
        from . import market_rules          # timing guide + market study (2026-12-15)
        from . import prob_calibration      # calibration check (weekly build, history/calibration_block.json)
        _cal = prob_calibration.feed_block()
        if _cal:
            doc["calibration"] = _cal
        from . import pinnacle_anchor       # Pinnacle-as-anchor test, pending until 14 days of Pinnacle closes (weekly retune)
        _pa = pinnacle_anchor.feed_block()
        if _pa:
            doc["pinnacle_anchor"] = _pa
        _blocks = market_rules.feed_blocks()
        if _blocks:
            doc["timing_guide"], doc["market_study"] = _blocks
    except Exception as ex:               # never block results.json on the extra block
        print("scorecard skipped:", repr(ex)[:120])
    try:                                   # 2026-12-22 Part 3: Pinnacle CLV scorecard by sport and market (additive key)
        from . import staking
        doc["clv_scorecard"] = staking.clv_scorecard()
        pin_note = pinnacle_lesson(doc["clv_scorecard"])
        if pin_note:
            doc["lessons"] = (doc["lessons"][:1] + [pin_note] + doc["lessons"][1:])[:16]
    except Exception as ex:
        print("clv scorecard skipped:", repr(ex)[:120])
    try:
        from . import integrity
        integrity.snapshot_ledger()
    except Exception:
        pass
    doc["clv_breakdown"] = summ.get("clv_breakdown", {})
    doc["clv_ev_pct"] = summ.get("clv_ev_pct", {})
    doc["props_under_split"] = build_props_under_split()
    doc["overlap"] = {
        "daily_and_flagged_same_side": int(summ.get("overlap_plays") or 0),
        "note": (f"{int(summ.get('overlap_plays') or 0)} flagged plays bet the same side as a daily pick and appear in both lists; "
                 "overall record combines both lists."),
    }
    try:
        from . import integrity as _integ
        _uw = _integ.check_warnings()
        if _uw:
            doc["warnings"] = _uw
    except Exception:
        pass
    _clv_mismatch = unified_clv_disagreements(doc)
    if _clv_mismatch:
        doc["warnings"] = list(doc.get("warnings") or []) + [
            "Closing-line value figures disagree: " + "; ".join(_clv_mismatch)
        ]
    return doc, {"summary": summ, "recal": recal, "n_live_moves": n_live, "playbook": pb}


def daily_report(today: dt.date, doc: dict, extra: dict, settled_now: int, imported: dict) -> str:
    s = extra["summary"]
    L = [f"# locksAI results: {today}", "",
         f"Settled this run: {settled_now}. Open (unsettled) rows: {s['n_open']}. Unparsed picks: {s['n_unparsed']}.",
         f"Picks imported: {imported}", "",
         "## Record (daily picks + locksAI flagged plays)", "",
         f"- Overall: {doc['record']['wins']}-{doc['record']['losses']}-{doc['record']['pushes']}, units {doc['record']['units']}, ROI {doc['record']['roi'] or 'n/a'}",
         f"- Last 7 days: {doc['last7']['wins']}-{doc['last7']['losses']}-{doc['last7']['pushes']}, units {doc['last7']['units']}",
         f"- Average CLV by bet type: {doc['clv_avg'] or 'n/a'} ({s['clv_samples']} plays)"]
    for sp, r in doc["by_sport"].items():
        L.append(f"- {sp}: {r['wins']}-{r['losses']}-{r['pushes']}, {r['units']} units")
    L += ["", "## By source (includes monitor signals)", ""]
    for src, r in s["by_source"].items():
        L.append(f"- {src}: {r['wins']}-{r['losses']}-{r['pushes']}, {r['units']} units")
    L += ["", "## Recent", ""] + [f"- {r['date']} {r['sport']} {r['game']}: {r['pick']}: {r['result']} (CLV {r['clv'] or 'n/a'})"
                                   for r in doc["recent"]] + ["", "## What we learned", ""] + [f"- {x}" for x in doc["lessons"]]
    t_alerts = (doc.get("trials") or {}).get("alerts") or []
    if t_alerts:
        L += ["", "## Trial alerts", ""] + [f"- {a.get('message', '')}" for a in t_alerts if a.get("message")]
    L += ["", "## Self-calibration (walk-forward only)", "", f"- {extra['recal'].get('text', '')}", "",
          "## Move playbook (rows with 30+ samples)", "", "| Type | Sport | n | Follow | Fade | Note |", "|---|---|---|---|---|---|"]
    for r in doc["move_playbook"]:
        if r["samples"] >= 30:
            L.append(f"| {r['type']} | {r['sport']} | {r['samples']} | {r['follow_win_pct']} | {r['fade_win_pct']} | {r['note']} |")
    return "\n".join(L) + "\n"


def build_injuries(entries: list[dict]) -> dict:
    """entries: [{sport, game ('Away at Home'), notes:[...]}] -> injuries.json."""
    games = []
    for e in entries[:400]:
        games.append({"sport": _clean(e["sport"]), "game": _clean(e["game"]),
                      "notes": [{k: _clean(injury_status(n) if k == "status" else n[k]) for k in ("team", "player", "status", "play_prob", "impact")}
                                for n in e["notes"]]})
    return {"updated_at": now_utc_iso(), "games": games}


def _board_names(game: str) -> tuple[str, str]:
    g = (game or "").replace(" @ ", " at ")
    if " at " not in g:
        return "", ""
    a, h = g.split(" at ", 1)
    return a.strip().lower(), h.strip().lower()


def _on_board(sport: str, home: str, away: str, board: list[dict]) -> bool:
    if not board:
        return True
    want = (str(sport).upper(), (away or "").strip().lower(), (home or "").strip().lower())
    for g in board:
        a, h = _board_names(g.get("game", ""))
        if g.get("sport", "").upper() == want[0] and a == want[1] and h == want[2]:
            return True
        if g.get("sport", "").upper() == want[0] and want[1] and want[2] and want[1] in g.get("game", "").lower() and want[2] in g.get("game", "").lower():
            return True
    return False


def coverage_from(snaps: list[dict], tilts: list[dict], games: list[dict] | None = None) -> dict:
    """Denominator is the number of games in games.json (today+tomorrow Pacific) when that list is given."""
    board = list(games or [])
    n = len(board) if board else len(snaps)
    if board:
        snaps_u = [s for s in snaps if _on_board(s.get("sport", ""), s.get("home", ""), s.get("away", ""), board)]
        tilts_u = [t for t in tilts if _on_board(t.get("sport", ""), t.get("home_name", t.get("home", "")),
                                                 t.get("away_name", t.get("away", "")), board)]
        note = (f"{n} games on the board (today and tomorrow, Pacific). "
                "The other counts are how many of those games have each kind of data.")
    else:
        snaps_u, tilts_u = snaps, tilts
        note = (f"{n} games in the latest line snapshot (the games feed was not available). "
                "The other counts use that same list.")
    inj = sum(1 for t in tilts_u if (t.get("n_notes") or 0) > 0 or t.get("has_report"))
    return {"games_total": n,
            "games_with_injury_data": min(inj, n) if n else inj,
            "games_with_opening_line": sum(1 for s in snaps_u if s.get("open_spread_home") is not None or s.get("open_p_home")),
            "games_with_public_split": sum(1 for s in snaps_u if (s.get("spread_tickets_home") or s.get("ml_tickets_home"))),
            "games_with_goalie_or_lineup_info": sum(1 for t in tilts_u if t.get("goalie_info")),
            "note": note}


def save_coverage_inputs(snaps: list[dict], tilts: list[dict], out_dir) -> None:
    """Keep the minimal monitor inputs so coverage can be recomputed after the final today+tomorrow board is built."""
    import json, time
    from .config import CACHE

    def value(v):
        if v is None:
            return None
        if isinstance(v, (float,)) and v != v:
            return None
        if isinstance(v, (str, int, float, bool)):
            return v
        return str(v)

    doc = {
        "saved_at": time.time(),
        "out_dir": str(Path(out_dir).resolve()),
        "snaps": [{k: value(s.get(k)) for k in
                   ("sport", "home", "away", "open_spread_home", "open_p_home", "spread_tickets_home", "ml_tickets_home")}
                  for s in snaps],
        "tilts": [{k: value(t.get(k)) for k in
                   ("sport", "home", "home_name", "away", "away_name", "n_notes", "has_report", "goalie_info")}
                  for t in tilts],
    }
    # Preserve which tilt fields were present: coverage_from uses home_name before home.
    for raw, clean in zip(tilts, doc["tilts"]):
        for k in ("home_name", "away_name"):
            if k not in raw:
                clean.pop(k, None)
    Path(CACHE).mkdir(parents=True, exist_ok=True)
    (Path(CACHE) / "coverage_inputs.json").write_text(json.dumps(doc))


def refresh_coverage(out_dir) -> dict | None:
    """Recompute health.json coverage for the final games.json board, without fetching any data."""
    import json, os, time
    from .config import CACHE, ROOT

    out_dir = Path(out_dir)
    cache = Path(CACHE) / "coverage_inputs.json"
    hp, gp = out_dir / "health.json", out_dir / "games.json"
    if not (cache.exists() and hp.exists() and gp.exists()):
        return None
    doc = json.loads(cache.read_text())
    if doc.get("out_dir") != str(out_dir.resolve()) or time.time() - float(doc.get("saved_at") or 0) > 3600:
        return None
    board = json.loads(gp.read_text()).get("games", [])
    if board:
        cov = coverage_from(doc["snaps"], doc["tilts"], board)
    else:
        cov = {"games_total": 0, "games_with_injury_data": 0, "games_with_opening_line": 0,
               "games_with_public_split": 0, "games_with_goalie_or_lineup_info": 0,
               "note": "0 games on the board (today and tomorrow, Pacific). The other counts are how many of those games have each kind of data."}
    h = json.loads(hp.read_text())
    if h.get("coverage") != cov:
        h["coverage"] = cov
        tmp = hp.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(h, indent=2, ensure_ascii=False) + "\n")
        os.replace(tmp, hp)
    from .feed import DEFAULT_DIR
    if out_dir.resolve() == Path(DEFAULT_DIR).resolve():
        (Path(ROOT) / "history" / "last_coverage.json").write_text(json.dumps(cov))
    return cov


def next_improvements() -> list[str]:
    return ["Archive injury-report snapshots daily so Questionable/Doubtful play rates can be calibrated on real outcomes",
            "Backfill 2024-25 box scores so player values start each season with a full prior",
            "Collect a few hundred settled picks with closing lines before trusting any record",
            "Test a travel and time-zone fatigue feature walk-forward (not modelled yet)",
            "Add NCAAB injury reports from a second public source (ESPN publishes none for college)"]


PROPS_FEED_CAP = 1500         # player_props.json row cap (300 before Dec 22 2026: today + tomorrow + started games)
PROPS_CARRY_MAX_AGE_H = 8      # a posted line from the last published update this recent may be carried over
PROPS_NOLINE_PER_GAME = 0      # hide props with no line posted (owner prefers empty/line-less rows hidden)


def carry_prop_lines(entries: list[dict], old_doc: dict | None, now: dt.datetime | None = None,
                     max_age_h: float = PROPS_CARRY_MAX_AGE_H) -> tuple[list[dict], int]:
    """Dec 9 2026: a run whose prop-line sources came back empty (Action Network's props page not answering, or
    FanDuel not posted for that game yet) replaced 75 posted NCAAB lines with blanks. For a row that has no line now,
    take the line the last published player_props.json had for the same sport, game, player and stat, if that file is
    at most max_age_h old. The side is re-derived from the new projection; the old price and book are kept only when
    the side is unchanged. The note says the line is carried. Returns (entries, number carried)."""
    if not old_doc or not entries:
        return entries, 0
    now = now or dt.datetime.now(dt.timezone.utc)
    try:
        upd = dt.datetime.fromisoformat(str(old_doc.get("updated_at", "")).replace("Z", "+00:00"))
    except ValueError:
        return entries, 0
    if (now - upd).total_seconds() > max_age_h * 3600:
        return entries, 0
    old = {}
    for r in old_doc.get("props") or []:
        # a line that was itself carried is not carried again (no stale line living on update after update)
        if isinstance(r, dict) and r.get("line") is not None and "Line from the" not in str(r.get("note", "")):
            old[(r.get("sport"), r.get("game"), r.get("player"), r.get("stat"))] = r
    when = upd.astimezone(dt.timezone(dt.timedelta(hours=-8))).strftime("%-I:%M %p")
    try:
        from zoneinfo import ZoneInfo
        when = upd.astimezone(ZoneInfo("America/Los_Angeles")).strftime("%-I:%M %p")
    except Exception:
        pass
    out, n = [], 0
    for e in entries:
        o = old.get((e.get("sport"), e.get("game"), e.get("player"), e.get("stat")))
        if e.get("line") is not None or o is None:
            out.append(e)
            continue
        try:
            line, proj = float(o["line"]), float(e.get("model_projection", e.get("projection")))
        except (TypeError, ValueError):
            out.append(e)
            continue
        unit = str(e.get("stat", "")).lower()
        side = "Over" if proj >= line else "Under"
        price, book = (o.get("price", ""), o.get("book", "")) if o.get("side") == side else ("", "")
        gap = abs(proj - line)
        e = dict(e)
        e.update({"market_line": f"{line:g}", "line": line, "side": side, "price": price, "book": book,
                  "edge": f"Model {proj:.1f} {unit} vs line {line:g}, {side}" + (f" by {gap:.1f}" if gap >= 0.05 else " (no lean)"),
                  "label": f"{e.get('player')} {side} {line:g} {unit}" + (f", {price} {book}" if price else ", price not posted"),
                  "note": (str(e.get("note", "")).rstrip(". ") + f". Line from the {when} PT update; recheck it at the book.").lstrip(". ")})
        out.append(e)
        n += 1
    return out, n


def trim_lineless_props(entries: list[dict], per_game: int = PROPS_NOLINE_PER_GAME) -> list[dict]:
    """Projection-only rows (no line posted) are kept only for games where no player has a posted line, at most
    per_game of them (the highest projections first). Dec 9 2026: 228 of 274 rows were blank lines on the site."""
    lined_games = {(e.get("sport"), e.get("game")) for e in entries if e.get("line") is not None}
    kept, per = [], {}
    lineless = sorted([e for e in entries if e.get("line") is None],
                      key=lambda e: -float(e.get("model_projection") or 0))
    for e in lineless:
        k = (e.get("sport"), e.get("game"))
        if k in lined_games or per.get(k, 0) >= per_game:
            continue
        per[k] = per.get(k, 0) + 1
        kept.append(e)
    keep_ids = {id(e) for e in kept}
    return [e for e in entries if e.get("line") is not None or id(e) in keep_ids]


def build_props_doc(entries: list[dict]) -> dict:
    """player_props.json: entries with a market line first, then the rest, capped at 300.
    Fields: sport, game, player, stat (Points, Rebounds, Assists, Shots on goal), projection and market_line (text, kept for
    older readers), line (number or null), side (Over/Under), price, book, model_projection (number), edge (a plain
    sentence), label (ready to show), note."""
    ent = sorted(trim_lineless_props(entries), key=lambda e: (e["market_line"] == "", e["sport"], e["game"]))[:PROPS_FEED_CAP]
    out = []
    for e in ent:
        row = {k: _clean(e[k]) for k in ("sport", "game", "player", "stat", "projection", "market_line")}
        row["line"] = e.get("line")
        row.update({k: _clean(e.get(k, "")) for k in ("side", "price", "book")})
        row["model_projection"] = e.get("model_projection")
        row.update({k: _clean(e.get(k, "")) for k in ("edge", "label", "note")})
        out.append(row)
    return {"updated_at": now_utc_iso(), "props": out}
