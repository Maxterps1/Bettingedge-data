"""Builders for results.json and injuries.json, the daily results report, coverage counts for health.json."""
from __future__ import annotations

import datetime as dt
import json

from .config import REPORTS, ROOT
from .feed import now_utc_iso, plain
from .movebook import build_playbook
from . import tracking

PLAYBOOK = ROOT / "history" / "playbook.json"
RECENT_CAP = 120  # every settled row from the last 7 days (about 65 today)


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


def lessons(summ: dict, pb: list[dict], recal: dict, inj: dict) -> list[str]:
    L = []
    r = summ["record"]
    n = r["wins"] + r["losses"] + r["pushes"]
    if n == 0:
        L.append("No settled picks yet. Tracking started Dec 3, 2026; judge nothing until a few hundred plays.")
    else:
        L.append(f"Settled daily picks + flagged plays {r['wins']}-{r['losses']}-{r['pushes']}, {r['units']} units. Under 300 plays this is mostly noise.")
    if summ.get("clv_avg"):
        L.append(f"Average closing line value {summ['clv_avg']} over {summ['clv_samples']} daily picks and flagged plays. Beating the close is the best early sign of an edge.")
    L.append(recal.get("text", ""))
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
    L.append("Big moves mostly happen for a reason the closing line already prices; the value is in getting the number before it moves.")
    return [_clean(x) for x in L if x][:12]


RECORD_LABELS = {
    "daily_picks": "10 AM daily picks (against the spread)",
    "flagged_plays": "locksAI flagged plays (paper bets)",
    "move_signals": "Big-move signals (alerts, not bets)",
    "opening_value_signals": "Opening-line value signals (alerts, not bets)",
    "bet_alerts": "Bet alerts (actionable line-move and value alerts, 1 unit each)",
    "totals_leans": "Totals leans (NCAAB Under, unproven, tracking only, 1 unit each at -110)",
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
                    "last7": f"{r['last7']['wins']}-{r['last7']['losses']}-{r['last7']['pushes']}, {r['last7']['units']} units"}
    return out


def record_label(summ: dict) -> str:
    r = summ["record"]
    n = r["wins"] + r["losses"] + r["pushes"]
    txt = f"Daily picks + flagged plays only: {n} settled plays since tracking began Dec 3, 2026."
    if summ.get("overlap_plays"):
        txt += f" {summ['overlap_plays']} flagged play bets the same side as a daily pick, so it appears in both lists."
    txt += " Move and opening-line signals are alerts, not bets, and bet alerts have their own record; neither is in this record. Totals leans are unproven and tracked on their own too."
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


def build_results(today: dt.date) -> tuple[dict, dict]:
    summ = tracking.summary(today)
    pb, n_live = playbook_rows()
    recal = tracking.recalibrate(today)
    calib = json.loads((ROOT / "calibration.json").read_text()) if (ROOT / "calibration.json").exists() else {}
    inj = {s: v.get("injury") for s, v in calib.items() if isinstance(v, dict)}
    recent = [{k: _clean(v) for k, v in r.items()} for r in summ["recent_all"]][:RECENT_CAP]
    doc = {"updated_at": now_utc_iso(), "record": summ["record"], "last7": summ["last7"], "by_sport": summ["by_sport"],
           "clv_avg": summ["clv_avg"], "recent": recent,
           "lessons": lessons(summ, pb, recal, inj), "move_playbook": pb[:80],
           "record_label": record_label(summ), "records": build_records(summ),
           "open_bet_alerts": open_bet_alerts()}
    return doc, {"summary": summ, "recal": recal, "n_live_moves": n_live, "playbook": pb}


def daily_report(today: dt.date, doc: dict, extra: dict, settled_now: int, imported: dict) -> str:
    s = extra["summary"]
    L = [f"# locksAI results: {today}", "",
         f"Settled this run: {settled_now}. Open (unsettled) rows: {s['n_open']}. Unparsed picks: {s['n_unparsed']}.",
         f"Picks imported: {imported}", "",
         "## Record (daily picks + locksAI flagged plays)", "",
         f"- Overall: {doc['record']['wins']}-{doc['record']['losses']}-{doc['record']['pushes']}, units {doc['record']['units']}, ROI {doc['record']['roi'] or 'n/a'}",
         f"- Last 7 days: {doc['last7']['wins']}-{doc['last7']['losses']}-{doc['last7']['pushes']}, units {doc['last7']['units']}",
         f"- Average CLV: {doc['clv_avg'] or 'n/a'} ({s['clv_samples']} plays)"]
    for sp, r in doc["by_sport"].items():
        L.append(f"- {sp}: {r['wins']}-{r['losses']}-{r['pushes']}, {r['units']} units")
    L += ["", "## By source (includes monitor signals)", ""]
    for src, r in s["by_source"].items():
        L.append(f"- {src}: {r['wins']}-{r['losses']}-{r['pushes']}, {r['units']} units")
    L += ["", "## Recent", ""] + [f"- {r['date']} {r['sport']} {r['game']}: {r['pick']}: {r['result']} (CLV {r['clv'] or 'n/a'})"
                                   for r in doc["recent"]] + ["", "## What we learned", ""] + [f"- {x}" for x in doc["lessons"]]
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
                      "notes": [{k: _clean(n[k]) for k in ("team", "player", "status", "play_prob", "impact")}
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
    inj = sum(1 for t in tilts_u if t.get("n_notes", 0) > 0 or t.get("has_report"))
    return {"games_total": n,
            "games_with_injury_data": min(inj, n) if n else inj,
            "games_with_opening_line": sum(1 for s in snaps_u if s.get("open_spread_home") is not None or s.get("open_p_home")),
            "games_with_public_split": sum(1 for s in snaps_u if (s.get("spread_tickets_home") or s.get("ml_tickets_home"))),
            "games_with_goalie_or_lineup_info": sum(1 for t in tilts_u if t.get("goalie_info")),
            "note": note}


def next_improvements() -> list[str]:
    return ["Archive injury-report snapshots daily so Questionable/Doubtful play rates can be calibrated on real outcomes",
            "Backfill 2024-25 box scores so player values start each season with a full prior",
            "Collect a few hundred settled picks with closing lines before trusting any record",
            "Test a travel and time-zone fatigue feature walk-forward (not modelled yet)",
            "Add NCAAB injury reports from a second public source (ESPN publishes none for college)"]


def build_props_doc(entries: list[dict]) -> dict:
    """player_props.json: entries with a market line first, then the rest, capped at 300.
    Fields: sport, game, player, stat (Points, Rebounds, Assists, Shots on goal), projection and market_line (text, kept for
    older readers), line (number or null), side (Over/Under), price, book, model_projection (number), edge (a plain
    sentence), label (ready to show), note."""
    ent = sorted(entries, key=lambda e: (e["market_line"] == "", e["sport"], e["game"]))[:300]
    out = []
    for e in ent:
        row = {k: _clean(e[k]) for k in ("sport", "game", "player", "stat", "projection", "market_line")}
        row["line"] = e.get("line")
        row.update({k: _clean(e.get(k, "")) for k in ("side", "price", "book")})
        row["model_projection"] = e.get("model_projection")
        row.update({k: _clean(e.get(k, "")) for k in ("edge", "label", "note")})
        out.append(row)
    return {"updated_at": now_utc_iso(), "props": out}
