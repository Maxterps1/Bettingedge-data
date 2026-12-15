"""Week-ahead tracking (added 2026-12-09): lines, opener / first-seen, moves and locksAI projections for games BEYOND the
site's today+tomorrow window, plus upcoming UFC cards. Everything here is kept out of games.json, moves.json,
public.json and picks.json: it goes to its own feed, lookahead.json, with a `lookahead` marker on every row.

Used by monitor.py (snapshots + move detection + the feed) and export_slate_games.py (projections for those games).
Horizons per sport are config.LOOKAHEAD_DAYS (NFL 7, NCAAF 21, NBA 5, NHL 4, NCAAB 5 Pacific dates counting today) and
config.UFC_LOOKAHEAD_DAYS (28). Books simply do not post NBA / NHL / NCAAB lines that early, so those sports usually
show only today's and tomorrow's lines; a game with no posted line is not stored. The first snapshot we see is the
"first seen" line when Action Network has no opener of its own.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from .config import LOOKAHEAD_DAYS, MOVE_THRESHOLDS, REPORTS, UFC_LOOKAHEAD_DAYS

TZ = ZoneInfo("America/Los_Angeles")
log = logging.getLogger("lookahead")
FOOTBALL = ("nfl", "ncaaf")
BASE_DAYS = 2                 # today + tomorrow: the site's window, handled by the normal monitor path
MAX_GAMES = 300
STATE_KEEP_DAYS = 25          # sent_state entries for week-ahead games live this long (normal entries: 4 days)
NOTE_KEYS = ["injury_adj", "injury_notes", "weather_note", "model_trial"]   # optional trailing keys
GAME_KEYS = ["sport", "game", "tip_time", "lookahead", "days_ahead", "market_spread", "open_spread", "market_total", "open_total",
             "market_win_prob_home", "open_win_prob_home", "books_quoted", "opener_source", "first_seen", "moved",
             "locksai_margin", "locksai_total", "locksai_win_prob_home"]
UFC_KEYS = ["sport", "event", "fight", "tip_time", "lookahead", "days_ahead", "fighter_a", "fighter_b", "opener_a", "opener_b",
            "market_a", "market_b", "opener_win_prob_a", "market_win_prob_a", "books_quoted", "moved", "model_view", "note"]
TOP_KEYS = ["updated_at", "note", "horizon_days", "games_by_sport", "games", "moves", "opening_value", "ufc", "ufc_moves"]
LA_NOTE = ("Week-ahead tracking, separate from games.json: games after tomorrow (UFC cards up to four weeks out) with the "
           "line when first seen, the opener where Action Network has one, the current line and locksAI's number where the "
           "model can make one. Books post NBA, NHL and NCAAB lines only a day or so ahead, so those sports mostly appear "
           "only once their lines are up. Information only, not picks. locksAI numbers for games more than a day out leave out injury and goalie news, and the football model has no injury model.")


def pt_date(iso_utc) -> str:
    try:
        return dt.datetime.fromisoformat(str(iso_utc).replace("Z", "+00:00")).astimezone(TZ).date().isoformat()
    except Exception:
        return ""


def horizon(sport: str) -> int:
    return int(LOOKAHEAD_DAYS.get(sport, BASE_DAYS))


def has_lines(s: dict) -> bool:
    return any(s.get(k) is not None for k in ("spread_home", "total", "p_home", "open_spread_home", "open_total", "open_p_home"))


def lookahead_snapshots(sport: str, today: dt.date, base_days: int = BASE_DAYS) -> list[dict]:
    """Scheduled games on Pacific dates from today+base_days up to the sport's horizon, tagged lookahead=True.
    Football: Action Network ignores `date` and returns the whole current window in one payload, so the payload the base
    path already fetched (same URL, cached 10 minutes) is read once more and filtered by Pacific tip date: no extra
    requests. Other sports: one cached scoreboard request per extra date."""
    from .actionnetwork import _fetch_day
    from .markets import day_snapshots, game_snapshot
    n = horizon(sport)
    if n <= base_days:
        return []
    out = []
    if sport in FOOTBALL:
        end = (today + dt.timedelta(days=n - 1)).isoformat()
        lo = (today + dt.timedelta(days=base_days)).isoformat()
        payload = _fetch_day(sport, today, today) or {}
        for g in payload.get("games", []):
            s = game_snapshot(g)
            if not s or s.get("status") not in ("scheduled", None):
                continue
            if lo <= pt_date(s.get("start_utc")) <= end:
                s["sport"] = sport
                out.append(s)
    else:
        for i in range(base_days, n):
            d = today + dt.timedelta(days=i)
            out += [s for s in day_snapshots(sport, d, today) if s.get("status") in ("scheduled", None)]
    for s in out:
        s["lookahead"] = True
        try:
            s["days_ahead"] = (dt.date.fromisoformat(pt_date(s.get("start_utc"))) - today).days
        except Exception:
            s["days_ahead"] = None
    seen, uniq = set(), []
    for s in out:
        if s["an_id"] not in seen:
            seen.add(s["an_id"])
            uniq.append(s)
    return uniq


def load_lookahead_projections(today: dt.date) -> list[dict]:
    """Rows from reports/<date>/lookahead_projections_<date>.csv (today's first, then yesterday's as a fallback)."""
    rows = []
    for back in (0, 1):
        d = (today - dt.timedelta(days=back)).isoformat()
        p = REPORTS / d / f"lookahead_projections_{d}.csv"
        if p.exists() and p.stat().st_size > 1:
            try:
                rows += pd.read_csv(p).to_dict("records")
            except Exception:
                pass
    return rows


# ------------------------------------------------------------------------------------------------ UFC
def ufc_fight_list(today: dt.date, days: int = UFC_LOOKAHEAD_DAYS) -> list[dict]:
    """Upcoming UFC fights within `days` with locksAI's win chance (ufc.upcoming). Written by export_slate_games.py."""
    from . import ufc
    _, up, _prm = ufc.upcoming(today, days=days)
    out = []
    for _, r in up.iterrows():
        et = sorted(set(ufc_dates(r.t)))
        out.append({"event": str(r.event), "a_name": str(r.a_name), "b_name": str(r.b_name), "start_utc": r.t.isoformat(),
                    "p_a": round(float(r.p_a), 4), "weight_class": str(r.weight_class), "card": str(r.card),
                    "et_dates": [d.isoformat() for d in et]})
    return out


def ufc_dates(t) -> list[dt.date]:
    from .ufc import ET
    t = pd.Timestamp(t)
    return [t.tz_convert(ET).date(), (t - pd.Timedelta(hours=6)).tz_convert(ET).date()]


def save_ufc_fights(date: str, fights: list[dict]) -> Path | None:
    if not fights:
        return None
    d = REPORTS / date
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"lookahead_ufc_{date}.json"
    p.write_text(json.dumps(fights))
    return p


def load_ufc_fights(today: dt.date) -> list[dict]:
    for back in (0, 1, 2):
        d = (today - dt.timedelta(days=back)).isoformat()
        p = REPORTS / d / f"lookahead_ufc_{d}.json"
        if p.exists():
            try:
                return json.loads(p.read_text())
            except Exception:
                continue
    return []


def ufc_snapshots(today: dt.date, fights: list[dict]) -> list[dict]:
    """Snapshot dicts shaped like the other sports (home = fighter A, p_home = fighter A's no-vig win chance) from
    Action Network UFC moneylines. Only the moneyline exists, so only the moneyline move rule applies."""
    from . import ufc
    from .markets import _median_price
    from .odds import no_vig
    if not fights:
        return []
    dates = sorted({dt.date.fromisoformat(d) for f in fights for d in f["et_dates"]})
    an_rows = ufc.an_odds(dates, today)
    out = []
    for f in fights:
        row, sw = ufc._orient({"a_name": f["a_name"], "b_name": f["b_name"]}, an_rows)
        if not row or row.get("status") not in ("scheduled", None):
            continue
        m = ufc.market_summary(row, sw)
        if m.get("p_mkt_a") is None:
            continue
        prices = {b: v for b, v in (m.get("prices") or {}).items() if b in ufc.REAL}
        s = {"sport": "ufc", "an_id": row["an_id"], "start_utc": row.get("start") or f["start_utc"], "status": "scheduled",
             "home": f["a_name"], "away": f["b_name"], "books": {int(b): {"ml_home": v[0], "ml_away": v[1]} for b, v in prices.items()},
             "n_books": len(prices), "p_home": m["p_mkt_a"], "lookahead": True, "event": f["event"], "p_model_a": f["p_a"]}
        if prices:
            s["ml_home"] = _median_price([v[0] for v in prices.values()])
            s["ml_away"] = _median_price([v[1] for v in prices.values()])
        op = m.get("open")
        if op and abs(op[0]) >= 100 and abs(op[1]) >= 100:
            s["open_ml_home"], s["open_ml_away"] = op
            s["open_p_home"] = no_vig(op[0], op[1])[0]
        try:
            s["days_ahead"] = (dt.date.fromisoformat(pt_date(s["start_utc"])) - today).days
        except Exception:
            s["days_ahead"] = None
        out.append(s)
    return out


def detect_ufc(base_p, cur_p) -> dict | None:
    """The same 15% relative implied-probability rule the other sports use (config MOVE_THRESHOLDS ml_rel)."""
    if not base_p or not cur_p or not (0 < base_p < 1 and 0 < cur_p < 1):
        return None
    side, p0, p1 = ("home", base_p, cur_p) if cur_p > base_p else ("away", 1 - base_p, 1 - cur_p)
    rel = (p1 - p0) / p0
    if rel >= MOVE_THRESHOLDS["nba"]["ml_rel"]:
        return {"market": "moneyline", "from": round(p0, 3), "to": round(p1, 3), "change": round(rel, 3), "toward": side}
    return None


# ------------------------------------------------------------------------------------------------ feed rows
def _signed(v) -> str:
    return "" if v is None or pd.isna(v) else f"{float(v):+g}"


def _num(v) -> str:
    return "" if v is None or pd.isna(v) else f"{float(v):g}"


def _pct(v) -> str:
    return "" if v is None or pd.isna(v) else f"{round(100 * float(v))}%"


def game_row(s: dict, p: dict | None, first: dict | None, move_notes: list[str]) -> dict:
    """One lookahead.json game row (all plain strings, home-view spreads: negative = home favoured)."""
    from .feed import HIDDEN_TOTAL_TEXT, football_total_implausible, plain, tip_time
    from .markets import SPORT_LABEL, game_label
    sport = s["sport"]
    ml_m = lt = lw = ""
    if p is not None:
        try:
            lm = float(p["proj_margin"])
            ml_m = f"{s['home']} {-lm:+.1f}"
            lt = f"{float(p['proj_total']):.1f}"
            if football_total_implausible(sport, lt, _num(s.get("total"))):
                lt = HIDDEN_TOTAL_TEXT
            lw = _pct(p["p_home_win"])
        except Exception:
            ml_m = lt = lw = ""
    fs = ""
    if first is not None and first.get("ts"):
        try:
            fs = dt.datetime.fromisoformat(str(first["ts"]).replace("Z", "+00:00")).astimezone(TZ).strftime("%b %-d, %-I:%M %p PT")
        except Exception:
            fs = ""
    open_known = s.get("open_spread_home") is not None or s.get("open_total") is not None or s.get("open_p_home") is not None
    row = {k: plain(v) for k, v in {
        "sport": SPORT_LABEL[sport], "game": game_label(s["away"], s["home"]), "tip_time": tip_time(s.get("start_utc")) or "",
        "lookahead": "yes", "days_ahead": "" if s.get("days_ahead") is None else str(s["days_ahead"]),
        "market_spread": _signed(s.get("spread_home")), "open_spread": _signed(s.get("open_spread_home")),
        "market_total": _num(s.get("total")), "open_total": _num(s.get("open_total")),
        "market_win_prob_home": _pct(s.get("p_home")), "open_win_prob_home": _pct(s.get("open_p_home")),
        "books_quoted": str(s.get("n_books", 0)),
        "opener_source": "Action Network opener" if open_known else "first line we saw",
        "first_seen": fs, "moved": "; ".join(move_notes),
        "locksai_margin": ml_m or "not available", "locksai_total": lt or "not available",
        "locksai_win_prob_home": lw or "not available"}.items()}
    if True:   # optional trailing notes (Dec 14 2026), always all three so every row has the same keys
        for k in NOTE_KEYS:
            v = p.get(k) if p is not None else None
            missing = v is None or (not isinstance(v, str) and pd.isna(v))
            if k == "model_trial":
                from .feed import trial_label
                row[k] = trial_label(row["sport"])
            else:
                _t = "" if missing else (f"{float(v):+.1f}" if k == "injury_adj" else plain(str(v)))
                row[k] = _t if len(_t) <= 600 else _t[:597].rstrip() + "..."
    return row


def ufc_row(s: dict, move_notes: list[str]) -> dict:
    from .feed import plain, tip_time
    from .ufc import fair_line
    p_model = s.get("p_model_a")
    cur = s.get("p_home")
    view = ("no locksAI rating for this fight" if p_model is None else
            f"locksAI {s['home']} {_pct(p_model)} (model line {fair_line(p_model)}) vs market {_pct(cur)}")
    price = lambda v: "" if v is None else f"{int(v):+d}"
    return {k: plain(v) for k, v in {
        "sport": "UFC", "event": s.get("event", ""), "fight": f"{s['home']} vs {s['away']}",
        "tip_time": tip_time(s.get("start_utc")) or "", "lookahead": "yes",
        "days_ahead": "" if s.get("days_ahead") is None else str(s["days_ahead"]),
        "fighter_a": s["home"], "fighter_b": s["away"],
        "opener_a": price(s.get("open_ml_home")), "opener_b": price(s.get("open_ml_away")),
        "market_a": price(s.get("ml_home")), "market_b": price(s.get("ml_away")),
        "opener_win_prob_a": _pct(s.get("open_p_home")), "market_win_prob_a": _pct(cur),
        "books_quoted": str(s.get("n_books", 0)), "moved": "; ".join(move_notes), "model_view": view,
        "note": "Moneyline only. Information, not a pick."}.items()}


def build_doc(updated_at: str, games: list[dict], moves: list[dict], opening_value: list[dict], ufc_rows: list[dict],
              ufc_moves: list[dict], counts: dict) -> dict:
    return {"updated_at": updated_at, "note": LA_NOTE,
            "horizon_days": {**{k.upper(): str(v) for k, v in LOOKAHEAD_DAYS.items()}, "UFC": str(UFC_LOOKAHEAD_DAYS)},
            "games_by_sport": {k: str(v) for k, v in sorted(counts.items())},
            "games": games[:MAX_GAMES], "moves": moves[:60], "opening_value": opening_value[:30],
            "ufc": ufc_rows[:60], "ufc_moves": ufc_moves[:30]}
