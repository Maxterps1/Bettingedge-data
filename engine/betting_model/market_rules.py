"""Market-behaviour rules from the 2026-12-15 "why do books set lines this way" study (market_theory_backtest.py).

Shared by the backtest and by the live picks (best_bets.py / trials.py). Everything here is an ESTIMATE from a small
history (two seasons of closing lines, 12 days of public splits); nothing is a guarantee. Rules are ADVICE LAYERS on a
pick that already passed every gate: they never create a pick, they only add a note and (for a trial) trim the bet
size by one step. They run as TRIALS (trials.py): scored against the old model, rolled back automatically if worse.

  popular_team(sport, name)     brand-name teams the public over-bets (a fixed, documented list, not fitted)
  is_primetime(sport, start_utc)  national-TV style windows (proxy from the start time, not a TV schedule)
  flags_for(sport, market, toward_home, line, ...) -> list of {key, effect, text}
"""
from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parent.parent
RULES_FILE = ROOT / "history" / "market_rules.json"

# Teams with the biggest national followings (bettors back them for who they are, not for the price). Fixed list, chosen
# BEFORE testing, so the test cannot be fitted to the data. Matched as a word inside the team name.
POPULAR = {
    "nfl": ["Cowboys", "Chiefs", "Packers", "Patriots", "49ers", "Steelers", "Eagles", "Giants", "Raiders", "Bears", "Jets",
            "Broncos", "Seahawks", "Dolphins"],
    "nba": ["Lakers", "Warriors", "Celtics", "Knicks", "Bulls", "Heat", "Nets", "Mavericks", "Clippers", "76ers", "Suns"],
    "nhl": ["Rangers", "Bruins", "Maple Leafs", "Canadiens", "Blackhawks", "Penguins", "Red Wings", "Flyers", "Golden Knights",
            "Oilers"],
}
# College: exact ESPN team names (so "Florida Atlantic" or "Tennessee State" never match "Florida" / "Tennessee").
POPULAR_EXACT = {
    "ncaaf": ["Alabama Crimson Tide", "Georgia Bulldogs", "Ohio State Buckeyes", "Michigan Wolverines", "Notre Dame Fighting Irish",
              "Texas Longhorns", "Oklahoma Sooners", "LSU Tigers", "Florida State Seminoles", "Clemson Tigers", "USC Trojans",
              "Penn State Nittany Lions", "Tennessee Volunteers", "Auburn Tigers", "Florida Gators", "Oregon Ducks", "Miami Hurricanes"],
    "ncaab": ["Duke Blue Devils", "North Carolina Tar Heels", "Kentucky Wildcats", "Kansas Jayhawks", "UCLA Bruins", "Gonzaga Bulldogs",
              "Michigan State Spartans", "Villanova Wildcats", "Arizona Wildcats", "UConn Huskies", "Indiana Hoosiers",
              "Louisville Cardinals", "Syracuse Orange", "Florida Gators", "Houston Cougars", "Purdue Boilermakers",
              "Tennessee Volunteers"],
}
_POP_RX = {s: re.compile(r"(?<![A-Za-z])(" + "|".join(re.escape(n) for n in names) + r")(?![A-Za-z])") for s, names in POPULAR.items()}


def popular_team(sport: str, name: str) -> bool:
    s = str(sport).lower()
    if s in POPULAR_EXACT:
        return str(name) in POPULAR_EXACT[s]
    rx = _POP_RX.get(s)
    return bool(rx and name and rx.search(str(name)))


def start_et(start_utc) -> dt.datetime | None:
    try:
        t = dt.datetime.fromisoformat(str(start_utc).replace("Z", "+00:00"))
        if t.tzinfo is None:
            t = t.replace(tzinfo=dt.timezone.utc)
        return t.astimezone(ET)
    except (TypeError, ValueError):
        return None


def is_primetime(sport: str, start_utc) -> bool:
    """A start-time proxy for national-TV windows (we have no TV schedule): NFL Thu/Sun/Mon night, NCAAF Sat 7pm ET+,
    NBA Fri-Sun 8pm ET+ and Christmas, NHL Sat 7pm ET+, NCAAB 9pm ET+ (the big TV slots)."""
    t = start_et(start_utc)
    if t is None:
        return False
    s, wd, h = str(sport).lower(), t.weekday(), t.hour + t.minute / 60
    if s == "nfl":
        return (wd in (3, 0) and h >= 19.5) or (wd == 6 and h >= 19.5)
    if s == "ncaaf":
        return wd == 5 and h >= 19
    if s == "nba":
        return (wd in (4, 5, 6) and h >= 20) or (t.month == 12 and t.day == 25)
    if s == "nhl":
        return wd == 5 and h >= 19
    if s == "ncaab":
        return h >= 21
    return False


def load_rules() -> dict:
    try:
        return json.loads(RULES_FILE.read_text())
    except Exception:
        return {}


# ============================================================================================ live trial rules
# Each rule is an ADVICE layer on a pick that already passed every gate (never creates or removes a pick):
#   caution  -> adds a plain-English risk line and trims the bet size one step (halved, floor 0.5u)
#   support  -> adds a plain-English note; the size is unchanged
# Every rule is a TRIAL (trials.py): scored on our own graded plays against the old model and rolled back automatically
# if it makes results worse. The numbers behind each rule come from market_theory_backtest.py (history/market_rules.json).
BIG_MOVE_PTS = {"nba": 2.0, "nfl": 1.5}
BIGGER_BETTORS_GAP = 10          # money % minus bets % on the pick's side
MIN_PLAYS_ROLLBACK = 30          # flagged plays since SINCE before a rollback is judged
ROLLBACK_ROI_GAP = 2.0           # ROI points the flagged plays may trail before the rule is rolled back
SINCE = "2026-12-15"

DEFAULTS = {
    "ml_longshot": {"effect": "caution", "label": "Moneyline longshot (+250 or longer)",
                    "text": "moneyline longshot: +250 or longer lost about 24% per bet over 4,400 games in five sports, because books charge the most on longshots",
                    "sports": "all"},
    "prime_fav": {"effect": "caution", "label": "Primetime favorite against the spread (NBA, NFL)",
                  "text": "primetime favorite: casual national-TV money is on the favorite, and primetime favorites covered only 45% in the NBA and NFL",
                  "sports": "nba, nfl"},
    "prime_dog": {"effect": "support", "label": "Primetime underdog against the spread (NBA, NFL)",
                  "text": "primetime underdog: the other side of the casual-money tilt, covered 55% in the NBA and NFL (small edge, unproven)",
                  "sports": "nba, nfl"},
    "against_big_move": {"effect": "caution", "label": "Betting against a big line move (NBA, NFL)",
                         "text": "the line moved a lot against this side since the open; betting against a big NBA or NFL move lost about 11% per bet",
                         "sports": "nba, nfl"},
    "hook7_dog": {"effect": "support", "label": "Football underdog at +7.5",
                  "text": "football underdog at +7.5: the half point over a touchdown covered 64% of the time (69 games, small sample)",
                  "sports": "nfl, ncaaf"},
    "pop_dog": {"effect": "support", "label": "Popular team as the underdog (spread)",
                "text": "popular team getting points: these covered 56% over 579 games in four sports (small edge, unproven)",
                "sports": "nba, nfl, ncaab, ncaaf"},
    "bigger_bettors_with": {"effect": "support", "label": "Bigger bettors on this side (money % well above bets %)",
                            "text": "bigger bettors are on this side: its share of the money is 10+ points above its share of the bets",
                            "sports": "all"},
    "bigger_bettors_against": {"effect": "caution", "label": "Bigger bettors on the other side",
                               "text": "bigger bettors are on the other side: this side has far more of the bets than of the money",
                               "sports": "all"},
}
TRIAL_KEYS = tuple(DEFAULTS)


def rule_text(key: str) -> str:
    st = load_rules().get("live", {}).get(key, {})
    return st.get("text") or DEFAULTS[key]["text"]


def _tip(v):
    if isinstance(v, dt.datetime):
        return v.astimezone(dt.timezone.utc).isoformat()
    return v


def evaluate(ctx: dict, live_only: bool = True) -> list[dict]:
    """ctx: sport (lower), market (spread|moneyline|total|puck line), line (number from the bet side's view; negative = favorite),
    price, tip (datetime or ISO), side_name, home, away, toward (home|away|over|under), move (points the line moved TOWARD the
    pick's side since the open; negative = against it) or None, tickets_pct / money_pct (the pick's side) or None.
    Returns [{"key","effect","text"}] for every live rule that applies."""
    sport = str(ctx.get("sport", "")).lower()
    market = "spread" if ctx.get("market") == "puck line" else ctx.get("market")
    line, price = ctx.get("line"), ctx.get("price")
    hit: list[str] = []
    try:
        pr = float(price) if price is not None else None
    except (TypeError, ValueError):
        pr = None
    if market == "moneyline" and pr is not None and pr >= 250:
        hit.append("ml_longshot")
    if market == "spread" and sport != "nhl" and line is not None:
        try:
            ln = float(line)
        except (TypeError, ValueError):
            ln = None
        if ln is not None:
            prime = is_primetime(sport, _tip(ctx.get("tip")))
            if sport in ("nba", "nfl") and prime and ln < 0:
                hit.append("prime_fav")
            if sport in ("nba", "nfl") and prime and ln > 0:
                hit.append("prime_dog")
            mv = ctx.get("move")
            if sport in BIG_MOVE_PTS and mv is not None and mv <= -BIG_MOVE_PTS[sport]:
                hit.append("against_big_move")
            if sport in ("nfl", "ncaaf") and abs(ln - 7.5) < 1e-9:
                hit.append("hook7_dog")
            if sport in ("nba", "nfl", "ncaab", "ncaaf") and ln > 0 and popular_team(sport, ctx.get("side_name", "")):
                other = ctx.get("away") if ctx.get("toward") == "home" else ctx.get("home")
                if not popular_team(sport, other or ""):
                    hit.append("pop_dog")
            tp, mp = ctx.get("tickets_pct"), ctx.get("money_pct")
            if tp is not None and mp is not None and tp > 0 and mp > 0:
                if mp - tp >= BIGGER_BETTORS_GAP:
                    hit.append("bigger_bettors_with")
                elif tp - mp >= BIGGER_BETTORS_GAP:
                    hit.append("bigger_bettors_against")
    return [{"key": k, "effect": DEFAULTS[k]["effect"], "text": rule_text(k)} for k in hit if (not live_only or is_live(k))]


def is_live(key: str) -> bool:
    try:
        from . import trials
        return trials.is_live("mr_" + key)
    except Exception:
        return True


def adjust_units(units, flags):
    """A caution flag halves the bet size (0.25u steps, floor 0.5u). Support flags never change it."""
    if units is None or not any(f.get("effect") == "caution" for f in (flags or [])):
        return units
    return max(0.5, round(float(units) * 0.5 / 0.25) * 0.25)


def flag_text(flags) -> str:
    return "; ".join(("CAUTION: " if f["effect"] == "caution" else "note: ") + f["text"] for f in (flags or []))


def pct(v):
    m = re.search(r"-?\d+(?:\.\d+)?", str(v if v is not None else ""))
    return float(m.group()) if m else None


# ------------------------------------------------------------------------------------------ scoring on graded plays
LINES_DB = ROOT / "history" / "lines.sqlite"
TRACK_DB = ROOT / "history" / "tracking.sqlite"
SCORE_SOURCES = ("daily_pick", "bet_alert", "locksai_flag")


def _parse_ts(s):
    try:
        t = dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        return t if t.tzinfo else t.replace(tzinfo=ZoneInfo("America/Los_Angeles"))
    except (TypeError, ValueError):
        return None


def _teams(game: str) -> tuple[str, str]:
    away, _, home = str(game).replace(" @ ", " at ").partition(" at ")
    return away.strip(), home.strip()


def row_context(row: dict, an_id=None, detected_at=None, con=None) -> dict | None:
    """Context for evaluate() from one graded/tracked play (same fields the live picks use). con = sqlite connection to
    history/lines.sqlite (optional: without it the primetime, move and split rules cannot fire)."""
    away, home = _teams(row.get("game", ""))
    tow, market = row.get("toward"), row.get("market")
    if tow not in ("home", "away") and market != "moneyline":
        return None
    ctx = {"sport": str(row.get("sport", "")).lower(), "market": market, "line": row.get("line"), "price": row.get("price"),
           "toward": tow, "home": home, "away": away, "side_name": home if tow == "home" else away if tow == "away" else "",
           "move": None, "tickets_pct": None, "money_pct": None, "tip": None}
    if con is not None and an_id:
        try:
            when = _parse_ts(detected_at) or _parse_ts(str(row.get("date")) + "T23:59:00")
            cut = when.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if when else "9999"
            q = "select start_utc, open_spread_home, spread_home, spread_tickets_home, spread_money_home from cons where sport=? and an_id=? "
            r = con.execute(q + "and ts<=? order by ts desc limit 1", (ctx["sport"], int(an_id), cut)).fetchone()
            if r is None:
                r = con.execute(q + "order by ts limit 1", (ctx["sport"], int(an_id))).fetchone()
            if r:
                ctx["tip"] = r[0]
                if r[1] is not None and r[2] is not None and tow in ("home", "away"):
                    d = float(r[1]) - float(r[2])                    # >0: the line moved toward the home team
                    ctx["move"] = d if tow == "home" else -d
                if r[3] and r[4] and tow in ("home", "away"):
                    t, m = float(r[3]), float(r[4])
                    ctx["tickets_pct"], ctx["money_pct"] = (t, m) if tow == "home" else (100 - t, 100 - m)
        except Exception:
            pass
    return ctx


def trial_features(rows: list[dict], rec_fn) -> dict:
    """Score every market rule on graded plays (rows from scorecard.load_rows, newest era only). Returns
    {"mr_<key>": {"label", "control": REC, "trial": REC, "n_flagged", "rollback", "why"}}.
      caution rule: control = every play flat; trial = the same plays with the flagged ones trimmed to half size
      support rule: control = plays without the note; trial = plays with it (both flat)
    Rollback (after MIN_PLAYS_ROLLBACK flagged plays): a caution rule whose flagged plays out-earned the rest by
    ROLLBACK_ROI_GAP points, or a support rule whose flagged plays trailed the rest by that much."""
    pre = [r.get("mr_hits") for r in rows]
    hits = pre if all(h is not None for h in pre) else row_hits(rows)
    out = {}

    def roi(rs):
        u = sum(float(x["units"] or 0) for x in rs)
        return 100 * u / len(rs) if rs else None

    for key, meta in DEFAULTS.items():
        flagged = [r for r, h in zip(rows, hits) if key in h]
        rest = [r for r, h in zip(rows, hits) if key not in h]
        if meta["effect"] == "caution":
            trimmed = []
            for r, h in zip(rows, hits):
                base = r["stake"] if r.get("stake") is not None else 1.0
                trimmed.append(dict(r, stake=adjust_units(base, [{"effect": "caution"}]) if key in h else base))
            ctl, trl = rec_fn(rows, False), rec_fn(trimmed, True)
        else:
            ctl, trl = rec_fn(rest, False), rec_fn(flagged, False)
        a, b = roi(flagged), roi(rest)
        rollback, why = False, ""
        if len(flagged) >= MIN_PLAYS_ROLLBACK and a is not None and b is not None:
            if meta["effect"] == "caution" and a > b + ROLLBACK_ROI_GAP:
                rollback, why = True, f"flagged plays returned {a:+.1f}% vs {b:+.1f}% for the rest over {len(flagged)} plays, so trimming them hurt"
            if meta["effect"] == "support" and a < b - ROLLBACK_ROI_GAP:
                rollback, why = True, f"flagged plays returned {a:+.1f}% vs {b:+.1f}% for the rest over {len(flagged)} plays"
        out["mr_" + key] = {"label": meta["label"], "control": ctl, "trial": trl, "n_flagged": len(flagged), "rollback": rollback, "why": why}
    return out


def row_hits(rows: list[dict]) -> list[set]:
    """For each graded play (scorecard.load_rows rows) the set of market-rule keys that apply to it (ignores trial status)."""
    extra = {}
    con = None
    try:
        import sqlite3
        c = sqlite3.connect(TRACK_DB)
        for a, d, g, m, tw, ln in c.execute("select an_id, detected_at, game, market, toward, line from tracked"):
            extra[(g, m, tw, ln)] = (a, d)
        if LINES_DB.exists():
            con = sqlite3.connect(LINES_DB)
    except Exception:
        pass
    out = []
    for r in rows:
        a, d = extra.get((r.get("game"), r.get("market"), r.get("toward"), r.get("line")), (None, None))
        try:
            ctx = row_context(r, a, d, con)
            out.append({f["key"] for f in evaluate(ctx, live_only=False)} if ctx else set())
        except Exception:
            out.append(set())
    return out


def trim_row(r: dict) -> dict:
    """The trial's version of a graded play: a live caution rule halves the stake (floor 0.5u)."""
    hits = r.get("mr_hits") or ()
    if any(DEFAULTS[k]["effect"] == "caution" and is_live(k) for k in hits if k in DEFAULTS):
        base = r["stake"] if r.get("stake") is not None else 1.0
        return dict(r, stake=adjust_units(base, [{"effect": "caution"}]))
    return r


# ------------------------------------------------------------------------------------------------ live picks
def _norm_game(s) -> str:
    return " ".join(str(s).replace(" @ ", " at ").lower().split())


def live_flags(r: dict, moves: list | None = None, public_row: dict | None = None) -> list[dict]:
    """Flags for a best_bets candidate row r (needs matchup, market, side, line_value, price, tip, sport_up or sport)."""
    away, home = _teams(r.get("matchup", ""))
    side = str(r.get("side", "")).strip()
    toward = "home" if side == home else "away" if side == away else None
    sport = str(r.get("sport_up") or r.get("sport") or "").lower()
    market = r.get("market")
    ctx = {"sport": sport, "market": market, "line": r.get("line_value"), "price": r.get("price"), "toward": toward, "home": home,
           "away": away, "side_name": side, "tip": r.get("tip"), "move": None, "tickets_pct": None, "money_pct": None}
    if market in ("spread", "puck line"):
        for m in moves or []:
            if m.get("market") != "spread":
                continue
            num = re.search(r"([+-]?\d+(?:\.\d+)?) ?pts? toward (.+)$", str(m.get("change", "")))
            if num:
                n = abs(float(num.group(1)))
                ctx["move"] = n if num.group(2).strip() == side else -n
                break
        if public_row:
            t, mo = pct(public_row.get("spread_tickets_home")), pct(public_row.get("spread_money_home"))
            if t is not None and mo is not None and toward:
                ctx["tickets_pct"], ctx["money_pct"] = (t, mo) if toward == "home" else (100 - t, 100 - mo)
    try:
        return evaluate(ctx)
    except Exception:
        return []


# ------------------------------------------------------------------------------------------------ results.json blocks
def _s(v) -> str:
    return "" if v is None else str(v)


def study_doc() -> dict:
    return load_rules()


def lessons_for_feed(n: int = 4) -> list[str]:
    try:
        return [str(x) for x in (study_doc().get("lessons") or [])[:n]]
    except Exception:
        return []


def feed_blocks() -> tuple[list, dict] | None:
    """(timing_guide, market_study) for results.json, or None when the study has not been run."""
    d = study_doc()
    if not d.get("timing_guide"):
        return None
    try:
        from . import trials
        state = trials.load_state()
    except Exception:
        state = {}
    guide = [{k: _s(g.get(k)) for k in ("sport", "market", "when", "why", "confidence")} for g in d["timing_guide"]][:24]
    live = []
    for key, meta in DEFAULTS.items():
        st = state.get("mr_" + key, {}).get("status") or "trial"
        ev = d.get("live", {}).get(key, {})
        live.append({"key": key, "label": meta["label"], "effect": "cuts the bet size and warns" if meta["effect"] == "caution" else "adds a note",
                     "status": st, "sports": meta["sports"], "text": ev.get("text") or meta["text"], "evidence": ev.get("evidence", "")})
    tested = []
    def _prio(t):                          # pooled and split rows first, then live trials, timing, clear losers, the rest
        v = str(t.get("verdict"))
        return (0 if ("+" in str(t.get("sport")) or str(t.get("sport")) == "ALL") else 1,
                0 if v.startswith("live trial") else 1 if v.startswith("timing") else 2 if v.startswith("clear") else 3)

    for t in sorted(d.get("tested") or [], key=_prio)[:60]:
        tested.append({"rule": _s(t.get("rule")), "sport": _s(t.get("sport")), "bets": _s(t.get("bets")), "record": _s(t.get("record")),
                       "units": f"{float(t.get('units') or 0):+.1f}", "roi": f"{float(t.get('roi') or 0):+.1f}%",
                       "verdict": _s(t.get("verdict"))})
    acc = [{"sport": a["sport"], "games": _s(a["n"]), "spread_error_open": _s(a["spread_error_open"]), "spread_error_close": _s(a["spread_error_close"]),
            "avg_move_points": _s(a["avg_abs_move_pts"])} for a in d.get("line_accuracy", [])]
    return guide, {"asof": _s(d.get("asof")), "note": _s(d.get("note")), "live_rules": live, "tested": tested, "line_accuracy": acc}
