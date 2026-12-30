"""Odds API lines logged in history/sharp_lines.sqlite (table odds_api) used by picks and price shopping (2026-12-22).

Reads only the saved rows (never calls The Odds API, so no credits are spent). For each sport the newest snapshot is
used when it is no older than MAX_AGE_H hours; otherwise nothing is added and the existing free feeds are used as before.

  enrich_odds_doc(doc)   odds_check.json games:
                         * Pinnacle: adds a Pinnacle reference line (same format as ci/reference_lines.py) when the game
                           has none, so sharp_pinnacle / soft_book_lag / ev_vs_pinnacle can use it. An existing Pinnacle
                           reference is kept, unless it fails the bad-line check against the US books and the Odds API
                           Pinnacle line passes it (then it is replaced).
                         * US books (DraftKings, FanDuel, BetMGM, BetRivers): a book missing from the game's lines is
                           added (via "The Odds API"); a book already listed gets its missing markets filled (e.g. the
                           away spread price or the under price). Existing quotes are never overwritten. A quote far from
                           the consensus (same caps as book_intel.drop_bad_lines) is skipped as a bad line.
                         Games marked "books split" keep their status; best_bets still drops them.
Matching: sport + team names (normalized, accents / "St" / "State" / common short names) + start within 6 hours.
Neutral-site games can list home/away differently, so a reversed match is accepted and its spread / moneylines flipped.
Every failure is soft: missing file, missing table, or bad rows return the document unchanged.
"""
from __future__ import annotations

import copy
import datetime as dt
import difflib
import re
import sqlite3
import unicodedata
from pathlib import Path

from .config import ROOT

SHARP_DB = ROOT / "history" / "sharp_lines.sqlite"
MAX_AGE_H = 12.0
START_WINDOW_H = 6.0
US_BOOKS = {"DraftKings", "FanDuel", "BetMGM", "BetRivers"}
VIA = "The Odds API"
BAD_CAP = {"spread": {"nhl": 1.0, "default": 4.0}, "total": {"nhl": 1.0, "nfl": 6.0, "ncaaf": 8.0, "default": 10.0}}
ALIAS = {"iupui": "iu indianapolis", "ole miss": "mississippi", "uconn": "connecticut", "pitt": "pittsburgh",
         "umass": "massachusetts", "miami fl": "miami", "miami florida": "miami", "southern california": "usc",
         "louisiana lafayette": "louisiana", "nc state": "north carolina state", "liu": "long island",
         "long island university": "long island", "american university": "american", "ut martin": "tenn martin",
         "tennessee martin": "tenn martin", "arkansas little rock": "little rock", "purdue fort wayne": "fort wayne",
         "appalachian state": "app state", "hawai i": "hawaii", "miami oh": "miami ohio"}
DROP = {"university", "the"}


def _norm_uncached(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode().lower()
    s = s.replace("&", " and ").replace("'", "").replace(".", "")
    s = re.sub(r"\((.*?)\)", r" \1 ", s)
    s = " ".join(w for w in re.sub(r"[^a-z0-9 ]", " ", s).split() if w not in DROP)
    s = re.sub(r"\bst\b", "state", s)
    s = re.sub(r"\bcsu\b", "cal state", s)
    s = ALIAS.get(s, s)
    # mascot-free alias on the leading school name
    for k, v in ALIAS.items():
        if s.startswith(k + " "):
            s = v + s[len(k):]
            break
    return ALIAS.get(s, s)


import functools

_norm_cached = functools.lru_cache(maxsize=32768)(_norm_uncached)


def norm(s: str) -> str:
    return _norm_cached(str(s or ""))


@functools.lru_cache(maxsize=131072)
def _sim_cached(a: str, b: str) -> float:
    a, b = norm(a), norm(b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    short, long_ = sorted((a, b), key=len)
    if long_.startswith(short + " ") and len(short) >= 4:
        return 0.95
    ta, tb = set(a.split()), set(b.split())
    jac = len(ta & tb) / len(ta | tb)
    return max(difflib.SequenceMatcher(None, a, b).ratio(), jac)


def sim(a: str, b: str) -> float:
    return _sim_cached(str(a or ""), str(b or ""))


def _ts(s):
    try:
        t = dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)
    except (TypeError, ValueError):
        return None


def load_latest(db: Path | None = None, now: dt.datetime | None = None, max_age_h: float = MAX_AGE_H) -> dict:
    """{sport: {"ts": ts, "events": {event_id: {"home","away","start","books": {book: row}}}}}. {} if unavailable/stale."""
    db = Path(db or SHARP_DB)
    if not db.exists():
        return {}
    now = now or dt.datetime.now(dt.timezone.utc)
    out: dict = {}
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            sports = [r[0] for r in con.execute("SELECT DISTINCT sport FROM odds_api")]
        except sqlite3.Error:
            con.close()
            return {}
        for sp in sports:
            ts = con.execute("SELECT MAX(ts) FROM odds_api WHERE sport=?", (sp,)).fetchone()[0]
            t = _ts(ts)
            if t is None or (now - t).total_seconds() / 3600 > max_age_h:
                continue
            events: dict = {}
            snap_newer = True
            for r in con.execute("SELECT * FROM odds_api WHERE sport=? AND ts=?", (sp, ts)):
                e = events.setdefault(r["event_id"], {"home": r["home"], "away": r["away"], "start": r["start"],
                                                      "books": {}})
                e["books"][r["book"]] = dict(r)
            out[str(sp).lower()] = {"ts": ts, "t": t, "events": events}
        con.close()
    except sqlite3.Error:
        return {}
    return out


def match(latest: dict, sport: str, away: str, home: str, tip) -> tuple:
    """(event, swapped) or (None, False). swapped = Odds API home is the feed's away team."""
    sp = latest.get(str(sport).lower())
    if not sp:
        return None, False
    tip_t = _ts(tip)
    best = None
    for e in sp["events"].values():
        st = _ts(e["start"])
        if tip_t is not None and st is not None and abs((st - tip_t).total_seconds()) > START_WINDOW_H * 3600:
            continue
        s_same = sim(e["home"], home) + sim(e["away"], away)
        s_swap = sim(e["home"], away) + sim(e["away"], home)
        s, sw = (s_same, False) if s_same >= s_swap else (s_swap, True)
        if best is None or s > best[0]:
            best = (s, e, sw)
    if best and best[0] >= 1.7 and min(best[0] - 0.0, 2.0) > 0:
        return best[1], best[2]
    return None, False


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _flip(v):
    x = _f(v)
    return None if x is None else -x


def oriented(row: dict, swapped: bool) -> dict:
    """Row in the feed's home/away orientation."""
    q = dict(row)
    if swapped:
        q["spread_home"] = _flip(row.get("spread_home"))
        q["spread_odds"], q["spread_other_odds"] = row.get("spread_other_odds"), row.get("spread_odds")
        q["ml_home"], q["ml_away"] = row.get("ml_away"), row.get("ml_home")
    return q


def _s(v) -> str:
    return "" if v is None else str(v)


def _num_tail(text):
    m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*$", str(text or ""))
    return float(m.group(1)) if m else None


def _consensus(g: dict, home: str, away: str) -> tuple:
    from .market_join import _spread_for_home
    cs = _spread_for_home(g.get("consensus_spread", ""), home, away)
    return cs, _f(g.get("consensus_total"))


def _bad(sport: str, q: dict, cs, ct) -> bool:
    sp = str(sport).lower()
    sh = _f(q.get("spread_home"))
    if sh is not None and cs is not None and abs(sh - cs) > BAD_CAP["spread"].get(sp, BAD_CAP["spread"]["default"]):
        return True
    tt = _f(q.get("total"))
    if tt is not None and ct is not None and abs(tt - ct) > BAD_CAP["total"].get(sp, BAD_CAP["total"]["default"]):
        return True
    return False


def _pin_ref_bad(sport: str, ref: dict, home: str, away: str, cs, ct) -> bool:
    from .market_join import _spread_for_home
    sh = _spread_for_home(ref.get("spread", ""), home, away) if ref.get("spread") else None
    return _bad(sport, {"spread_home": sh, "total": _num_tail(ref.get("total"))}, cs, ct)


PRIMARY_MAX_LAG_MIN = 45   # Odds API snapshot older than the free quote by more than this = stale, keep the free quote


def _odds_api_primary_ok(sport: str, latest: dict, doc_t, now) -> bool:
    """True when the Odds API snapshot for this sport is not much older than the free Pinnacle quote in odds_check."""
    snap_t = (latest.get(sport) or {}).get("t")
    if snap_t is None:
        return False
    ref_t = doc_t or now or dt.datetime.now(dt.timezone.utc)
    if snap_t < ref_t - dt.timedelta(minutes=PRIMARY_MAX_LAG_MIN):
        return False
    # Also require the Odds API snapshot itself to be recent (within about an hour of now), so an old Odds API
    # quote can never override a fresh free-feed line just because odds_check carries an old updated_at.
    now_t = now or dt.datetime.now(dt.timezone.utc)
    return (now_t - snap_t) <= dt.timedelta(minutes=60)


def pinnacle_reference(q: dict, home_name: str) -> dict:
    sh = _f(q.get("spread_home"))
    return {"book": "Pinnacle", "via": "The Odds API (Pinnacle, reference only)",
            "spread": "" if sh is None else f"{home_name} {sh:+g}",
            "spread_odds": _s(q.get("spread_odds")), "spread_other_odds": _s(q.get("spread_other_odds")),
            "total": "" if _f(q.get("total")) is None else f"{_f(q.get('total')):g}",
            "over_odds": _s(q.get("over_odds")), "under_odds": _s(q.get("under_odds")),
            "moneyline_home": _s(q.get("ml_home")), "moneyline_away": _s(q.get("ml_away"))}


def _us_line(book: str, q: dict, home_name: str) -> dict:
    sh = _f(q.get("spread_home"))
    return {"book": book, "via": VIA, "spread": "" if sh is None else f"{home_name} {sh:+g}",
            "spread_odds": _s(q.get("spread_odds")), "spread_other_odds": _s(q.get("spread_other_odds")),
            "total": "" if _f(q.get("total")) is None else f"{_f(q.get('total')):g}",
            "over_odds": _s(q.get("over_odds")), "under_odds": _s(q.get("under_odds")),
            "moneyline_home": _s(q.get("ml_home")), "moneyline_away": _s(q.get("ml_away"))}


FILL = ("spread_other_odds", "under_odds", "moneyline_home", "moneyline_away", "spread_odds", "over_odds")


def enrich_odds_doc(doc: dict, db: Path | None = None, now: dt.datetime | None = None) -> dict:
    """Returns a summary; mutates doc in place. Never raises."""
    stats = {"games": 0, "matched": 0, "pinnacle_added": 0, "pinnacle_replaced": 0, "pinnacle_available": 0,
             "us_books_added": 0, "us_prices_filled": 0, "bad_skipped": 0, "snapshots": {}}
    try:
        latest = load_latest(db, now)
        if not latest or not isinstance(doc, dict):
            return stats
        stats["snapshots"] = {k: v["ts"] for k, v in latest.items()}
        doc_t = _ts(doc.get("updated_at"))
        for g in doc.get("games", []) or []:
            stats["games"] += 1
            sport = str(g.get("sport", "")).lower()
            away, _, home = str(g.get("game", "")).replace(" @ ", " at ").partition(" at ")
            if not home:
                continue
            ev, sw = match(latest, sport, away.strip(), home.strip(), g.get("tip_time"))
            if not ev:
                continue
            stats["matched"] += 1
            g["odds_api_matched"] = True
            cs, ct = _consensus(g, home.strip(), away.strip())
            books = {b: oriented(r, sw) for b, r in ev["books"].items()}
            # ---- Pinnacle reference
            pin = books.get("Pinnacle")
            if pin:
                refs = list(g.get("reference_lines") or [])
                cur = next((x for x in refs if x.get("book") == "Pinnacle"), None)
                if _bad(sport, pin, cs, ct):
                    stats["bad_skipped"] += 1
                else:
                    stats["pinnacle_available"] += 1
                    new = pinnacle_reference(pin, home.strip())
                    if cur is None:
                        refs.append(new)
                        g["reference_lines"] = refs
                        stats["pinnacle_added"] += 1
                    elif _pin_ref_bad(sport, cur, home.strip(), away.strip(), cs, ct):
                        refs[refs.index(cur)] = new
                        g["reference_lines"] = refs
                        stats["pinnacle_replaced"] += 1
                    elif _odds_api_primary_ok(sport, latest, doc_t, now):
                        # 2026-12-29: The Odds API is the primary Pinnacle source, the free public feed the backup.
                        # Use the Odds API quote unless it is much older than the free quote fetched in this run.
                        if cur.get("via") != new["via"]:
                            refs[refs.index(cur)] = new
                            g["reference_lines"] = refs
                            stats["pinnacle_primary_replaced"] = stats.get("pinnacle_primary_replaced", 0) + 1
                            g["pinnacle_no_vig_home"] = ""
                    else:
                        stats["pinnacle_kept_fresher_free"] = stats.get("pinnacle_kept_fresher_free", 0) + 1
                    if not g.get("pinnacle_no_vig_home"):
                        from .pick_signals import _am, _nv
                        p = next((x for x in g.get("reference_lines") or [] if x.get("book") == "Pinnacle"), None)
                        nv = _nv(_am(p.get("moneyline_home")), _am(p.get("moneyline_away"))) if p else None
                        if nv is not None:
                            g["pinnacle_no_vig_home"] = f"{100 * nv:.0f}%"
            # ---- US books for price shopping (only when the Odds API snapshot is at least as new as odds_check,
            # so an older snapshot can never bring back a line the books have since moved off)
            snap_t = (latest.get(sport) or {}).get("t")
            if doc_t is not None and snap_t is not None and snap_t < doc_t - dt.timedelta(minutes=15):
                stats["us_skipped_older_snapshot"] = stats.get("us_skipped_older_snapshot", 0) + 1
                continue
            lines = g.setdefault("lines", [])
            for b in sorted(US_BOOKS):
                q = books.get(b)
                if not q:
                    continue
                if _bad(sport, q, cs, ct):
                    stats["bad_skipped"] += 1
                    continue
                new = _us_line(b, q, home.strip())
                ex = next((l for l in lines if str(l.get("book", "")).lower() == b.lower()), None)
                if ex is None:
                    lines.append(new)
                    stats["us_books_added"] += 1
                    continue
                # fill only missing markets; spread prices only when the listed spread is the same number
                from .market_join import _spread_for_home
                ex_sh = _spread_for_home(ex.get("spread", ""), home.strip(), away.strip()) if ex.get("spread") else None
                same_spread = ex_sh is not None and _f(q.get("spread_home")) is not None \
                    and abs(ex_sh - _f(q.get("spread_home"))) < 1e-9
                ex_tot = _f(ex.get("total"))
                same_total = ex_tot is not None and _f(q.get("total")) is not None and abs(ex_tot - _f(q.get("total"))) < 1e-9
                for k in FILL:
                    if ex.get(k) not in (None, ""):
                        continue
                    if k in ("spread_odds", "spread_other_odds") and not same_spread:
                        continue
                    if k in ("over_odds", "under_odds") and not same_total:
                        continue
                    if new.get(k) not in (None, ""):
                        ex[k] = new[k]
                        stats["us_prices_filled"] += 1
    except Exception as e:  # never break a feed on enrichment
        stats["error"] = type(e).__name__
    return stats


def enrich_copy(doc: dict, db: Path | None = None, now: dt.datetime | None = None) -> tuple:
    d = copy.deepcopy(doc) if isinstance(doc, dict) else doc
    return d, enrich_odds_doc(d, db, now)
