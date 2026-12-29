"""Multi-book odds from Action Network's public scoreboard JSON (no login, no key).

Books requested: Consensus (15), Open (30), DraftKings (68), FanDuel (69), BetRivers (71), BetMGM (75),
bet365 (79), Caesars (123), Unibet (247). For past dates the prices shown are the final (closing) prices.

How the market is summarised (documented in README "Conflict resolution"):
  * line   = the most common home spread / total across the real books (ties -> the one closest to the median)
  * fair p = median across books of each book's no-vig probability *at that line*
  * best   = the best price available for each side at that line, and which book offers it
  * open   = the line from the 'Open' feed (book 30)
"""
from __future__ import annotations

import datetime as dt
import difflib
import json
import logging
import re
import statistics
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .fetch import get_json
from .odds import american_to_decimal, decimal_to_american, no_vig, overround

log = logging.getLogger("actionnetwork")
BOOKS = {15: "Consensus", 30: "Open", 68: "DraftKings", 69: "FanDuel", 71: "BetRivers", 75: "BetMGM",
         79: "bet365", 123: "Caesars", 2988: "Fanatics", 1903: "Bally Bet", 2724: "Hard Rock"}
RETIRED_BOOKS = {247: "Unibet"}   # Unibet exited the US market (June 2024); kept here only for historical lookups
REAL_BOOKS = [68, 69, 71, 75, 79, 123, 2988, 1903, 2724]   # Fanatics, Bally Bet, Hard Rock added 2026-12-15; Unibet removed 2026-12-29
AN_LEAGUE = {"nba": "nba", "nhl": "nhl", "ncaab": "ncaab", "nfl": "nfl", "ncaaf": "ncaaf"}
URL = "https://api.actionnetwork.com/web/v2/scoreboard/{lg}?bookIds={books}&date={d}&periods=event{extra}"
# Football: the scoreboard ignores `date` (it returns the current week); history needs season + week.
WEEK_URL = "https://api.actionnetwork.com/web/v2/scoreboard/{lg}?bookIds={books}&season={y}&week={w}&periods=event{extra}"
FOOTBALL_WEEKS = {"nfl": [("reg", w) for w in range(1, 19)] + [("post", w) for w in range(1, 5)],
                  "ncaaf": [("reg", w) for w in range(1, 17)] + [("post", 1)]}
DIVISION = {"ncaab": "&division=D1", "ncaaf": "&division=FBS"}


def _fetch_week(sport: str, year: int, stype: str, week: int):
    """One football week. Cached forever once every game in it is final; otherwise refreshed after 10 minutes."""
    extra = DIVISION.get(sport, "") + ("&seasonType=post" if stype == "post" else "")
    url = WEEK_URL.format(lg=AN_LEAGUE[sport], books=",".join(map(str, BOOKS)), y=year, w=week, extra=extra)
    src = f"Action Network {sport} odds"
    j = get_json(url, f"an_{sport}", max_age_s=None, source=src)
    gs = (j or {}).get("games", [])
    if j is None or any(str(g.get("status")).lower() not in ("complete", "closed", "final", "cancelled", "postponed")
                        for g in gs):
        j = get_json(url, f"an_{sport}", max_age_s=600, source=src)
    return j


def _fetch_day(sport: str, d: dt.date, today: dt.date):
    extra = DIVISION.get(sport, "")
    url = URL.format(lg=AN_LEAGUE[sport], books=",".join(map(str, BOOKS)), d=f"{d:%Y%m%d}", extra=extra)
    age = None if d < today - dt.timedelta(days=1) else 600
    return get_json(url, f"an_{sport}", max_age_s=age, source=f"Action Network {sport} odds")


def _book_lines(ev: dict, home_id: int) -> dict:
    """One book's event markets -> flat dict (home perspective)."""
    out = {}
    for o in ev.get("spread", []):
        if o.get("is_live"):
            continue
        if o.get("team_id") == home_id or o.get("side") == "home":
            out["spread_home"], out["spread_odds_home"] = o.get("value"), o.get("odds")
        else:
            out["spread_odds_away"] = o.get("odds")
    for o in ev.get("moneyline", []):
        if o.get("is_live"):
            continue
        if o.get("team_id") == home_id or o.get("side") == "home":
            out["ml_home"] = o.get("odds")
        else:
            out["ml_away"] = o.get("odds")
    t, oo, uo = _pick_main_total(ev)
    if t is not None:
        out["total"], out["over_odds"] = t, oo
    if uo is not None:
        out["under_odds"] = uo
    return out


# Full-game plausibility ranges for one book's total (points / goals). A book's "event" market on Action Network is
# sometimes a partial-game line: BetMGM NBA has shown totals of 8.5-33.5 and spreads like -1.5 (+290) while every other
# book had 217.5 and +5.5. Such values are dropped (blank), never shown as a book's line.
FULL_GAME_TOTAL = {"nba": (150.0, 320.0), "ncaab": (90.0, 230.0), "wnba": (110.0, 230.0), "nhl": (3.0, 12.0),
                   "nfl": (20.0, 80.0), "ncaaf": (20.0, 110.0)}
# A book's home spread further than this from the median of the other books is not a full-game main line.
SPREAD_MAX_DEV = {"nba": 6.0, "ncaab": 10.0, "wnba": 6.0, "nhl": 2.0, "nfl": 5.0, "ncaaf": 10.0}


def _f(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f else None


def _sport_of(g: dict) -> str:
    return str((g.get("league") or {}).get("name") or g.get("league_name") or "").lower()


def _pick_main_total(ev: dict) -> tuple:
    """(total, over_odds, under_odds) for the main line: an over/under pair listed at the same number (Action Network
    can list alternate totals too; the last outcome is not always the main one). Falls back to the last over."""
    overs = [o for o in ev.get("total", []) or [] if o.get("side") == "over" and not o.get("is_live")]
    unders = [o for o in ev.get("total", []) or [] if o.get("side") == "under" and not o.get("is_live")]
    if not overs:
        return None, None, (unders[-1].get("odds") if unders else None)
    uv = {_f(o.get("value")) for o in unders}
    paired = [o for o in overs if _f(o.get("value")) in uv]
    main = (paired or overs)[-1]
    under = next((o for o in reversed(unders) if _f(o.get("value")) == _f(main.get("value"))), None)
    return main.get("value"), main.get("odds"), (under.get("odds") if under else None)


ML_GUARD_GAP = 0.05          # a book's no-vig home probability must differ from the other books' median by more than this
ML_GUARD_MIN_OTHERS = 2      # ... and at least this many other books must quote a valid moneyline
ML_GUARD_LOGFILE = Path(__file__).resolve().parent.parent / "history" / "ml_guard_log.jsonl"
REVERSED_ML_LOG: list[dict] = []   # this process's blanked moneylines (also appended to history/ml_guard_log.jsonl)


_SEEN_GUARD: set = set()


def _new_guard_entry(e: dict) -> bool:
    """True once per (sport, game, book, prices) ever, so repeated season re-reads do not flood the log."""
    if not _SEEN_GUARD and ML_GUARD_LOGFILE is not None and ML_GUARD_LOGFILE.exists():
        try:       # skip anything already in the log file from earlier runs
            for line in ML_GUARD_LOGFILE.read_text().splitlines():
                o = json.loads(line)
                _SEEN_GUARD.add((o["sport"], o["game"], o["book_id"], o["ml_home"], o["ml_away"]))
        except Exception:
            pass
    k = (e["sport"], e["game"], e["book_id"], e["ml_home"], e["ml_away"])
    if k in _SEEN_GUARD:
        return False
    _SEEN_GUARD.add(k)
    return True


def _bid(b):
    try:
        return int(b)
    except (TypeError, ValueError):
        return None


def _ml_home_prob(l: dict):
    h, a = _f(l.get("ml_home")), _f(l.get("ml_away"))
    if h is None or a is None or abs(h) < 100 or abs(a) < 100:
        return None
    return no_vig(h, a)[0]


def drop_reversed_moneylines(books: dict, sport: str = "", label: str = "", record: bool = True,
                             only_real: bool = True) -> int:
    """Blank a book's moneyline pair (ml_home, ml_away) when Action Network swapped its sides: the book's ML favorite is
    the opposite of the median of the other books (>= ML_GUARD_MIN_OTHERS of them, no-vig gap > ML_GUARD_GAP) and, when
    the book has a non-pick'em spread, also the opposite of its own spread favorite. Spread and total are left alone.
    books: {book_id: lines} for one game, home perspective. Returns the number of books blanked.
    Called only for current games: source_merge._an_day (odds_check, bet_alerts), markets.game_snapshot (monitor snapshots)
    and linehistory.previous_books. fetch_lines (model history, past seasons) is left unchanged on purpose."""
    # only real sportsbooks vote and are judged; Consensus (15) repeats them and Open (30) is an older, different line
    probs = {b: _ml_home_prob(l) for b, l in books.items() if not only_real or _bid(b) in REAL_BOOKS}
    n = 0
    for b, p in probs.items():
        if p is None:
            continue
        others = [v for ob, v in probs.items() if ob != b and v is not None]
        if len(others) < ML_GUARD_MIN_OTHERS:
            continue
        med = statistics.median(others)
        if not ((p - 0.5) * (med - 0.5) < 0 and abs(p - med) > ML_GUARD_GAP):
            continue
        sp = _f(books[b].get("spread_home"))
        if sp is not None and sp != 0 and (sp < 0) == (p > 0.5):
            continue        # the book's own spread backs its moneyline favorite: not a plain side swap, leave it
        l = books[b]
        entry = {"ts": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "sport": str(sport or ""),
                 "game": label, "book": l.get("book") or BOOKS.get(b, b), "book_id": b, "ml_home": l.get("ml_home"),
                 "ml_away": l.get("ml_away"), "others_p_home": round(med, 3), "book_p_home": round(p, 3)}
        l["ml_home"] = l["ml_away"] = None
        n += 1
        if record and _new_guard_entry(entry):
            log.warning("reversed moneyline blanked: %s %s %s", sport, label, entry)
            REVERSED_ML_LOG.append(entry)
            try:
                if ML_GUARD_LOGFILE is not None and ML_GUARD_LOGFILE.parent.is_dir():
                    with ML_GUARD_LOGFILE.open("a") as fh:
                        fh.write(json.dumps(entry) + "\n")
            except Exception:
                pass
    return n


def drop_partial_game_lines(books: dict, sport: str) -> int:
    """Blank a book's spread / total when it is not a full-game main line (see FULL_GAME_TOTAL). books: {book_id: lines}
    for one game, home perspective. Returns the number of fields blanked."""
    sport = str(sport or "").lower()
    rng = FULL_GAME_TOTAL.get(sport)
    n = 0
    totals = {b: _f(l.get("total")) for b, l in books.items() if _f(l.get("total")) is not None}
    for b, t in totals.items():
        others = [v for ob, v in totals.items() if ob != b]
        bad = bool(rng) and not (rng[0] <= t <= rng[1])
        if not bad and len(others) >= 2:
            med = statistics.median(others)
            bad = med > 0 and (t < 0.6 * med or t > 1.5 * med)
        if bad:
            l = books[b]
            l["total"] = l["over_odds"] = l["under_odds"] = None
            n += 1
    dev = SPREAD_MAX_DEV.get(sport)
    spreads = {b: _f(l.get("spread_home")) for b, l in books.items() if _f(l.get("spread_home")) is not None}
    if dev:
        for b, s in spreads.items():
            others = [v for ob, v in spreads.items() if ob != b]
            if len(others) < 2:
                continue
            med = statistics.median(canonicalize_spreads(others))
            best = min(abs(s - med), abs(-s - med))   # books can list the other side of the same line
            if best > dev:
                l = books[b]
                l["spread_home"] = l["spread_odds_home"] = l["spread_odds_away"] = None
                n += 1
    return n     # the reversed-moneyline guard is NOT applied here: fetch_lines also re-reads past seasons for the model


def fetch_lines(sport: str, start: str, end: str, today: dt.date, workers: int = 4) -> pd.DataFrame:
    """Long table: one row per (AN game, book)."""
    d0, d1 = dt.date.fromisoformat(start), min(dt.date.fromisoformat(end), today + dt.timedelta(days=1))
    if d0 > d1:
        return pd.DataFrame()
    if sport in FOOTBALL_WEEKS:
        wk = FOOTBALL_WEEKS[sport]
        with ThreadPoolExecutor(workers) as ex:
            payloads = list(ex.map(lambda sw: _fetch_week(sport, d0.year, *sw), wk))
    else:
        days = [d0 + dt.timedelta(days=i) for i in range((d1 - d0).days + 1)]
        with ThreadPoolExecutor(workers) as ex:
            payloads = list(ex.map(lambda d: _fetch_day(sport, d, today), days))
    rows = []
    for p in payloads:
        for g in (p or {}).get("games", []):
            teams = {t["id"]: t for t in g.get("teams", [])}
            h, a = teams.get(g.get("home_team_id")), teams.get(g.get("away_team_id"))
            if not h or not a:
                continue
            base = {"an_id": g["id"], "an_start": g["start_time"], "an_status": g.get("status"),
                    "an_home": h["full_name"], "an_away": a["full_name"]}
            books = {}
            for bk, m in (g.get("markets") or {}).items():
                bl = _book_lines(m.get("event", {}), g["home_team_id"])
                if bl:
                    books[int(bk)] = bl
            drop_partial_game_lines(books, sport)
            for bk, bl in books.items():
                if any(v is not None for v in bl.values()):
                    rows.append({**base, "book_id": bk, "book": BOOKS.get(bk, bk), **bl})
    df = pd.DataFrame(rows)
    if not df.empty:   # football weeks overlap (and the live call repeats a week): one row per game and book
        df = df.drop_duplicates(["an_id", "book_id"], keep="last").reset_index(drop=True)
    return df


def _n(s: str) -> str:
    s = s.lower().replace("&", "and").replace("'", "").replace(".", "")
    s = re.sub(r"\bstate\b", "st", s)
    s = re.sub(r"\bsaint\b", "st", s)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


@lru_cache(maxsize=None)
def _ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def match_games(espn: pd.DataFrame, an: pd.DataFrame) -> pd.DataFrame:
    """Map ESPN game_id -> AN game id using start time (+-4h) and team-name similarity (either orientation).
    Same result as the original row-by-row version (same candidate order, strict '>' tie-break), but the +-4h window is
    found with a binary search on the sorted start times and name ratios are cached: a full season used to take minutes."""
    if an.empty or espn.empty:
        return pd.DataFrame(columns=["game_id", "an_id", "an_swapped", "match_score"])
    ag = an.drop_duplicates("an_id")[["an_id", "an_start", "an_home", "an_away"]].copy()
    ag["t"] = pd.to_datetime(ag.an_start, utc=True)
    ag["nh"], ag["na"] = ag.an_home.map(_n), ag.an_away.map(_n)
    ag = ag.sort_values("t")
    a_t = ag.t.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy().astype("datetime64[ns]")
    a_id, a_nh, a_na = ag.an_id.tolist(), ag.nh.tolist(), ag.na.tolist()
    out = []
    et = pd.to_datetime(espn.start_utc, utc=True)
    e_t = et.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy().astype("datetime64[ns]")
    four = np.timedelta64(4, "h")
    los = np.searchsorted(a_t, e_t - four, side="left")
    his = np.searchsorted(a_t, e_t + four, side="right")
    for gid, hn, an_, lo, hi in zip(espn.game_id, espn.home_name.map(_n), espn.away_name.map(_n), los, his):
        best, bs, sw = None, 0.0, False
        for k in range(lo, hi):
            s1 = _ratio(hn, a_nh[k]) + _ratio(an_, a_na[k])
            s2 = _ratio(hn, a_na[k]) + _ratio(an_, a_nh[k])
            if max(s1, s2) > bs:
                best, bs, sw = a_id[k], max(s1, s2), s2 > s1
        if best is not None and bs >= 1.5:
            out.append({"game_id": gid, "an_id": best, "an_swapped": sw, "match_score": round(bs, 3)})
    m = pd.DataFrame(out)
    if not m.empty:  # one AN game -> at most one ESPN game (keep the best score)
        m = m.sort_values("match_score", ascending=False).drop_duplicates("an_id")
    return m


def _median_price(vals) -> float:
    """Median of American prices taken in decimal space (American odds are not linear around +/-100)."""
    return round(decimal_to_american(statistics.median([american_to_decimal(v) for v in vals])), 1)


def is_side_flip(a, b) -> bool:
    """True when two home-view spreads are the same number with opposite signs (two sides of one line)."""
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return False
    if a != a or b != b:  # NaN
        return False
    return abs(abs(a) - abs(b)) < 1e-9 and abs(a - b) > 1e-9


def canonicalize_spreads(vals: list) -> list:
    """Map opposite-side listings of the same absolute number to the majority sign.

    Books often list both sides of one puck/point line as the same team's number (home -1.5 and
    home +1.5). Those are not two different lines. Ties prefer the negative (home-favorite) side.
    Values that are None/NaN are left unchanged. Groups are formed by absolute value.
    """
    out = list(vals)
    groups = {}
    for i, v in enumerate(vals):
        if v is None:
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if pd.isna(f):
            continue
        groups.setdefault(round(abs(f), 2), []).append((i, f))
    for abs_v, items in groups.items():
        if abs_v == 0 or len(items) < 2:
            continue
        pos = sum(1 for _, v in items if v > 0)
        neg = sum(1 for _, v in items if v < 0)
        if pos == 0 or neg == 0:
            continue
        canon = abs_v if pos > neg else -abs_v
        for i, _ in items:
            out[i] = canon
    return out


def mode_spread(vals: list) -> float | None:
    """Most common home spread after collapsing opposite-side listings of the same number."""
    return _mode_line(canonicalize_spreads(vals))


def spread_range(vals: list) -> float:
    """max-min of canonicalized home spreads (0 when books only disagree on which side is listed)."""
    nums = [float(v) for v in canonicalize_spreads(vals)
            if v is not None and not (isinstance(v, float) and pd.isna(v))]
    # also drop leftover non-numerics
    clean = []
    for v in nums:
        try:
            if v == v:
                clean.append(v)
        except Exception:
            pass
    return float(max(clean) - min(clean)) if clean else 0.0


def _mode_line(vals: list[float]) -> float | None:
    vals = [v for v in vals if v is not None and not pd.isna(v)]
    if not vals:
        return None
    counts = pd.Series(vals).value_counts()
    top = counts[counts == counts.max()].index
    med = statistics.median(vals)
    return float(min(top, key=lambda v: abs(v - med)))


def _sane_quotes(a, b, max_dev: float = 0.035) -> list[bool]:
    """Which books' two-sided quotes are usable for 'best price'.

    A book is kept when its own hold is plausible (0-12%) and its no-vig probability is within `max_dev` of the
    median across books. This drops stale, alternate-line or mis-keyed quotes (e.g. an over 6.5 at +650 while
    every other book is near -105) that would otherwise create fake 'best price' EV."""
    a, b = [float(x) for x in a], [float(x) for x in b]
    nv = [no_vig(x, y)[0] for x, y in zip(a, b)]
    med = statistics.median(nv)
    keep = []
    for x, y, p in zip(a, b, nv):
        hold = overround(x, y)
        keep.append(0.0 <= hold <= 0.12 and abs(p - med) <= max_dev)
    return keep


def _pick_best(df: pd.DataFrame, col_a: str, col_b: str):
    """Rows of df whose quotes pass _sane_quotes (falls back to all rows if none do)."""
    keep = _sane_quotes(df[col_a], df[col_b])
    ok = df[keep]
    return ok if len(ok) else df


SUMMARISE_VERSION = 1   # bump when _summarise_game changes: it is part of the per-game cache key


def _summarise_game(gid, g: pd.DataFrame) -> dict:
    """One ESPN game's market summary from its Action Network book rows (see summarise)."""
    real = g[g.book_id.isin(REAL_BOOKS)]
    r = {"game_id": gid, "an_books": int(real.book_id.nunique())}
    op = g[g.book_id == 30]
    if len(op):
        r["an_open_spread_home"] = op.spread_home.iloc[0]
        r["an_open_total"] = op.total.iloc[0]
    # spreads (collapse opposite-side listings of the same number before consensus/range)
    line = mode_spread(list(real.spread_home))
    if line is not None:
        at = real[(real.spread_home == line)].dropna(subset=["spread_odds_home", "spread_odds_away"])
        r["an_spread_home"], r["an_spread_range"] = line, spread_range(list(real.spread_home))
        if len(at):
            nv = [no_vig(h, a)[0] for h, a in zip(at.spread_odds_home, at.spread_odds_away)]
            r["an_spread_p_home"] = float(statistics.median(nv))
            ok = _pick_best(at, "spread_odds_home", "spread_odds_away")
            ih, ia = ok.spread_odds_home.astype(float).idxmax(), ok.spread_odds_away.astype(float).idxmax()
            r["best_spread_home_odds"], r["best_spread_home_book"] = at.loc[ih, "spread_odds_home"], at.loc[ih, "book"]
            r["best_spread_away_odds"], r["best_spread_away_book"] = at.loc[ia, "spread_odds_away"], at.loc[ia, "book"]
            r["an_spread_odds_home"] = _median_price(at.spread_odds_home)
            r["an_spread_odds_away"] = _median_price(at.spread_odds_away)
    # moneylines
    ml = real.dropna(subset=["ml_home", "ml_away"])
    ml = ml[(ml.ml_home.abs() >= 100) & (ml.ml_away.abs() >= 100)]
    if len(ml):
        nv = [no_vig(h, a)[0] for h, a in zip(ml.ml_home, ml.ml_away)]
        r["an_ml_p_home"] = float(statistics.median(nv))
        ok = _pick_best(ml, "ml_home", "ml_away")
        ih, ia = ok.ml_home.astype(float).idxmax(), ok.ml_away.astype(float).idxmax()
        r["best_ml_home_odds"], r["best_ml_home_book"] = ml.loc[ih, "ml_home"], ml.loc[ih, "book"]
        r["best_ml_away_odds"], r["best_ml_away_book"] = ml.loc[ia, "ml_away"], ml.loc[ia, "book"]
        r["an_ml_home"], r["an_ml_away"] = _median_price(ml.ml_home), _median_price(ml.ml_away)
    # totals
    tl = _mode_line(list(real.total))
    if tl is not None:
        at = real[real.total == tl].dropna(subset=["over_odds", "under_odds"])
        r["an_total"], r["an_total_range"] = tl, float(real.total.max() - real.total.min())
        if len(at):
            nv = [no_vig(o, u)[0] for o, u in zip(at.over_odds, at.under_odds)]
            r["an_over_p"] = float(statistics.median(nv))
            ok = _pick_best(at, "over_odds", "under_odds")
            io, iu = ok.over_odds.astype(float).idxmax(), ok.under_odds.astype(float).idxmax()
            r["best_over_odds"], r["best_over_book"] = at.loc[io, "over_odds"], at.loc[io, "book"]
            r["best_under_odds"], r["best_under_book"] = at.loc[iu, "under_odds"], at.loc[iu, "book"]
            r["an_over_odds"], r["an_under_odds"] = _median_price(at.over_odds), _median_price(at.under_odds)
    dk = g[g.book_id == 68]
    if len(dk):
        r["an_dk_spread_home"] = dk.spread_home.iloc[0]
        r["an_dk_total"] = dk.total.iloc[0]
    return r


def _summary_cache_path():
    from .config import CACHE
    return CACHE / f"summarise_v{SUMMARISE_VERSION}.pkl"


def summarise(an: pd.DataFrame, matches: pd.DataFrame, use_cache: bool = True) -> pd.DataFrame:
    """Per ESPN game: consensus line, median no-vig probs, best prices, book count, open line, spread range.
    Each game's summary depends only on that game's rows, so it is cached on disk under a hash of those rows (the same
    rows always give the same summary): a full-season re-read only recomputes games whose lines changed."""
    if an.empty or matches.empty:
        return pd.DataFrame()
    an = an.merge(matches, on="an_id")
    # flip to ESPN orientation where AN lists home/away the other way (neutral sites)
    sw = an.an_swapped
    for a_, b_ in (("spread_odds_home", "spread_odds_away"), ("ml_home", "ml_away")):
        an.loc[sw, [a_, b_]] = an.loc[sw, [b_, a_]].values
    an.loc[sw, "spread_home"] = -an.loc[sw, "spread_home"]
    keys, cache, path, dirty = {}, {}, None, False
    if use_cache:
        try:
            import pickle
            hh = pd.util.hash_pandas_object(an.reset_index(drop=True), index=False)
            keys = hh.groupby(an.game_id.to_numpy()).agg(lambda x: tuple(int(v) for v in x)).to_dict()
            path = _summary_cache_path()
            if path.exists():
                cache = pickle.loads(path.read_bytes())
        except Exception:
            keys, cache = {}, {}
    rows = []
    for gid, g in an.groupby("game_id"):
        k = (gid, keys[gid]) if gid in keys else None
        if k is not None and k in cache:
            rows.append(dict(cache[k]))
            continue
        r = _summarise_game(gid, g)
        if k is not None:
            cache[k] = dict(r)
            dirty = True
        rows.append(r)
    if dirty and path is not None:
        try:
            import os
            import pickle
            if len(cache) > 80000:       # keep the file bounded: drop the oldest entries
                cache = dict(list(cache.items())[-60000:])
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_bytes(pickle.dumps(cache, protocol=4))
            os.replace(tmp, path)
        except Exception:
            pass
    return pd.DataFrame(rows)


# One load per daily run, shared by the daily run and its child processes.
from .run_cache import shared as _shared_run
fetch_lines = _shared_run(fetch_lines)
match_games = _shared_run(match_games)
