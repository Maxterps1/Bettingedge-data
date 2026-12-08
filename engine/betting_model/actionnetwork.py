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
import logging
import re
import statistics
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .fetch import get_json
from .odds import american_to_decimal, decimal_to_american, no_vig, overround

log = logging.getLogger("actionnetwork")
BOOKS = {15: "Consensus", 30: "Open", 68: "DraftKings", 69: "FanDuel", 71: "BetRivers", 75: "BetMGM",
         79: "bet365", 123: "Caesars", 247: "Unibet"}
REAL_BOOKS = [68, 69, 71, 75, 79, 123, 247]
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
    return n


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


def match_games(espn: pd.DataFrame, an: pd.DataFrame) -> pd.DataFrame:
    """Map ESPN game_id -> AN game id using start time (+-4h) and team-name similarity (either orientation)."""
    if an.empty or espn.empty:
        return pd.DataFrame(columns=["game_id", "an_id", "an_swapped", "match_score"])
    ag = an.drop_duplicates("an_id")[["an_id", "an_start", "an_home", "an_away"]].copy()
    ag["t"] = pd.to_datetime(ag.an_start, utc=True)
    ag["nh"], ag["na"] = ag.an_home.map(_n), ag.an_away.map(_n)
    ag = ag.sort_values("t")
    out = []
    et = pd.to_datetime(espn.start_utc, utc=True)
    for (gid, hn, an_, t) in zip(espn.game_id, espn.home_name.map(_n), espn.away_name.map(_n), et):
        c = ag[(ag.t >= t - pd.Timedelta(hours=4)) & (ag.t <= t + pd.Timedelta(hours=4))]
        best, bs, sw = None, 0.0, False
        for _, r in c.iterrows():
            s1 = difflib.SequenceMatcher(None, hn, r.nh).ratio() + difflib.SequenceMatcher(None, an_, r.na).ratio()
            s2 = difflib.SequenceMatcher(None, hn, r.na).ratio() + difflib.SequenceMatcher(None, an_, r.nh).ratio()
            if max(s1, s2) > bs:
                best, bs, sw = r.an_id, max(s1, s2), s2 > s1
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


def summarise(an: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Per ESPN game: consensus line, median no-vig probs, best prices, book count, open line, spread range."""
    if an.empty or matches.empty:
        return pd.DataFrame()
    an = an.merge(matches, on="an_id")
    # flip to ESPN orientation where AN lists home/away the other way (neutral sites)
    sw = an.an_swapped
    for a_, b_ in (("spread_odds_home", "spread_odds_away"), ("ml_home", "ml_away")):
        an.loc[sw, [a_, b_]] = an.loc[sw, [b_, a_]].values
    an.loc[sw, "spread_home"] = -an.loc[sw, "spread_home"]
    rows = []
    for gid, g in an.groupby("game_id"):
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
        rows.append(r)
    return pd.DataFrame(rows)
