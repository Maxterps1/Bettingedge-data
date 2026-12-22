"""Learning from the books (added 2026-12-15, model upgrade #2).

Uses only data locksAI already logs for free: Action Network public multi-book snapshots (history/lines.sqlite, about
hourly since Dec 3, US books) and, from Dec 15, Pinnacle/Bovada reference lines that ci/reference_lines.py adds to
odds_check.json (logged here into history/sharp_lines.sqlite on every box push so openers and closers are kept).

  book_report()      per sport/market/book: how often the book moves first, how many snapshots it lags behind the
                     other books, how far it sits from the consensus and from the eventual close (sharpness).
  sharp_anchor()     per game: no-vig "sharp anchor" line = median of the sharpest books (Pinnacle when logged,
                     else the books whose lines best predicted the close in the walk-forward ranking).
  stale_lines()      soft-book lag: a book still hanging the old number after the sharp/other books moved.
  backtest_lag()     CLV (points vs the closing consensus) of betting the stale number, by sport and market.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LINES_DB = ROOT / "history" / "lines.sqlite"
SHARP_DB = ROOT / "history" / "sharp_lines.sqlite"
REPORT = ROOT / "history" / "book_intel.json"
NAMES = {68: "DraftKings", 69: "FanDuel", 71: "BetRivers", 75: "BetMGM", 79: "bet365", 123: "Caesars", 247: "Unibet",
         2988: "Fanatics", 1903: "Bally Bet", 2724: "Hard Rock", -1: "Pinnacle", -2: "Bovada"}
STEP = {"nba": 0.5, "ncaab": 0.5, "nfl": 0.5, "ncaaf": 0.5, "nhl": 0.5}
LAG_MIN = {"spread": {"nba": 1.0, "ncaab": 1.0, "nfl": 0.5, "ncaaf": 1.0, "nhl": 9.9},
           "total": {"nba": 1.0, "ncaab": 1.0, "nfl": 1.0, "ncaaf": 1.0, "nhl": 0.5}}


# ------------------------------------------------------------------------------------------- data
def load_snaps(sport: str | None = None, db: Path = LINES_DB) -> pd.DataFrame:
    con = sqlite3.connect(db)
    q = "SELECT s.ts, s.sport, s.an_id, s.book, s.spread_home, s.total, c.start_utc, c.home, c.away FROM snaps s " \
        "JOIN cons c ON c.ts=s.ts AND c.sport=s.sport AND c.an_id=s.an_id"
    args = []
    if sport:
        q += " WHERE s.sport=?"
        args.append(sport)
    d = pd.read_sql(q, con, params=args)
    con.close()
    d = _add_sharp(d, sport)
    d["t"] = pd.to_datetime(d.ts, utc=True)
    d["start"] = pd.to_datetime(d.start_utc, utc=True, errors="coerce")
    d = d[d.t < d.start]                         # pre-game only
    return drop_bad_lines(d)


BAD_CAP = {"spread_home": {"nhl": 1.0, "default": 4.0}, "total": {"nhl": 1.0, "nfl": 6.0, "ncaaf": 8.0, "default": 10.0}}


def drop_bad_lines(d: pd.DataFrame) -> pd.DataFrame:
    """Blank a book's number when it sits far from the other books at the same snapshot (feed glitches such as a
    BetMGM NBA total of 11.5): same idea as the site's bad-line filter."""
    d = d.copy()
    for col, caps in BAD_CAP.items():
        med = d.groupby(["ts", "sport", "an_id"])[col].transform("median")
        cap = d.sport.map(lambda s: caps.get(s, caps["default"]))
        d.loc[(d[col] - med).abs() > cap, col] = np.nan
    return d


def _add_sharp(d: pd.DataFrame, sport: str | None) -> pd.DataFrame:
    """Append logged Pinnacle/Bovada rows (book -1 / -2), matched to Action Network games by team names + date."""
    if not SHARP_DB.exists() or d.empty:
        return d
    con = sqlite3.connect(SHARP_DB)
    s = pd.read_sql("SELECT * FROM ref", con)
    con.close()
    if sport:
        s = s[s.sport == sport]
    if s.empty:
        return d
    games = d.drop_duplicates(["sport", "an_id"])[["sport", "an_id", "home", "away", "start_utc"]]
    from difflib import SequenceMatcher

    def norm(x):
        return " ".join(str(x).lower().replace(".", "").split())
    idx = {}
    for r in games.itertuples():
        idx.setdefault((r.sport, str(r.start_utc)[:10]), []).append(r)
    rows = []
    for r in s.itertuples():
        cands = idx.get((r.sport, str(r.start)[:10]), []) + idx.get((r.sport, _shift(str(r.start)[:10], -1)), [])
        best = None
        for g in cands:
            sc = SequenceMatcher(None, norm(g.home), norm(r.home)).ratio() + SequenceMatcher(None, norm(g.away), norm(r.away)).ratio()
            if sc > 1.6 and (best is None or sc > best[0]):
                best = (sc, g)
        if best:
            g = best[1]
            rows.append({"ts": r.ts, "sport": r.sport, "an_id": g.an_id, "book": -1 if r.book == "Pinnacle" else -2,
                         "spread_home": r.spread_home, "total": r.total, "start_utc": g.start_utc, "home": g.home, "away": g.away})
    return pd.concat([d, pd.DataFrame(rows)], ignore_index=True) if rows else d


def _shift(d: str, k: int) -> str:
    try:
        return (dt.date.fromisoformat(d) + dt.timedelta(days=k)).isoformat()
    except ValueError:
        return d


def log_reference(odds_doc: dict, ts: str | None = None, db: Path = SHARP_DB) -> int:
    """Store Pinnacle/Bovada reference lines from odds_check.json (reference_lines) with a timestamp."""
    ts = ts or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    db.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE IF NOT EXISTS ref (ts TEXT, sport TEXT, home TEXT, away TEXT, start TEXT, book TEXT, "
                "spread_home REAL, spread_odds TEXT, spread_other_odds TEXT, total REAL, over_odds TEXT, under_odds TEXT, "
                "ml_home TEXT, ml_away TEXT, PRIMARY KEY (ts, sport, home, away, book))")
    n = 0
    for g in odds_doc.get("games", []):
        away, _, home = str(g.get("game", "")).replace(" @ ", " at ").partition(" at ")
        for r in g.get("reference_lines") or []:
            sp = _f(str(r.get("spread", "")).rsplit(" ", 1)[-1]) if r.get("spread") else None
            con.execute("INSERT OR REPLACE INTO ref VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (ts, str(g.get("sport", "")).lower(), home.strip(), away.strip(), str(g.get("tip_time") or g.get("tip") or g.get("start") or g.get("date") or ""),
                         r.get("book"), sp, r.get("spread_odds"), r.get("spread_other_odds"), _f(r.get("total")),
                         r.get("over_odds"), r.get("under_odds"), r.get("moneyline_home"), r.get("moneyline_away")))
            n += 1
    con.commit()
    con.close()
    return n


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------------------------------------- analysis
def _closing(d: pd.DataFrame, col: str) -> pd.Series:
    """Closing consensus per game = median over books at the last pre-game snapshot."""
    last = d.groupby("an_id").t.transform("max")
    return d[d.t == last].groupby("an_id")[col].median()


def book_report(d: pd.DataFrame, sport: str) -> dict:
    out = {}
    for col, mk in (("spread_home", "spread"), ("total", "total")):
        x = d.dropna(subset=[col])
        if x.empty:
            continue
        close = _closing(x, col)
        piv = x.pivot_table(index=["an_id", "t"], columns="book", values=col, aggfunc="first").sort_index()
        med = piv.median(axis=1)
        stats = {b: {"moves": 0, "first": 0, "lag_snaps": [], "dev": [], "close_err": []} for b in piv.columns}
        for gid, gp in piv.groupby(level=0):
            gm = med.loc[gid]
            cl = close.get(gid)
            hrs = (gp.index.get_level_values(1).max() - gp.index.get_level_values(1))
            vals = gp.to_numpy(float)
            mv = gm.to_numpy(float)
            for j, b in enumerate(gp.columns):
                col_v = vals[:, j]
                ok = ~np.isnan(col_v)
                if ok.sum() == 0:
                    continue
                stats[b]["dev"].extend(np.abs(col_v[ok] - mv[ok]).tolist())
                if cl is not None:
                    early = ok & (hrs.total_seconds().to_numpy() >= 3 * 3600)
                    stats[b]["close_err"].extend(np.abs(col_v[early] - cl).tolist())
            # consensus moves: median changes between consecutive snapshots
            for i in range(1, len(mv)):
                if np.isnan(mv[i]) or np.isnan(mv[i - 1]) or abs(mv[i] - mv[i - 1]) < 0.5:
                    continue
                direction = np.sign(mv[i] - mv[i - 1])
                for j, b in enumerate(gp.columns):
                    if np.isnan(vals[i - 1, j]):
                        continue
                    stats[b]["moves"] += 1
                    # first mover: the book was already at/through the new median one snapshot earlier, or moved at i
                    if i >= 2 and not np.isnan(vals[i - 1, j]) and direction * (vals[i - 1, j] - mv[i - 1]) >= 0.5:
                        stats[b]["first"] += 1
                    k = i
                    while k < len(mv) and not np.isnan(vals[k, j]) and direction * (vals[k, j] - vals[i - 1, j]) < 0.5 \
                            and direction * (mv[k] - vals[k, j]) >= 0.5:
                        k += 1
                    stats[b]["lag_snaps"].append(k - i)
        out[mk] = {NAMES.get(int(b), str(b)): {
            "moves_seen": s["moves"], "moved_first_pct": round(100 * s["first"] / max(s["moves"], 1), 1),
            "avg_lag_snapshots": round(float(np.mean(s["lag_snaps"])), 2) if s["lag_snaps"] else None,
            "avg_off_consensus": round(float(np.mean(s["dev"])), 3) if s["dev"] else None,
            "avg_error_vs_close_3h_plus": round(float(np.mean(s["close_err"])), 3) if s["close_err"] else None,
            "n_lines": len(s["dev"])} for b, s in stats.items()}
    return out


def sharp_books(report: dict, market: str, k: int = 3) -> list[str]:
    """Books ranked by how well their earlier lines predicted the close (lowest error), top k (Pinnacle first if logged)."""
    rows = [(v["avg_error_vs_close_3h_plus"], b) for b, v in report.get(market, {}).items()
            if v.get("avg_error_vs_close_3h_plus") is not None and v.get("n_lines", 0) >= 100]
    rows.sort()
    names = [b for _, b in rows]
    if "Pinnacle" in names:
        names.remove("Pinnacle")
        names.insert(0, "Pinnacle")
    return names[:k]


def lag_events(d: pd.DataFrame, sport: str, market: str, min_gap: float | None = None, need_move: bool = True,
               sharp: list[str] | None = None) -> pd.DataFrame:
    """Each (game, snapshot, book) where the book's number is at least min_gap better for one side than the anchor
    (median of the sharp books if given, else of the other books) right after the anchor moved (need_move).
    gain = points of the stale number vs the anchor; clv = points vs the closing consensus (>0 = beat the close)."""
    col = "spread_home" if market == "spread" else "total"
    gap_min = min_gap if min_gap is not None else LAG_MIN[market][sport]
    x = d.dropna(subset=[col])
    close = _closing(x, col)
    piv = x.pivot_table(index=["an_id", "t"], columns="book", values=col, aggfunc="first").sort_index()
    ids = {NAMES.get(int(b), str(b)): b for b in piv.columns}
    sharp_cols = [ids[s] for s in (sharp or []) if s in ids]
    rows = []
    for gid, gp in piv.groupby(level=0):
        cl = close.get(gid)
        if cl is None or len(gp) < 2:
            continue
        v = gp.to_numpy(float)
        ts = gp.index.get_level_values(1)
        for i in range(1, len(v)):
            if i == len(v) - 1:
                continue                     # the closing snapshot itself is not a bettable signal
            for j, b in enumerate(gp.columns):
                if np.isnan(v[i, j]):
                    continue
                others = [jj for jj in (range(len(gp.columns)) if not sharp_cols else
                          [list(gp.columns).index(c) for c in sharp_cols]) if jj != j]
                cur, prev = _nmed(v[i, others]), _nmed(v[i - 1, others])
                if np.isnan(cur):
                    continue
                gap = v[i, j] - cur
                if abs(gap) < gap_min:
                    continue
                moved = not np.isnan(prev) and abs(cur - prev) >= 0.5 and np.sign(cur - prev) == -np.sign(gap)
                if need_move and not moved:
                    continue
                # spread: book home line higher than anchor (e.g. +5 vs +4) -> take home at the book; total: lower -> Over
                side = ("home" if gap > 0 else "away") if market == "spread" else ("under" if gap > 0 else "over")
                clv = (v[i, j] - cl) if side in ("home", "under") else (cl - v[i, j])
                rows.append({"an_id": gid, "ts": ts[i], "book": NAMES.get(int(b), str(b)), "side": side, "line": v[i, j],
                             "anchor": cur, "gain": abs(gap), "close": cl, "clv": clv, "moved": moved})
    return pd.DataFrame(rows)


def _nmed(a):
    a = np.asarray(a, float)
    a = a[~np.isnan(a)]
    return float(np.median(a)) if len(a) else np.nan


def grade(ev: pd.DataFrame, results: dict) -> pd.DataFrame:
    """results: an_id -> (home_score, away_score). Adds won (1/0/0.5 push) for the stale-number bet."""
    if ev.empty:
        return ev
    out = []
    for r in ev.itertuples():
        sc = results.get(r.an_id)
        if not sc:
            out.append(np.nan)
            continue
        hs, as_ = sc
        if r.side in ("home", "away"):
            m = (hs - as_ + r.line) * (1 if r.side == "home" else -1)
        else:
            m = (hs + as_ - r.line) * (1 if r.side == "over" else -1)
        out.append(0.5 if m == 0 else float(m > 0))
    return ev.assign(won=out)


def lag_summary(ev: pd.DataFrame) -> dict:
    if ev.empty:
        return {"events": 0}
    ev = ev.sort_values("ts").drop_duplicates(["an_id", "book", "side"])   # first signal per game/book/side
    return {"events": int(len(ev)), "games": int(ev.an_id.nunique()), "avg_gain_vs_anchor": round(float(ev.gain.mean()), 2),
            "avg_clv_pts": round(float(ev.clv.mean()), 3), "beat_close_pct": round(100 * float((ev.clv > 0).mean()), 1),
            "matched_close_pct": round(100 * float((ev.clv == 0).mean()), 1), "lost_to_close_pct": round(100 * float((ev.clv < 0).mean()), 1),
            **({"graded": int(ev.won.notna().sum()), "W": int((ev.won == 1).sum()), "L": int((ev.won == 0).sum()),
                "units_at_-110": round(float((ev.won == 1).sum() * 0.909 - (ev.won == 0).sum()), 1)} if "won" in ev else {}),
            "by_book": {b: {"n": int(len(g)), "avg_clv": round(float(g.clv.mean()), 2)} for b, g in ev.groupby("book") if len(g) >= 5}}


def anchor_vs_consensus(d: pd.DataFrame, report: dict, market: str, hours=(3, 24)) -> dict:
    """At snapshots 3-24 h before tip: which predicts the closing consensus better, the median of all books or the
    median of the sharp books? (mean absolute error in points; lower is better)"""
    col = "spread_home" if market == "spread" else "total"
    x = d.dropna(subset=[col])
    close = _closing(x, col)
    sharp = sharp_books(report, market)
    ids = [b for b, n in NAMES.items() if n in sharp]
    h = (x.start - x.t).dt.total_seconds() / 3600
    x = x[(h >= hours[0]) & (h <= hours[1])]
    allm = x.groupby(["an_id", "t"])[col].median()
    shm = x[x.book.isin(ids)].groupby(["an_id", "t"])[col].median()
    j = pd.DataFrame({"all": allm, "sharp": shm}).dropna()
    j["close"] = [close.get(i) for i in j.index.get_level_values(0)]
    j = j.dropna()
    if j.empty:
        return {}
    return {"sharp_books": sharp, "snapshots": int(len(j)), "mae_all_books": round(float((j["all"] - j.close).abs().mean()), 3),
            "mae_sharp_books": round(float((j["sharp"] - j.close).abs().mean()), 3)}


def run(sports=("nba", "ncaab", "nhl", "nfl", "ncaaf"), write: bool = True, games_by_sport: dict | None = None) -> dict:
    res = {"generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "sports": {}}
    for sp in sports:
        d = load_snaps(sp)
        if d.empty:
            continue
        rep = book_report(d, sp)
        res_map = {}
        if games_by_sport and sp in games_by_sport:
            res_map = results_by_anid(sp, d, games_by_sport[sp])
        r = {"books": rep, "games": int(d.an_id.nunique()), "snapshots": int(d.ts.nunique())}
        for mk in ("spread", "total"):
            if mk == "spread" and sp == "nhl":
                continue
            sharp = sharp_books(rep, mk)
            r[f"{mk}_sharp_books"] = sharp
            r[f"{mk}_anchor_test"] = anchor_vs_consensus(d, rep, mk)
            r[f"{mk}_lag_after_move"] = lag_summary(grade(lag_events(d, sp, mk, need_move=True), res_map))
            r[f"{mk}_lag_vs_sharp"] = lag_summary(grade(lag_events(d, sp, mk, need_move=True, sharp=sharp), res_map))
            r[f"{mk}_off_market_any"] = lag_summary(grade(lag_events(d, sp, mk, need_move=False), res_map))
        res["sports"][sp] = r
    if write:
        REPORT.write_text(json.dumps(res, indent=1, default=str) + "\n")
    return res


def results_by_anid(sport: str, snaps: pd.DataFrame, games: pd.DataFrame) -> dict:
    """Match Action Network games (team display names + start) to ESPN results (home_name/away_name + date)."""
    from difflib import SequenceMatcher
    g = games[games.completed]
    idx = {}
    for r in g.itertuples():
        idx.setdefault(str(r.start_utc)[:10], []).append(r)
    out = {}
    for r in snaps.drop_duplicates("an_id").itertuples():
        day = str(r.start_utc)[:10]
        best = None
        for c in idx.get(day, []):
            sc = SequenceMatcher(None, str(c.home_name).lower(), str(r.home).lower()).ratio() + \
                 SequenceMatcher(None, str(c.away_name).lower(), str(r.away).lower()).ratio()
            if sc > 1.5 and (best is None or sc > best[0]):
                best = (sc, c)
        if best:
            out[r.an_id] = (float(best[1].home_score), float(best[1].away_score))
    return out
