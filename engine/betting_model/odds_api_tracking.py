"""Pinnacle closing lines and US book moves from the saved Odds API rows (history/sharp_lines.sqlite, table odds_api).

Added 2026-12-22. Reads the database only; never calls The Odds API (0 credits).

  record(db)      groups every saved odds_api snapshot by sport + event, and writes history/odds_api_tracking.json:
                  * per game: the last Pinnacle quote saved before the start (Pinnacle close) with minutes before start,
                    the first Pinnacle quote saved (Pinnacle open of our logging), Pinnacle spread / total moves between
                    them, and each US book's first and last pre-start quote with its move
                  * per graded NCAAB/NBA/NHL/NFL play: CLV against the Pinnacle close (points for spreads / totals,
                    percent vs Pinnacle's no-vig close for moneylines), stored next to the play's existing consensus CLV
                    without changing it
Missing table or database -> empty summary, never an error.
"""
from __future__ import annotations

import datetime as dt
from functools import lru_cache
import json
import sqlite3
from pathlib import Path
from zoneinfo import ZoneInfo

from .config import ROOT

SHARP_DB = ROOT / "history" / "sharp_lines.sqlite"
OUT = ROOT / "history" / "odds_api_tracking.json"
US_BOOKS = ("DraftKings", "FanDuel", "BetMGM", "BetRivers", "Caesars")


def _ts(s):
    try:
        t = dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)
    except (TypeError, ValueError):
        return None


def _rows(db: Path) -> list[dict]:
    if not Path(db).exists():
        return []
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            rows = [dict(r) for r in con.execute("SELECT * FROM odds_api")]
        except sqlite3.Error:
            rows = []
        con.close()
        return rows
    except sqlite3.Error:
        return []


def _q(r: dict) -> dict:
    return {k: r.get(k) for k in ("spread_home", "spread_odds", "spread_other_odds", "total", "over_odds", "under_odds",
                                  "ml_home", "ml_away")}


def _move(a, b):
    try:
        return round(float(b) - float(a), 2)
    except (TypeError, ValueError):
        return None




# ------------------------------------------------------------------------------------------- free-feed backup
# 2026-12-29: The Odds API is the primary Pinnacle source; the free public Pinnacle feed (history/sharp_lines.sqlite
# table ref, written about hourly by ci/reference_lines.py and near tip by the pregame job) is the backup.
#   * Odds API close within CLOSE_FRESH_MIN (90) minutes of the start -> used (close enough to game time).
#   * Odds API close missing, or more than 90 minutes before the start ("clearly stale") -> the free-feed close is used
#     only if it is a valid pre-start quote and was captured later (closer to the start) than the Odds API close.
#   * Otherwise the Odds API close stays, even if stale, and a game with only a free-feed close uses that.
# A free-feed quote is valid only if its start time is known (stored, or filled from another snapshot of the same
# matchup within 36 h) and it was captured at or before that start (no live / post-start quotes).
# Each close records "source": "odds_api" or "free_pinnacle_feed".
CLOSE_FRESH_MIN = 90
FREE_START_FILL_H = 36


def _ref_rows(db: Path) -> tuple[list[dict], set]:
    if not Path(db).exists():
        return [], set()
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            ref = [dict(r) for r in con.execute("SELECT * FROM ref WHERE book='Pinnacle'")]
        except sqlite3.Error:
            ref = []
        try:  # ref rows written by odds_api.store share the Odds API snapshot timestamp: not free-feed rows
            oa_ts = {(str(r[0]).lower(), r[1]) for r in con.execute("SELECT sport, ts FROM odds_api WHERE book='Pinnacle'")}
        except sqlite3.Error:
            oa_ts = set()
        con.close()
        return ref, oa_ts
    except sqlite3.Error:
        return [], set()


def _pacific(t: dt.datetime) -> str:
    return t.astimezone(ZoneInfo("America/Los_Angeles")).date().isoformat()


@lru_cache(maxsize=1)
def _schedule_starts() -> tuple:
    """Scheduled start times from the committed consensus snapshots (history/near_close/*.json.gz and
    history/backup_lines.json.gz, in the engine history or the data repo) plus history/lines.sqlite when present.

    2026-12-29 audit: free-feed Pinnacle rows saved Dec 15 and Dec 20-22 (early) have no start time, and no later
    snapshot of those games carried one, so every one of them was dropped as "start unknown". The consensus
    snapshots carry each game's scheduled start, so those rows can be checked as pre-start and used.
    Returns ((sport, home, away, start_datetime), ...). Never raises."""
    import gzip
    import os
    out = set()

    def add(sport, home, away, start):
        st = _ts(start)
        if st is not None and home and away:
            out.add((str(sport or "").lower(), str(home), str(away), st))

    hist = ROOT / "history"
    dirs = [hist]
    repo_hist = Path(os.environ.get("BE_DATA_REPO", "/workspace/bettingedge-data-repo")) / "engine" / "history"
    try:
        if repo_hist.exists() and repo_hist.resolve() != hist.resolve():
            dirs.append(repo_hist)
    except OSError:
        pass
    ldb = hist / "lines.sqlite"
    if ldb.exists():
        try:
            con = sqlite3.connect(f"file:{ldb}?mode=ro", uri=True)
            for sp, h, a, st in con.execute("SELECT DISTINCT sport, home, away, start_utc FROM cons"):
                add(sp, h, a, st)
            con.close()
        except sqlite3.Error:
            pass
    files = []
    for d in dirs:
        files.append(d / "backup_lines.json.gz")
        files += sorted((d / "near_close").glob("*.json.gz"))
    for f in files:
        if not f.exists():
            continue
        try:
            d = json.loads(gzip.decompress(f.read_bytes()))
            cols = list(d.get("cons_cols") or [])
            ix = [cols.index(c) for c in ("sport", "home", "away", "start_utc")]
            for row in d.get("cons") or []:
                add(row[ix[0]], row[ix[1]], row[ix[2]], row[ix[3]])
        except Exception:
            continue
    return tuple(sorted(out, key=lambda x: (x[0], x[1], x[2], x[3])))


def _schedule_candidates(sport: str, home: str, away: str, t: dt.datetime) -> list:
    """Scheduled starts for this matchup that are at or after the snapshot (minus 10 min) and within 36 h."""
    from .odds_api_lines import sim
    cands = []
    for sp, h, a, s in _schedule_starts():
        if sp != sport:
            continue
        if s < t or s > t + dt.timedelta(hours=FREE_START_FILL_H):
            continue
        if max(sim(h, home) + sim(a, away), sim(h, away) + sim(a, home)) >= 1.7:
            cands.append(s)
    return cands


def free_feed_games(db: Path | None = None) -> list[dict]:
    """Per free-feed game: latest valid pre-start Pinnacle quote from the free public feed."""
    from .odds_api_lines import sim
    ref, oa_ts = _ref_rows(Path(db or SHARP_DB))
    ref = [r for r in ref if (str(r.get("sport")).lower(), r.get("ts")) not in oa_ts]
    # known starts per matchup (either orientation), from free-feed rows and Odds API rows
    known: dict = {}
    for r in ref:
        st = _ts(r.get("start"))
        if st is not None:
            known.setdefault(str(r["sport"]).lower(), []).append((r["home"], r["away"], st))
    for r in _rows(Path(db or SHARP_DB)):
        st = _ts(r.get("start"))
        if st is not None and r.get("book") == "Pinnacle":
            known.setdefault(str(r["sport"]).lower(), []).append((r["home"], r["away"], st))
    # exact-name index (plus reversed orientation) so filling missing starts stays fast
    known_idx: dict = {}
    for sport_, lst in known.items():
        for h, a, s in lst:
            known_idx.setdefault((sport_, h, a), []).append((h, a, s))
            known_idx.setdefault((sport_, a, h), []).append((h, a, s))
    groups: dict = {}
    for r in ref:
        sport = str(r.get("sport") or "").lower()
        t = _ts(r.get("ts"))
        if t is None:
            continue
        st = _ts(r.get("start"))
        if st is None:
            cands = []
            for h, a, s in known_idx.get((sport, r["home"], r["away"]), []):
                if s < t - dt.timedelta(minutes=10) or s > t + dt.timedelta(hours=FREE_START_FILL_H):
                    continue
                cands.append(s)
            if not cands:
                # 2026-12-29 audit: fall back to the scheduled start from the committed consensus snapshots
                cands = _schedule_candidates(sport, r["home"], r["away"], t)
            if not cands:
                continue
            st = min(cands)
        if t > st:
            continue  # live or post-start quote
        key = (sport, str(r["home"]), str(r["away"]), st.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
        groups.setdefault(key, []).append((t, st, r))
    out = []
    for (sport, home, away, _), rs in groups.items():
        rs.sort(key=lambda x: x[0])
        t, st, last = rs[-1]
        out.append({"sport": sport, "home": home, "away": away, "start": st.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "snapshots": len({x[2]["ts"] for x in rs}),
                    "pinnacle_close": dict(_q(last), snapshot_at=last["ts"], source="free_pinnacle_feed",
                                           minutes_before_start=round((st - t).total_seconds() / 60))})
    return out


def _same_game(g: dict, f: dict) -> bool:
    from .odds_api_lines import sim
    if g["sport"] != f["sport"]:
        return False
    gs, fs = _ts(g.get("start")), _ts(f.get("start"))
    if gs is not None and fs is not None and abs((gs - fs).total_seconds()) > 6 * 3600:
        return False
    s1 = sim(g["home"], f["home"]) + sim(g["away"], f["away"])
    s2 = sim(g["home"], f["away"]) + sim(g["away"], f["home"])
    return max(s1, s2) >= 1.7


def _oriented_to(f: dict, g_home: str, g_away: str) -> dict:
    """Free-feed close expressed in the Odds API game's home/away orientation (neutral sites can be reversed)."""
    from .odds_api_lines import sim, oriented
    pc = dict(f["pinnacle_close"])
    sw = sim(f["home"], g_home) + sim(f["away"], g_away) < sim(f["home"], g_away) + sim(f["away"], g_home)
    q = oriented(pc, sw)
    q["snapshot_at"], q["source"] = pc.get("snapshot_at"), pc.get("source")
    q["minutes_before_start"] = pc.get("minutes_before_start")
    return q


def _apply_free_backup(gs: list[dict], db: Path) -> list[dict]:
    free = free_feed_games(db)
    used = set()
    for g in gs:
        pc = g.get("pinnacle_close")
        if pc is not None:
            pc.setdefault("source", "odds_api")
        best = None
        for i, f in enumerate(free):
            if i in used or not _same_game(g, f):
                continue
            best = i
            break
        f = free[best] if best is not None else None
        if f is not None:
            used.add(best)
        if pc is None:
            if f is not None:
                g["pinnacle_close"] = dict(f["pinnacle_close"], snapshot_at=f["pinnacle_close"]["snapshot_at"])
                if f["home"] != g["home"] or f["away"] != g["away"]:
                    g["pinnacle_close"] = _oriented_to(f, g["home"], g["away"])
                g["pinnacle_close_backup_used"] = True
            continue
        mins = pc.get("minutes_before_start")
        stale = mins is None or mins > CLOSE_FRESH_MIN
        if stale and f is not None:
            ft, ot = _ts(f["pinnacle_close"]["snapshot_at"]), _ts(pc.get("snapshot_at"))
            if ft is not None and (ot is None or ft > ot):
                g["odds_api_close_replaced"] = {"snapshot_at": pc.get("snapshot_at"),
                                                "minutes_before_start": mins}
                g["pinnacle_close"] = _oriented_to(f, g["home"], g["away"])
    for i, f in enumerate(free):
        if i in used:
            continue
        gs.append({"sport": f["sport"], "event_id": f"free:{f['home']}|{f['away']}|{f['start']}", "home": f["home"],
                   "away": f["away"], "start": f["start"], "snapshots": f["snapshots"],
                   "pinnacle_close": dict(f["pinnacle_close"])})
    return sorted(gs, key=lambda g: str(g["start"]))

# 2026-12-29: one maximum age for every Pinnacle close used in closing-line value, from either source.
# Same rule as pinnacle_anchor.CLOSE_MAX_HOURS: the last pre-start quote must be within 6 hours of the start.
# Recovered Dec 15 free-feed quotes were morning prices 11-14 hours before tip, which are not closing lines.
PINNACLE_CLOSE_MAX_HOURS = 6.0


def _within_close_window(g: dict) -> bool:
    pc = g.get("pinnacle_close")
    if pc is None:
        return True
    mins = pc.get("minutes_before_start")
    if mins is None:
        start, snap = _ts(g.get("start")), _ts(pc.get("snapshot_at"))
        if start is None or snap is None:
            return False
        mins = (start - snap).total_seconds() / 60
    try:
        mins = float(mins)
    except (TypeError, ValueError):
        return False
    return -10 <= mins <= PINNACLE_CLOSE_MAX_HOURS * 60


def games(db: Path | None = None) -> list[dict]:
    """Games with a Pinnacle close. The Odds API is the primary Pinnacle source; the free public Pinnacle feed
    (table ref, book 'Pinnacle', rows not written by The Odds API) is the backup. See _apply_free_backup.
    A close captured more than PINNACLE_CLOSE_MAX_HOURS (6) before the start, or with no known age, is not a
    closing line and is dropped, so the play is scored against the consensus close instead."""
    out = _odds_api_games(db)
    try:
        out = _apply_free_backup(out, Path(db or SHARP_DB))
    except Exception:
        pass
    return [g for g in out if _within_close_window(g)]


def _odds_api_games(db: Path | None = None) -> list[dict]:
    rows = _rows(Path(db or SHARP_DB))
    by: dict = {}
    for r in rows:
        by.setdefault((str(r["sport"]).lower(), r["event_id"]), []).append(r)
    out = []
    for (sport, eid), rs in by.items():
        start = _ts(rs[0]["start"])
        pre = [r for r in rs if start is None or (_ts(r["ts"]) or start) <= start]
        if not pre:
            continue
        g = {"sport": sport, "event_id": eid, "home": rs[0]["home"], "away": rs[0]["away"], "start": rs[0]["start"],
             "snapshots": len({r["ts"] for r in pre})}
        pin = sorted([r for r in pre if r["book"] == "Pinnacle"], key=lambda r: r["ts"])
        if pin:
            first, last = pin[0], pin[-1]
            lt = _ts(last["ts"])
            g["pinnacle_close"] = dict(_q(last), snapshot_at=last["ts"], source="odds_api",
                                       minutes_before_start=round((start - lt).total_seconds() / 60) if start and lt else None)
            g["pinnacle_first"] = dict(_q(first), snapshot_at=first["ts"])
            g["pinnacle_spread_move"] = _move(first["spread_home"], last["spread_home"])
            g["pinnacle_total_move"] = _move(first["total"], last["total"])
        us = {}
        for b in US_BOOKS:
            br = sorted([r for r in pre if r["book"] == b], key=lambda r: r["ts"])
            if br:
                us[b] = {"first": dict(_q(br[0]), snapshot_at=br[0]["ts"]), "last": dict(_q(br[-1]), snapshot_at=br[-1]["ts"]),
                         "spread_move": _move(br[0]["spread_home"], br[-1]["spread_home"]),
                         "total_move": _move(br[0]["total"], br[-1]["total"])}
        if us:
            g["us_books"] = us
        out.append(g)
    return sorted(out, key=lambda g: str(g["start"]))


def _am(v):
    try:
        f = float(str(v).replace("+", ""))
        return f if abs(f) >= 100 else None
    except (TypeError, ValueError):
        return None


def _imp(a):
    return 100 / (a + 100) if a > 0 else -a / (-a + 100)


@lru_cache(maxsize=8192)
def _pacific_day(start) -> str | None:
    t = _ts(start)
    return t.astimezone(ZoneInfo("America/Los_Angeles")).date().isoformat() if t else None


def _match_pinnacle_game(row: dict, gs: list[dict]):
    from .odds_api_lines import sim
    sport = str(row.get("sport") or "").lower()
    parts = str(row.get("game") or "").replace(" @ ", " at ").split(" at ")
    if len(parts) != 2:
        return None
    away, home = parts[0].strip(), parts[1].strip()
    day = str(row.get("date") or "")[:10]
    if day:
        try:
            day = dt.date.fromisoformat(day).isoformat()
        except ValueError:
            return None
    best = None
    for g in gs:
        if g["sport"] != sport or "pinnacle_close" not in g:
            continue
        if day and _pacific_day(str(g.get("start") or "")) != day:
            continue
        s1 = sim(g["home"], home) + sim(g["away"], away)
        s2 = sim(g["home"], away) + sim(g["away"], home)
        s, sw = (s1, False) if s1 >= s2 else (s2, True)
        if s >= 1.7 and (best is None or s > best[0]):
            best = (s, g, sw)
    return best


def play_clv_pct(row: dict, gs: list[dict]) -> float | None:
    """Unified percent CLV (EV % vs Pinnacle no-vig closing line) for spreads, totals, and moneylines."""
    from .clv import clv_ev_pct, no_vig_prob
    best = _match_pinnacle_game(row, gs)
    if best is None:
        return None
    _, g, sw = best
    pc = g["pinnacle_close"]
    mk, tw = str(row.get("market") or "").lower(), str(row.get("toward") or "").lower()
    sp = str(row.get("sport") or "").lower()
    price = _am(row.get("price"))
    try:
        line = float(row.get("line")) if row.get("line") is not None else None
    except (TypeError, ValueError):
        line = None
    if mk in ("spread", "puck line", "puckline", "run line") and line is not None and pc.get("spread_home") is not None:
        sh = float(pc["spread_home"]) * (-1 if sw else 1)
        close_side = sh if tw == "home" else -sh
        sh_o = pc.get("spread_odds_home") if pc.get("spread_odds_home") is not None else pc.get("spread_odds")
        sa_o = pc.get("spread_odds_away") if pc.get("spread_odds_away") is not None else pc.get("spread_other_odds")
        if sw:
            sh_o, sa_o = sa_o, sh_o
        p_side = no_vig_prob(sh_o, sa_o) if tw == "home" else no_vig_prob(sa_o, sh_o)
        return clv_ev_pct("spread", sport=sp, toward=tw, line=line, price=price, close_line=close_side, close_p=p_side)
    if mk == "total" and line is not None and pc.get("total") is not None:
        t = float(pc["total"])
        over = tw.startswith("o")
        p_side = no_vig_prob(pc.get("over_odds"), pc.get("under_odds")) if over else no_vig_prob(pc.get("under_odds"), pc.get("over_odds"))
        return clv_ev_pct("total", sport=sp, toward=tw, line=line, price=price, close_line=t, close_p=p_side)
    if mk == "moneyline":
        mh, ma = _am(pc.get("ml_home")), _am(pc.get("ml_away"))
        if mh is None or ma is None or price is None:
            return None
        ph = _imp(mh) / (_imp(mh) + _imp(ma))
        if sw:
            ph = 1.0 - ph
        p = ph if tw == "home" else 1.0 - ph
        return clv_ev_pct("moneyline", sport=sp, toward=tw, price=price, close_p=p)
    return None


def play_clv(row: dict, gs: list[dict]) -> float | None:
    """CLV of one graded play vs the Pinnacle close (points; moneyline in %)."""
    from .odds_api_lines import sim
    sport = str(row.get("sport") or "").lower()
    parts = str(row.get("game") or "").replace(" @ ", " at ").split(" at ")
    if len(parts) != 2:
        return None
    away, home = parts[0].strip(), parts[1].strip()
    # The same teams can meet several times in a season. Only the game on the play's Pacific date is its close.
    day = str(row.get("date") or "")[:10]
    if day:
        try:
            day = dt.date.fromisoformat(day).isoformat()
        except ValueError:
            return None
    best = None
    for g in gs:
        if g["sport"] != sport or "pinnacle_close" not in g:
            continue
        if day and _pacific_day(str(g.get("start") or "")) != day:
            continue
        s1 = sim(g["home"], home) + sim(g["away"], away)
        s2 = sim(g["home"], away) + sim(g["away"], home)
        s, sw = (s1, False) if s1 >= s2 else (s2, True)
        if s >= 1.7 and (best is None or s > best[0]):
            best = (s, g, sw)
    if best is None:
        return None
    _, g, sw = best
    pc = g["pinnacle_close"]
    mk, tw = str(row.get("market") or "").lower(), str(row.get("toward") or "").lower()
    try:
        line = float(row.get("line"))
    except (TypeError, ValueError):
        line = None
    if mk in ("spread", "puck line") and line is not None and pc.get("spread_home") is not None:
        sh = float(pc["spread_home"]) * (-1 if sw else 1)
        close_side = sh if tw == "home" else -sh
        return round(line - close_side, 2)
    if mk == "total" and line is not None and pc.get("total") is not None:
        t = float(pc["total"])
        return round((t - line) if tw == "over" else (line - t), 2)
    if mk == "moneyline":
        mh, ma = _am(pc.get("ml_home")), _am(pc.get("ml_away"))
        price = _am(row.get("price"))
        if mh is None or ma is None or price is None:
            return None
        ph = _imp(mh) / (_imp(mh) + _imp(ma))
        if sw:
            ph = 1 - ph
        p = ph if tw == "home" else 1 - ph
        dec = 1 + price / 100 if price > 0 else 1 + 100 / -price
        return round(100 * (p * dec - 1), 2)
    return None


def record(db: Path | None = None, out: Path | None = None, plays: list[dict] | None = None) -> dict:
    try:
        gs = games(db)
    except Exception:
        gs = []
    if plays is None:
        try:
            from . import shadow_trials
            plays = shadow_trials.graded_rows()
        except Exception:
            plays = []
    clv_rows = []
    for r in plays:
        c = play_clv(r, gs)
        if c is not None:
            clv_rows.append({"date": r.get("date"), "sport": r.get("sport"), "game": r.get("game"),
                             "market": r.get("market"), "toward": r.get("toward"), "line": r.get("line"),
                             "price": r.get("price"), "result": r.get("result"), "consensus_clv": r.get("clv"),
                             "clv_vs_pinnacle_close": c, "clv_ev_pct_vs_pinnacle_close": play_clv_pct(r, gs)})
    pts = [x["clv_vs_pinnacle_close"] for x in clv_rows if str(x["market"]).lower() != "moneyline"]
    doc = {
        "updated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": "From saved Odds API rows only (no API calls). Pinnacle close = last Pinnacle quote saved before the start. "
                "Moves need 2+ saved snapshots.",
        "games": len(gs),
        "games_with_pinnacle_close": sum(1 for g in gs if "pinnacle_close" in g),
        "games_with_us_books": sum(1 for g in gs if g.get("us_books")),
        "games_with_2plus_snapshots": sum(1 for g in gs if g.get("snapshots", 0) >= 2),
        "graded_plays_with_pinnacle_close": len(clv_rows),
        "avg_spread_total_clv_vs_pinnacle_close": round(sum(pts) / len(pts), 2) if pts else None,
        "avg_clv_ev_pct_vs_pinnacle_close": (round(sum(x["clv_ev_pct_vs_pinnacle_close"] for x in clv_rows if x.get("clv_ev_pct_vs_pinnacle_close") is not None) / max(1, sum(1 for x in clv_rows if x.get("clv_ev_pct_vs_pinnacle_close") is not None)), 2) if any(x.get("clv_ev_pct_vs_pinnacle_close") is not None for x in clv_rows) else None),
        "plays": clv_rows,
        "game_rows": gs,
    }
    try:  # 2026-12-22 Part 3: sport/market Pinnacle CLV scorecard (additive key)
        from . import staking
        doc["clv_scorecard"] = staking.clv_scorecard(plays=plays, gs=gs)
    except Exception as e:
        doc["clv_scorecard_error"] = repr(e)[:120]
    try:
        p = Path(out or OUT)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc, indent=1))
    except Exception:
        pass
    return doc
