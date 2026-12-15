"""Player-props UNDER check: the same "the public likes overs, so books shade lines up" idea as the totals leans.

TRACKING ONLY, NOT A PROVEN EDGE. Every prop in player_props.json with a posted line is logged once per player, stat and
game day as an Under (alerts/props_under_log.json), imported into tracking.sqlite as source "props_under_lean" and graded
nightly from ESPN box scores (data_cache/boxscores.sqlite, fetched for the finished games). A player who did not play is a
void (push, 0 units), as the books grade it. The Under price is the posted Under price when the feed's side is Under, else
-110 is assumed (the feed carries one price per prop). The tag "model_gap" = line - locksAI projection (+ = model below
the line, i.e. on the Under side), so the weekly self-learning step can test whether a minimum model gap helps, per sport.

Historical check (props_under_backtest(), from the data repo's git history of player_props.json since Dec 3, 2026):
see reports/props_under_backtest_<date>.json. There is no older free history of prop lines.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from .config import ROOT

PT = ZoneInfo("America/Los_Angeles")
LOG_FILE = ROOT / "alerts" / "props_under_log.json"
SOURCE = "props_under_lean"
SPOT_SOURCE = "props_spotlight_lean"   # trial (2026-12-15): star-player Unders in popular / national-TV games, tracking only
STAR_PCTL = 0.85                       # "star" = prop line in the top 15% of that sport+stat's lines that day
STAT_COL = {("nba", "points"): "pts", ("nba", "rebounds"): "reb", ("nba", "assists"): "ast", ("nba", "threes made"): "fg3",
            ("ncaab", "points"): "pts", ("ncaab", "rebounds"): "reb", ("ncaab", "assists"): "ast",
            ("nhl", "shots on goal"): "sog", ("nhl", "goals"): "goals", ("nhl", "assists"): "assists"}


def _norm(s) -> str:
    s = re.sub(r"[^a-z0-9 ]", "", str(s).lower().replace("-", " "))
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s)
    return " ".join(s.split())


def _game(g) -> str:
    return " ".join(str(g).replace(" @ ", " at ").lower().split())


def _f(x):
    try:
        return float(str(x).replace("+", "").strip())
    except (TypeError, ValueError):
        return None


def _tip(s):
    try:
        t = dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return t if t.tzinfo else t.replace(tzinfo=PT)


def under_rows(props_doc: dict, games_doc: dict | None, now: dt.datetime) -> list[dict]:
    """One Under row per prop with a line, for games that have not started (tip time from games.json)."""
    tips = {_game(g.get("game")): _tip(g.get("tip_time")) for g in (games_doc or {}).get("games", [])}
    out = []
    for p in (props_doc or {}).get("props", []):
        line = _f(p.get("line"))
        sport = str(p.get("sport", "")).lower()
        stat = str(p.get("stat", "")).lower()
        if line is None or (sport, stat) not in STAT_COL or not p.get("player"):
            continue
        tip = tips.get(_game(p.get("game")))
        if tip is None or tip <= now:
            continue
        price = _f(p.get("price")) if str(p.get("side", "")).lower() == "under" else None
        proj = _f(p.get("model_projection"))
        out.append({"date": tip.astimezone(PT).date().isoformat(), "sport": sport, "game": p.get("game", ""),
                    "player": p["player"], "stat": stat, "line": line,
                    "price": price if price is not None and abs(price) >= 100 else -110.0,
                    "price_assumed": price is None, "model_projection": proj,
                    "model_gap": round(line - proj, 2) if proj is not None else None, "book": p.get("book", "")})
    return out


def log_unders(rows: list[dict], path: Path | None = LOG_FILE, now: dt.datetime | None = None) -> int:
    """First line seen per (date, sport, player, stat) is kept. Returns rows newly logged."""
    if path is None or not rows:
        return 0
    now = now or dt.datetime.now(dt.timezone.utc)
    try:
        log = json.loads(Path(path).read_text())
    except Exception:
        log = {}
    n = 0
    for r in rows:
        k = f"{r['date']}|{r['sport']}|{_norm(r['player'])}|{r['stat']}"
        if k in log:
            continue
        log[k] = {**r, "logged_at": now.astimezone(PT).isoformat(timespec="seconds")}
        n += 1
    if n:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(path) + ".tmp")
        tmp.write_text(json.dumps(log, indent=1))
        os.replace(tmp, path)
    return n


def refresh(out_dir: Path | str, log_path: Path | None = None, now: dt.datetime | None = None) -> dict:
    out_dir = Path(out_dir)
    now = now or dt.datetime.now(dt.timezone.utc)
    try:
        props = json.loads((out_dir / "player_props.json").read_text())
        games = json.loads((out_dir / "games.json").read_text())
    except Exception as e:
        return {"rows": 0, "logged": 0, "note": f"skipped: {type(e).__name__}"}
    rows = under_rows(props, games, now)
    try:  # tag (never drop) rows that an adopted per-sport learned minimum-gap rule would skip
        from .learn import lean_allowed
        for r in rows:
            r["learned_ok"] = lean_allowed(SOURCE, r["sport"], r.get("model_gap"))[0]
    except Exception:
        pass
    if log_path is not None:
        try:
            tag_spotlight(rows)
        except Exception:
            pass
    return {"rows": len(rows), "logged": log_unders(rows, log_path, now)}


def tag_spotlight(rows: list[dict], broadcasts: dict | None = None) -> None:
    """Mark star-player props in spotlight games (popular team or national TV). Tracking only: the 'public likes the
    star's Over' idea has only a few days of graded props, so nothing is shown until it builds a record."""
    from . import spotlight
    by = {}
    for r in rows:
        if r.get("line") is not None:
            by.setdefault((r["sport"], str(r["stat"]).lower()), []).append(float(r["line"]))
    cut = {k: sorted(v)[min(len(v) - 1, int(STAR_PCTL * len(v)))] for k, v in by.items() if len(v) >= 5}
    bc_cache = {}
    for r in rows:
        k = (r["sport"], str(r["stat"]).lower())
        star = k in cut and r.get("line") is not None and float(r["line"]) >= cut[k]
        away, _, home = _game(r.get("game", "")).partition(" at ")
        pop = spotlight.popular_count(r["sport"], home, away) if r["sport"] in spotlight.POPULAR else 0
        if broadcasts is not None:
            bc = broadcasts.get((r["sport"], _game(r.get("game", ""))))
        else:
            key = (r["sport"], r["date"])
            if key not in bc_cache:
                try:
                    bc_cache[key] = spotlight.live_broadcasts(r["sport"], dt.date.fromisoformat(r["date"]))
                except Exception:
                    bc_cache[key] = {}
            bc = bc_cache[key].get(_game(r.get("game", "")))
        nat = spotlight.national_tv(bc)
        r["spotlight"] = {"star": bool(star), "popular": int(pop), "national": int(nat),
                          "hit": bool(star and (pop or nat))}


# --------------------------------------------------------------------------------------------- tracking + grading
def import_rows(path: Path | None = None) -> int:
    from . import tracking
    try:
        log = json.loads((path or LOG_FILE).read_text())
    except Exception:
        return 0
    n = 0
    for k, a in log.items():
        if not isinstance(a, dict) or a.get("line") is None:
            continue
        n += tracking.add({"key": f"propu|{k}", "source": SOURCE, "date": str(a.get("date", ""))[:10],
                           "sport": a.get("sport", ""), "game": a.get("game", ""), "market": "prop", "toward": "under",
                           "side_text": f"{a.get('player')} Under {a['line']:g} {a.get('stat')}", "line": float(a["line"]),
                           "price": float(a.get("price") or -110), "detected_at": a.get("logged_at", ""),
                           "tags": json.dumps({"player": a.get("player"), "stat": a.get("stat"),
                                               "model_projection": a.get("model_projection"), "gap": a.get("model_gap"),
                                               "price_assumed": a.get("price_assumed")}),
                           "note": "props under lean (unproven, tracking only)"})
        if (a.get("spotlight") or {}).get("hit"):
            n += tracking.add({"key": f"propspot|{k}", "source": SPOT_SOURCE, "date": str(a.get("date", ""))[:10],
                               "sport": a.get("sport", ""), "game": a.get("game", ""), "market": "prop", "toward": "under",
                               "side_text": f"{a.get('player')} Under {a['line']:g} {a.get('stat')}", "line": float(a["line"]),
                               "price": float(a.get("price") or -110), "detected_at": a.get("logged_at", ""),
                               "tags": json.dumps({"player": a.get("player"), "stat": a.get("stat"), "gap": a.get("model_gap"),
                                                   "spotlight": a.get("spotlight")}),
                               "note": "props spotlight Under (trial idea, tracking only)"})
    return n


def _box_for(sport: str, game: str, day: dt.date, fetch: bool, cache: dict):
    """(game_id, completed, player rows by normalized name) for the ESPN game matching 'Away at Home' on day (+-1)."""
    from .pipeline import load_sport
    from . import players
    if ("g", sport) not in cache:
        cache[("g", sport)] = load_sport(sport, day + dt.timedelta(days=1), with_lines=False, with_extras=False)
    g = cache[("g", sport)]
    away, _, home = _game(game).partition(" at ")
    for dd in (day, day - dt.timedelta(days=1), day + dt.timedelta(days=1)):
        x = g[(g.date.astype(str) == dd.isoformat())]
        for r in x.itertuples(index=False):
            hn, an = _game(getattr(r, "home_name", "")), _game(getattr(r, "away_name", ""))
            if (hn == home and an == away) or (hn == away and an == home):
                gid = str(r.game_id)
                if not bool(r.completed):
                    return gid, False, {}
                if fetch:
                    players.backfill(sport, [gid])
                if ("pg", sport) not in cache:
                    cache[("pg", sport)] = players.load(sport)
                pg = cache[("pg", sport)]
                rows = pg[pg.game_id.astype(str) == gid]
                if rows.empty and fetch:
                    cache[("pg", sport)] = pg = players.load(sport)
                    rows = pg[pg.game_id.astype(str) == gid]
                return gid, True, {_norm(n): r2 for n, r2 in zip(rows.name, rows.to_dict("records"))}
    return None, False, {}


def grade(line: float, val, dnp: bool) -> str:
    if dnp or val is None:
        return "V"
    return "P" if abs(val - line) < 1e-9 else ("W" if val < line else "L")


def settle(today: dt.date, fetch: bool = True) -> int:
    """Grade open props_under_lean rows whose game is final. Never touches other sources."""
    from . import tracking
    con = tracking.connect()
    df = pd.read_sql("SELECT * FROM tracked WHERE source IN (?, ?) AND result IS NULL", con, params=[SOURCE, SPOT_SOURCE])
    cache, n = {}, 0
    for r in df.itertuples(index=False):
        try:
            day = dt.date.fromisoformat(str(r.date)[:10])
            if day >= today:
                continue
            tags = json.loads(r.tags or "{}")
            col = STAT_COL.get((str(r.sport), str(tags.get("stat", "")).lower()))
            gid, done, box = _box_for(r.sport, r.game, day, fetch, cache)
            if not gid or not done or not box:
                continue
            p = box.get(_norm(tags.get("player")))
            dnp = p is None or bool(p.get("dnp")) or not (p.get("minutes") or 0) > 0
            val = None if p is None else p.get(col)
            res = grade(float(r.line), val, dnp)
            units = 0.0 if res in ("P", "V") else tracking._units(res, r.price)
            con.execute("UPDATE tracked SET result=?, units=?, settled_at=?, close_line=?, note=? WHERE key=?",
                        ("P" if res == "V" else res, units, dt.datetime.now(PT).isoformat(timespec="seconds"),
                         val if val is not None else None,
                         "void: did not play" if res == "V" else f"actual {val:g}", r.key))
            n += 1
        except Exception as e:  # one bad row never blocks the rest
            print(f"props under settle skipped {r.key}: {e!r}")
    con.commit()
    con.close()
    return n


# --------------------------------------------------------------------------------------------- historical check
def history_rows(repo: Path) -> list[dict]:
    """Every prop ever published in the data repo's player_props.json (git history), last pre-game snapshot kept."""
    import subprocess
    out = subprocess.run(["git", "-C", str(repo), "log", "--format=%H %cI", "--", "player_props.json"],
                         capture_output=True, text=True, check=True).stdout.split("\n")
    seen = {}
    for line in reversed([l for l in out if l.strip()]):
        sha, ts = line.split(" ", 1)
        try:
            doc = json.loads(subprocess.run(["git", "-C", str(repo), "show", f"{sha}:player_props.json"],
                                            capture_output=True, text=True, check=True).stdout)
        except Exception:
            continue
        when = dt.datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(PT)
        for p in doc.get("props", []):
            line_v = _f(p.get("line"))
            sport, stat = str(p.get("sport", "")).lower(), str(p.get("stat", "")).lower()
            if line_v is None or (sport, stat) not in STAT_COL:
                continue
            day = when.date() if when.hour >= 4 else when.date() - dt.timedelta(days=1)
            k = (day.isoformat(), sport, _norm(p.get("player")), stat)
            proj = _f(p.get("model_projection"))
            price = _f(p.get("price")) if str(p.get("side", "")).lower() == "under" else None
            seen[k] = {"date": k[0], "sport": sport, "game": p.get("game", ""), "player": p.get("player"), "stat": stat,
                       "line": line_v, "price": price if price is not None and abs(price) >= 100 else -110.0,
                       "model_gap": round(line_v - proj, 2) if proj is not None else None}
    return list(seen.values())


def props_under_backtest(repo: Path, today: dt.date, fetch: bool = True) -> dict:
    from . import tracking
    rows = history_rows(repo)
    cache, graded = {}, []
    for r in rows:
        day = dt.date.fromisoformat(r["date"])
        if day >= today:
            continue
        gid, done, box = _box_for(r["sport"], r["game"], day, fetch, cache)
        if not done or not box:
            continue
        p = box.get(_norm(r["player"]))
        dnp = p is None or bool(p.get("dnp")) or not (p.get("minutes") or 0) > 0
        res = grade(r["line"], None if p is None else p.get(STAT_COL[(r["sport"], r["stat"])]), dnp)
        if res == "V":
            continue
        graded.append({**r, "res": res, "units": 0.0 if res == "P" else tracking._units(res, r["price"])})
    g = pd.DataFrame(graded)
    out = {"props_seen": len(rows), "graded": int(len(g))}
    if g.empty:
        return out

    def rec(x):
        w, l = int((x.res == "W").sum()), int((x.res == "L").sum())
        return {"n": int(len(x)), "w": w, "l": l, "p": int((x.res == "P").sum()), "units": round(float(x.units.sum()), 2),
                "roi": round(100 * float(x.units.sum()) / max(1, w + l), 1), "under_win_pct": round(100 * w / max(1, w + l), 1)}
    out["all"] = rec(g)
    out["by_sport_stat"] = {f"{s}|{t}": rec(x) for (s, t), x in g.groupby(["sport", "stat"])}
    out["by_day"] = {d: rec(x) for d, x in g.groupby("date")}
    gg = g.dropna(subset=["model_gap"])
    out["model_gap"] = {f">={t:g}": rec(gg[gg.model_gap >= t]) for t in (-99, 0, 0.5, 1, 2) if len(gg[gg.model_gap >= t])}
    out["model_over_side"] = rec(gg[gg.model_gap < 0]) if len(gg[gg.model_gap < 0]) else None
    return out
