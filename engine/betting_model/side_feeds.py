"""injuries.json / player_props.json for the whole Pacific today+tomorrow slate, kept through the end of the PT day.

Dec 22 2026 parity audit:
  * run_daily.py only builds injuries.json and player_props.json for today's games, so tomorrow's games (29 on Dec 22
    evening) never had injury notes or props in these feeds;
  * feed.prune_started_side_feeds dropped started games, so evening runs shrank injuries from 10 games to 1 and props
    from 59 rows to 1.
Now:
  * add_tomorrow(): called at the end of export_slate_games.py (which already loads each sport once for today+tomorrow),
    adds tomorrow's injury notes and player props from the same free sources run_daily uses (ESPN, NBA official report,
    Covers, BartTorvik, FanDuel / Action Network prop pages). Never calls The Odds API.
  * retain_same_day(): called from feed.prune_started_side_feeds (every pipeline run). Rows for games that started today
    (Pacific) stay in the feeds until the end of the Pacific day, like closing.json keeps today's slate; rows whose tip
    is before today's Pacific midnight are dropped. Rows lost earlier the same day (before this change, or by a rewrite)
    are restored from today's published git history of the feed when the data repo checkout is available.
Everything fails softly: a problem here never stops the feeds.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import subprocess
from pathlib import Path
from zoneinfo import ZoneInfo

PT = ZoneInfo("America/Los_Angeles")
SIDE = {"injuries.json": "games", "player_props.json": "props"}
PROPS_CAP = 1500         # was 300: today + tomorrow + today's started games (feed.CAPS and validate_feeds follow)
_GIT_CACHE: dict = {}


def _now_utc(now=None) -> dt.datetime:
    now = now or dt.datetime.now(dt.timezone.utc)
    return now if now.tzinfo else now.replace(tzinfo=dt.timezone.utc)


def pt_day_start(now=None) -> dt.datetime:
    n = _now_utc(now).astimezone(PT)
    return dt.datetime.combine(n.date(), dt.time(0), tzinfo=PT)


def _key(sport, game) -> tuple[str, str]:
    import re
    return str(sport or "").upper(), re.sub(r"\s+", " ", str(game or "").replace(" @ ", " at ")).strip().lower()


def _read(p: Path):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def _write(p: Path, doc) -> None:
    tmp = Path(p).with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(p)


def tip_map(out_dir: Path) -> dict:
    """(sport, game) -> tip datetime (aware) from every feed that carries tip times, closing.json included."""
    from .feed import _game_key, _tip_dt
    tips = {}
    for name, key, field in (("closing.json", "games", "start_time"), ("odds_check.json", "games", "tip_time"),
                             ("lookahead.json", "games", "tip_time"), ("football_week.json", "games", "tip_time"),
                             ("games.json", "games", "tip_time")):
        doc = _read(Path(out_dir) / name)
        if not isinstance(doc, dict):
            continue
        for g in doc.get(key) or []:
            if not isinstance(g, dict):
                continue
            t = _tip_dt(g.get(field))
            if t is not None:
                tips[_game_key(g.get("sport"), g.get("game"))] = t
    return tips


def _row_tip(row, tips, now):
    from .feed import _game_key, _tip_any
    if not isinstance(row, dict):
        return None
    t = _tip_any(row.get("tip_time"), now) if row.get("tip_time") else None
    if t is not None:
        return t
    k = _game_key(row.get("sport"), row.get("game"))
    if k in tips:
        return tips[k]
    return _loose_tip(k, tips)


def _loose_tip(k, tips):
    """Tip for a row whose game name spells a team differently from the other feeds (e.g. 'Seattle U Redhawks' vs
    'Seattle Redhawks' in closing.json): same sport, and on each side one name contains the other."""
    sport, game = k
    if " at " not in game:
        return None
    norm_u = lambda x: " ".join(w for w in x.split() if w != "u")   # 'Seattle U Redhawks' vs 'Seattle Redhawks'
    a, h = (norm_u(x) for x in game.split(" at ", 1))
    for (sp, g2), t in tips.items():
        if sp != sport or " at " not in g2:
            continue
        a2, h2 = (norm_u(x) for x in g2.split(" at ", 1))
        if ((a in a2 or a2 in a) and (h in h2 or h2 in h)) or ((a in h2 or h2 in a) and (h in a2 or a2 in h)):
            return t   # either home/away order
    return _fuzzy_tip(k, tips)


# Dec 22 2026: college feeds spell some schools differently from closing.json ('NC State Wolfpack' vs 'North Carolina
# State Wolfpack', 'LIU Sharks' vs 'Long Island University Sharks', 'Grand Canyon Lopes' vs 'Antelopes', 'UT Martin' vs
# 'Tennessee-Martin'). Those rows never found a tip, so started games stayed as watchdog join warnings and rows from an
# earlier day could never be dropped. Fallback only, used when the exact and containment lookups find nothing.
_ALIAS = {"smu": "southern methodist", "ole miss": "mississippi", "pitt": "pittsburgh", "uconn": "connecticut"}


def _fold(x: str) -> str:
    import unicodedata
    x = unicodedata.normalize("NFKD", str(x)).encode("ascii", "ignore").decode().lower()
    x = x.replace("&", " and ").replace("-", " ")
    x = " ".join(re.sub(r"[^a-z0-9 ]", "", x).split())
    for k, v in _ALIAS.items():
        if x == k or x.startswith(k + " "):
            x = v + x[len(k):]
    return " ".join(w for w in x.split() if w != "u")


def _team_ok(a: str, b: str, college: bool) -> bool:
    import difflib
    if a == b:
        return True
    ta, tb = a.split(), b.split()
    if not ta or not tb:
        return False
    for x, y in ((ta, tb), (tb, ta)):   # initials: 'nc state wolfpack' / 'north carolina state wolfpack'
        if len(x[0]) >= 2 and len(y) > len(x) and "".join(w[0] for w in y[:len(x[0])]) == x[0] and x[1:] == y[len(x[0]):]:
            return True
    if ta[-1] != tb[-1]:
        if not college:
            return False
        if ta[:-1] == tb[:-1] and len(ta) >= 2:   # same school, nickname variant (antelopes/lopes, beach/49ers)
            return True
        return False
    if set(ta) <= set(tb) or set(tb) <= set(ta):
        return True
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.75


def _fuzzy_tip(k, tips):
    import re as _re
    sport, game = k
    if " at " not in game:
        return None
    college = sport in ("NCAAB", "NCAAF")
    a, h = (_fold(x) for x in game.split(" at ", 1))
    hits = []
    for (sp, g2), t in tips.items():
        if sp != sport or " at " not in g2:
            continue
        a2, h2 = (_fold(x) for x in g2.split(" at ", 1))
        if (_team_ok(a, a2, college) and _team_ok(h, h2, college)) or (_team_ok(a, h2, college) and _team_ok(h, a2, college)):
            hits.append(t)
    if hits and all(abs((t - hits[0]).total_seconds()) < 6 * 3600 for t in hits):
        return hits[0]   # only trust an unambiguous match
    return None


def _git_root(out_dir: Path) -> Path | None:
    d = Path(out_dir).resolve()
    return d if (d / ".git").exists() else None


def _board_now(out_dir: Path) -> set:
    from .feed import _game_key
    keys = set()
    for name in ("games.json", "football_week.json"):
        doc = _read(Path(out_dir) / name)
        if isinstance(doc, dict):
            keys |= {_game_key(g.get("sport"), g.get("game")) for g in doc.get("games") or [] if isinstance(g, dict)}
    return keys


def _today_history(repo: Path, name: str, now) -> list[dict]:
    """Rows published in <name> by commits since today's Pacific midnight (newest commit first)."""
    start = pt_day_start(now)
    ck = (str(repo), name, start.date().isoformat())
    if ck in _GIT_CACHE:
        return _GIT_CACHE[ck]
    rows: list[dict] = []
    try:
        log = subprocess.run(["git", "-C", str(repo), "log", "--format=%H", "--since", start.isoformat(), "--", name],
                             capture_output=True, text=True, timeout=30).stdout.split()
        # the working tree may be ahead of HEAD only by this run; HEAD's own version is included via the log
        for sha in log[:60]:
            txt = subprocess.run(["git", "-C", str(repo), "show", f"{sha}:{name}"], capture_output=True, text=True,
                                 timeout=30).stdout
            try:
                doc = json.loads(txt or "{}")
            except ValueError:
                continue
            rows.append(doc)
    except Exception:
        pass
    _GIT_CACHE[ck] = rows
    return rows


def _row_id(name: str, r: dict) -> tuple:
    if name == "injuries.json":
        return _key(r.get("sport"), r.get("game"))
    return _key(r.get("sport"), r.get("game")) + (str(r.get("player", "")).lower(), str(r.get("stat", "")).lower())


def retain_same_day(out_dir: Path, now=None, tips: dict | None = None) -> dict:
    """Keep injuries.json / player_props.json rows for games that started earlier today (Pacific) and drop rows from
    earlier Pacific days. Restores today's rows that are missing from the file from today's git history."""
    out_dir = Path(out_dir)
    now = _now_utc(now)
    start = pt_day_start(now)
    stats = {}
    tips_all = None
    repo = _git_root(out_dir)
    for name, key in SIDE.items():
        p = out_dir / name
        doc = _read(p)
        if not isinstance(doc, dict) or not isinstance(doc.get(key), list):
            continue
        if tips_all is None:
            tips_all = tip_map(out_dir)
            if tips:
                for k, v in tips.items():
                    tips_all.setdefault(k, v)
        rows = doc[key]
        keep, dropped = [], 0
        for r in rows:
            t = _row_tip(r, tips_all, now)
            if t is not None and t < start:
                dropped += 1
                continue
            keep.append(r)
        restored = 0
        if repo is not None:
            have = {_row_id(name, r) for r in keep if isinstance(r, dict)}
            games_have = {_key(r.get("sport"), r.get("game")) for r in keep if isinstance(r, dict)}
            for old in _today_history(repo, name, now):
                for r in old.get(key) or []:
                    if not isinstance(r, dict):
                        continue
                    rid = _row_id(name, r)
                    if rid in have:
                        continue
                    if name == "player_props.json" and r.get("line") is None:
                        continue   # hide line-less props (PROPS_NOLINE_PER_GAME = 0)
                    if name == "player_props.json" and _key(r.get("sport"), r.get("game")) in games_have:
                        continue   # the game still has current prop rows: do not mix in older lines for it
                    t = _row_tip(r, tips_all, now)
                    if t is None:
                        if _key(r.get("sport"), r.get("game")) not in _board_now(out_dir):
                            continue   # tip unknown and not on the board: cannot tell which day it belongs to
                    elif t < start or t > now:
                        continue   # only games that started today (upcoming games are rebuilt by the model runs)
                    keep.append(r)
                    have.add(rid)
                    restored += 1
        if dropped or restored:
            doc[key] = keep
            _write(p, doc)
        if dropped:
            stats[name.replace(".json", "") + "_previous_days_dropped"] = dropped
        if restored:
            stats[name.replace(".json", "") + "_same_day_restored"] = restored
    return stats


# ------------------------------------------------------------------------------------------- tomorrow
def _tomorrow_entries(sport: str, date: str, today: dt.date, games) -> tuple[list[dict], list[dict]]:
    """(injury entries, prop entries) for one sport on <date>, built like run_daily.py does for today."""
    import pandas as pd
    from .model import apply_inputs, components, finalize, load_params
    FOOTBALL = ("nfl", "ncaaf")
    prm = load_params(sport)
    comp = components(sport, games, date, prm, rested=True)
    if comp.empty:
        return [], []
    comp = apply_inputs(sport, comp, date)
    inj_entries: list[dict] = []
    inj_notes: list[dict] = []
    if sport in FOOTBALL:
        try:
            from .football import apply_live
            comp, f_entries, _ = apply_live(sport, games, comp, date, prm, weather_date=today.isoformat())
            inj_entries.extend(f_entries)
        except Exception as e:
            print(f"side feeds: football injuries skipped {sport} {date}: {e!r}")
    else:
        try:
            from .injuries import live_adjustments
            _, inj_notes = live_adjustments(sport, games, comp, date, prm)
            by_gid = {str(n["game_id"]): n["notes"] for n in inj_notes}
            for _, row in comp.iterrows():
                inj_entries.append({"sport": sport.upper(), "game": f"{row.away_name} at {row.home_name}",
                                    "notes": by_gid.get(str(row.game_id), [])})
        except Exception as e:
            print(f"side feeds: injuries skipped {sport} {date}: {e!r}")
    props: list[dict] = []
    if sport not in FOOTBALL:
        try:
            from .props import build_props
            from .config import REPORTS
            bts = sorted(Path(REPORTS).glob("props_backtest_*.json"))
            bt = json.loads(bts[-1].read_text()).get(sport) if bts else None
            props, _ = build_props(sport, games, comp, date, inj_notes, bt)
        except Exception as e:
            print(f"side feeds: props skipped {sport} {date}: {e!r}")
    return inj_entries, props


def add_tomorrow(date: str, out_dir: Path, load_games=None) -> dict:
    """Add tomorrow's (Pacific) injury notes and player props to injuries.json / player_props.json in out_dir.
    load_games(sport, today) -> games frame; defaults to pipeline.load_sport (memoised inside export_slate_games)."""
    from .results_feed import build_injuries, build_props_doc, carry_prop_lines
    from .ratings import add_rest
    out_dir = Path(out_dir)
    today = dt.date.fromisoformat(date)
    tomorrow = (today + dt.timedelta(days=1)).isoformat()
    if load_games is None:
        from .pipeline import load_sport as load_games
    inj_new, props_new, stats = [], [], {}
    for sport in ("nba", "nhl", "ncaab", "nfl", "ncaaf"):
        try:
            games = add_rest(load_games(sport, today))
        except Exception as e:
            print(f"side feeds: load failed {sport}: {e!r}")
            continue
        try:
            if games is None or games.empty or not (games["date"] == tomorrow).any():
                continue
            ie, pe = _tomorrow_entries(sport, tomorrow, today, games)
        except Exception as e:
            print(f"side feeds: tomorrow skipped {sport}: {e!r}")
            continue
        inj_new += ie
        props_new += pe
    # injuries: keep every current row, append tomorrow's games that are not listed yet
    ip = out_dir / "injuries.json"
    doc = _read(ip)
    if isinstance(doc, dict) and isinstance(doc.get("games"), list) and inj_new:
        have = {_key(g.get("sport"), g.get("game")) for g in doc["games"]}
        add = [g for g in build_injuries(inj_new)["games"] if _key(g["sport"], g["game"]) not in have]
        if add:
            doc["games"] = (doc["games"] + add)[:400]
            _write(ip, doc)
        stats["injuries_tomorrow_added"] = len(add)
    # props: tomorrow's rows replace older tomorrow rows for the same game; today's rows stay as they are
    pp = out_dir / "player_props.json"
    pdoc = _read(pp)
    if props_new:
        try:
            props_new, _ = carry_prop_lines(props_new, pdoc)
        except Exception:
            pass
        new_rows = build_props_doc(props_new)["props"]
        if isinstance(pdoc, dict) and isinstance(pdoc.get("props"), list):
            new_games = {_key(r["sport"], r["game"]) for r in new_rows}
            keep = [r for r in pdoc["props"] if _key(r.get("sport"), r.get("game")) not in new_games]
            pdoc["props"] = (keep + new_rows)[:PROPS_CAP]
            _write(pp, pdoc)
            stats["props_tomorrow_games"] = len(new_games)
            stats["props_tomorrow_rows"] = len(new_rows)
    return stats
