"""Shadow-only model trials (added 2026-12-22, owner-approved Dec 21, 2026).

Four outside-the-box angles that are TRACKED ONLY. Nothing here is read by pick selection, gating, ranking or bet
sizing: this module only reads graded plays and logged lines and returns Lab rows for results.json "trials.items"
(status "tracking only", the same status the site already shows for the low-major NCAAB tracking row).

  shadow_pinnacle_lag_window    a recreational book offered a line >= 0.5 pts better than Pinnacle, or a price worth
                                >= +2.0% EV against Pinnacle's no-vig fair price, when the play was logged
  shadow_nhl_goalie_travel      NHL: the opponent starts a backup goalie, or the opponent is on a back-to-back, playing
                                its 3rd game in 4 nights, or visiting Denver / Utah (altitude)
  shadow_ncaab_schedule_letdown NCAAB: the opponent plays its 3rd game in 5 days / on a back-to-back, or is coming off
                                an upset win (won its previous game as an underdog)
  shadow_nba_late_injury_fade   NBA: backing an underdog after the spread moved >= 2.5 pts against it since the open,
                                or after an injury-tagged big move against it

Each row compares the matched graded plays (New) with the other graded plays in the same comparison group (Old):
record, units, ROI and beat-the-close %. Promotion is never automatic.
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import re
import sqlite3
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HIST = ROOT / "history"
CACHE = ROOT / "data_cache"
STATUS = "tracking only"
STARTED = "2026-12-21"
MIN_PROMOTE = 30
RULE = (f"shadow-only (never changes picks or bet size): worth a live trial only if, over {MIN_PROMOTE}+ graded plays, "
        "its ROI beats the other plays by 2+ points and it beats the close more than 52% of the time")
SOURCES = ("daily_pick", "bet_alert", "locksai_flag")
SHARP_BOOKS = ("pinnacle", "circa", "bookmaker", "cris")
LAG_PTS = 0.5
LAG_EV = 0.02
NBA_MOVE = 2.5
ALTITUDE_NHL = {"COL", "UTA", "UTAH"}
SPREADS = ("spread", "puck line", "puck_line")

LABELS = {
    "shadow_pinnacle_lag_window": "Slow-book reaction window (stale soft-book line after Pinnacle moves)",
    "shadow_nhl_goalie_travel": "NHL backup goalie & 3-in-4 / altitude travel fatigue",
    "shadow_ncaab_schedule_letdown": "NCAAB schedule fatigue (3-in-5 / quick turnaround) & post-upset letdown",
    "shadow_nba_late_injury_fade": "Fading big late NBA injury spread overreactions",
    "shadow_cbb_luck_regression_fade": "CBB KenPom luck regression fade (fading high-luck teams, especially favorites)",
    "shadow_cbb_pace_mismatch_under": "CBB pace-mismatch Unders (slow-tempo team vs fast-tempo team)",
    "shadow_cbb_conf_home_dog": "CBB conference-play home underdogs vs ranked / name-brand visitors",
    "shadow_cbb_small_major_pinnacle_steam": "Mid- and low-major CBB Pinnacle steam (1.5+ pt Pinnacle move) vs slow US books",
}
CONTROLS = {
    "shadow_pinnacle_lag_window": "graded plays where no soft book was lagging Pinnacle",
    "shadow_nhl_goalie_travel": "all other graded NHL plays",
    "shadow_ncaab_schedule_letdown": "all other graded NCAAB plays",
    "shadow_nba_late_injury_fade": "all other graded NBA plays",
    "shadow_cbb_luck_regression_fade": "all other graded NCAAB spread / moneyline plays",
    "shadow_cbb_pace_mismatch_under": "all other graded NCAAB total plays",
    "shadow_cbb_conf_home_dog": "all other graded NCAAB spread / moneyline plays",
    "shadow_cbb_small_major_pinnacle_steam": "all other graded mid- and low-major NCAAB plays",
}
CBB_STARTED = "2026-12-22"
CBB_KEYS = ("shadow_cbb_luck_regression_fade", "shadow_cbb_pace_mismatch_under", "shadow_cbb_conf_home_dog",
            "shadow_cbb_small_major_pinnacle_steam")
HIGH_LUCK_RANK = 60          # KenPom luck rank 60 or better = among the luckiest ~16% of D-I
LUCK_FAV_MAX = 1.0           # "especially as favorites": the lucky team is favoured, or within a point of pick'em
SLOW_TEMPO_RANK = 316        # bottom 50 of ~365 D-I by KenPom AdjT
FAST_TEMPO_RANK = 50         # top 50 by KenPom AdjT
MAJOR_CONFS = {"ACC", "B10", "B12", "SEC", "BE"}   # name-brand visitors: power-conference teams
NAME_BRAND_RANK = 25         # visitor ranked in the AP/coaches top 25 (ESPN curatedRank) or KenPom top 25
STEAM_PTS = 1.5
STEAM_LAG_PTS = 0.5


# ------------------------------------------------------------------ small helpers
def _norm(s) -> str:
    return " ".join(str(s or "").lower().replace(".", "").replace("'", "").split())


def _ts(s) -> dt.datetime | None:
    s = str(s or "").strip()
    if not s or len(s) <= 10:
        return None
    try:
        t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    if t.tzinfo is None:
        t = t.replace(tzinfo=dt.timezone.utc)
    return t.astimezone(dt.timezone.utc)


def _american_p(a) -> float | None:
    try:
        a = float(str(a).replace("+", ""))
    except (TypeError, ValueError):
        return None
    if a == 0:
        return None
    return 100.0 / (a + 100.0) if a > 0 else -a / (-a + 100.0)


def _payout(a) -> float | None:
    try:
        a = float(a)
    except (TypeError, ValueError):
        return None
    if a == 0:
        return None
    return a / 100.0 if a > 0 else 100.0 / -a


def _f(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if v != v else v


ALIASES = {"uconn": "connecticut", "ualbany": "albany", "ut martin": "tennessee-martin", "nc state": "north carolina state",
           "texas am-cc": "texas am-corpus christi", "app state": "appalachian state", "ole miss": "mississippi", "miami": "miami fl", "pitt": "pittsburgh",
           "liu": "long island university", "siu edwardsville": "siu-edwardsville", "texas a&m-cc": "texas a&m-corpus christi",
           "unc": "north carolina", "lsu": "louisiana state", "smu": "southern methodist", "vcu": "virginia commonwealth",
           "unlv": "nevada-las vegas", "utep": "texas-el paso", "ucf": "central florida", "byu": "brigham young"}
DROP = {"fightin", "the"}
STATE = {"maryland": "md", "florida": "fl", "ohio": "oh", "pa": "pa"}


def _team(s) -> str:
    s = _norm(str(s or "").replace("&", ""))
    s = " ".join(STATE.get(w.strip("()"), w.strip("()")) for w in s.split() if w not in DROP)
    for a, b in ALIASES.items():
        if s == a or s.startswith(a + " "):
            s = b + s[len(a):]
            break
    return s


def _same_team(a: str, b: str) -> bool:
    if not a or not b:
        return False
    if a == b:
        return True
    ta, tb = a.split(), b.split()
    # "grand canyon lopes" vs "grand canyon antelopes": same school words, nickname differs
    n = 0
    for x, y in zip(ta, tb):
        if x != y:
            break
        n += 1
    return n >= 2 or (n == 1 and len(ta) == 2 and len(tb) == 2 and ta[0] == tb[0] and len(ta[0]) >= 5)


def _sides(game: str) -> tuple[str, str]:
    parts = re.split(r"\s+at\s+|\s+@\s+", str(game or ""), maxsplit=1)
    return (_team(parts[0]), _team(parts[1])) if len(parts) == 2 else ("", "")


def _sharp(book) -> bool:
    b = str(book or "").lower()
    return any(s in b for s in SHARP_BOOKS)


# ------------------------------------------------------------------ line history (box sqlite + committed backup copy)
def _line_rows() -> tuple[list[tuple], list[tuple]]:
    from .linehistory import CONS_COLS, BOOK_COLS
    cons, snaps = [], []
    db = HIST / "lines.sqlite"
    if db.exists():
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            tabs = {n for (n,) in con.execute("select name from sqlite_master where type='table'")}
            if "cons" in tabs:
                cons += con.execute(f"select {', '.join(CONS_COLS)} from cons").fetchall()
            if "snaps" in tabs:
                snaps += con.execute(f"select {', '.join(BOOK_COLS)} from snaps").fetchall()
            con.close()
        except sqlite3.Error:
            pass
    bk = HIST / "backup_lines.json.gz"
    files = ([bk] if bk.exists() else []) + sorted((HIST / "near_close").glob("*.json.gz"))
    for bk in files:
        try:
            b = json.loads(gzip.decompress(bk.read_bytes()))
            ci = [b["cons_cols"].index(c) for c in CONS_COLS]
            bi = [b["book_cols"].index(c) for c in BOOK_COLS]
            cons += [tuple(r[i] for i in ci) for r in b.get("cons", [])]
            snaps += [tuple(r[i] for i in bi) for r in b.get("snaps", [])]
        except Exception:
            pass
    return cons, snaps


class Lines:
    # CONS: ts0 sport1 an_id2 start3 home4 away5 ... spread_home8 ... open_spread_home15
    # SNAP: ts0 sport1 an_id2 book3 spread_home4 sh_odds5 sa_odds6 ml_home7 ml_away8 total9 over10 under11
    def __init__(self, cons: list[tuple] | None = None, snaps: list[tuple] | None = None):
        if cons is None or snaps is None:
            c2, s2 = _line_rows()
            cons = c2 if cons is None else cons
            snaps = s2 if snaps is None else snaps
        self.cons: dict[int, list] = defaultdict(list)
        self.snaps: dict[int, list] = defaultdict(list)
        self.names: dict[int, tuple[str, str]] = {}
        seen = set()
        for r in cons:
            k = (r[0], r[2])
            if k in seen:
                continue
            seen.add(k)
            try:
                aid = int(r[2])
            except (TypeError, ValueError):
                continue
            self.cons[aid].append(r)
            self.names[aid] = (_team(r[5]), _team(r[4]))
        seen = set()
        for r in snaps:
            k = (r[0], r[2], r[3])
            if k in seen:
                continue
            seen.add(k)
            try:
                self.snaps[int(r[2])].append(r)
            except (TypeError, ValueError):
                pass
        for d in (self.cons, self.snaps):
            for v in d.values():
                v.sort(key=lambda r: str(r[0]))

    def an_id_for(self, row: dict) -> int | None:
        if row.get("an_id") is not None:
            try:
                return int(row["an_id"])
            except (TypeError, ValueError):
                pass
        want = _sides(row.get("game"))
        for aid, nm in self.names.items():
            if nm == want:
                return aid
        return None

    def consensus_at(self, aid: int | None, when: dt.datetime | None):
        rows = [r for r in (self.cons.get(aid) or []) if _f(r[8]) is not None] if aid is not None else []
        if not rows:
            return None
        if when is None:
            return rows[0]
        i = bisect_right([str(r[0]) for r in rows], when.strftime("%Y-%m-%dT%H:%M:%SZ"))
        if i > 0:
            return rows[i - 1]
        t = _ts(rows[0][0])
        return rows[0] if t is not None and (t - when).total_seconds() <= 2 * 3600 else None

    def books_near(self, aid: int | None, when: dt.datetime | None, tol_h: float = 3.0) -> dict:
        rows = self.snaps.get(aid) if aid is not None else None
        if not rows:
            return {}
        out = {}
        for r in rows:
            t = _ts(r[0])
            if when is not None and t is not None:
                gap = (when - t).total_seconds() / 3600
                if gap < -0.25 or gap > tol_h:
                    continue
            out[r[3]] = r
        return out


class Pinnacle:
    # row: ts0 sport1 home2 away3 spread_home4 spread_odds5 spread_other_odds6 total7 over8 under9 ml_home10 ml_away11
    def __init__(self, rows: list[tuple] | None = None):
        if rows is None:
            rows = []
            db = HIST / "sharp_lines.sqlite"
            if db.exists():
                try:
                    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
                    rows = con.execute("select ts, sport, home, away, spread_home, spread_odds, spread_other_odds, total, "
                                       "over_odds, under_odds, ml_home, ml_away from ref where book='Pinnacle'").fetchall()
                    con.close()
                except sqlite3.Error:
                    rows = []
        self.by_game: dict[tuple, list] = defaultdict(list)
        for r in rows:
            self.by_game[(str(r[1]).lower(), _team(r[3]), _team(r[2]))].append(r)
        for v in self.by_game.values():
            v.sort(key=lambda r: str(r[0]))

    def at(self, sport: str, game: str, when: dt.datetime | None):
        rows = self.by_game.get((str(sport).lower(),) + _sides(game))
        if not rows:
            return None
        if when is None:
            return rows[-1]
        i = bisect_right([str(r[0]) for r in rows], when.strftime("%Y-%m-%dT%H:%M:%SZ"))
        if i > 0:
            t = _ts(rows[i - 1][0])
            if t is None or (when - t).total_seconds() <= 6 * 3600:
                return rows[i - 1]
        if i < len(rows):
            t = _ts(rows[i][0])
            if t is not None and (t - when).total_seconds() <= 3600:
                return rows[i]
        return None


# ------------------------------------------------------------------ schedules (ESPN scoreboards already cached)
_SCHED: dict[str, object] = {}


def schedule(sport: str):
    if sport in _SCHED:
        return _SCHED[sport]
    g = None
    try:
        from .data import fetch_games
        start = {"nhl": "2026-09-15", "nba": "2026-10-15"}.get(sport, "2026-11-01")
        end = (dt.date.today() + dt.timedelta(days=1)).isoformat()
        g = fetch_games(sport, start, end)
        if g is not None and g.empty:
            g = None
    except Exception:
        g = None
    _SCHED[sport] = g
    return g


def team_logs(g) -> dict[str, list[dict]]:
    logs: dict[str, list[dict]] = defaultdict(list)
    for r in g.sort_values("start_utc").itertuples():
        for side in ("home", "away"):
            m = None
            if r.completed and r.home_score == r.home_score and r.away_score == r.away_score:
                m = (r.home_score - r.away_score) * (1 if side == "home" else -1)
            logs[str(getattr(r, f"{side}_id"))].append({"game_id": str(r.game_id), "date": str(r.date), "side": side,
                                                        "margin": m})
    return logs


def _team_cached(fn):
    from functools import lru_cache, wraps
    cached = lru_cache(maxsize=32768)(fn)

    @wraps(fn)
    def wrapper(s):
        if isinstance(s, str):
            return cached(s)
        return fn(s)
    return wrapper


_team = _team_cached(_team)


_FIND_INDEX: dict = {}


def _game_index(g):
    """Index each schedule by Pacific date once, instead of scanning a whole season for every play."""
    cols = ["date", "away_name", "home_name", "game_id"]
    # Keep a reference and detect replacement/mutation of the matched columns.
    signature = (len(g), g.shape[1], tuple(g["date"].tolist()), tuple(g["away_name"].tolist()),
                 tuple(g["home_name"].tolist()), tuple(g["game_id"].tolist()))
    key = id(g)
    hit = _FIND_INDEX.get(key)
    if hit is not None and hit[0] is g and hit[1] == signature:
        return hit[2]
    by_day = defaultdict(list)
    for pos, r in enumerate(g.itertuples()):
        try:
            d = dt.date.fromisoformat(str(r.date))
        except ValueError:
            continue
        by_day[d].append((pos, r, _team(r.away_name), _team(r.home_name)))
    if len(_FIND_INDEX) >= 8:
        _FIND_INDEX.clear()
    _FIND_INDEX[key] = (g, signature, by_day)
    return by_day


def find_game(g, row: dict, an_id: int | None, lines: "Lines | None"):
    if g is None:
        return None
    away, home = _sides(row.get("game"))
    if lines is not None and an_id in lines.names:
        away, home = lines.names[an_id]
    try:
        d0 = dt.date.fromisoformat(str(row.get("date"))[:10])
    except ValueError:
        return None
    index = _game_index(g)
    candidates = []
    for off in range(-2, 3):
        try:
            day = d0 + dt.timedelta(days=off)
        except OverflowError:
            continue
        for pos, r, a, h in index.get(day, ()):
            candidates.append((pos, r, a, h, abs(off)))
    candidates.sort(key=lambda x: x[0])
    best = None
    for _, r, a, h, dd in candidates:
        exact = a == away and h == home
        swapped = a == home and h == away
        loose = _same_team(a, away) and _same_team(h, home)
        if not (exact or swapped or loose):
            continue
        score = (0 if exact else 1, dd)
        if best is None or score < best[0]:
            best = (score, r)
    return best[1] if best else None


def _days(a: str, b: str) -> int:
    return (dt.date.fromisoformat(str(a)[:10]) - dt.date.fromisoformat(str(b)[:10])).days


def schedule_spot(logs: dict, team: str, game_id: str, span_days: int, n_games: int) -> dict:
    out = {"b2b": False, "dense": False, "prev": None, "found": False}
    L = logs.get(str(team)) or []
    idx = next((i for i, x in enumerate(L) if x["game_id"] == str(game_id)), None)
    if idx is None:
        return out
    out["found"] = True
    cur = L[idx]["date"]
    prior = L[:idx]
    if prior:
        out["prev"] = prior[-1]
        out["b2b"] = _days(cur, prior[-1]["date"]) == 1
    out["dense"] = 1 + sum(1 for x in prior if 0 <= _days(cur, x["date"]) <= span_days - 1) >= n_games
    return out


# ------------------------------------------------------------------ NHL goalies
def nhl_goalie_starts() -> dict[tuple[str, str], str]:
    out = {}
    d = CACHE / "espn_nhl_sb"
    if not d.exists():
        return out
    for p in d.glob("*.json*"):
        try:
            raw = p.read_bytes()
            try:
                j = json.loads(gzip.decompress(raw))
            except Exception:
                j = json.loads(raw)
        except Exception:
            continue
        for ev in j.get("events", []) or []:
            for comp in ev.get("competitions", []) or []:
                for t in comp.get("competitors", []) or []:
                    for pr in t.get("probables", []) or []:
                        nm = (pr.get("athlete") or {}).get("displayName")
                        if pr.get("name") == "probableStartingGoalie" and nm:
                            out[(str(ev.get("id")), str((t.get("team") or {}).get("id")))] = nm
    return out


def backup_flags(g, starts: dict, max_share: float = 0.35, min_prior: int = 5) -> dict:
    # backup = the starting goalie made at most max_share of the team's earlier starts this season
    flags = {}
    cnt: dict[str, Counter] = defaultdict(Counter)
    for r in g.sort_values("start_utc").itertuples():
        for side in ("home", "away"):
            tid = str(getattr(r, f"{side}_id"))
            nm = starts.get((str(r.game_id), tid))
            if not nm:
                continue
            n = sum(cnt[tid].values())
            if n >= min_prior:
                flags[(str(r.game_id), tid)] = cnt[tid][nm] / n <= max_share
            cnt[tid][nm] += 1
    return flags


# ------------------------------------------------------------------ detectors (True / False / None = cannot tell)
def lag_match(row: dict, lines: Lines, pin: Pinnacle) -> bool | None:
    when = _ts(row.get("detected_at"))
    mk, toward = str(row.get("market") or "").lower(), str(row.get("toward") or "").lower()
    p = pin.at(row.get("sport"), row.get("game"), when)
    if p is None:
        return None
    fair = None
    if mk == "moneyline":
        a, b = _american_p(p[10]), _american_p(p[11])
        if a and b:
            fair = (a if toward == "home" else b) / (a + b)
    elif mk in SPREADS:
        a, b = _american_p(p[5]), _american_p(p[6])
        if a and b:
            fair = (a if toward == "home" else b) / (a + b)
    elif mk == "total":
        a, b = _american_p(p[8]), _american_p(p[9])
        if a and b:
            fair = (a if toward == "over" else b) / (a + b)
    pin_line = None
    if mk in SPREADS and _f(p[4]) is not None:
        pin_line = _f(p[4]) * (1 if toward == "home" else -1)
    elif mk == "total":
        pin_line = _f(p[7])
    offers = []
    if not _sharp(row.get("book")):
        offers.append((_f(row.get("line")), _f(row.get("price"))))
    aid = lines.an_id_for(row)
    try:
        from .actionnetwork import BOOKS
    except Exception:
        BOOKS = {}
    for bid, s in lines.books_near(aid, when).items():
        if _sharp(BOOKS.get(bid, bid)) or bid in (15, 30):
            continue
        if mk in SPREADS:
            sh = _f(s[4])
            offers.append((None if sh is None else sh * (1 if toward == "home" else -1),
                           _f(s[5]) if toward == "home" else _f(s[6])))
        elif mk == "total":
            offers.append((_f(s[9]), _f(s[10]) if toward == "over" else _f(s[11])))
        elif mk == "moneyline":
            offers.append((None, _f(s[7]) if toward == "home" else _f(s[8])))
    checked = False
    for ol, op in offers:
        if pin_line is not None and ol is not None and mk != "moneyline":
            checked = True
            better = (pin_line - ol) if (mk == "total" and toward == "over") else (ol - pin_line)
            if better >= LAG_PTS - 1e-9:
                return True
            if abs(ol - pin_line) > 1e-9:
                continue          # a worse number is not rescued by its price
        if fair and op is not None:
            pay = _payout(op)
            if pay is not None:
                checked = True
                if fair * pay - (1 - fair) >= LAG_EV - 1e-9:
                    return True
    return False if checked else None


def _team_and_opp(row: dict, game):
    toward = str(row.get("toward") or "").lower()
    if toward == "home":
        return str(game.home_id), str(game.away_id)
    if toward == "away":
        return str(game.away_id), str(game.home_id)
    return None, None


def nhl_match(row: dict, game, logs: dict, backups: dict) -> bool | None:
    if game is None:
        return None
    gid = str(game.game_id)
    _, opp = _team_and_opp(row, game)
    opps = [opp] if opp is not None else [str(game.home_id), str(game.away_id)]
    for o in opps:
        if backups.get((gid, o)):
            return True
        spot = schedule_spot(logs, o, gid, 4, 3)
        if spot["b2b"] or spot["dense"]:
            return True
        if o == str(game.away_id) and str(game.home_abbr) in ALTITUDE_NHL:
            return True
    return False


def ncaab_lines() -> dict[str, float]:
    db = CACHE / "hist_lines.sqlite"
    out = {}
    if db.exists():
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            for gid, sp in con.execute("select game_id, spread_home from lines where sport='ncaab' and spread_home is not null"):
                out[str(gid)] = float(sp)
            con.close()
        except sqlite3.Error:
            pass
    return out


def ncaab_match(row: dict, game, logs: dict, closes: dict) -> bool | None:
    if game is None:
        return None
    gid = str(game.game_id)
    _, opp = _team_and_opp(row, game)
    opps = [opp] if opp is not None else [str(game.home_id), str(game.away_id)]
    for o in opps:
        spot = schedule_spot(logs, o, gid, 5, 3)
        if spot["b2b"] or spot["dense"]:
            return True
        prev = spot["prev"]
        if prev and prev.get("margin") is not None and prev["margin"] > 0:
            sp = closes.get(prev["game_id"])
            if sp is not None and (sp if prev["side"] == "home" else -sp) > 0:
                return True           # opponent won its previous game as an underdog: letdown risk
    return False


def nba_match(row: dict, lines: Lines, injury_games: set) -> bool | None:
    mk, toward = str(row.get("market") or "").lower(), str(row.get("toward") or "").lower()
    if mk == "total" or toward not in ("home", "away"):
        return False
    line, price = _f(row.get("line")), _f(row.get("price"))
    dog = (mk in SPREADS and line is not None and line > 0) or (mk == "moneyline" and price is not None and price > 0)
    if not dog:
        return False
    aid = lines.an_id_for(row)
    sgn = 1 if toward == "home" else -1
    rows_all = lines.cons.get(aid) or [] if aid is not None else []
    op = next((_f(r[15]) for r in rows_all if _f(r[15]) is not None), None)
    if mk in SPREADS and line is not None and op is not None:
        # the spread we bet vs the opening spread, from our side
        side_open = op * sgn
        moved_against = line - side_open          # our side's spread grew since the open = moved against us
    else:
        c = lines.consensus_at(aid, _ts(row.get("detected_at")))
        if c is None or op is None:
            return None
        now = _f(c[8])
        if now is None:
            return None
        moved_against = now * sgn - op * sgn     # home spread rises when the market moves toward the away team
    if moved_against >= NBA_MOVE - 1e-9:
        return True
    return bool(aid in injury_games and moved_against > 0)


def injury_move_games() -> set:
    out = set()
    try:
        con = sqlite3.connect(f"file:{HIST / 'tracking.sqlite'}?mode=ro", uri=True)
        for aid, tags in con.execute("select an_id, tags from tracked where source='big_move' and sport='nba'"):
            if aid is not None and "injury_news" in str(tags or ""):
                out.add(int(aid))
        con.close()
    except sqlite3.Error:
        pass
    return out


def _play_books() -> dict[int, str]:
    out = {}
    try:
        con = sqlite3.connect(f"file:{ROOT / 'bets' / 'bets.sqlite'}?mode=ro", uri=True)
        for i, note in con.execute("select id, note from bets"):
            m = re.search(r";\s*([^;]+)$", str(note or ""))
            if m:
                out[int(i)] = m.group(1).strip()
        con.close()
    except sqlite3.Error:
        pass
    return out


def graded_rows() -> list[dict]:
    from . import scorecard
    books = _play_books()
    rows = [dict(r) for r in scorecard.load_rows() if r["source"] in SOURCES]
    idx = defaultdict(list)
    try:
        con = sqlite3.connect(f"file:{HIST / 'tracking.sqlite'}?mode=ro", uri=True)
        for src, d, g, mk, tw, ln, aid, det in con.execute(
                "select source, date, game, market, toward, line, an_id, detected_at from tracked "
                "where result in ('W','L','P') order by detected_at"):
            idx[(src, str(d), str(g), str(mk), str(tw), None if ln is None else round(float(ln), 2))].append((aid, det))
        con.close()
    except sqlite3.Error:
        pass
    used = Counter()
    for r in rows:
        kk = (r["source"], str(r["date"]), str(r["game"]), str(r["market"]), str(r["toward"]),
              None if r.get("line") is None else round(float(r["line"]), 2))
        L = idx.get(kk) or []
        if L:
            aid, det = L[min(used[kk], len(L) - 1)]
            used[kk] += 1
            r["an_id"], r["detected_at"] = aid, det
        m = re.search(r"id (\d+)", str(r.get("note") or ""))
        if m and int(m.group(1)) in books:
            r["book"] = books[int(m.group(1))]
    return rows


def evaluate(rows: list[dict] | None = None) -> dict[str, dict]:
    rows = graded_rows() if rows is None else rows
    lines = Lines()
    pin = Pinnacle()
    out = {k: {"matched": [], "rest": [], "unknown": 0} for k in LABELS}

    def put(key, r, m):
        if m is None:
            out[key]["unknown"] += 1
        elif m:
            out[key]["matched"].append(r)
        else:
            out[key]["rest"].append(r)

    for r in rows:
        put("shadow_pinnacle_lag_window", r, lag_match(r, lines, pin))

    nhl = [r for r in rows if str(r.get("sport") or "").lower() == "nhl"]
    if nhl:
        g = schedule("nhl")
        logs = team_logs(g) if g is not None else {}
        backups = backup_flags(g, nhl_goalie_starts()) if g is not None else {}
        for r in nhl:
            put("shadow_nhl_goalie_travel", r, nhl_match(r, find_game(g, r, lines.an_id_for(r), lines), logs, backups))

    nc = [r for r in rows if str(r.get("sport") or "").lower() == "ncaab"]
    if nc:
        g = schedule("ncaab")
        logs = team_logs(g) if g is not None else {}
        closes = ncaab_lines()
        if not closes and g is not None:
            try:
                from .data import fetch_historical_lines
                L = fetch_historical_lines("ncaab", [str(x) for x in g[g.completed].game_id])
                closes = {str(a): float(b) for a, b in zip(L.game_id, L.spread_home) if b is not None and b == b}
            except Exception:
                closes = {}
        for r in nc:
            put("shadow_ncaab_schedule_letdown", r, ncaab_match(r, find_game(g, r, lines.an_id_for(r), lines), logs, closes))

    inj = injury_move_games()
    for r in rows:
        if str(r.get("sport") or "").lower() == "nba":
            put("shadow_nba_late_injury_fade", r, nba_match(r, lines, inj))
    try:
        evaluate_cbb(rows, out, lines, pin)
    except Exception as ex:
        print("CBB shadow trials skipped:", repr(ex)[:160])
        for k in CBB_KEYS:
            out.setdefault(k, {"matched": [], "rest": [], "unknown": 0})
    return out


def _fmt(rec: dict) -> str:
    s = f"{rec['wins']}-{rec['losses']}-{rec['pushes']}, {rec['units']} units"
    if rec.get("roi"):
        s += f", {rec['roi']} ROI"
    if rec.get("clv_pct"):
        s += f", beat the close {rec['clv_pct']}"
    return s


def items(rows: list[dict] | None = None) -> list[dict]:
    from . import scorecard
    try:
        ev = evaluate(rows)
    except Exception as ex:          # tracking must never break results.json
        print("shadow trials skipped:", repr(ex)[:160])
        ev = {k: {"matched": [], "rest": [], "unknown": 0} for k in LABELS}
    out = []
    for key in LABELS:
        e = ev[key]
        trec, crec = scorecard._rec(e["matched"]), scorecard._rec(e["rest"])
        if trec["plays"] or crec["plays"]:
            evidence = (f"tracked graded plays so far: matched {trec['plays']} ({_fmt(trec)}) vs other plays "
                        f"{crec['plays']} ({_fmt(crec)})")
        else:
            evidence = "no graded plays matched yet; tracking starts with the next graded plays"
        if e["unknown"]:
            evidence += f"; {e['unknown']} play{'s' if e['unknown'] != 1 else ''} could not be checked (needed line or schedule data missing)"
        evidence += (". Shadow-only, added Dec 22, 2026." if key in CBB_KEYS
                     else ". Shadow-only, approved by the owner on Dec 21, 2026.")
        out.append({"key": key, "label": LABELS[key], "status": STATUS,
                    "started": CBB_STARTED if key in CBB_KEYS else STARTED, "control": CONTROLS[key],
                    "rule": RULE, "evidence": evidence, "control_rec": crec, "trial_rec": trec})
    return out


# ------------------------------------------------------------------ CBB shadow trials (2026-12-22, tracking only)
_KP: dict = {}


def kenpom_lookup():
    """(index, lookup) from the cached KenPom ratings; lookup(name) -> record or None. Empty if no cache."""
    if "idx" not in _KP:
        try:
            from . import kenpom
            from .ncaab_backup import _kp_team, kenpom_index
            idx = kenpom_index(kenpom.cached().get("teams") or {})
        except Exception:
            idx, _kp_team = {}, None
        _KP["idx"] = idx
        _KP["find"] = (lambda *names: _kp_team(idx, [n for n in names if n])) if _kp_team else (lambda *n: None)
    return _KP["idx"], _KP["find"]


def espn_game_flags() -> dict:
    """{game_id: {"conf": bool, "neutral": bool, "rank_home": int|None, "rank_away": int|None}} from cached ESPN scoreboards."""
    out = {}
    for f in list((CACHE / "espn_ncaab_sb").glob("*.gz")) + list((CACHE / "espn_ncaab_sb_x").glob("*.gz")):
        try:
            d = json.loads(gzip.decompress(f.read_bytes()))
        except Exception:
            continue
        for e in d.get("events", []) or []:
            try:
                comp = e["competitions"][0]
                rec = {"conf": bool(comp.get("conferenceCompetition")), "neutral": bool(comp.get("neutralSite")),
                       "rank_home": None, "rank_away": None}
                for c in comp.get("competitors", []):
                    rk = (c.get("curatedRank") or {}).get("current")
                    rk = int(rk) if rk and int(rk) <= 25 else None
                    if c.get("homeAway") == "home":
                        rec["rank_home"] = rk
                    elif c.get("homeAway") == "away":
                        rec["rank_away"] = rk
                out[str(e.get("id"))] = rec
            except Exception:
                continue
    return out


def _game_teams(game) -> tuple:
    return (str(getattr(game, "home", "")), str(getattr(game, "home_name", ""))), \
        (str(getattr(game, "away", "")), str(getattr(game, "away_name", "")))


def luck_fade_match(row: dict, game, kp_find, close_home: float | None) -> bool | None:
    """Bet against a high-luck team (KenPom luck rank <= HIGH_LUCK_RANK) that is favoured or near pick'em."""
    mk, tw = str(row.get("market") or "").lower(), str(row.get("toward") or "").lower()
    if mk == "total" or tw not in ("home", "away"):
        return "skip"
    if game is None:
        return None
    home, away = _game_teams(game)
    opp = away if tw == "home" else home
    rec = kp_find(*opp)
    if not rec or rec.get("luck_rank") is None:
        return None
    if rec["luck_rank"] > HIGH_LUCK_RANK:
        return False
    # opponent's spread: positive = opponent is the underdog
    sp = close_home
    if sp is None:
        sp = _f(row.get("line")) if mk in SPREADS and tw == "home" else (None if _f(row.get("line")) is None else -_f(row.get("line")))
    if sp is None:
        return None
    opp_spread = sp if tw == "away" else -sp      # tw == home -> opponent is away
    return bool(opp_spread <= LUCK_FAV_MAX)


def pace_under_match(row: dict, game, kp_find) -> bool | None:
    if str(row.get("market") or "").lower() != "total":
        return "skip"
    if game is None:
        return None
    home, away = _game_teams(game)
    h, a = kp_find(*home), kp_find(*away)
    if not h or not a or h.get("adj_t_rank") is None or a.get("adj_t_rank") is None:
        return None
    mismatch = (h["adj_t_rank"] >= SLOW_TEMPO_RANK and a["adj_t_rank"] <= FAST_TEMPO_RANK) or \
               (a["adj_t_rank"] >= SLOW_TEMPO_RANK and h["adj_t_rank"] <= FAST_TEMPO_RANK)
    if str(row.get("toward") or "").lower() != "under":
        return False
    return bool(mismatch)


def conf_home_dog_match(row: dict, game, flags: dict, kp_find) -> bool | None:
    mk, tw = str(row.get("market") or "").lower(), str(row.get("toward") or "").lower()
    if mk == "total":
        return "skip"
    if game is None:
        return None
    f = flags.get(str(game.game_id))
    if f is None:
        return None
    if tw != "home" or not f["conf"] or f["neutral"] or bool(getattr(game, "neutral", False)):
        return False
    home_sp = _f(getattr(game, "spread_home", None))
    if home_sp is None and mk in SPREADS:
        home_sp = _f(row.get("line"))
    if home_sp is None:
        ml = _f(getattr(game, "ml_home", None))
        if ml is None:
            return None
        dog = ml > 0
    else:
        dog = home_sp > 0
    if not dog:
        return False
    away = _game_teams(game)[1]
    rec = kp_find(*away)
    major = rec is not None and str(rec.get("conf") or "") in MAJOR_CONFS
    name_brand = (f.get("rank_away") is not None) or major or (rec is not None and rec.get("rank") is not None
                                                              and rec["rank"] <= NAME_BRAND_RANK)
    return bool(name_brand)


def pinnacle_steam_match(row: dict, game, pin: "Pinnacle", lines: "Lines", tier_fn) -> bool | None:
    """Mid/low-major game where Pinnacle moved 1.5+ pts toward the play's side and the US book still lags by 0.5+."""
    if game is None:
        return None
    home, away = _game_teams(game)
    try:
        tier = tier_fn(home[1] or home[0], away[1] or away[0])
    except Exception:
        tier = None
    if tier is None:
        return None
    if tier not in ("mid", "low"):
        return "skip"
    mk, tw = str(row.get("market") or "").lower(), str(row.get("toward") or "").lower()
    when = _ts(row.get("detected_at"))
    rows = pin.by_game.get(("ncaab",) + _sides(row.get("game"))) or \
        pin.by_game.get(("ncaab",) + _sides(row.get("game"))[::-1])
    if not rows:
        return None
    if when is not None:
        rows = [r for r in rows if (_ts(r[0]) or when) <= when]
    if len(rows) < 2:
        return None
    col = 7 if mk == "total" else 4
    if mk == "moneyline":
        return None
    a, b = _f(rows[0][col]), _f(rows[-1][col])
    if a is None or b is None:
        return None
    move = b - a                                   # home spread: negative = toward home; total: negative = toward under
    if mk == "total":
        toward_play = -move if tw == "over" else move
    else:
        toward_play = -move if tw == "home" else move
    if toward_play < STEAM_PTS - 1e-9:
        return False
    line = _f(row.get("line"))
    if line is None or _sharp(row.get("book")):
        return False
    pin_side = b if mk == "total" else (b if tw == "home" else -b)
    better = (pin_side - line) if (mk == "total" and tw == "over") else (line - pin_side)
    return bool(better >= STEAM_LAG_PTS - 1e-9)


def evaluate_cbb(rows: list[dict], out: dict, lines: "Lines", pin: "Pinnacle") -> None:
    nc = [r for r in rows if str(r.get("sport") or "").lower() == "ncaab"]
    for k in CBB_KEYS:
        out.setdefault(k, {"matched": [], "rest": [], "unknown": 0})
    if not nc:
        return

    def put(key, r, m):
        if m == "skip":
            return
        if m is None:
            out[key]["unknown"] += 1
        elif m:
            out[key]["matched"].append(r)
        else:
            out[key]["rest"].append(r)
    g = schedule("ncaab")
    _, kp_find = kenpom_lookup()
    flags = espn_game_flags()
    try:
        from .ncaab_tiers import game_tier
    except Exception:
        game_tier = lambda h, a: None
    for r in nc:
        game = find_game(g, r, lines.an_id_for(r), lines)
        close_home = _f(getattr(game, "spread_home", None)) if game is not None else None
        put("shadow_cbb_luck_regression_fade", r, luck_fade_match(r, game, kp_find, close_home))
        put("shadow_cbb_pace_mismatch_under", r, pace_under_match(r, game, kp_find))
        put("shadow_cbb_conf_home_dog", r, conf_home_dog_match(r, game, flags, kp_find))
        put("shadow_cbb_small_major_pinnacle_steam", r, pinnacle_steam_match(r, game, pin, lines, game_tier))
