"""BartTorvik player-level stats for NCAAB injury impact (live trial ncaab_barttorvik_player_injuries, Dec 22 2026).

Free source: BartTorvik player advanced stats CSV, https://barttorvik.com/getadvstats.php?year=2027&csv=1
(2026-27 season = year 2027; headerless, 78 fields). Columns used (0-based, Bart Torvik's standard layout):
  0 player, 1 team, 3 GP, 4 Min%, 6 usage %, 28 PORPAGATU!, 31 season year, 50 BPM, 51 OBPM, 52 DBPM, 54 minutes/game.
Cached 18 h in data_cache/barttorvik_players/. If the fetch fails, a saved copy up to 7 days old is used; with no usable
copy the NCAAB injury adjustment stays exactly the previous box-score estimate (fail-soft, never raises).

Replacement value (points of margin the team loses when the player misses a whole game):
    porpag   = max(PORPAGATU!, 0)                       (points over replacement per adjusted game)
    quality  = clip(0.75 + BPM / 12, 0.5, 1.25)         (BPM shrunk: small-sample BPM outliers damped)
    raw      = 0.62 * porpag * quality
    sample   = GP / (GP + 2)                            (early-season small samples shrunk)
    value    = min(raw * sample, cap(Min%))
    cap(Min%): < 15 -> 0.4 (bench), < 35 -> 1.5 (rotation), < 55 -> 2.5 (role starter), else 4.0 (star starter)
Absence tonight vs the team's recent baseline (the ratings already include games the player missed):
    baseline_played = clip(m_hist / mpg, 0, 1)           (recency-weighted share of recent team games played)
    absent_tonight  = Out/IR/suspension 1.0, Doubtful 0.75, Questionable 0.35, GTD/Day-To-Day 0.30, Probable 0.15,
                      missed-game estimate: 1 - play_prob
    delta_absent    = absent_tonight - (1 - baseline_played)
    margin impact   = -value * delta_absent             (team view; capped at +-5.0 per team)
Totals: losing a player lowers that team's scoring by about OFFENSE_SHARE of his margin value, scaled by usage
    (0.75 + 0.5 * min(usage / 25, 1.2)); total impact capped at +-6.0 per game.
The previous NCAAB injury adjustment (box-score game score per minute) stays the control and is logged per game.
"""
from __future__ import annotations

import csv
import datetime as dt
import gzip
import io
import json
import logging
import re
import time
import unicodedata

from .config import CACHE

log = logging.getLogger("barttorvik_players")

TRIAL_KEY = "ncaab_barttorvik_player_injuries"
SEASON_YEAR = 2027
URL = "https://barttorvik.com/getadvstats.php?year={year}&csv=1"
DIR = CACHE / "barttorvik_players"
TTL_S = 18 * 3600
MAX_STALE_S = 7 * 24 * 3600
STATUS_FILE = DIR / "status.json"
SRC = "BartTorvik NCAAB player stats"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0 Safari/537.36",
      "Accept": "text/csv,text/plain,*/*;q=0.8"}

COL = {"player": 0, "team": 1, "gp": 3, "min_pct": 4, "usage": 6, "porpag": 28, "year": 31, "bpm": 50,
       "obpm": 51, "dbpm": 52, "mpg": 54}
MIN_FIELDS = 67

VALUE_SCALE = 0.62
TEAM_CAP = 5.0
GAME_TOTAL_CAP = 6.0
OFFENSE_SHARE = 0.55
ABSENCE = {"out": 1.0, "injured reserve": 1.0, "ir": 1.0, "suspension": 1.0, "suspended": 1.0, "ofs": 1.0,
           "doubtful": 0.75, "questionable": 0.35, "gtd": 0.30, "day-to-day": 0.30, "probable": 0.15}

LAST_INFO: dict = {}


# ---------------------------------------------------------------------------------------------------- parsing
def _f(x, default=0.0) -> float:
    try:
        v = float(x)
        return v if v == v else default
    except (TypeError, ValueError):
        return default


def parse_csv(text: str, season_year: int = SEASON_YEAR) -> list[dict]:
    """Headerless BartTorvik player CSV -> rows. [] for an HTML bot-check page or an unexpected layout."""
    if not text or text.lstrip().startswith("<"):
        return []
    out = []
    for r in csv.reader(io.StringIO(text)):
        if len(r) < MIN_FIELDS:
            continue
        yr = int(_f(r[COL["year"]], 0))
        if yr and yr != season_year:
            continue
        if not r[COL["player"]].strip() or not r[COL["team"]].strip():
            continue
        out.append({"player": r[COL["player"]].strip(), "team": r[COL["team"]].strip(),
                    "gp": _f(r[COL["gp"]]), "min_pct": _f(r[COL["min_pct"]]), "usage": _f(r[COL["usage"]]),
                    "porpag": _f(r[COL["porpag"]]), "bpm": _f(r[COL["bpm"]]), "obpm": _f(r[COL["obpm"]]),
                    "dbpm": _f(r[COL["dbpm"]]), "mpg": _f(r[COL["mpg"]])})
    return out


# ---------------------------------------------------------------------------------------------------- fetch / cache
def _cache_file(year: int):
    return DIR / f"players_{year}.csv.gz"


def _write_status(**kw):
    try:
        DIR.mkdir(parents=True, exist_ok=True)
        st = status()
        st.update(kw)
        STATUS_FILE.write_text(json.dumps(st, indent=1))
    except Exception:
        pass


def status() -> dict:
    try:
        return json.loads(STATUS_FILE.read_text())
    except Exception:
        return {}


def _read_cache(year: int):
    p = _cache_file(year)
    if not p.exists():
        return None, None
    try:
        with gzip.open(p, "rt") as f:
            return f.read(), time.time() - p.stat().st_mtime
    except Exception:
        return None, None


def fetch_players(season_year: int = SEASON_YEAR, getter=None, force: bool = False) -> tuple[list[dict], dict]:
    """(rows, info). info: source fresh|cache|stale_cache|none, players, fetched_at, error."""
    text, age = _read_cache(season_year)
    if text is not None and age is not None and age < TTL_S and not force:
        rows = parse_csv(text, season_year)
        if rows:
            info = {"source": "cache", "players": len(rows), "age_h": round(age / 3600, 2), "season_year": season_year}
            LAST_INFO.clear(); LAST_INFO.update(info)
            return rows, info
    err = None
    try:
        if getter is None:
            import requests
            getter = lambda url: requests.get(url, headers=UA, timeout=40)
        rows = []
        code = 0
        for attempt in range(3):   # brief blocks are common from cloud runners; retry with a short backoff
            try:
                resp = getter(URL.format(year=season_year))
                code = getattr(resp, "status_code", 0)
                body = getattr(resp, "text", "") or ""
                rows = parse_csv(body, season_year) if code == 200 else []
            except Exception as e:
                if attempt == 2:
                    raise
                rows = []
            if rows and len(rows) >= 1000:
                break
            if attempt < 2:
                import time
                time.sleep(2.0 * (attempt + 1))
        if rows and len(rows) >= 1000:
            DIR.mkdir(parents=True, exist_ok=True)
            with gzip.open(_cache_file(season_year), "wt") as f:
                f.write(body)
            now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            info = {"source": "fresh", "players": len(rows), "age_h": 0.0, "season_year": season_year}
            LAST_INFO.clear(); LAST_INFO.update(info)
            _write_status(last_ok=now, last_error=None, players=len(rows), season_year=season_year, source="fresh")
            return rows, info
        err = f"HTTP {code}" + ("" if code != 200 else ", unexpected content")
    except Exception as e:
        err = repr(e)[:120]
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if text is not None and age is not None and age < MAX_STALE_S:
        rows = parse_csv(text, season_year)
        if rows:
            info = {"source": "stale_cache", "players": len(rows), "age_h": round(age / 3600, 2), "error": err,
                    "season_year": season_year}
            LAST_INFO.clear(); LAST_INFO.update(info)
            _write_status(last_error=err, last_error_at=now)
            return rows, info
    info = {"source": "none", "players": 0, "error": err, "season_year": season_year}
    LAST_INFO.clear(); LAST_INFO.update(info)
    _write_status(last_error=err, last_error_at=now)
    log.warning("BartTorvik player stats unavailable (%s); NCAAB injuries keep the previous estimate", err)
    return [], info


# ---------------------------------------------------------------------------------------------------- matching
_SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b")


def norm_player(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = s.replace("-", " ").replace("'", "").replace(".", " ").replace("\u2019", "")
    s = re.sub(r"[^a-z ]", " ", s)
    s = _SUFFIX.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def loose_player(s: str) -> str:
    """Spaces removed, so 'K J Windham' == 'KJ Windham' == 'K.J. Windham Jr.'."""
    return norm_player(s).replace(" ", "")


def team_key(name: str) -> str:
    from .data import _norm
    return _norm(str(name))


class PlayerIndex:
    def __init__(self, rows: list[dict]):
        self.by_team: dict[str, list[dict]] = {}
        for r in rows:
            self.by_team.setdefault(team_key(r["team"]), []).append(r)
        self.n = len(rows)

    def team_rows(self, keys: list[str]) -> list[dict]:
        from .data import ALIASES
        for k in keys:
            if not k:
                continue
            kk = team_key(k)
            for cand in (ALIASES.get(kk, kk), kk):
                if cand in self.by_team:
                    return self.by_team[cand]
        return []

    def find(self, team_keys: list[str], player: str) -> dict | None:
        rows = self.team_rows(team_keys)
        if not rows:
            return None
        lp = loose_player(player)
        hits = [r for r in rows if loose_player(r["player"]) == lp]
        if len(hits) == 1:
            return hits[0]
        if hits:
            return None
        # nickname / short form: same last name, first name prefix (>= 3 letters)
        np_ = norm_player(player).split()
        if len(np_) >= 2:
            cand = []
            for r in rows:
                rn = norm_player(r["player"]).split()
                if len(rn) >= 2 and rn[-1] == np_[-1]:
                    a, b = rn[0], np_[0]
                    if len(a) >= 3 and len(b) >= 3 and (a.startswith(b) or b.startswith(a)):
                        cand.append(r)
            if len(cand) == 1:
                return cand[0]
        # extra surname / compound surname: 'Kany Musungay' vs 'Kany Musungay Tchanda'
        toks = norm_player(player).split()
        if len(toks) >= 2:
            cand = [r for r in rows if norm_player(r["player"]).split()[:len(toks)] == toks
                    or norm_player(r["player"]).split()[-len(toks):] == toks]
            if len(cand) == 1:
                return cand[0]
        return None


# ---------------------------------------------------------------------------------------------------- value
def cap_for_minutes(min_pct: float) -> float:
    if min_pct < 15:
        return 0.4
    if min_pct < 35:
        return 1.5
    if min_pct < 55:
        return 2.5
    return 4.0


def player_value(row: dict) -> float:
    """Points of margin the team loses if this player misses a full game (replacement-level impact)."""
    porpag = max(_f(row.get("porpag")), 0.0)
    bpm = max(-12.0, min(15.0, _f(row.get("bpm"))))
    quality = max(0.5, min(1.25, 0.75 + bpm / 12.0))
    gp = max(0.0, _f(row.get("gp")))
    sample = gp / (gp + 2.0)
    raw = VALUE_SCALE * porpag * quality * sample
    return round(max(0.0, min(raw, cap_for_minutes(_f(row.get("min_pct"))))), 3)


def absence_tonight(status: str, play_prob: float) -> float:
    s = str(status or "").lower().strip()
    head = s.split(" (")[0].strip()
    if "not on report" in s:
        return max(0.0, min(1.0, 1.0 - float(play_prob)))
    for k, v in ABSENCE.items():
        if head == k or head.startswith(k):
            return v
    return max(0.0, min(1.0, 1.0 - float(play_prob)))


def offense_factor(usage: float) -> float:
    return 0.75 + 0.5 * min(max(usage, 0.0) / 25.0, 1.2)


def team_adjustment(players: list[dict]) -> dict:
    """players: [{pid, name, status, play_prob, baseline_played, bt (BartTorvik row or None), old_impact}] for the
    players on one team that carry an injury status tonight.
    Returns margin delta (team view), total delta (points of game total), per-player details."""
    margin, total, det = 0.0, 0.0, []
    for p in players:
        bt = p.get("bt")
        if bt is None:
            m = float(p.get("old_impact", 0.0))
            margin += m
            det.append({**p, "matched": False, "margin": m, "total": 0.0})
            continue
        val = player_value(bt)
        base = max(0.0, min(1.0, float(p.get("baseline_played", 1.0))))
        da = absence_tonight(p.get("status", ""), float(p.get("play_prob", 1.0))) - (1.0 - base)
        m = -val * da
        t = -OFFENSE_SHARE * val * offense_factor(_f(bt.get("usage"))) * da
        margin += m
        total += t
        det.append({**p, "matched": True, "value": val, "delta_absent": da, "margin": m, "total": t})
    margin = max(-TEAM_CAP, min(TEAM_CAP, margin))
    return {"margin": margin, "total": total, "players": det}


def note_text(d: dict) -> str:
    bt = d.get("bt") or {}
    return (f"BartTorvik {bt.get('min_pct', 0):.0f}% min, PORPAGATU {bt.get('porpag', 0):+.1f}, "
            f"BPM {bt.get('bpm', 0):+.1f}, worth {d.get('margin', 0.0):+.1f} pts")
