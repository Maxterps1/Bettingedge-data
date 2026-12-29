"""Injury / availability model: player values from box scores -> team rating adjustments.

How it works (all inputs public; see README "Injury / availability model"):

1. Player value. For every player we keep recency-weighted box-score totals (same half-life as the team ratings):
   * basketball: Hollinger game score (GmSc) per minute; NHL skaters: a simple skater game score per minute of
     ice time. The per-minute rate is shrunk toward a league prior with `M0` prior minutes:
         rate = (sum GmSc + prior_rate * M0) / (minutes + M0)
   * value per minute above replacement = rate - repl  (repl is tuned on the 2025-26 season only).
2. Team baseline. The team ratings were fitted on games in which some players were missing. So we only adjust
   for the CHANGE versus that baseline:   m_hist = recency-weighted minutes per team game (zeros when absent).
3. Tonight. expected minutes = play_prob * minutes-when-playing. Team delta (rating units)
         delta = sum_players (rate - repl) * (expected_minutes - m_hist)
   converted to points (basketball) or goals (NHL) with a factor k fitted on 2025-26 margins.
4. NHL goalies. starter save % (regressed toward league average) minus the team's usage-weighted goalie save %,
   times shots per game = goals saved vs the team's norm. Weighted by the probability that goalie starts.
5. Status -> play probability (STATUS_PLAY_PROB, documented defaults; re-calibrated from the archived injury
   reports once >= 30 settled cases exist per status). Players not on any report who missed recent games get an
   empirical return probability fitted from box scores (P(plays next | missed last n games)).

Backtest: injury_backtest.py. In the backtest the availability is what actually happened (who played), which is
what the inactive lists show shortly before tip-off; live it is a probability, so live gains will be smaller.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import math
import re
import sqlite3
from collections import defaultdict

import numpy as np
import pandas as pd

from .config import CACHE, ROOT, SPORTS

log = logging.getLogger("injuries")

# --------------------------------------------------------------------------------------------- constants
# Documented defaults (ESPN / league report wording). NBA's official definitions: Probable ~75%+,
# Questionable ~50%, Doubtful ~25%; ESPN's "Day-To-Day"/GTD sits between Probable and Questionable.
STATUS_PLAY_PROB = {"out": 0.0, "injured reserve": 0.0, "suspension": 0.0, "ir": 0.0, "ir-lt": 0.0, "ir-nr": 0.0,
                    "ofs": 0.0, "doubtful": 0.2, "questionable": 0.5, "gtd": 0.6, "day-to-day": 0.6,
                    "probable": 0.85, "available": 1.0, "active": 1.0}
GOALIE_START_PROB = {"Confirmed": 0.97, "Likely": 0.85, "Unconfirmed": 0.6, "unknown": 0.5}
PRIOR_MINUTES = {"nba": 250.0, "ncaab": 150.0, "nhl": 300.0}
MIN_MHIST = {"nba": 4.0, "ncaab": 4.0, "nhl": 4.0}       # ignore deep-bench players
LEAGUE_SV, SHOTS_PER_GAME, PRIOR_SHOTS = 0.900, 28.0, 1500.0
ARCHIVE = CACHE / "injury_archive.sqlite"
PARAMS_FILE = ROOT / "calibration.json"


def status_prob(status: str, fantasy: str = "", table: dict | None = None) -> float:
    t = table or STATUS_PLAY_PROB
    for key in (str(fantasy).strip().lower(), str(status).strip().lower()):
        if key in t:
            return t[key]
    return 0.5


# --------------------------------------------------------------------------------------------- engine
def _new_player_state() -> list:
    return [0.0, 0.0, 0.0, "", ""]


def _new_goalie_state() -> list:
    return [0.0, 0.0]


def _new_return_state() -> list:
    return [0, 0]


class Availability:
    """Walks dates in order, keeping recency-weighted player/team state built ONLY from earlier games."""

    def __init__(self, sport: str, half_life: float, repl: float | None = None):
        self.sport, self.hl = sport, float(half_life)
        self.repl = repl
        self.m0 = PRIOR_MINUTES[sport]
        self.team_w = defaultdict(float)                       # team -> weighted team games
        self.tp = {}                                           # (team, pid) -> dict
        self.by_team = defaultdict(set)                        # team -> pids with a (team, pid) entry
        self.pr = defaultdict(_new_player_state)  # pid -> [w gmsc, w minutes, w games played, name, last team]
        self.gk = defaultdict(_new_goalie_state)               # goalie pid -> [w shots against, w saves]
        self.last_day = None
        self.season = None
        self.league = [0.0, 0.0]                               # w gmsc, w minutes (league prior rate)
        self.returns = defaultdict(_new_return_state)             # missed-streak n -> [cases, played next]

    # ---- helpers
    def _decay(self, day: dt.date):
        if self.last_day is not None and day > self.last_day:
            f = 0.5 ** ((day - self.last_day).days / self.hl)
            for k in self.team_w:
                self.team_w[k] *= f
            for v in self.tp.values():
                v["wmin"] *= f
                v["wplay"] *= f
            for v in self.pr.values():
                v[0] *= f; v[1] *= f; v[2] *= f
            for v in self.gk.values():
                v[0] *= f; v[1] *= f
            self.league[0] *= f; self.league[1] *= f
        self.last_day = day

    def new_season(self, season: str):
        """New season: all weights (team usage and player rates) carry over at half weight. Team usage is NOT
        reset, because the team ratings also start from last season's (carried-over) ratings."""
        if self.season is not None and season != self.season:
            for k in self.team_w:
                self.team_w[k] *= 0.5
            for v in self.tp.values():
                v["wmin"] *= 0.5
                v["wplay"] *= 0.5
            for v in self.pr.values():
                v[0] *= 0.5; v[1] *= 0.5; v[2] *= 0.5
            for v in self.gk.values():
                v[0] *= 0.5; v[1] *= 0.5
        self.season = season

    def league_rate(self) -> float:
        return self.league[0] / self.league[1] if self.league[1] > 50 else {"nba": 0.30, "ncaab": 0.28, "nhl": 0.02}[self.sport]

    def prior_rate(self) -> float:
        return 0.85 * self.league_rate()

    def rate(self, pid: str) -> float:
        g, m = self.pr[pid][0], self.pr[pid][1]
        return (g + self.prior_rate() * self.m0) / (m + self.m0)

    def repl_level(self) -> float:
        """Replacement level = repl_mult x league-average rate (repl_mult tuned on 2025-26; default 0.85)."""
        return (self.repl if self.repl is not None else 0.85) * self.league_rate()

    def sv(self, pid: str) -> float:
        sa, s = self.gk[pid]
        return (s + LEAGUE_SV * PRIOR_SHOTS) / (sa + PRIOR_SHOTS)

    # ---- per-team snapshot (what we know before the game)
    def roster(self, team: str) -> list[dict]:
        tw = self.team_w.get(team, 0.0)
        out = []
        for pid in self.by_team.get(team, ()):
            v = self.tp[(team, pid)]
            if v["goalie"] or tw <= 0:
                continue
            m_hist = v["wmin"] / tw
            mpg = v["wmin"] / v["wplay"] if v["wplay"] > 1e-9 else 0.0
            if m_hist < MIN_MHIST[self.sport] and v["missed"] > 0:
                continue
            out.append({"pid": pid, "name": v["name"], "m_hist": m_hist, "mpg": mpg, "missed": v["missed"],
                        "rate": self.rate(pid)})
        return out

    def goalie_table(self, team: str) -> list[dict]:
        rows = [(pid, self.tp[(team, pid)]) for pid in self.by_team.get(team, ()) if self.tp[(team, pid)]["goalie"]]
        tot = sum(v["wmin"] for _, v in rows)
        return [{"pid": pid, "name": v["name"], "share": (v["wmin"] / tot if tot else 0.0), "sv": self.sv(pid)}
                for pid, v in rows]

    def team_delta(self, team: str, expected: dict[str, float], newcomers: dict[str, float] | None = None):
        """expected: pid -> expected minutes tonight for players on the roster. Returns (delta, details)."""
        repl = self.repl_level()
        delta, det = 0.0, []
        for p in self.roster(team):
            e = expected.get(p["pid"], 0.0)
            d = (p["rate"] - repl) * (e - p["m_hist"])
            delta += d
            det.append({**p, "exp": e, "delta": d})
        for pid, mins in (newcomers or {}).items():
            d = (self.rate(pid) - repl) * mins
            delta += d
            det.append({"pid": pid, "name": self.pr[pid][3], "m_hist": 0.0, "mpg": mins, "missed": 0,
                        "rate": self.rate(pid), "exp": mins, "delta": d})
        return delta, det

    def goalie_delta(self, team: str, start_probs: dict[str, float]) -> float:
        """Goals prevented vs the team's usage-weighted goalie norm (positive helps the team)."""
        tab = self.goalie_table(team)
        if not tab:
            return 0.0
        norm = sum(g["share"] * g["sv"] for g in tab)
        exp_sv, ptot = 0.0, 0.0
        for g in tab:
            p = start_probs.get(g["pid"], 0.0)
            exp_sv += p * g["sv"]; ptot += p
        for pid, p in start_probs.items():          # goalie new to the team
            if pid not in {g["pid"] for g in tab}:
                exp_sv += p * self.sv(pid); ptot += p
        if ptot <= 0:
            return 0.0
        exp_sv += (1 - min(ptot, 1.0)) * norm
        return (exp_sv - norm) * SHOTS_PER_GAME

    # ---- update with one completed game's box score
    def update(self, team: str, box: pd.DataFrame):
        self.team_w[team] += 1.0
        played = {}
        for r in _box_rows(box):
            if r.dnp or r.minutes <= 0:
                continue
            played[r.player_id] = r
        for pid in self.by_team.get(team, ()):
            v = self.tp[(team, pid)]
            if v["goalie"]:
                continue
            if v["missed"] > 0 and v["wplay"] > 0.5:       # empirical return rates for non-listed absences
                n = min(v["missed"], 5)
                self.returns[n][0] += 1
                self.returns[n][1] += 1 if pid in played else 0
            v["missed"] = 0 if pid in played else v["missed"] + 1
        for pid, r in played.items():
            key = (team, pid)
            if key not in self.tp:
                self.tp[key] = {"wmin": 0.0, "wplay": 0.0, "missed": 0, "name": r.name, "goalie": int(r.goalie)}
                self.by_team[team].add(pid)
            v = self.tp[key]
            v["wmin"] += r.minutes
            v["wplay"] += 1.0
            if r.goalie:
                self.gk[pid][0] += r.sa
                self.gk[pid][1] += r.saves
            else:
                p = self.pr[pid]
                p[0] += r.gmsc; p[1] += r.minutes; p[2] += 1.0; p[3] = r.name; p[4] = team
                self.league[0] += r.gmsc; self.league[1] += r.minutes


class _BoxRow:
    """Lightweight stand-in for a pandas itertuples row (attribute access to the box-score columns)."""
    __slots__ = ("player_id", "name", "dnp", "minutes", "gmsc", "sa", "saves", "goalie")

    def __init__(self, player_id, name, dnp, minutes, gmsc, sa, saves, goalie):
        self.player_id = player_id
        self.name = name
        self.dnp = dnp
        self.minutes = minutes
        self.gmsc = gmsc
        self.sa = sa
        self.saves = saves
        self.goalie = goalie


class _GameRows:
    """Column accessor with itertuples(index=False) semantics for one games frame (see _game_rows)."""
    __slots__ = ("_cols",)

    def __init__(self, cols):
        self._cols = cols


class _GameRow:
    """One games-frame row: attribute access by column name, like a pandas itertuples row."""
    __slots__ = ("_cols", "_i")

    def __init__(self, cols, i):
        self._cols = cols
        self._i = i

    def __getattr__(self, name):
        try:
            return self._cols[name][self._i]
        except KeyError:
            raise AttributeError(name) from None


def _game_rows(day):
    """Rows of a games frame slice in order, with the same values and Python scalar types that
    day.itertuples(index=False) yields, without building a namedtuple class per call (pandas does that for every
    day slice, which dominated history_features). Falls back to itertuples when a column name would be renamed by
    pandas (not a valid identifier, leading underscore, or duplicate)."""
    cols = list(day.columns)
    if (any((not isinstance(c, str)) or (not c.isidentifier()) or c.startswith("_") for c in cols)
            or len(set(cols)) != len(cols) or isinstance(day.columns, pd.MultiIndex)):
        return day.itertuples(index=False)
    data = {c: day[c].tolist() for c in cols}
    holder = _GameRows(data)
    return [_GameRow(holder._cols, i) for i in range(len(day))]


def _box_rows(box):
    """Rows of one team box score in frame order. Same values as itertuples(index=False), without the
    per-call namedtuple construction and per-attribute pandas indexing that made history_features slow."""
    if isinstance(box, _BoxTable):
        return box.rows
    return box.itertuples(index=False)


class _BoxTable:
    """One (game, team) box score kept as plain Python rows (see _box_rows)."""
    __slots__ = ("rows", "played_ids", "skater_ids", "goalie_starter")

    def __init__(self, rows):
        self.rows = rows
        pl = [r for r in rows if not r.dnp and r.minutes > 0]
        self.played_ids = {r.player_id for r in pl}
        sk = [r for r in pl if r.goalie == 0]
        self.skater_ids = {r.player_id for r in sk}
        gl = [r for r in pl if r.goalie == 1]
        # stable sort by minutes descending, like sort_values(...).iloc[0] on ties? pandas default quicksort is not stable.
        self.goalie_starter = None
        if gl:
            best = gl[0]
            for r in gl[1:]:
                if r.minutes > best.minutes:
                    best = r
            self.goalie_starter = best.player_id


def _box_by_game(pg: pd.DataFrame) -> dict:
    cols = ["player_id", "name", "dnp", "minutes", "gmsc", "sa", "saves", "goalie"]
    if pg.empty or any(c not in pg.columns for c in cols + ["game_id", "team_id"]):
        return {(g, t): d for (g, t), d in pg.groupby(["game_id", "team_id"])}
    data = {c: pg[c].tolist() for c in cols}
    groups: dict = {}
    for i, key in enumerate(zip(pg["game_id"].tolist(), pg["team_id"].tolist())):
        groups.setdefault(key, []).append(i)
    out = {}
    for key, ix in groups.items():
        out[key] = _BoxTable([_BoxRow(*(data[c][i] for c in cols)) for i in ix])
    return out


def history_features(sport: str, games: pd.DataFrame, pg: pd.DataFrame, half_life: float,
                     repl: float | None = None, stop_before: str | None = None):
    """Per completed game: availability deltas using only earlier games (actual availability = who played).
    Returns (features DataFrame, engine state after the last processed date)."""
    eng = Availability(sport, half_life, repl)
    g = games.sort_values("start_utc")
    rows = []
    from . import run_cache as _rc
    rc = _rc.active() if stop_before is None else None
    cp_path = proj = cp_base = None
    done_dates = set()
    checkpoints = []
    restored_exact = False
    if rc is not None:
        try:
            import hashlib as _hl
            import pickle as _pk
            needed = ["date", "start_utc", "game_id", "season", "completed", "home_id", "away_id"]
            proj = g.loc[g["date"].notna(), needed].reset_index(drop=True)
            cp_base = _hl.sha1(repr((sport, half_life, repl, _rc._key(pg))).encode()).hexdigest()
            cp_path = rc / f"injury-state-{sport}.data"
            if cp_path.exists():
                with open(cp_path, "rb") as f:
                    checkpoints = _pk.load(f)
            best = None
            for c in checkpoints:
                prev = c["games"]
                n = len(prev)
                if c["base"] != cp_base or n == 0 or n > len(proj):
                    continue
                if not proj.iloc[:n].reset_index(drop=True).equals(prev):
                    continue
                prev_dates = set(prev["date"])
                if prev_dates.intersection(proj["date"].iloc[n:]):
                    continue
                if best is None or n > len(best["games"]):
                    best = c
            if best is not None:
                eng = best["eng"]
                rows = list(best["rows"])
                done_dates = set(best["games"]["date"])
                restored_exact = len(best["games"]) == len(proj)
        except Exception:
            log.debug("injury history checkpoint unavailable", exc_info=True)
            eng = Availability(sport, half_life, repl)
            rows, done_dates, checkpoints = [], set(), []
            restored_exact = False
    if restored_exact:
        return pd.DataFrame(rows), eng  # restored
    box = _box_by_game(pg)
    have = set(pg.game_id.unique())
    groups = g.groupby("date", sort=True)
    for d, day in groups:
        if d in done_dates:
            continue
        if stop_before and d >= stop_before:
            break
        eng._decay(dt.date.fromisoformat(d))
        for r in _game_rows(day):
            eng.new_season(r.season)
            if not r.completed or r.game_id not in have:
                continue
            rec = {"game_id": r.game_id}
            for side in ("home", "away"):
                tid = str(getattr(r, f"{side}_id"))
                b = box.get((r.game_id, tid))
                if b is None:
                    rec[f"{side}_inj"], rec[f"{side}_goalie"] = 0.0, 0.0
                    continue
                if isinstance(b, _BoxTable):
                    sk_ids = b.skater_ids
                else:
                    pl = b[(b.dnp == 0) & (b.minutes > 0)]
                    sk = pl[pl.goalie == 0]
                    sk_ids = set(sk.player_id)
                roster_ids = {p["pid"]: p for p in eng.roster(tid)}
                exp = {pid: (p["mpg"] if pid in sk_ids else 0.0) for pid, p in roster_ids.items()}
                newcomers = {}
                for pid in sk_ids - set(roster_ids):
                    pm = eng.pr[pid]
                    if pm[2] >= 3 and pm[4] and pm[4] != tid:        # established player arriving from another team
                        newcomers[pid] = pm[1] / pm[2]
                delta, det = eng.team_delta(tid, exp, newcomers)
                rec[f"{side}_inj"] = delta
                miss = sorted([x for x in det if x["exp"] == 0 and x["delta"] < 0], key=lambda x: x["delta"])[:3]
                rec[f"{side}_missing"] = "; ".join(f"{x['name']} {x['delta']:+.1f}" for x in miss)
                if sport == "nhl":
                    if isinstance(b, _BoxTable):
                        starter = b.goalie_starter
                    else:
                        gl = pl[pl.goalie == 1]
                        starter = gl.sort_values("minutes", ascending=False).player_id.iloc[0] if len(gl) else None
                    rec[f"{side}_goalie"] = eng.goalie_delta(tid, {starter: 1.0}) if starter else 0.0
                else:
                    rec[f"{side}_goalie"] = 0.0
            rows.append(rec)
        for r in _game_rows(day):
            if not r.completed or r.game_id not in have:
                continue
            for side in ("home", "away"):
                tid = str(getattr(r, f"{side}_id"))
                b = box.get((r.game_id, tid))
                if b is not None:
                    eng.update(tid, b)
    if rc is not None and cp_path is not None and proj is not None and len(proj):
        try:
            import pickle as _pk
            import os as _os
            # Save the state before the caller applies its date-specific decay.
            kept = [c for c in checkpoints if c["base"] == cp_base]
            # Retain the earliest snapshot (today) and the latest one, so a later process can extend either.
            kept = kept[:1] + kept[-1:] if len(kept) > 1 else kept
            kept.append({"base": cp_base, "games": proj, "rows": rows, "eng": eng})
            tmp = cp_path.with_name(f"{cp_path.name}.{_os.getpid()}.tmp")
            with open(tmp, "wb") as f:
                _pk.dump(kept, f, protocol=_pk.HIGHEST_PROTOCOL)
            _os.replace(tmp, cp_path)
        except Exception:
            log.debug("injury history checkpoint write failed", exc_info=True)
    return pd.DataFrame(rows), eng
def return_probs(eng: Availability, min_cases: int = 30) -> dict[int, float]:
    """Empirical P(rotation player plays next game | missed the last n games), n = 1..5+."""
    out = {}
    for n in range(1, 6):
        c, p = eng.returns.get(n, [0, 0])
        out[n] = round(p / c, 3) if c >= min_cases else None
    return out


# --------------------------------------------------------------------------------------------- params
def load_injury_params(sport: str) -> dict:
    if PARAMS_FILE.exists():
        ip = json.loads(PARAMS_FILE.read_text()).get(sport, {}).get("injury", {}) or {}
        if ip.get("rolled_back"):   # trial guard (trial_guard.py) rolled this adjustment back: control model
            ip = {**ip, "adopted": False}
        return ip
    return {}


# --------------------------------------------------------------------------------------------- live reports
def _norm_name(s: str) -> str:
    s = re.sub(r"[^a-z ]", "", str(s).lower().replace("-", " "))
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def espn_reports(sport: str) -> list[dict]:
    """ESPN league injury report (NBA, NHL; ESPN publishes none for NCAAB) -> rows with play probability.
    Returns [] (never raises) when ESPN is down or the response has an unexpected shape."""
    from .fetch import get_json
    try:
        path = SPORTS[sport].espn_path
        j = get_json(f"https://site.api.espn.com/apis/site/v2/sports/{path}/injuries", f"espn_{sport}_inj",
                     max_age_s=1800, source=f"ESPN {sport} injuries")
        teams = (j or {}).get("injuries", []) if isinstance(j, dict) else []
    except Exception as e:
        log.warning("ESPN %s injuries unavailable: %r", sport, e)
        return []
    out = []
    for t in teams or []:
        if not isinstance(t, dict):
            continue
        for i in t.get("injuries") or []:
            if not isinstance(i, dict):
                continue
            ath = i.get("athlete") or {}
            href = next((l.get("href", "") for l in (ath.get("links") or [])), "")
            m = re.search(r"/id/(\d+)", href)
            fant = ((i.get("details") or {}).get("fantasyStatus") or {}).get("abbreviation", "")
            out.append({"team": t.get("displayName", ""), "player": ath.get("displayName", ""),
                        "pid": m.group(1) if m else "", "status": i.get("status", ""), "fantasy": fant,
                        "date": i.get("date", ""), "detail": (i.get("details") or {}).get("type", ""),
                        "play_prob": status_prob(i.get("status", ""), fant)})
    return out


# ------------------------------------------------------------------------------------- primary injury feeds
# Dec 22 2026: official / primary injury feeds merged over ESPN (ESPN stays the fallback).
#   NBA   : NBA official injury report PDF (nba_official.py) wins for every team that has submitted its report
#           for that game date; teams marked NOT YET SUBMITTED, or no PDF yet, keep ESPN.
#   NCAAB : Covers NCAAB injury report (covers_injuries.py); ESPN publishes no NCAAB injuries. Players who have
#           played since the Covers note was posted are treated as stale notes and ignored.
LAST_SOURCES: dict = {}     # sport -> summary of which injury sources were used in the last live_reports() call
NBA_OFFICIAL_TAG = "NBA official"
NCAAB_COVERS_TAG = "Covers"
NCAAB_TEAM_ALIAS = {   # ESPN display name -> Covers team slug (names that differ)
    "American University Eagles": "american-eagles", "Fairleigh Dickinson Knights": "fdu-knights",
    "IU Indianapolis Jaguars": "iu-indy-jaguars", "Long Island University Sharks": "liu-sharks",
    "NC State Wolfpack": "north-carolina-state-wolfpack", "Ole Miss Rebels": "mississippi-rebels",
    "Pennsylvania Quakers": "penn-quakers", "SE Louisiana Lions": "southeastern-louisiana-lions",
    "Seattle U Redhawks": "seattle-redhawks", "UNLV Rebels": "unlv-runnin-rebels",
    "UT Martin Skyhawks": "tennessee-martin-skyhawks", "Utah Utes": "utah-runnin-utes",
}
_NICKNAMES = {"matt": "matthew", "will": "william", "bill": "william", "mike": "michael", "alex": "alexandros",
              "nick": "nikolas", "nik": "nikolas", "tony": "anthony", "chris": "christopher", "joe": "joseph",
              "dan": "daniel", "danny": "daniel", "tom": "thomas", "rob": "robert", "bob": "robert", "jim": "james",
              "jimmy": "james", "jon": "jonathan", "sam": "samuel", "ben": "benjamin", "zach": "zachary",
              "josh": "joshua", "andy": "andrew", "drew": "andrew", "steve": "steven", "ed": "edward", "tj": "tj"}


def _loose_name(s: str) -> str:
    """Normalized name with spaces removed, so 'K J Windham' == 'KJ Windham' and 'P.J.' == 'PJ'."""
    return _norm_name(s).replace(" ", "")


def _nickname_match(a: str, b: str) -> bool:
    """Same last name and first names that are a nickname / short form of each other (Matt Hodge ~ Matthew Hodge)."""
    a, b = _norm_name(a).split(), _norm_name(b).split()
    if len(a) < 2 or len(b) < 2 or a[-1] != b[-1]:
        return False
    fa, fb = a[0], b[0]
    if _NICKNAMES.get(fa, fa) == _NICKNAMES.get(fb, fb):
        return True
    return len(fa) >= 3 and len(fb) >= 3 and (fa.startswith(fb) or fb.startswith(fa))


def _mdy_to_iso(s: str) -> str:
    try:
        return dt.datetime.strptime(s, "%m/%d/%Y").date().isoformat()
    except Exception:
        return ""


def merge_nba_official(espn: list[dict], official: list[dict], submissions: dict) -> tuple[list[dict], dict]:
    """Merge the NBA official report over ESPN rows.

    official: nba_official.parse_text rows (with game_date 'MM/DD/YYYY'); submissions: nba_official.team_submissions.
    Returns (rows, info). Rows keep the ESPN schema (team, player, pid, status, fantasy, date, detail, play_prob)
    plus 'source' and 'game_dates' (ISO dates of the official listings; [] = ESPN row, applies to every game).
    For a team/date the official report has submitted: official statuses win, official-only players are added, and
    ESPN-only players are dropped (the official report lists every unavailable player; ESPN keeps stale entries)."""
    submitted = {(d, t) for (d, t), v in submissions.items() if v == "submitted"}
    for r in official:   # a team with player rows has submitted, even if the header text differs
        gd = r.get("game_date", "")
        if gd:
            submitted.add((gd, r["team"]))
    info = {"official_rows": len(official), "submitted_team_dates": len(submitted), "overrides": 0, "status_changes": [],
            "added_from_official": 0, "espn_dropped": 0, "espn_rows": len(espn)}
    if not submitted:
        return [dict(r, source="ESPN", game_dates=[]) for r in espn], info
    dates_by_team = defaultdict(set)
    for d, t in submitted:
        dates_by_team[t].add(_mdy_to_iso(d))
    off_by = {}
    for r in official:
        k = (r["team"], _loose_name(r["player"]))
        cur = off_by.setdefault(k, dict(r, game_dates=[]))
        iso = _mdy_to_iso(r.get("game_date", ""))
        if iso and iso not in cur["game_dates"]:
            cur["game_dates"].append(iso)
        # keep the latest listing's status
        cur["status"], cur["reason"], cur["play_prob"] = r["status"], r.get("reason", ""), r["play_prob"]
    used = set()
    out = []
    for e in espn:
        team = e.get("team", "")
        if team not in dates_by_team:
            out.append(dict(e, source="ESPN", game_dates=[]))
            continue
        k = (team, _loose_name(e["player"]))
        o = off_by.get(k)
        if o is None:
            cands = [kk for kk in off_by if kk[0] == team and _nickname_match(kk[1], e["player"])]
            o = off_by[cands[0]] if len(cands) == 1 else None
            if o is not None:
                k = cands[0]
        sub_dates = sorted(dates_by_team[team])
        if o is not None:
            used.add(k)
            row = dict(e, status=o["status"], fantasy="", source=NBA_OFFICIAL_TAG,
                       detail=o.get("reason", "") or e.get("detail", ""), game_dates=sub_dates,
                       play_prob=status_prob(o["status"]))
            info["overrides"] += 1
            if str(e.get("status", "")).lower() != o["status"].lower():
                info["status_changes"].append(f"{e['player']} ({team}): ESPN {e.get('status')}"
                                              f"{'/' + e['fantasy'] if e.get('fantasy') else ''} -> official {o['status']}")
            out.append(row)
        else:
            # ESPN lists him but the submitted official report does not: the official report wins for the submitted
            # dates; the ESPN row is kept only for this team's other report dates (e.g. tomorrow, not yet submitted)
            info["espn_dropped"] += 1
            others = sorted({_mdy_to_iso(d) for (d, t), v in submissions.items() if t == team} - set(sub_dates))
            if others:
                out.append(dict(e, source="ESPN", game_dates=others))
    for k, o in off_by.items():
        if k in used or o["team"] not in dates_by_team:
            continue
        if o["status"] == "Available":
            continue
        info["added_from_official"] += 1
        out.append({"team": o["team"], "player": o["player"], "pid": "", "status": o["status"], "fantasy": "",
                    "date": "", "detail": o.get("reason", ""), "play_prob": status_prob(o["status"]),
                    "source": NBA_OFFICIAL_TAG, "game_dates": sorted(dates_by_team[o["team"]])})
    return out, info


def nba_reports() -> list[dict]:
    """NBA injury rows: official report merged over ESPN, ESPN alone when the official PDF is unavailable."""
    espn = espn_reports("nba")
    official, url, subs = [], "", {}
    try:
        from . import nba_official
        official, url = nba_official.report()
        subs = nba_official.team_submissions(nba_official.LAST_TEXT.get("text", "")) if url else {}
    except Exception as e:
        log.warning("NBA official injury report unavailable, using ESPN: %r", e)
    rows, info = merge_nba_official(espn, official, subs)
    info.update(official_url=url, fallback_espn=not info["submitted_team_dates"])
    LAST_SOURCES["nba"] = info
    return rows


def ncaab_reports(pg: pd.DataFrame | None = None, games: pd.DataFrame | None = None) -> list[dict]:
    """NCAAB injury rows from Covers, mapped to ESPN team ids / player names. [] when Covers is unavailable."""
    try:
        from . import covers_injuries as C
        cov = C.ncaab_reports()
    except Exception as e:
        log.warning("Covers NCAAB injuries unavailable: %r", e)
        cov = []
    LAST_SOURCES["ncaab"] = {"covers_rows": len(cov), "fallback_estimates": not cov}
    if not cov or pg is None or pg.empty:
        return []
    # team id -> names
    names_by_tid = defaultdict(set)
    if games is not None and len(games):
        for side in ("home", "away"):
            if f"{side}_id" in games and f"{side}_name" in games:
                for tid, nm in zip(games[f"{side}_id"].astype(str), games[f"{side}_name"].astype(str)):
                    names_by_tid[tid].add(nm)
    alias = {C.slug_key(k): v for k, v in NCAAB_TEAM_ALIAS.items()}
    by_slug = defaultdict(list)
    for c in cov:
        by_slug[c["team_slug"]].append(c)
    slug_keys = {C.slug_key(s): s for s in by_slug}
    # last game date each player played (minutes > 0) and team rosters
    played = pg[(pg.dnp == 0) & (pg.minutes > 0)]
    if "date" not in played.columns and games is not None and "date" in games:
        played = played.merge(games[["game_id", "date"]].drop_duplicates("game_id"), on="game_id", how="left")
    last_played = played.groupby("player_id")["date"].max().to_dict() if "date" in played.columns else {}
    rosters = pg.drop_duplicates(["team_id", "player_id"])
    out, matched, stale = [], 0, 0
    for tid, grp in rosters.groupby(rosters.team_id.astype(str)):
        slug = None
        for nm in names_by_tid.get(tid, ()):
            k = alias.get(nm) or alias.get(C.slug_key(nm))
            if k and k in by_slug:
                slug = k
                break
            if C.slug_key(nm) in slug_keys:
                slug = slug_keys[C.slug_key(nm)]
                break
        if slug is None:
            continue
        rnames = [(str(p.player_id), str(p.name)) for p in grp.itertuples()]
        for c in by_slug[slug]:
            ck = _loose_name(c["player"])
            hit = [pid for pid, nm in rnames if _loose_name(nm) == ck]
            if not hit:
                hit = [pid for pid, nm in rnames if _nickname_match(nm, c["player"])]
            pid = hit[0] if len(hit) == 1 else ""
            if pid:
                matched += 1
                lp = str(last_played.get(pid, "") or "")[:10]
                if lp and c["note_date"] and lp > c["note_date"]:
                    stale += 1
                    continue   # played after the note was posted: stale listing
            tname = sorted(names_by_tid.get(tid, {slug}))[0]
            out.append({"team": tname, "team_id": tid, "player": c["player"], "pid": pid, "status": c["status"],
                        "fantasy": "", "date": c["note_date"], "detail": c["detail"],
                        "play_prob": status_prob(c["status"]), "source": NCAAB_COVERS_TAG, "game_dates": []})
    LAST_SOURCES["ncaab"].update(matched_players=matched, stale_dropped=stale, rows=len(out))
    return out


def live_reports(sport: str, pg: pd.DataFrame | None = None, games: pd.DataFrame | None = None) -> list[dict]:
    """Injury report rows used by the live model for a sport (primary source merged over ESPN)."""
    if sport == "nba":
        return nba_reports()
    if sport == "ncaab":
        return ncaab_reports(pg, games)
    return espn_reports(sport)


def report_applies(rep: dict, game_date: str) -> bool:
    """Official NBA rows only apply to the game dates the team submitted a report for."""
    gd = rep.get("game_dates") or []
    return not gd or str(game_date)[:10] in gd


def archive_reports(sport: str, date: str, rows: list[dict]):
    """Keep every report we see so status -> play-probability can be calibrated on real outcomes later."""
    CACHE.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(ARCHIVE)
    con.execute("""CREATE TABLE IF NOT EXISTS reports (date TEXT, sport TEXT, team TEXT, pid TEXT, player TEXT,
        status TEXT, fantasy TEXT, seen_at TEXT, PRIMARY KEY (date, sport, pid, status))""")
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    con.executemany("INSERT OR IGNORE INTO reports VALUES (?,?,?,?,?,?,?,?)",
                    [(date, sport, r["team"], r["pid"], r["player"], r["status"], r["fantasy"], now) for r in rows])
    con.commit()
    con.close()


def calibrated_status_probs(sport: str, pg: pd.DataFrame, games: pd.DataFrame, min_n: int = 30) -> tuple[dict, dict]:
    """Status -> observed play rate from archived reports joined to box scores (needs >= min_n per status).
    Returns (table to use, {status: (n, rate)})."""
    table, seen = dict(STATUS_PLAY_PROB), {}
    if not ARCHIVE.exists() or pg.empty:
        return table, seen
    con = sqlite3.connect(ARCHIVE)
    try:
        rep = pd.read_sql("SELECT * FROM reports WHERE sport=?", con, params=[sport])
    except Exception:
        rep = pd.DataFrame()
    con.close()
    if rep.empty:
        return table, seen
    gd = games[games.completed][["game_id", "date", "home_id", "away_id"]]
    played = set(zip(pg[(pg.dnp == 0) & (pg.minutes > 0)].game_id, pg[(pg.dnp == 0) & (pg.minutes > 0)].player_id))
    teamgames = pd.concat([gd.rename(columns={"home_id": "tid"})[["game_id", "date", "tid"]],
                           gd.rename(columns={"away_id": "tid"})[["game_id", "date", "tid"]]])
    pteam = pg.drop_duplicates("player_id", keep="last").set_index("player_id").team_id
    res = defaultdict(_new_return_state)
    for r in rep.itertuples(index=False):
        tid = pteam.get(r.pid)
        if tid is None:
            continue
        m = teamgames[(teamgames.tid == tid) & (teamgames.date == r.date)]
        if m.empty:
            continue
        key = (r.fantasy or r.status).lower()
        res[key][0] += 1
        res[key][1] += 1 if (m.game_id.iloc[0], r.pid) in played else 0
    for k, (n, p) in res.items():
        seen[k] = (n, round(p / n, 3))
        if n >= min_n:
            table[k] = round(p / n, 3)
    return table, seen


# --------------------------------------------------------------------------------------------- live adjustments
def live_adjustments(sport: str, games: pd.DataFrame, target: pd.DataFrame, date: str, prm: dict,
                     goalie_df: pd.DataFrame | None = None, skip_teams: set | None = None,
                     skip_goalie_teams: set | None = None) -> tuple[pd.DataFrame, list[dict]]:
    """For the target date's games: expected-availability team deltas in points/goals and per-player notes.

    Returns (DataFrame game_id, inj_adj_home (home view, already scaled by k), notes list for injuries.json).
    skip_teams / skip_goalie_teams: lower-case team names/abbreviations with a manual row in inputs/adjustments.csv /
    inputs/goalies.csv for the date; the manual numbers override the model for those teams.
    The adjustment is only returned non-zero when calibration.json marks the injury model as adopted for the sport;
    notes are always produced (they are information)."""
    from . import players
    ip = load_injury_params(sport)
    k, kg = float(ip.get("k", 0.0)), float(ip.get("k_goalie", 0.0))
    adopted = bool(ip.get("adopted", False))
    pg = players.load(sport)
    hl = prm.get("half_life", SPORTS[sport].half_life_days)
    past = games[(games.date < date)]
    skip_teams, skip_goalie_teams = skip_teams or set(), skip_goalie_teams or set()
    if pg.empty:
        return pd.DataFrame(columns=["game_id", "inj_adj_home", "inj_adj_home_unadopted"]), []
    _, eng = history_features(sport, past, pg, hl, ip.get("repl_mult"))
    eng._decay(dt.date.fromisoformat(date))
    reports = live_reports(sport, pg, games)
    if reports and sport != "ncaab":
        archive_reports(sport, date, [r for r in reports if r.get("source", "ESPN") == "ESPN"] or reports)
    table, _ = calibrated_status_probs(sport, pg, games)
    for r in reports:
        if r.get("source") in (NBA_OFFICIAL_TAG, NCAAB_COVERS_TAG):
            r["play_prob"] = status_prob(r["status"], "", table)
        else:
            r["play_prob"] = status_prob(r["status"], r["fantasy"], table)
    by_pid = {r["pid"]: r for r in reports if r["pid"]}
    by_name = {(_norm_name(r["team"]), _norm_name(r["player"])): r for r in reports}
    by_loose = {(_norm_name(r["team"]), _loose_name(r["player"])): r for r in reports}
    by_tid_loose = {(r["team_id"], _loose_name(r["player"])): r for r in reports if r.get("team_id")}
    by_tid_pid = {(r["team_id"], r["pid"]): r for r in reports if r.get("team_id") and r.get("pid")}
    ret = return_probs(eng)
    btv = None
    if sport == "ncaab":
        try:
            from . import barttorvik_players as BP
            _rows, _binfo = BP.fetch_players()
            if _rows:
                btv = BP.PlayerIndex(_rows)
            LAST_SOURCES.setdefault("ncaab", {}).update(barttorvik_players=_binfo)
        except Exception as e:
            log.warning("BartTorvik player stats unavailable: %r", e)
    btv_games: dict = {}     # game_id -> {side: {...}} BartTorvik player-injury trial details
    rows, notes = [], []
    unit = "goals" if sport == "nhl" else "pts"
    for g in target.itertuples(index=False):
        adj_home, game_notes = 0.0, []
        btv_side: dict = {}
        ctrl_home = 0.0
        for side, sign in (("home", 1), ("away", -1)):
            tid, tname = str(getattr(g, f"{side}_id")), getattr(g, f"{side}_name")
            exp, info = {}, {}
            for p in eng.roster(tid):
                rep = by_pid.get(p["pid"]) or by_name.get((_norm_name(tname), _norm_name(p["name"])))
                if rep is None:
                    rep = (by_tid_pid.get((tid, p["pid"])) or by_loose.get((_norm_name(tname), _loose_name(p["name"])))
                           or by_tid_loose.get((tid, _loose_name(p["name"]))))
                gdate = str(getattr(g, "date", date))[:10]
                if rep is not None and not report_applies(rep, gdate):
                    rep = None
                    # official row for another date: use this player's ESPN row if there is one
                    alt = next((r for r in reports if r.get("source") == "ESPN" and
                                ((r.get("pid") and r["pid"] == p["pid"]) or
                                 (_norm_name(r["team"]) == _norm_name(tname) and _loose_name(r["player"]) == _loose_name(p["name"])))), None)
                    rep = alt if alt is not None else rep   # no ESPN row: the latest official status still applies
                if rep is not None:
                    pp, st = rep["play_prob"], (rep["fantasy"] if rep["fantasy"] in ("GTD", "OFS") else rep["status"])
                    if rep.get("source") == NBA_OFFICIAL_TAG and st:
                        st = f"{st} ({NBA_OFFICIAL_TAG})"
                    elif rep.get("source") == NCAAB_COVERS_TAG and st:
                        st = f"{st} ({NCAAB_COVERS_TAG}{', ' + rep['detail'] if rep.get('detail') else ''})"
                    if rep.get("source") == NBA_OFFICIAL_TAG and str(rep.get("status", "")).lower() == "available":
                        st = ""
                elif p["missed"] > 0:
                    n = min(p["missed"], 5)
                    pp = ret.get(n) if ret.get(n) is not None else {1: 0.7, 2: 0.5, 3: 0.35, 4: 0.3, 5: 0.25}[n]
                    st = f"Not on report, missed last {p['missed']} game{'s' if p['missed'] > 1 else ''} (estimate)"
                else:
                    pp, st = 1.0, ""
                exp[p["pid"]] = pp * p["mpg"]
                if st:
                    info[p["pid"]] = (st, pp)
            delta, det = eng.team_delta(tid, exp)
            old_delta = delta
            manual = {str(tname).lower(), str(getattr(g, f"{side}_abbr")).lower()} & skip_teams
            if manual:
                delta = 0.0
                old_delta = 0.0
                game_notes.append({"team": tname, "player": "Manual adjustment", "status": "inputs/adjustments.csv overrides the model",
                                   "play_prob": "", "impact": "", "_abs": 99})
            if sport == "ncaab" and btv is not None and not manual:
                try:
                    delta = _btv_team(btv, eng, g, side, tid, tname, det, info, k, delta, btv_side)
                except Exception as e:
                    log.warning("BartTorvik player injury impact skipped for %s: %r", tname, e)
            for x in sorted(det, key=lambda x: x["delta"]):
                if x["pid"] not in info:
                    continue
                st, pp = info[x["pid"]]
                impact = (k if k else 1.0) * x["delta"]
                if abs(impact) < (0.05 if sport == "nhl" else 0.3) and pp > 0.95:
                    continue
                bnote = ((btv_side.get(side) or {}).get("notes") or {}).get(x["pid"]) if sport == "ncaab" else None
                if bnote:
                    st = f"{st}; {bnote}" if st else bnote
                    if btv_trial_live():
                        bd = next((d for d in (btv_side.get(side) or {}).get("players", []) if d["pid"] == x["pid"]), None)
                        if bd is not None:
                            impact = float(bd["margin"])
                game_notes.append({"team": tname, "player": x["name"], "status": st,
                                   "play_prob": f"{round(100 * pp)}%",
                                   "impact": f"{impact:+.2f} {unit}" if sport == "nhl" else f"{impact:+.1f} {unit}",
                                   "_abs": abs(impact)})
            gdel = 0.0
            gmanual = {str(tname).lower(), str(getattr(g, f"{side}_abbr")).lower()} & skip_goalie_teams
            if sport == "nhl" and goalie_df is not None and len(goalie_df) and not gmanual:
                gr = goalie_df[goalie_df.game_id == g.game_id]
                if len(gr):
                    gname = gr.iloc[0].get(f"{side}_goalie")
                    gstat = gr.iloc[0].get(f"{side}_goalie_status") or "unknown"
                    tab = eng.goalie_table(tid)
                    match = next((t for t in tab if gname and _norm_name(t["name"]).split()[-1:] == _norm_name(gname).split()[-1:]), None)
                    if match:
                        p = GOALIE_START_PROB.get(str(gstat), 0.5)
                        gdel = eng.goalie_delta(tid, {match["pid"]: p})
                        game_notes.append({"team": tname, "player": f"{gname} (G)", "status": f"Starter {gstat}",
                                           "play_prob": f"{round(100 * p)}%",
                                           "impact": f"{(kg or 1.0) * gdel:+.2f} goals", "_abs": abs(gdel)})
            adj_home += sign * (k * delta + kg * gdel)
            ctrl_home += sign * (k * old_delta + kg * gdel)
        has_goalie = any(n["player"].endswith("(G)") for n in game_notes)
        row = {"game_id": g.game_id, "inj_adj_home": adj_home if adopted else 0.0,
               "inj_adj_home_unadopted": adj_home, "has_report": bool(reports) or bool(game_notes),
               "goalie_info": has_goalie}
        if sport == "ncaab":
            row.update(_btv_game_columns(btv_side, ctrl_home, adj_home, adopted, btv is not None))
            btv_games[str(g.game_id)] = btv_side
        rows.append(row)
        game_notes = sorted(game_notes, key=lambda n: -n["_abs"])[:8]
        for n in game_notes:
            n.pop("_abs", None)
        notes.append({"game_id": g.game_id, "notes": game_notes})
    return pd.DataFrame(rows), notes


# ------------------------------------------------------ BartTorvik player-level NCAAB injury impact (Dec 22 2026)
# Live trial "ncaab_barttorvik_player_injuries" (betting_model/barttorvik_players.py). For NCAAB players with an injury
# status tonight (Covers report or missed-game estimate) that match a BartTorvik player row, the player's contribution
# to the team injury delta is replaced by his BartTorvik replacement value (minutes %, PORPAGATU!, BPM), scaled by the
# change in absence vs his recent baseline. Unmatched players keep the previous box-score estimate. The previous
# adjustment is kept as the control (btv_inj_control_home) and logged by trial_model.py.
BTV_TRIAL = "ncaab_barttorvik_player_injuries"


def btv_trial_live() -> bool:
    try:
        from .trial_model import is_live
        return bool(is_live(BTV_TRIAL))
    except Exception:
        return True


def _btv_team(btv, eng, g, side: str, tid: str, tname: str, det: list, info: dict, k: float, delta: float,
             btv_side: dict) -> float:
    """Replace matched injured players' contributions with BartTorvik replacement values.
    Returns the team delta in the same rating units as `delta` (points = k * delta)."""
    from . import barttorvik_players as BP
    kk = k if k else 1.0
    loc = str(getattr(g, side, "") or "")
    plist, by_pid_det = [], {x["pid"]: x for x in det}
    for pid, (st, pp) in info.items():
        x = by_pid_det.get(pid)
        if x is None:
            continue
        bt = btv.find([loc, tname], x["name"])
        base = (x["m_hist"] / x["mpg"]) if x.get("mpg", 0) > 1e-9 else 1.0
        plist.append({"pid": pid, "name": x["name"], "status": st, "play_prob": pp, "baseline_played": base,
                      "bt": bt, "old_impact": kk * x["delta"]})
    res = BP.team_adjustment(plist)
    old_pts = kk * delta
    # team delta = full old delta (includes healthy players' small drift) - old injured contributions + new ones
    injured_old = sum(p["old_impact"] for p in plist)
    new_pts = old_pts - injured_old + res["margin"]
    matched = [d for d in res["players"] if d["matched"]]
    total_pts = sum(d["total"] for d in matched)
    live = btv_trial_live()
    btv_side[side] = {"team": tname, "old_pts": old_pts, "new_pts": new_pts if matched else old_pts,
                      "total_pts": total_pts, "matched": len(matched), "injured": len(plist),
                      "players": [{k2: d.get(k2) for k2 in ("pid", "name", "status", "matched", "value", "margin",
                                                            "total", "old_impact")} |
                                   ({"min_pct": d["bt"]["min_pct"], "porpag": d["bt"]["porpag"], "bpm": d["bt"]["bpm"],
                                     "usage": d["bt"]["usage"]} if d.get("bt") else {})
                                   for d in res["players"]],
                      "notes": {d["pid"]: BP.note_text(d) for d in matched}}
    if not matched or not live:
        return delta
    return new_pts / kk


def _btv_game_columns(btv_side: dict, ctrl_home: float, adj_home: float, adopted: bool, available: bool) -> dict:
    from . import barttorvik_players as BP
    h, a = btv_side.get("home") or {}, btv_side.get("away") or {}
    tot = float(h.get("total_pts", 0.0)) + float(a.get("total_pts", 0.0))
    tot = max(-BP.GAME_TOTAL_CAP, min(BP.GAME_TOTAL_CAP, tot))
    live = btv_trial_live() and available
    applied_shift = (adj_home - ctrl_home) if adopted else 0.0
    return {"btv_inj_control_home": ctrl_home,
            "btv_margin_shift": applied_shift,
            "btv_total_adj": tot if (live and adopted) else 0.0,
            "btv_total_trial": tot if available else 0.0,
            "btv_matched": int(h.get("matched", 0)) + int(a.get("matched", 0)),
            "btv_available": bool(available), "btv_live": bool(live)}


# One load per daily run, shared by the daily run and its child processes.
from .run_cache import shared as _shared_run
def _injury_cache_args(a, index=1):
    # Only these game columns affect the availability history; market-line columns do not.
    g = a.get("games")
    cols = ["date", "start_utc", "game_id", "season", "completed", "home_id", "away_id"]
    if isinstance(g, pd.DataFrame) and all(c in g.columns for c in cols):
        a["games"] = g[cols]
    return a


def _status_cache_args(a):
    g = a.get("games")
    cols = ["game_id", "date", "home_id", "away_id", "completed"]
    if isinstance(g, pd.DataFrame) and all(c in g.columns for c in cols):
        a["games"] = g.loc[g.completed, cols]
    return a


history_features = _shared_run(history_features, normalize=_injury_cache_args)
calibrated_status_probs = _shared_run(calibrated_status_probs, normalize=_status_cache_args)
