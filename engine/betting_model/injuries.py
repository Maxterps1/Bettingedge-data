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
class Availability:
    """Walks dates in order, keeping recency-weighted player/team state built ONLY from earlier games."""

    def __init__(self, sport: str, half_life: float, repl: float | None = None):
        self.sport, self.hl = sport, float(half_life)
        self.repl = repl
        self.m0 = PRIOR_MINUTES[sport]
        self.team_w = defaultdict(float)                       # team -> weighted team games
        self.tp = {}                                           # (team, pid) -> dict
        self.by_team = defaultdict(set)                        # team -> pids with a (team, pid) entry
        self.pr = defaultdict(lambda: [0.0, 0.0, 0.0, "", ""])  # pid -> [w gmsc, w minutes, w games played, name, last team]
        self.gk = defaultdict(lambda: [0.0, 0.0])               # goalie pid -> [w shots against, w saves]
        self.last_day = None
        self.season = None
        self.league = [0.0, 0.0]                               # w gmsc, w minutes (league prior rate)
        self.returns = defaultdict(lambda: [0, 0])             # missed-streak n -> [cases, played next]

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
        for r in box.itertuples(index=False):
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


def _box_by_game(pg: pd.DataFrame) -> dict:
    return {(g, t): d for (g, t), d in pg.groupby(["game_id", "team_id"])}


def history_features(sport: str, games: pd.DataFrame, pg: pd.DataFrame, half_life: float,
                     repl: float | None = None, stop_before: str | None = None):
    """Per completed game: availability deltas using only earlier games (actual availability = who played).
    Returns (features DataFrame, engine state after the last processed date)."""
    eng = Availability(sport, half_life, repl)
    box = _box_by_game(pg)
    have = set(pg.game_id.unique())
    g = games.sort_values("start_utc")
    rows = []
    for d, day in g.groupby("date", sort=True):
        if stop_before and d >= stop_before:
            break
        eng._decay(dt.date.fromisoformat(d))
        for r in day.itertuples(index=False):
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
                pl = b[(b.dnp == 0) & (b.minutes > 0)]
                sk = pl[pl.goalie == 0]
                roster_ids = {p["pid"]: p for p in eng.roster(tid)}
                exp = {pid: (p["mpg"] if pid in set(sk.player_id) else 0.0) for pid, p in roster_ids.items()}
                newcomers = {}
                for pid in set(sk.player_id) - set(roster_ids):
                    pm = eng.pr[pid]
                    if pm[2] >= 3 and pm[4] and pm[4] != tid:        # established player arriving from another team
                        newcomers[pid] = pm[1] / pm[2]
                delta, det = eng.team_delta(tid, exp, newcomers)
                rec[f"{side}_inj"] = delta
                miss = sorted([x for x in det if x["exp"] == 0 and x["delta"] < 0], key=lambda x: x["delta"])[:3]
                rec[f"{side}_missing"] = "; ".join(f"{x['name']} {x['delta']:+.1f}" for x in miss)
                if sport == "nhl":
                    gl = pl[pl.goalie == 1]
                    starter = gl.sort_values("minutes", ascending=False).player_id.iloc[0] if len(gl) else None
                    rec[f"{side}_goalie"] = eng.goalie_delta(tid, {starter: 1.0}) if starter else 0.0
                else:
                    rec[f"{side}_goalie"] = 0.0
            rows.append(rec)
        for r in day.itertuples(index=False):
            if not r.completed or r.game_id not in have:
                continue
            for side in ("home", "away"):
                tid = str(getattr(r, f"{side}_id"))
                b = box.get((r.game_id, tid))
                if b is not None:
                    eng.update(tid, b)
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
    res = defaultdict(lambda: [0, 0])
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
    reports = espn_reports(sport) if sport != "ncaab" else []
    if reports:
        archive_reports(sport, date, reports)
    table, _ = calibrated_status_probs(sport, pg, games)
    for r in reports:
        r["play_prob"] = status_prob(r["status"], r["fantasy"], table)
    by_pid = {r["pid"]: r for r in reports if r["pid"]}
    by_name = {(_norm_name(r["team"]), _norm_name(r["player"])): r for r in reports}
    ret = return_probs(eng)
    rows, notes = [], []
    unit = "goals" if sport == "nhl" else "pts"
    for g in target.itertuples(index=False):
        adj_home, game_notes = 0.0, []
        for side, sign in (("home", 1), ("away", -1)):
            tid, tname = str(getattr(g, f"{side}_id")), getattr(g, f"{side}_name")
            exp, info = {}, {}
            for p in eng.roster(tid):
                rep = by_pid.get(p["pid"]) or by_name.get((_norm_name(tname), _norm_name(p["name"])))
                if rep is not None:
                    pp, st = rep["play_prob"], (rep["fantasy"] if rep["fantasy"] in ("GTD", "OFS") else rep["status"])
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
            manual = {str(tname).lower(), str(getattr(g, f"{side}_abbr")).lower()} & skip_teams
            if manual:
                delta = 0.0
                game_notes.append({"team": tname, "player": "Manual adjustment", "status": "inputs/adjustments.csv overrides the model",
                                   "play_prob": "", "impact": "", "_abs": 99})
            for x in sorted(det, key=lambda x: x["delta"]):
                if x["pid"] not in info:
                    continue
                st, pp = info[x["pid"]]
                impact = (k if k else 1.0) * x["delta"]
                if abs(impact) < (0.05 if sport == "nhl" else 0.3) and pp > 0.95:
                    continue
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
        has_goalie = any(n["player"].endswith("(G)") for n in game_notes)
        rows.append({"game_id": g.game_id, "inj_adj_home": adj_home if adopted else 0.0,
                     "inj_adj_home_unadopted": adj_home, "has_report": bool(reports) or bool(game_notes),
                     "goalie_info": has_goalie})
        game_notes = sorted(game_notes, key=lambda n: -n["_abs"])[:8]
        for n in game_notes:
            n.pop("_abs", None)
        notes.append({"game_id": g.game_id, "notes": game_notes})
    return pd.DataFrame(rows), notes
