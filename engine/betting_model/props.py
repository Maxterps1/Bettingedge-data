"""Player stat projections (points / rebounds / assists / threes; NHL goals / assists / shots) from ESPN box scores,
compared with Action Network's public consensus prop lines where the page is posted for the date.

Projection (if the player plays) = per-minute rate x expected minutes.
  rate    : recency-weighted (half-life HL_GAMES of the player's games) stat / minutes, shrunk toward the league
            per-minute rate with PRIOR_MIN prior minutes
  minutes : recency-weighted minutes over the player's recent games (half-life MIN_HL games)
The walk-forward check (props_backtest) compares this with the naive "season average per game" on 2026-27 games.
Historical prop lines are not available for free, so the projections are NOT tested against the betting market.
"""
from __future__ import annotations

import datetime as dt
import json
import re
from collections import defaultdict

import numpy as np
import pandas as pd
import requests

from .fetch import FAILURES, SUCCESSES

HL_GAMES, MIN_HL, PRIOR_MIN = 15.0, 6.0, {"nba": 120.0, "ncaab": 80.0, "nhl": 150.0}
STATS = {"nba": ["pts", "reb", "ast", "fg3"], "ncaab": ["pts", "reb", "ast"], "nhl": ["goals", "assists", "sog"]}
STAT_LABEL = {"pts": "Points", "reb": "Rebounds", "ast": "Assists", "fg3": "Threes made", "goals": "Goals",
              "assists": "Assists", "sog": "Shots on goal"}
AN_PAGES = {("nba", "pts"): "nba/props/points", ("nba", "reb"): "nba/props/rebounds", ("nba", "ast"): "nba/props/assists",
            ("ncaab", "pts"): "ncaab/props/points", ("ncaab", "reb"): "ncaab/props/rebounds",
            ("ncaab", "ast"): "ncaab/props/assists"}
# Published stats: only those where the projection beat the season-average baseline in the 2026-27 walk-forward
# check (props_backtest.py). NBA threes and NHL goals/assists did not, so they are not published.
PUBLISH = {"nba": ["pts", "reb", "ast"], "ncaab": ["pts", "reb", "ast"], "nhl": ["sog"]}
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"}


class Rates:
    """Per player decayed sums, updated game by game (only earlier games are ever used for a projection)."""

    def __init__(self, sport: str):
        self.sport = sport
        self.s = defaultdict(lambda: defaultdict(float))
        self.league = defaultdict(float)

    def project(self, pid: str, stat: str) -> tuple[float | None, float | None, float]:
        v = self.s.get(pid)
        if not v or v["wm_n"] < 1.0:
            return None, None, 0.0
        lr = self.league[stat] / self.league["min"] if self.league["min"] > 0 else 0.0
        rate = (v[stat] + lr * PRIOR_MIN[self.sport]) / (v["min"] + PRIOR_MIN[self.sport])
        mins = v["wm"] / v["wm_n"]
        naive = v["raw_" + stat] / v["n"] if v["n"] else None
        return rate * mins, naive, mins

    def update(self, r):
        v = self.s[r.player_id]
        f, fm = 0.5 ** (1 / HL_GAMES), 0.5 ** (1 / MIN_HL)
        for st in STATS[self.sport]:
            v[st] = v[st] * f + getattr(r, st)
            v["raw_" + st] += getattr(r, st)
            self.league[st] += getattr(r, st)
        v["min"] = v["min"] * f + r.minutes
        v["wm"], v["wm_n"] = v["wm"] * fm + r.minutes, v["wm_n"] * fm + 1
        v["n"] += 1
        self.league["min"] += r.minutes


def walk(sport: str, pg: pd.DataFrame, games: pd.DataFrame, test_from: str | None = None, until: str | None = None):
    """Process games in date order. Returns (engine, backtest rows for games on/after test_from)."""
    eng = Rates(sport)
    dates = games.set_index("game_id")["date"].to_dict()
    p = pg[(pg.goalie == 0)].copy()
    p["date"] = p.game_id.map(dates)
    p = p.dropna(subset=["date"]).sort_values("date")
    if until:
        p = p[p.date < until]
    rows = []
    for d, day in p.groupby("date", sort=True):
        played = day[(day.dnp == 0) & (day.minutes > 0)]
        if test_from and d >= test_from:
            for r in played.itertuples(index=False):
                for st in STATS[sport]:
                    proj, naive, mins = eng.project(r.player_id, st)
                    if proj is not None and naive is not None and mins >= (10 if sport != "nhl" else 8):
                        rows.append({"stat": st, "proj": proj, "naive": naive, "actual": getattr(r, st)})
        for r in played.itertuples(index=False):
            eng.update(r)
    return eng, pd.DataFrame(rows)


def backtest(sport: str, pg: pd.DataFrame, games: pd.DataFrame, test_from: str) -> dict:
    _, bt = walk(sport, pg, games, test_from)
    out = {}
    for st, d in bt.groupby("stat"):
        out[st] = {"n": int(len(d)), "mae_model": round(float((d.proj - d.actual).abs().mean()), 3),
                   "mae_naive_season_avg": round(float((d.naive - d.actual).abs().mean()), 3),
                   "bias": round(float((d.proj - d.actual).mean()), 3)}
    return out


AN_BOOK_NAMES = {"68": "DraftKings", "69": "FanDuel", "71": "BetRivers", "75": "BetMGM", "79": "bet365", "123": "Caesars",
                 "247": "Unibet", "2988": "Fanatics", "1903": "Bally Bet", "2724": "Hard Rock"}
AN_QUOTES: dict = {}  # (sport, stat) -> {player: [{"book", "line", "over", "under"}]} from the latest an_lines call


def an_lines(sport: str, stat: str, date: dt.date) -> tuple[dict, str]:
    """Consensus over/under line by player name from the public Action Network props page (only if it is for `date`)."""
    page = AN_PAGES.get((sport, stat))
    if not page:
        return {}, "no free prop-line page for this stat"
    url = f"https://www.actionnetwork.com/{page}"
    try:
        m = None
        for attempt in range(3):   # retries: a single refused or empty answer blanked a whole sport's lines (Dec 9)
            r = requests.get(url, headers=UA, timeout=25)
            m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', r.text, re.S) if r.status_code == 200 else None
            if m:
                break
            if attempt < 2:
                import time
                time.sleep(3 * (attempt + 1))
        if not m:
            FAILURES.append({"source": "Action Network props page", "url": url, "error": f"HTTP {r.status_code} or no data"})
            return {}, "prop page unavailable"
        cfg = json.loads(m.group(1))["props"]["pageProps"].get("initialMarketConfig") or {}
        SUCCESSES["Action Network props page"] = SUCCESSES.get("Action Network props page", 0) + 1
        if str(cfg.get("date")) != f"{date:%Y%m%d}":
            return {}, f"prop lines for {date} not posted yet"
        resp = cfg.get("response") or {}
        names = {p["id"]: p["full_name"] for p in resp.get("players", [])}
        out = defaultdict(list)
        quotes = defaultdict(dict)
        for bk, mk in (resp.get("markets") or {}).items():
            if bk == "30":
                continue
            for outcomes in (mk.get("event") or {}).values():
                for o in outcomes:
                    if o.get("side") == "over" and o.get("player_id") in names and o.get("value") is not None:
                        out[names[o["player_id"]]].append((bk, float(o["value"]), o.get("odds")))
                    if o.get("side") in ("over", "under") and o.get("player_id") in names and o.get("value") is not None \
                            and bk in AN_BOOK_NAMES:
                        q = quotes[names[o["player_id"]]].setdefault(bk, {"book": AN_BOOK_NAMES[bk], "line": float(o["value"])})
                        q[o["side"]] = o.get("odds")
        AN_QUOTES[(sport, stat)] = {n: list(v.values()) for n, v in quotes.items()}
        lines = {}
        for name, v in out.items():
            cons = [x for x in v if x[0] == "15"]
            vals = [x[1] for x in (cons or v)]
            lines[name] = float(np.median(vals))
        return lines, ""
    except Exception as e:
        FAILURES.append({"source": "Action Network props page", "url": url, "error": repr(e)[:80]})
        return {}, "prop page error"


def quote_for(sport: str, stat: str, name: str, line: float, side: str) -> tuple[str, str]:
    """Best American price and its book for `side` ('Over' or 'Under') at exactly `line`, from FanDuel direct and
    the Action Network per-book copies. Returns ('', '') when no book quotes that line and side."""
    from .odds import american_to_decimal
    from . import fanduel
    qs = []
    fd = fanduel.LAST_QUOTES.get((sport, stat), {}).get(name)
    if fd and fd.get("line") is not None:
        qs.append({"book": "FanDuel", "line": float(fd["line"]), "over": fd.get("over_odds"), "under": fd.get("under_odds")})
    qs += AN_QUOTES.get((sport, stat), {}).get(name, [])
    best = None
    for q in qs:
        v = q.get(side.lower())
        if v is None or abs(float(q["line"]) - float(line)) > 1e-6:
            continue
        try:
            v = int(round(float(v)))
        except (TypeError, ValueError):
            continue
        if abs(v) < 100:
            continue
        if best is None or american_to_decimal(v) > american_to_decimal(best[0]):
            best = (v, q["book"])
    return (f"{best[0]:+d}", best[1]) if best else ("", "")


def prop_fields(sport: str, st: str, name: str, proj: float, line: float | None) -> dict:
    """The clear, ready-to-show fields for one prop (side follows the model: Over when the projection is above the line)."""
    stat = STAT_LABEL[st]
    unit = stat.lower()
    if line is None:
        return {"line": None, "side": "", "price": "", "book": "", "model_projection": round(proj, 1),
                "edge": f"Model {proj:.1f} {unit}, no market line posted yet",
                "label": f"{name} projected {proj:.1f} {unit} (no line posted yet)"}
    side = "Over" if proj >= line else "Under"
    price, book = quote_for(sport, st, name, line, side)
    gap = abs(proj - line)
    edge = f"Model {proj:.1f} {unit} vs line {line:g}, {side}" + (f" by {gap:.1f}" if gap >= 0.05 else " (no lean)")
    label = f"{name} {side} {line:g} {unit}" + (f", {price} {book}" if price else ", price not posted")
    return {"line": float(line), "side": side, "price": price, "book": book, "model_projection": round(proj, 1),
            "edge": edge, "label": label}


def build_props(sport: str, games: pd.DataFrame, target: pd.DataFrame, date: str, inj_notes: list[dict],
                bt: dict | None = None, per_team: int = 3) -> tuple[list[dict], str]:
    """player_props.json entries for the target date's games. Returns (entries, status note)."""
    from . import players
    pg = players.load(sport)
    if pg.empty or target.empty or "pts" not in pg:
        return [], "no box-score data"
    pg = pg.dropna(subset=["pts"]) if sport != "nhl" else pg.dropna(subset=["sog"])
    eng, _ = walk(sport, pg, games[games.completed], until=date)
    dates = games.set_index("game_id")["date"].to_dict()
    recent = pg[(pg.dnp == 0) & (pg.minutes > 0) & (pg.goalie == 0)].copy()
    recent["date"] = recent.game_id.map(dates)
    recent = recent[recent.date < date].sort_values("date")
    last_team = recent.groupby("player_id").agg(team=("team_id", "last"), last=("date", "last"), name=("name", "last"))
    cutoff = (dt.date.fromisoformat(date) - dt.timedelta(days=21)).isoformat()
    last_team = last_team[last_team["last"] >= cutoff]
    pp = {}
    for n in inj_notes:
        for x in n.get("notes", []):
            try:
                pp[(n["game_id"], x["player"])] = int(str(x["play_prob"]).rstrip("%")) / 100
            except ValueError:
                pass
    lines, status = {}, []
    for st in PUBLISH[sport]:
        try:  # FanDuel's own prop lines first, Action Network consensus as fallback (fanduel.merged_prop_lines)
            from .fanduel import merged_prop_lines
            l, s = merged_prop_lines(sport, st, dt.date.fromisoformat(date), an_lines)
        except Exception:
            l, s = an_lines(sport, st, dt.date.fromisoformat(date))
        lines[st] = l
        if s:
            status.append(f"{STAT_LABEL[st]}: {s}")
    out = []
    for g in target.itertuples(index=False):
        game = f"{g.away_name} at {g.home_name}"
        for side in ("home", "away"):
            tid = str(getattr(g, f"{side}_id"))
            roster = last_team[last_team.team == tid]
            cand = []
            for pid, r in roster.iterrows():
                prob = pp.get((g.game_id, r["name"]), 1.0)
                if prob < 0.5:
                    continue
                for st in PUBLISH[sport]:
                    proj, naive, mins = eng.project(pid, st)
                    if proj is None or mins < (15 if sport != "nhl" else 10):
                        continue
                    line = lines[st].get(r["name"])
                    cand.append((st, r["name"], proj, line, prob, mins))
            with_line = [c for c in cand if c[3] is not None]
            main = STATS[sport][0] if sport != "nhl" else "sog"
            top = sorted([c for c in cand if c[0] == main and c[3] is None], key=lambda c: -c[2])[:per_team]
            for st, name, proj, line, prob, mins in with_line + top:
                b = (bt or {}).get(st, {})
                note = (f"Projection if he plays, about {mins:.0f} min expected"
                        + (f"; play chance {round(100 * prob)}%" if prob < 1 else "")
                        + (f"; 2026-27 test error {b['mae_model']} vs {b['mae_naive_season_avg']} for a season average"
                           if b else "")
                        + "; not tested against prop lines (no free history). Estimate only.")
                out.append({"sport": sport.upper(), "game": game, "player": name, "stat": STAT_LABEL[st],
                            "projection": f"{proj:.1f}", "market_line": f"{line:g}" if line is not None else "",
                            **prop_fields(sport, st, name, proj, line), "note": note})
    return out, "; ".join(status)
