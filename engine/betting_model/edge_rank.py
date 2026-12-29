"""Edge ranking for games.json: which games disagree most with the market in a way we can trust.

Adds six NEW fields to each game that has a market (existing fields are never touched):
  edge_rank    int, 1 = best on that Pacific tip date, across all sports (ties broken by earlier tip)
  edge_score   int 0-100
  edge_market  "spread" or "total"
  edge_side    e.g. "UMBC -4.5" or "Under 141.5"
  edge_points  float, model-vs-market gap in points (goals for hockey totals) in our direction
  edge_note    one plain sentence
Games with no market line get none of the six keys.

How the score is built (all numbers are estimates, not guarantees):
  1. Probability edge = raw locksAI probability of the side minus the no-vig market probability, the same
     edges.market_rows math best_bets.py uses. Games.json carries only the consensus line, so the market probability is
     50% at that line (best_bets.py "feed screen" assumption). The raw edge is capped at 15 points (an edge that large
     is treated as bad data, best_bets.py max_ev idea), then shrunk toward the market with the fitted model weight for
     that sport and market (calibration.json, floored at 0.1 as in edges.model_weight): the same blend best_bets.py
     ranks by, so a market where the model has shown no skill counts for less.
  2. Reliability factor in [0, 1], product of:
       size     huge spreads are the least reliable (blowouts: bench play, garbage time, rating errors at the extremes)
       gap      a gap bigger than the sport's usual scale shrinks again. The Dec 3 backtest found NCAAB spread gaps of 6+
                points won less often (42.4%) than gaps of 2+ (45.7%), so a bigger raw gap is not a stronger signal
       mismatch NCAAB games with a 15+ point spread (low-major vs high-major, thin ratings)
       injury   unknown or uncertain injuries / unconfirmed goalies (injuries.json)
       side     NBA / NCAAB total Overs (the backtest shows model Overs not paying)
       line     books split, wide book range, few books, odds_check older than 3 h, or odds_check and games.json
                disagree on the number
  3. edge_score = 100 * min(1, blended probability edge * reliability / 0.02).
Nothing here is a bet recommendation: the closing market has beaten locksAI in backtests.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from .config import SPORTS
from .edges import market_rows
from .market_join import _row_market, _spread_for_home, _teams
from .model import load_params

PT = ZoneInfo("America/Los_Angeles")
EDGE_KEYS = ["edge_rank", "edge_score", "edge_market", "edge_side", "edge_points", "edge_note"]
PROB_EDGE_CAP = 0.15
SCORE_FULL_AT = 0.02          # blended (shrunk) edge * reliability that earns 100
ODDS_STALE_H = 3.0
# typical size of a model-vs-market gap, in points (goals for NHL): beyond this a bigger gap is less trustworthy
GAP_SCALE = {("nba", "spread"): 6.0, ("ncaab", "spread"): 6.0, ("nfl", "spread"): 6.0, ("ncaaf", "spread"): 7.0,
             ("nhl", "spread"): 1.0, ("nba", "total"): 8.0, ("ncaab", "total"): 8.0, ("nfl", "total"): 8.0,
             ("ncaaf", "total"): 10.0, ("nhl", "total"): 1.0}
UNSURE = re.compile(r"gtd|day-to-day|questionable|doubtful|probable|unconfirmed|unknown", re.I)

MULTI_MASCOTS = {
    "trail blazers", "maple leafs", "blue jackets", "golden knights", "red wings", "fighting illini", "blue devils",
    "golden gophers", "red raiders", "demon deacons", "yellow jackets", "crimson tide", "tar heels", "golden eagles",
    "blue jays", "red storm", "golden hurricane", "mean green", "green wave", "scarlet knights", "nittany lions",
    "horned frogs", "sun devils", "running rebels", "fighting irish", "delta devils", "blue hens", "red foxes",
    "black bears", "golden bears", "red wolves", "black knights", "golden flashes", "rainbow warriors",
    "fighting hawks", "great danes", "mountain hawks", "blue raiders", "ragin cajuns", "golden lions", "lady vols",
    "thundering herd", "purple aces", "big green", "big red", "big blue", "red flash", "scarlet hawks", "wolf pack", "sea wolves",
    "river hawks", "blue hose", "golden panthers", "gray wolves", "red hawks", "blue demons", "orange",
    "wildcats", "mountaineers", "fighting camels", "bearkats", "golden grizzlies", "demon", "jackrabbits",
}
PRO_SPORTS = ("nba", "nhl", "nfl")


def short_name(team: str, sport: str) -> str:
    """'UMBC Retrievers' -> 'UMBC'; pro teams keep the nickname ('Atlanta Hawks' -> 'Hawks'). Falls back to the full name."""
    words = str(team).split()
    if len(words) < 2:
        return str(team)
    last2 = " ".join(words[-2:]).lower()
    nick = words[-2:] if last2 in MULTI_MASCOTS else words[-1:]
    if sport in PRO_SPORTS:
        return " ".join(nick)
    rest = words[:-len(nick)]
    return " ".join(rest) or str(team)


def _f(x) -> float | None:
    try:
        v = float(str(x).replace("%", "").strip())
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def _norm(g: str) -> str:
    return " ".join(str(g).replace(" @ ", " at ").lower().split())


def _parse_ts(s):
    try:
        t = dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return t if t.tzinfo else t.replace(tzinfo=PT)


def model_margin_home(game: dict, home: str, away: str) -> float | None:
    """games.json 'locksai_margin' is spread notation for a named team ('UMBC Retrievers -2.8' = UMBC favored by 2.8)."""
    t = str(game.get("locksai_margin") or "").strip()
    try:
        team, num = t.rsplit(" ", 1)
        val = float(num)
    except ValueError:
        return None
    if team == home:
        return -val
    if team == away:
        return val
    return None


# ------------------------------------------------------------------------------------------ reliability pieces
def size_factor(sport: str, market: str, market_spread_home: float | None) -> float:
    """Huge spreads are the least reliable. 1.0 up to 10, then down to 0.2 at 30+ (spreads only)."""
    if market != "spread" or market_spread_home is None:
        return 1.0
    a = abs(market_spread_home)
    if sport == "nhl":
        return 1.0
    if a <= 10:
        return 1.0
    if a <= 20:
        return 1.0 - 0.4 * (a - 10) / 10          # 10 -> 1.0, 20 -> 0.6
    if a <= 30:
        return 0.6 - 0.25 * (a - 20) / 10         # 20 -> 0.6, 30 -> 0.35
    return max(0.2, 0.35 - 0.015 * (a - 30))      # 30 -> 0.35, 40+ -> 0.2


def gap_factor(sport: str, market: str, gap_pts: float) -> float:
    scale = GAP_SCALE.get((sport, market), 6.0)
    r = abs(gap_pts) / scale
    return 1.0 if r <= 1 else 1.0 / (1.0 + (r - 1.0) ** 2)


def mismatch_factor(sport: str, market: str, market_spread_home: float | None) -> float:
    if sport == "ncaab" and market == "spread" and market_spread_home is not None and abs(market_spread_home) >= 15:
        return 0.85
    return 1.0


def side_factor(sport: str, market: str, side: str) -> float:
    """Backtest (reports/totals_backtest_2026-12-08): locksAI Over leans on NBA and NCAAB totals won 49 to 50% (gap 2+),
    below the 50% coin flip and the 52.4% break-even, in both seasons; Unders were closer to 52%. Overs count 15% less."""
    return 0.85 if (market == "total" and side == "Over" and sport in ("nba", "ncaab")) else 1.0


def injury_factor(sport: str, inj: dict | None) -> tuple[float, str]:
    """(factor, short reason or ''). No injury row for the game costs 8% (NHL: 5%, goalies are the main risk);
    each uncertain player 6% (max 24%); a large listed impact 5% more. A player is uncertain when his status says
    GTD / day-to-day / questionable / doubtful / unconfirmed, or the feed gives a 10-90% chance to play and an impact
    of 0.5+ points (an 'estimate' of a bench player missing a game is not counted)."""
    if inj is None:
        return (0.95, "goalie news not in the feed") if sport == "nhl" else (0.92, "no injury data for this game")
    unsure, impact = 0, 0.0
    for n in inj.get("notes") or []:
        imp = re.search(r"-?\d+(?:\.\d+)?", str(n.get("impact", "")))
        mag = abs(float(imp.group(0))) if imp else 0.0
        impact += mag
        pp = _f(n.get("play_prob"))
        if UNSURE.search(str(n.get("status", ""))) or (pp is not None and 10 < pp < 90 and mag >= 0.5):
            unsure += 1
    f = 1.0 - min(0.24, 0.06 * unsure)
    reason = ""
    if unsure:
        reason = "unconfirmed goalie or injury news" if sport == "nhl" else "uncertain injury news"
    if impact >= 3.0:
        f -= 0.05
        reason = reason or "large injury impact"
    return max(0.5, f), reason


def line_factor(odds: dict | None, game: dict, market: str, now: dt.datetime, odds_age_h: float | None) -> tuple[float, str]:
    """Stale or split lines. Returns (factor, short reason or '')."""
    if odds is None:
        return 0.8, "no live book quotes"
    f, why = 1.0, []
    from .source_merge import books_split_blocks_market
    market_split = books_split_blocks_market(odds, market)
    if market_split:
        f *= 0.5
        why.append("books split")
    rng = _f(odds.get("spread_range" if market == "spread" else "total_range"))
    if rng is not None and rng >= 1.0 and not market_split:
        f *= 0.85
        why.append("books differ by a point or more")
    nb = _f(odds.get("books_quoted"))
    if nb is not None and nb < 3:
        f *= 0.85
        why.append("few books")
    if odds_age_h is not None and odds_age_h > ODDS_STALE_H:
        f *= 0.8
        why.append("stale odds feed")
    home_away = _teams(game["game"])
    if home_away:
        away, home = home_away
        sp, tot, _ = _row_market(odds, home, away)
        mine = _f(game.get("market_spread")) if market == "spread" else _f(game.get("market_total"))
        theirs = sp if market == "spread" else tot
        if mine is not None and theirs is not None and abs(mine - theirs) >= 1.0:
            f *= 0.6
            why.append("games and odds feeds disagree on the number")
    return f, ", ".join(why)


# --------------------------------------------------------------------------------------------- core scoring
def _market_series(sport: str, game: dict, home: str, away: str, mm: float, mt: float, ms: float | None,
                   tot: float | None) -> pd.Series:
    row = {"game_id": game["game"], "date": str(game.get("tip_time", ""))[:10], "start_utc": game.get("tip_time"),
           "away_name": away, "home_name": home, "market_source": "games.json consensus",
           "proj_margin": mm, "proj_total": mt,
           "spread_home": ms if ms is not None else float("nan"), "total": tot if tot is not None else float("nan"),
           "p_spread_home_mkt": 0.5 if ms is not None else float("nan"),
           "p_over_mkt": 0.5 if tot is not None else float("nan"),
           "p_ml_home_mkt": float("nan")}
    for k in ("best_spread_home_odds", "best_spread_away_odds", "best_over_odds", "best_under_odds"):
        row[k] = -110.0
    if sport == "nhl":
        row["lam_home"], row["lam_away"] = (mt + mm) / 2, (mt - mm) / 2
    return pd.Series(row)


def score_game(game: dict, odds: dict | None, inj: dict | None, now: dt.datetime, odds_age_h: float | None,
               prm_cache: dict) -> dict | None:
    """The six edge fields for one game, or None when the game has no market or no locksAI projection."""
    sport = str(game.get("sport", "")).lower()
    if sport not in SPORTS:
        return None
    t = _teams(game.get("game", ""))
    if not t:
        return None
    away, home = t
    ms, tot = _f(game.get("market_spread")), _f(game.get("market_total"))
    mm = model_margin_home(game, home, away)
    mt = _f(game.get("locksai_total"))
    if mm is None or mt is None or (ms is None and tot is None):
        return None
    if sport not in prm_cache:
        prm_cache[sport] = load_params(sport)
    prm = prm_cache[sport]
    rows = market_rows(sport, _market_series(sport, game, home, away, mm, mt, ms, tot), prm)
    best = None
    for r in rows:
        if r["market"] == "moneyline":
            continue
        market = "total" if r["market"] == "total" else "spread"
        p_edge = float(r["p_model_raw"]) - float(r["p_market_fair"])
        if market == "total":
            gap = (mt - tot) if r["side"] == "Over" else (tot - mt)
        else:
            gap = (mm + ms) if r["side"] == home else -(mm + ms)
        gap = float(gap)
        f_size = size_factor(sport, market, ms)
        f_gap = gap_factor(sport, market, gap)
        f_mis = mismatch_factor(sport, market, ms)
        f_inj, why_inj = injury_factor(sport, inj)
        f_line, why_line = line_factor(odds, game, market, now, odds_age_h)
        f_side = side_factor(sport, market, r["side"])
        rel = f_size * f_gap * f_mis * f_inj * f_line * f_side
        adj = max(0.0, min(p_edge, PROB_EDGE_CAP)) * float(r["model_weight"]) * rel
        score = int(round(100 * min(1.0, adj / SCORE_FULL_AT)))
        cand = {"market": market, "row": r, "gap": gap, "p_edge": p_edge, "rel": rel, "score": score, "adj": adj,
                "f": {"side": f_side, "size": f_size, "gap": f_gap, "mismatch": f_mis, "injury": f_inj, "line": f_line},
                "why_inj": why_inj, "why_line": why_line}
        if best is None or (cand["adj"], cand["gap"]) > (best["adj"], best["gap"]):
            best = cand
    if best is None:
        return None
    r, market, gap = best["row"], best["market"], best["gap"]
    if market == "total":
        side = f"{r['side']} {tot:g}"
        unit = "goals" if sport == "nhl" else "points"
    else:
        team = r["side"]
        side = f"{short_name(team, sport)} {r['line']}"
        unit = "points"
    reasons = []
    if best["f"]["size"] < 0.9:
        reasons.append(f"a huge {abs(ms):g}-point spread")
    if best["f"]["gap"] < 0.9:
        reasons.append("an unusually large model gap")
    if best["f"]["mismatch"] < 1:
        reasons.append("a team-quality mismatch")
    if best["f"]["side"] < 1:
        reasons.append("model Overs not paying in the backtest")
    if best["why_inj"]:
        reasons.append(best["why_inj"])
    if best["why_line"]:
        reasons.append(best["why_line"])
    if gap <= 0 or best["p_edge"] <= 0:
        note = f"locksAI has no side differing from the {market} line in a way worth ranking; closest is {side}."
    else:
        note = (f"locksAI is {gap:.1f} {unit} from the market {market} on {side} (raw {100 * float(r['p_model_raw']):.0f}% "
                f"vs market {100 * float(r['p_market_fair']):.0f}%)")
        note += f"; score cut for {', '.join(reasons[:3])}." if reasons else "; no reliability concerns found."
    from .feed import plain
    return {"edge_score": best["score"], "edge_market": market, "edge_side": plain(side),
            "edge_points": round(gap, 1), "edge_note": plain(note)}


def rank_doc(games_doc: dict, odds_doc: dict | None = None, inj_doc: dict | None = None,
             now: dt.datetime | None = None) -> dict:
    """Add the edge_* fields to games_doc['games'] in place (existing keys untouched, old edge_* removed first).
    Returns counts. Rank restarts for each Pacific tip date."""
    now = now or dt.datetime.now(dt.timezone.utc)
    odds_by = {_norm(g.get("game", "")): g for g in (odds_doc or {}).get("games", [])}
    inj_by = {_norm(g.get("game", "")): g for g in (inj_doc or {}).get("games", [])}
    ots = _parse_ts((odds_doc or {}).get("updated_at"))
    odds_age = (now - ots).total_seconds() / 3600 if ots else None
    cache: dict = {}
    scored = []
    ranked = unranked = 0
    for g in games_doc.get("games", []):
        for k in EDGE_KEYS:
            g.pop(k, None)
        k = _norm(g.get("game", ""))
        res = score_game(g, odds_by.get(k), inj_by.get(k), now, odds_age, cache)
        if res is None:
            unranked += 1
            continue
        tip = _parse_ts(g.get("tip_time"))
        day = tip.astimezone(PT).date().isoformat() if tip else "?"
        scored.append((day, -res["edge_score"], -(res["edge_points"] if res["edge_points"] > 0 else 0),
                       tip.timestamp() if tip else 0, g["game"], g, res))
    scored.sort(key=lambda x: x[:5])
    counter: dict = {}
    for day, _, _, _, _, g, res in scored:
        counter[day] = counter.get(day, 0) + 1
        g["edge_rank"] = counter[day]
        for k in ("edge_score", "edge_market", "edge_side", "edge_points", "edge_note"):
            g[k] = res[k]
        ranked += 1
    return {"ranked": ranked, "unranked": unranked}


def rank_feed(out_dir: Path | str | None = None, now: dt.datetime | None = None) -> dict:
    """Recompute edge_* in <out_dir>/games.json using odds_check.json and injuries.json from the same folder.
    Writes only when something changed (updated_at is left alone). Safe to run repeatedly."""
    out_dir = Path(out_dir or os.environ.get("BE_DATA_REPO", "/workspace/bettingedge-data-repo"))
    p = out_dir / "games.json"
    if not p.exists():
        return {"ranked": 0, "unranked": 0, "changed": False}

    def load(name):
        q = out_dir / name
        try:
            return json.loads(q.read_text()) if q.exists() else None
        except Exception:
            return None

    doc = json.loads(p.read_text())
    before = json.dumps(doc, sort_keys=True)
    stats = rank_doc(doc, load("odds_check.json"), load("injuries.json"), now)
    changed = json.dumps(doc, sort_keys=True) != before
    if changed:
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
        os.replace(tmp, p)
    return {**stats, "changed": changed}
