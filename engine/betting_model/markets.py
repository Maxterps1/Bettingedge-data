"""Per-game market snapshot from Action Network's public scoreboard JSON: opener, multi-book consensus, public splits.

Used by monitor.py (live line-move monitor), public.json, results settlement and the move-playbook backfill.
Home-team view everywhere: spread_home < 0 means the home team is favoured.
"""
from __future__ import annotations

import datetime as dt
import statistics
from zoneinfo import ZoneInfo

from .actionnetwork import REAL_BOOKS, _book_lines, _fetch_day, _mode_line, mode_spread
from .odds import no_vig

TZ = ZoneInfo("America/Los_Angeles")
SPORT_LABEL = {"nba": "NBA", "nhl": "NHL", "ncaab": "NCAAB", "nfl": "NFL", "ncaaf": "NCAAF"}


def _pct(o: dict | None, kind: str):
    try:
        v = o["bet_info"][kind]["percent"]
        return int(v) if v is not None else None
    except (KeyError, TypeError):
        return None


def public_split(ev: dict, home_id: int) -> dict:
    """Book 15 (consensus) bet_info: share of tickets and of money on the home side / over."""
    out = {}
    for mk, side_key in (("spread", "spread"), ("moneyline", "ml")):
        for o in ev.get(mk, []) or []:
            if o.get("is_live"):
                continue
            if o.get("team_id") == home_id or o.get("side") == "home":
                out[f"{side_key}_tickets_home"], out[f"{side_key}_money_home"] = _pct(o, "tickets"), _pct(o, "money")
    for o in ev.get("total", []) or []:
        if o.get("side") == "over" and not o.get("is_live"):
            out["total_over_tickets"], out["total_over_money"] = _pct(o, "tickets"), _pct(o, "money")
    return {k: v for k, v in out.items() if v is not None and not (v == 0 and k.endswith("money_home") and False)}


def game_snapshot(g: dict) -> dict | None:
    """One AN game -> flat dict: names, start, status, score, open line, consensus line, per-book lines, splits."""
    teams = {t["id"]: t for t in g.get("teams", [])}
    h, a = teams.get(g.get("home_team_id")), teams.get(g.get("away_team_id"))
    if not h or not a:
        return None
    hid = g["home_team_id"]
    mk = g.get("markets") or {}
    books = {}
    for bk, m in mk.items():
        bk = int(bk)
        if bk in REAL_BOOKS:
            bl = _book_lines(m.get("event", {}), hid)
            if bl:
                books[bk] = bl
    from .actionnetwork import drop_partial_game_lines, _sport_of
    drop_partial_game_lines(books, _sport_of(g))
    from .actionnetwork import drop_reversed_moneylines
    drop_reversed_moneylines(books, _sport_of(g), f"{a.get('full_name')} at {h.get('full_name')}")
    out = {"an_id": g["id"], "start_utc": g.get("start_time"), "status": g.get("status"),
           "home": h.get("full_name"), "away": a.get("full_name"),
           "home_abbr": h.get("abbr"), "away_abbr": a.get("abbr"), "books": books, "n_books": len(books)}
    bx = g.get("boxscore") or {}
    if g.get("status") == "complete" and bx.get("total_home_points") is not None:
        out["home_score"], out["away_score"] = bx.get("total_home_points"), bx.get("total_away_points")
    op = _book_lines((mk.get("30") or {}).get("event", {}), hid)
    for k in ("spread_home", "total", "ml_home", "ml_away"):
        if op.get(k) is not None:
            out[f"open_{k}"] = op[k]
    if op.get("ml_home") and op.get("ml_away") and abs(op["ml_home"]) >= 100 and abs(op["ml_away"]) >= 100:
        out["open_p_home"] = no_vig(op["ml_home"], op["ml_away"])[0]
    vals = list(books.values())
    sp = mode_spread([b.get("spread_home") for b in vals])
    tl = _mode_line([b.get("total") for b in vals])
    if sp is not None:
        out["spread_home"] = sp
        oh = [b.get("spread_odds_home") for b in vals if b.get("spread_home") == sp and b.get("spread_odds_home")]
        if oh:
            out["spread_odds_home"] = statistics.median(oh)
        oa = [b.get("spread_odds_away") for b in vals if b.get("spread_home") == sp and b.get("spread_odds_away")]
        if oa:
            out["spread_odds_away"] = statistics.median(oa)
    if tl is not None:
        out["total"] = tl
    ps = [no_vig(b["ml_home"], b["ml_away"])[0] for b in vals
          if b.get("ml_home") and b.get("ml_away") and abs(b["ml_home"]) >= 100 and abs(b["ml_away"]) >= 100]
    if ps:
        out["p_home"] = statistics.median(ps)
        out["ml_home"] = _median_price([b["ml_home"] for b in vals if b.get("ml_home")])
        out["ml_away"] = _median_price([b["ml_away"] for b in vals if b.get("ml_away")])
    out.update(public_split((mk.get("15") or {}).get("event", {}), hid))
    return out


def _median_price(prices):
    """Median American price taken in implied-probability space (a plain median of -110 and +100 would be -5)."""
    ps = [abs(x) / (abs(x) + 100) if x < 0 else 100 / (x + 100) for x in prices if abs(x) >= 100]
    if not ps:
        return None
    p = statistics.median(ps)
    return round(-100 * p / (1 - p)) if p > 0.5 else round(100 * (1 - p) / p)


FOOTBALL_LEAGUES = ("nfl", "ncaaf")


def _pt_date(iso_utc) -> str:
    try:
        return dt.datetime.fromisoformat(str(iso_utc).replace("Z", "+00:00")).astimezone(TZ).date().isoformat()
    except Exception:
        return ""


def day_snapshots(sport: str, d: dt.date, today: dt.date) -> list[dict]:
    p = _fetch_day(sport, d, today) or {}
    out = []
    for g in p.get("games", []):
        s = game_snapshot(g)
        if s:
            # football: Action Network ignores the date and returns the whole week -> keep the Pacific date only
            if sport in FOOTBALL_LEAGUES and _pt_date(s.get("start_utc")) != d.isoformat():
                continue
            s["sport"] = sport
            out.append(s)
    if sport in FOOTBALL_LEAGUES and not out and d < today:
        # a past football date outside the current week: read that season's weekly payloads (cached once final)
        from .config import SPORTS
        for lab, (s0, e0) in SPORTS[sport].seasons.items():
            if s0 <= d.isoformat() <= e0:
                out = [x for x in week_snapshots(sport, s0, today) if _pt_date(x.get("start_utc")) == d.isoformat()]
    return out


def week_snapshots(sport: str, season_start: str, asof: dt.date) -> list[dict]:
    """Football history: every game of a season from the season+week endpoint (completed games carry scores)."""
    from .actionnetwork import FOOTBALL_WEEKS, _fetch_week
    out = []
    for stype, w in FOOTBALL_WEEKS[sport]:
        for g in (_fetch_week(sport, int(season_start[:4]), stype, w) or {}).get("games", []):
            s = game_snapshot(g)
            if s and _pt_date(s.get("start_utc")) < asof.isoformat():
                s["sport"] = sport
                out.append(s)
    return out


def game_label(away: str, home: str) -> str:
    return f"{away} at {home}"


def pt_text(iso_utc: str | None) -> str:
    try:
        t = dt.datetime.fromisoformat(str(iso_utc).replace("Z", "+00:00")).astimezone(TZ)
        return t.strftime("%a %b %-d, %-I:%M %p PT")
    except Exception:
        return ""


def completed_table(sport: str, asof: dt.date, espn_games, seasons=("2025-26", "2026-27")):
    """Every completed AN game in the seasons, matched to ESPN game ids: opener, closing consensus, final public
    splits, scores. Returns a DataFrame (game_id = ESPN id)."""
    import pandas as pd
    from .actionnetwork import match_games
    from .config import SPORTS
    snaps = []
    for season in seasons:
        s, e = SPORTS[sport].seasons[season]
        d, end = dt.date.fromisoformat(s), min(dt.date.fromisoformat(e), asof - dt.timedelta(days=1))
        if sport in FOOTBALL_LEAGUES:
            if d <= end:
                snaps += [x for x in week_snapshots(sport, s, asof) if x.get("home_score") is not None]
            continue
        while d <= end:
            snaps += [x for x in day_snapshots(sport, d, asof) if x.get("home_score") is not None]
            d += dt.timedelta(days=1)
    if not snaps:
        return pd.DataFrame()
    df = pd.DataFrame([{k: v for k, v in x.items() if k != "books"} for x in snaps])
    m = match_games(espn_games[espn_games.completed], df.rename(columns={"start_utc": "an_start", "home": "an_home",
                                                                          "away": "an_away"}))
    df = df.merge(m, on="an_id")
    # orient to ESPN home where AN lists teams the other way (neutral sites)
    sw = df.an_swapped.astype(bool)
    for c in ("open_spread_home", "spread_home"):
        df.loc[sw, c] = -df.loc[sw, c]
    for c in ("spread_tickets_home", "spread_money_home", "ml_tickets_home", "ml_money_home"):
        if c in df:
            df.loc[sw, c] = 100 - df.loc[sw, c]
    for c in ("p_home", "open_p_home"):
        if c in df:
            df.loc[sw, c] = 1 - df.loc[sw, c]
    if "ml_home" in df:
        df.loc[sw, ["ml_home", "ml_away"]] = df.loc[sw, ["ml_away", "ml_home"]].values
    return df
