"""Merge and cross-check every odds and public-split source for the day's games -> odds_check.json (plain text).

Line sources per game:
  * Action Network per-book copies: Consensus, DraftKings, FanDuel, BetMGM, Caesars, bet365, BetRivers, Unibet
  * FanDuel Sportsbook direct (fanduel.py): FanDuel's own feed; also catches a stale Action Network copy of FanDuel
  * ESPN scoreboard odds (DraftKings, ESPN's provider)
Public splits: Action Network (tickets % and money %) and ScoresAndOdds (bets % and money %, cross-check).

Rules (also in README "Data sources"):
  * consensus line = most common line across real books (same as the model); range = max - min across books
  * "books split" when the spread range >= SPLIT_SPREAD[sport] or total range >= SPLIT_TOTAL[sport]
  * "source conflict" when the same book differs between two sources (FanDuel direct vs Action Network's FanDuel,
    ESPN DraftKings vs Action Network's DraftKings) by >= CONFLICT[sport] on spread or total, or when the two split
    sources disagree on the majority-ticket side by >= SPLIT_CONFLICT_PCT points
"""
from __future__ import annotations

import datetime as dt
import math
import re
import statistics
from zoneinfo import ZoneInfo

import requests

from . import actionnetwork as an
from . import fanduel
from .fetch import FAILURES, SUCCESSES, get_json
from .teamnames import clean_team_name

PT = ZoneInfo("America/Los_Angeles")
SPLIT_SPREAD = {"nba": 1.5, "ncaab": 1.5, "nhl": 1.0, "nfl": 1.5, "ncaaf": 2.0}
SPLIT_TOTAL = {"nba": 2.0, "ncaab": 2.0, "nhl": 1.0, "nfl": 1.5, "ncaaf": 2.0}
CONFLICT = {"nba": 1.0, "ncaab": 1.0, "nhl": 0.5, "nfl": 1.0, "ncaaf": 1.5}
LARGE_SPREAD_PTS = 20.0


def market_split_limit(sport: str, market: str, line=None) -> float:
    """Shared book-split limit for odds_check status, pick_gates.gate_books, and early_picks.
    Normal spreads/totals use CONFLICT[sport]. Very large spreads (|spread| >= 20 pts, e.g. NCAAB blowouts)
    allow SPLIT_SPREAD[sport] (1.5 pts in basketball/NFL, 2.0 in NCAAF) so a normal 1-pt difference on a
    30-pt spread is not treated as a book split."""
    sp = str(sport or "").lower()
    mk = "total" if str(market or "").lower() == "total" else "spread"
    base = CONFLICT.get(sp, 1.0)
    if mk == "spread" and sp in ("nba", "ncaab", "nfl", "ncaaf") and line is not None:
        try:
            if abs(float(line)) >= LARGE_SPREAD_PTS:
                try:
                    from . import trials
                    if not trials.is_live("large_spread_split_relax"):
                        return base
                except Exception:
                    pass
                return max(base, SPLIT_SPREAD.get(sp, 1.5))
        except (TypeError, ValueError):
            pass
    return base
SPLIT_CONFLICT_PCT = 15
ESPN_PATH = {"nba": "basketball/nba", "nhl": "hockey/nhl", "ncaab": "basketball/mens-college-basketball",
             "nfl": "football/nfl", "ncaaf": "football/college-football"}
SAO = {"nba": "nba", "nhl": "nhl", "ncaab": "ncaab", "nfl": "nfl", "ncaaf": "ncaaf"}
ESPN_EXTRA = {"ncaab": "&groups=50&limit=500", "ncaaf": "&groups=80&limit=300"}   # D-I basketball, FBS football


def _n(s: str) -> str:
    s = re.sub(r"[^a-z0-9 ]", "", str(s).lower().replace("&", "and").replace("st.", "state"))
    return re.sub(r"\s+", " ", s).strip()


_NOT_MASCOT = {"state", "st", "tech", "am", "and", "southern", "northern", "eastern", "western", "central",
               "christian", "international", "university", "college"}


# abbreviations that differ between ESPN and Action Network
ABBR_ALIAS = {"rgv": "utrgv", "utrgv": "utrgv", "conn": "uconn", "uconn": "uconn", "utah": "uta", "uta": "uta",
              "wsh": "was", "was": "was", "gs": "gsw", "gsw": "gsw", "ny": "nyk", "nyk": "nyk", "no": "nop",
              "nop": "nop", "sa": "sas", "sas": "sas", "sjs": "sj", "sj": "sj"}


def _abbr(a: str) -> str:
    a = (a or "").lower().replace(".", "")
    return ABBR_ALIAS.get(a, a)


def _same_team(a: str, b: str, abbr_a: str = "", abbr_b: str = "") -> bool:
    """Same team when equal, abbreviations match, or one is the other plus a nickname
    ("Milwaukee" vs "Milwaukee Panthers"), but not "Kansas" vs "Kansas State Wildcats"."""
    if _abbr(abbr_a) and _abbr(abbr_a) == _abbr(abbr_b):
        return True
    a, b = _n(a), _n(b)
    if not a or not b:
        return False
    if a == b:
        return True
    short, long_ = sorted((a, b), key=len)
    if long_.startswith(short + " "):
        rest = long_[len(short) + 1:].split()
        if len(rest) <= 2 and rest[0] not in _NOT_MASCOT:
            return True
    # "Grambling Tigers" vs "Grambling State Tigers"; "Loyola Chicago Ramblers" vs "Loyola (IL) Ramblers"
    ta, tb = a.split(), b.split()
    ignorable = _NOT_MASCOT | {"rainbow", "fighting", "college", "univ", "chicago",
                               "il", "ny", "ca", "pa", "md", "mn", "nc", "oh", "tx", "fl"}
    if ta and tb and ta[0] == tb[0] and ta[-1] == tb[-1] and ta[0] not in _NOT_MASCOT:
        if (set(ta[1:-1]) | set(tb[1:-1])) <= ignorable:
            return True
    # abbreviations like AUG vs AUGC, RGV vs UTRGV (one contains the other, both length >= 3)
    aa, ab = _abbr(abbr_a), _abbr(abbr_b)
    if aa and ab and len(aa) >= 3 and len(ab) >= 3 and (aa in ab or ab in aa):
        return True
    return False


def _fmt(v, signed=False):
    if v is None or (isinstance(v, float) and v != v):
        return ""
    v = float(v)
    s = f"{v:+g}" if signed else f"{v:g}"
    return s


def _odds(v):
    return "" if v is None or (isinstance(v, float) and v != v) else f"{int(v):+d}"


def _pt_iso(utc: str) -> str:
    try:
        t = dt.datetime.fromisoformat(utc.replace("Z", "+00:00")).astimezone(PT)
        return t.strftime("%Y-%m-%dT%H:%M") + t.strftime("%z")[:3] + ":" + t.strftime("%z")[3:]
    except Exception:
        return ""


def _espn_spread(o: dict):
    ps = o.get("pointSpread") or {}
    line = None
    for when in ("current", "close", "open"):
        line = ((ps.get("home") or {}).get(when) or {}).get("line")
        if line is not None:
            break
    try:
        return float(str(line).replace("PK", "0")) if line is not None else None
    except ValueError:
        return None


def _finite(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _espn_price(v):
    if v is None:
        return None
    if str(v).strip().upper() in ("EVEN", "EV", "EVS"):
        return 100
    f = _finite(str(v).strip())
    return int(f) if f is not None and abs(f) >= 100 else None


def _espn_quote(o: dict, market: str, side: str, when: str) -> dict:
    m = o.get(market) or {}
    s = m.get(side) or {}
    q = s.get(when) or {}
    return q if isinstance(q, dict) else {}


def _espn_prices(o: dict) -> dict:
    """ESPN now puts DraftKings prices under current/close (close is ESPN's name for the latest pregame quote).
    Take each price only from the same line that is published; never substitute an opening price."""
    out = {"spread_odds_home": None, "spread_odds_away": None, "over_odds": None, "under_odds": None,
           "ml_home": _espn_price((o.get("homeTeamOdds") or {}).get("moneyLine")),
           "ml_away": _espn_price((o.get("awayTeamOdds") or {}).get("moneyLine"))}
    spread = _espn_spread(o)
    if spread is not None:
        for when in ("current", "close", "open"):
            h = _espn_quote(o, "pointSpread", "home", when)
            if h.get("line") is not None:
                if when != "open":
                    out["spread_odds_home"] = _espn_price(h.get("odds"))
                    a = _espn_quote(o, "pointSpread", "away", when)
                    try:
                        av = float(str(a.get("line")).upper().replace("PK", "0"))
                    except (TypeError, ValueError):
                        av = None
                    if av is not None and abs(av + spread) < 1e-9:
                        out["spread_odds_away"] = _espn_price(a.get("odds"))
                break
    total = _finite(o.get("overUnder"))
    if total is not None:
        for when in ("current", "close"):
            found = False
            for side, key, prefix in (("over", "over_odds", "o"), ("under", "under_odds", "u")):
                q = _espn_quote(o, "total", side, when)
                line = str(q.get("line") or "").strip().lower()
                if line.startswith(prefix):
                    line = line[1:]
                n = _finite(line)
                if n is not None and abs(n - total) < 1e-9:
                    out[key] = _espn_price(q.get("odds"))
                found = found or bool(q)
            if found:
                break
    for side in ("home", "away"):
        if out[f"ml_{side}"] is None:
            for when in ("current", "close"):
                q = _espn_quote(o, "moneyline", side, when)
                if q:
                    out[f"ml_{side}"] = _espn_price(q.get("odds"))
                    break
    return out


def espn_slate(sport: str, d: dt.date) -> list[dict]:
    """Every game on ESPN's scoreboard for calendar date d (NCAAB: Division I group 50, including exhibitions
    against non-D1 opponents). Games without odds are still returned."""
    j = get_json(f"https://site.api.espn.com/apis/site/v2/sports/{ESPN_PATH[sport]}/scoreboard?dates={d:%Y%m%d}"
                 + ESPN_EXTRA.get(sport, ""), f"espn_{sport}_sb_x", max_age_s=600,
                 source=f"ESPN {sport} scoreboard")
    out = []
    for e in (j or {}).get("events", []):
        c = e["competitions"][0]
        h = next((x for x in c["competitors"] if x["homeAway"] == "home"), None)
        a = next((x for x in c["competitors"] if x["homeAway"] == "away"), None)
        if not h or not a:
            continue
        o = (c.get("odds") or [None])[0] or {}
        spread = _espn_spread(o) if o else None
        if spread is None and o and not (o.get("pointSpread") or {}):
            spread = _finite(o.get("spread"))
        out.append({"home": clean_team_name(h["team"]), "away": clean_team_name(a["team"]),
                    "home_abbr": h["team"].get("abbreviation", ""), "away_abbr": a["team"].get("abbreviation", ""),
                    "start_utc": e.get("date", ""), "book": (o.get("provider") or {}).get("name", "ESPN"),
                    "spread_home": spread, "total": o.get("overUnder"),
                    **_espn_prices(o), "books": {}, "an_split": {}})
    return out


def espn_finals(sport: str, d: dt.date) -> list[dict]:
    """Final scores from ESPN's scoreboard for calendar date d: [{home, away, home_score, away_score, start_utc}].
    Used by settlement when the Action Network scoreboard still lists a finished game as scheduled."""
    j = get_json(f"https://site.api.espn.com/apis/site/v2/sports/{ESPN_PATH[sport]}/scoreboard?dates={d:%Y%m%d}"
                 + ESPN_EXTRA.get(sport, ""), f"espn_{sport}_sb_x", max_age_s=1800,
                 source=f"ESPN {sport} scoreboard")
    # A saved copy of an earlier day taken while its games were still in play showed only 4 of 54 games final, so Dec 9-12
    # plays could not be graded (cache file age is not content age). For a past day, re-fetch whenever the copy still has
    # unfinished games.
    try:
        past = d < dt.datetime.now(dt.timezone(dt.timedelta(hours=-8))).date()
        unfinished = any(not (((e["competitions"][0].get("status") or {}).get("type") or {}).get("completed"))
                         for e in (j or {}).get("events", []))
        if past and unfinished:
            j2 = get_json(f"https://site.api.espn.com/apis/site/v2/sports/{ESPN_PATH[sport]}/scoreboard?dates={d:%Y%m%d}"
                          + ESPN_EXTRA.get(sport, ""), f"espn_{sport}_sb_x", max_age_s=0,
                          source=f"ESPN {sport} scoreboard")
            j = j2 or j
    except Exception:
        pass
    out = []
    for e in (j or {}).get("events", []):
        c = e["competitions"][0]
        st = ((c.get("status") or {}).get("type") or {})
        if not st.get("completed"):
            continue
        h = next((x for x in c["competitors"] if x["homeAway"] == "home"), None)
        a = next((x for x in c["competitors"] if x["homeAway"] == "away"), None)
        if not h or not a:
            continue
        try:
            hs, as_ = float(h.get("score")), float(a.get("score"))
        except (TypeError, ValueError):
            continue
        out.append({"home": clean_team_name(h["team"]), "away": clean_team_name(a["team"]),
                    "home_abbr": h["team"].get("abbreviation", ""), "away_abbr": a["team"].get("abbreviation", ""),
                    "home_score": hs, "away_score": as_, "start_utc": e.get("date", "")})
    return out


def espn_lines(sport: str, d: dt.date) -> list[dict]:
    """Back-compat alias: ESPN games that already have a line."""
    return [g for g in espn_slate(sport, d) if g.get("spread_home") is not None or g.get("total") is not None]


def sao_splits(sport: str) -> list[dict]:
    """ScoresAndOdds consensus page: [{away_abbr, home_abbr, market, bets_away, bets_home, money_away, money_home}]."""
    url = f"https://www.scoresandodds.com/{SAO[sport]}/consensus-picks"
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (personal research model; contact: none)"}, timeout=20)
    except Exception as e:
        FAILURES.append({"source": "ScoresAndOdds", "url": url, "error": repr(e)[:80]})
        return []
    if r.status_code != 200:
        FAILURES.append({"source": "ScoresAndOdds", "url": url, "error": f"HTTP {r.status_code}"})
        return []
    out = []
    for blk in re.split(r'<div class="trend-card consensus consensus-table-', r.text)[1:]:
        mkt = blk.split("--", 1)[0]
        teams = re.findall(r'<strong>\s*([A-Z0-9]{2,5})\s*</strong>', blk[:6000])
        pcts = re.findall(r'percentage-[ab]" style="width:(\d+)%', blk[:6000])
        if len(teams) >= 2 and len(pcts) >= 4 and mkt in ("spread", "total", "moneyline"):
            out.append({"away_abbr": teams[0], "home_abbr": teams[1], "market": mkt, "bets_away": int(pcts[0]),
                        "bets_home": int(pcts[1]), "money_away": int(pcts[2]), "money_home": int(pcts[3])})
    SUCCESSES["ScoresAndOdds"] = SUCCESSES.get("ScoresAndOdds", 0) + 1   # page answered; splits may not be posted yet
    return out


def _an_day(sport: str, d: dt.date, today: dt.date) -> list[dict]:
    """Action Network games for date d with per-book lines and consensus splits."""
    raw = an._fetch_day(sport, d, today) if sport in an.AN_LEAGUE else get_json(
        an.URL.format(lg=sport, books=",".join(map(str, an.BOOKS)), d=f"{d:%Y%m%d}", extra=""), f"an_{sport}",
        max_age_s=600, source=f"Action Network {sport} odds")
    games = []
    for g in (raw or {}).get("games", []):
        teams = {t["id"]: t for t in g.get("teams", [])}
        h, a = teams.get(g.get("home_team_id")), teams.get(g.get("away_team_id"))
        if not h or not a or str(g.get("status") or "scheduled").lower() in ("final", "closed", "complete", "completed"):
            continue
        books = {}
        for bk, m in (g.get("markets") or {}).items():
            bl = an._book_lines(m.get("event", {}), g["home_team_id"])
            if bl:
                books[int(bk)] = bl
        an.drop_partial_game_lines(books, sport)
        an.drop_reversed_moneylines(books, sport, f"{a['full_name']} at {h['full_name']}")
        split = {}
        cons = ((g.get("markets") or {}).get("15") or {}).get("event", {})
        for mk in ("spread", "moneyline"):
            for o in cons.get(mk, []):
                bi = o.get("bet_info") or {}
                side = "home" if (o.get("team_id") == g["home_team_id"] or o.get("side") == "home") else "away"
                split[(mk, side)] = ((bi.get("tickets") or {}).get("percent"), (bi.get("money") or {}).get("percent"))
        games.append({"home": h["full_name"], "away": a["full_name"], "home_abbr": h.get("abbr", ""),
                      "away_abbr": a.get("abbr", ""), "start_utc": g.get("start_time", ""), "books": books,
                      "an_split": split})
    return games


def _sides_match(x: dict, y: dict) -> bool:
    return (_same_team(x["home"], y["home"], x.get("home_abbr", ""), y.get("home_abbr", ""))
            and _same_team(x["away"], y["away"], x.get("away_abbr", ""), y.get("away_abbr", "")))


def build(sport: str, d: dt.date, today: dt.date | None = None) -> list[dict]:
    """One calendar-date fetch. Callers (document) union today+tomorrow and then keep only Pacific tip dates
    in that window, so a Sunday NFL game in Action Network's weekly payload never appears."""
    today = today or d
    ang = _an_day(sport, d, today)
    es = espn_slate(sport, d)
    # Use the board's names before matching, so all books join one game and one consensus is computed.
    from .market_join import TEAM_ALIASES
    ang = [{**a, "home": TEAM_ALIASES.get(a["home"], a["home"]),
            "away": TEAM_ALIASES.get(a["away"], a["away"])} for a in ang]
    fd = fanduel.game_lines(sport) if sport in fanduel.PAGE else []
    sao = sao_splits(sport)
    # ESPN is the schedule of record (all D1 / league games, even without a line). Attach AN, then leftover AN games.
    used = [False] * len(ang)
    games = []
    for e in es:
        hit = next((i for i, a in enumerate(ang) if not used[i] and _sides_match(e, a)), None)
        if hit is not None:
            used[hit] = True
            g = {**ang[hit], "start_utc": e.get("start_utc") or ang[hit].get("start_utc", ""),
                 "home": e["home"], "away": e["away"],
                 "home_abbr": e.get("home_abbr") or ang[hit].get("home_abbr", ""),
                 "away_abbr": e.get("away_abbr") or ang[hit].get("away_abbr", ""),
                 "espn": e}
        else:
            g = {**e, "espn": e}
        games.append(g)
    for i, a in enumerate(ang):
        if not used[i]:
            games.append({**a, "espn": {}})
    out = []
    for g in games:
        lines = []
        for bid in an.REAL_BOOKS:
            b = g["books"].get(bid)
            if b:
                lines.append({"book": an.BOOKS[bid], "via": "Action Network", **b})
        real_sp = [x["spread_home"] for x in lines if x.get("spread_home") is not None]
        real_tot = [x["total"] for x in lines if x.get("total") is not None]
        f = next((x for x in fd if _same_team(x["home"], g["home"]) and _same_team(x["away"], g["away"])), None)
        e = g.get("espn") or {}
        if e.get("spread_home") is None and e.get("total") is None:
            e = {}
        if f:
            lines.append({"book": "FanDuel", "via": "FanDuel direct", **{k: f.get(k) for k in
                          ("spread_home", "spread_odds_home", "spread_odds_away", "total", "over_odds", "under_odds",
                           "ml_home", "ml_away")}})
        if e:
            lines.append({"book": "DraftKings" if "draft" in e["book"].lower() else e["book"], "via": "ESPN",
                          "spread_home": e["spread_home"], "total": e["total"], "ml_home": e["ml_home"],
                          "ml_away": e["ml_away"],
                          **{k: e.get(k) for k in ("spread_odds_home", "spread_odds_away", "over_odds", "under_odds")}})
        # Compare every book shown for the game, including FanDuel direct and DraftKings via ESPN.
        # Keep the Action Network consensus when it exists; use fallback books only for a missing market.
        all_sp = [_finite(x.get("spread_home")) for x in lines if _finite(x.get("spread_home")) is not None]
        all_tot = [_finite(x.get("total")) for x in lines if _finite(x.get("total")) is not None]
        cons_sp = an.mode_spread(real_sp) if real_sp else (an.mode_spread(all_sp) if all_sp else None)
        cons_tot = an._mode_line(real_tot) if real_tot else (an._mode_line(all_tot) if all_tot else None)
        sp_rng = an.spread_range(all_sp) if all_sp else 0.0
        tot_rng = max(all_tot) - min(all_tot) if all_tot else 0.0
        notes, status = [], "agree"
        raw_sp_rng = (max(all_sp) - min(all_sp)) if all_sp else 0.0
        if all_sp and raw_sp_rng > sp_rng + 1e-9:
            notes.append("books list both sides of the same spread or puck line; consensus uses the more common side")
        off = []
        for l in lines:
            sv = _finite(l.get("spread_home"))
            if cons_sp is not None and sv is not None:
                shown = sv
                if an.is_side_flip(sv, cons_sp):
                    sv = cons_sp
                if abs(sv - cons_sp) >= SPLIT_SPREAD[sport]:
                    off.append(f"{l['book']} {shown:g}")
            tv = _finite(l.get("total"))
            if cons_tot is not None and tv is not None and abs(tv - cons_tot) >= SPLIT_TOTAL[sport]:
                off.append(f"{l['book']} {tv:g}")
        off = list(dict.fromkeys(off))
        if off:
            status = "books split"
            notes.append("books off the consensus: " + ", ".join(off))
        # Keep odds_check status aligned with gate_books: never report "agree" when a market range hits the gate limit.
        sp_lim = market_split_limit(sport, "spread", cons_sp)
        tot_lim = market_split_limit(sport, "total", cons_tot)
        if sp_rng + 1e-9 >= sp_lim:
            if status == "agree":
                status = "books split"
            if not any("spread" in n for n in notes):
                notes.append(f"books differ by {sp_rng:g} on the spread (limit under {sp_lim:g})")
        if tot_rng + 1e-9 >= tot_lim:
            if status == "agree":
                status = "books split"
            if not any("total" in n for n in notes):
                notes.append(f"books differ by {tot_rng:g} on the total (limit under {tot_lim:g})")
        # Caesars is shown in its own box on the site while the table uses the consensus: say so when they differ
        cz = next((l for l in lines if l["book"] == "Caesars"), None)
        if cz:
            hn_ = g["home"]
            if cons_sp is not None and cz.get("spread_home") is not None and not an.is_side_flip(cz["spread_home"], cons_sp) \
                    and abs(float(cz["spread_home"]) - cons_sp) >= 0.5 - 1e-9 and f"Caesars {cz['spread_home']:g}" not in off:
                notes.append(f"Caesars spread {hn_} {_fmt(cz['spread_home'], True)} vs consensus {hn_} {_fmt(cons_sp, True)}")
            if cons_tot is not None and cz.get("total") is not None and abs(float(cz["total"]) - cons_tot) >= 0.5 - 1e-9 \
                    and f"Caesars {cz['total']:g}" not in off:
                notes.append(f"Caesars total {_fmt(cz['total'])} vs consensus {_fmt(cons_tot)}")
        # same book, two sources
        for book, via in (("FanDuel", "FanDuel direct"), ("DraftKings", "ESPN")):
            x = next((l for l in lines if l["book"] == book and l["via"] == "Action Network"), None)
            y = next((l for l in lines if l["book"] == book and l["via"] == via), None)
            if not x or not y:
                continue
            for k, lab in (("spread_home", "spread"), ("total", "total")):
                if x.get(k) is None or y.get(k) is None:
                    continue
                if k == "spread_home" and an.is_side_flip(x[k], y[k]):
                    continue
                if abs(float(x[k]) - float(y[k])) >= CONFLICT[sport]:
                    status = "source conflict"
                    notes.append(f"{book} {lab}: {x[k]:g} on Action Network vs {float(y[k]):g} on {via}")
        public = []
        s = g["an_split"]
        for mk in ("spread", "moneyline"):
            v = s.get((mk, "home"))
            if v and v[0] is not None and not (v[0] == 0 and (v[1] or 0) == 0):  # 0%/0% = not posted
                public.append({"source": "Action Network", "market": mk, "home_tickets": f"{v[0]}%",
                               "home_money": f"{v[1]}%"})
        for so in [x for x in sao if x["home_abbr"] == g["home_abbr"] and x["away_abbr"] == g["away_abbr"]]:
            public.append({"source": "ScoresAndOdds", "market": so["market"], "home_tickets": f"{so['bets_home']}%",
                           "home_money": f"{so['money_home']}%"})
            v = s.get((so["market"], "home"))
            if v and v[0] is not None and abs(so["bets_home"] - v[0]) >= SPLIT_CONFLICT_PCT:
                notes.append(f"public {so['market']} tickets differ: Action Network {v[0]}% vs ScoresAndOdds "
                             f"{so['bets_home']}% on {g['home']}")
                if status == "agree":
                    status = "source conflict"
        # moneyline sanity guard over ALL lines of the game, including FanDuel direct and ESPN copies that are not
        # Action Network books: blank a moneyline pair whose favorite side disagrees with the other lines (>= 2) and
        # with that line's own spread. Keyed per line so a book quoted by two sources is judged once per source.
        keyed = dict(enumerate(lines))
        if an.drop_reversed_moneylines(keyed, sport, f"{g['away']} at {g['home']}", only_real=False):
            pass
        hn = g["home"]
        out.append({
            "sport": sport.upper(), "game": f"{g['away']} at {hn}", "tip_time": _pt_iso(g["start_utc"]),
            "consensus_spread": f"{hn} {_fmt(cons_sp, True)}" if cons_sp is not None else "",
            "consensus_total": _fmt(cons_tot), "spread_range": _fmt(sp_rng), "total_range": _fmt(tot_rng),
            "books_quoted": str(len({l['book'] for l in lines})),
            "lines": [{"book": l["book"], "via": l["via"], "spread": f"{hn} {_fmt(l.get('spread_home'), True)}"
                       if l.get("spread_home") is not None else "",
                       "spread_odds": _odds(l.get("spread_odds_home")), "total": _fmt(l.get("total")),
                       "over_odds": _odds(l.get("over_odds")), "moneyline_home": _odds(l.get("ml_home")),
                       "moneyline_away": _odds(l.get("ml_away"))} for l in lines],
            "public": public, "status": status, "note": "; ".join(notes)})
    return out


def tip_date(iso: str) -> str:
    """Pacific calendar date of a tip_time or UTC timestamp, or ''."""
    if not iso:
        return ""
    if len(iso) >= 10 and iso[10:11] in "T " and ("+" in iso[10:] or iso.endswith("Z") or len(iso) == 10):
        # already a Pacific tip_time like 2026-12-03T19:00-08:00 — first 10 chars are the PT date
        if iso.endswith("Z") or "+00:00" in iso or iso.endswith("+00:00"):
            return _pt_iso(iso)[:10]
        return iso[:10]
    return _pt_iso(iso)[:10] if "T" in iso or iso.endswith("Z") else iso[:10]


def in_slate_window(tip: str, start: dt.date, days: int = 2) -> bool:
    """True only when the Pacific tip date is today or one of the next (days-1) days. days=2 => today+tomorrow."""
    d = tip_date(tip)
    if not d:
        return False
    end = start + dt.timedelta(days=days - 1)
    return start.isoformat() <= d <= end.isoformat()


def _pair_key(g: dict) -> tuple:
    parts = str(g.get("game", "")).split(" at ")
    return (g.get("sport"), frozenset(x.strip() for x in parts), str(g.get("tip_time", ""))[:16])


def _richness(g: dict) -> tuple:
    return (bool(g.get("consensus_spread") or g.get("consensus_total")), int(str(g.get("books_quoted") or "0") or 0),
            len(g.get("lines") or []))


def drop_swapped_duplicates(games: list[dict]) -> list[dict]:
    """Two sources can list the same game with away/home swapped (e.g. 'Alabama Crimson Tide at Houston Cougars'
    with no consensus next to 'Houston Cougars at Alabama Crimson Tide' with one). Keep the richer row: one with a
    consensus line first, then more books quoted. Rows with TBD teams are left alone."""
    best: dict[tuple, int] = {}
    drop = set()
    for i, g in enumerate(games):
        k = _pair_key(g)
        if len(k[1]) < 2 or "TBD" in k[1]:
            continue
        if k not in best:
            best[k] = i
            continue
        j = best[k]
        if _richness(g) > _richness(games[j]):
            drop.add(j)
            best[k] = i
        else:
            drop.add(i)
    return [g for i, g in enumerate(games) if i not in drop]


def _same_instant(a: str, b: str) -> bool:
    try:
        return dt.datetime.fromisoformat(a.replace("Z", "+00:00")) == dt.datetime.fromisoformat(b.replace("Z", "+00:00"))
    except (ValueError, TypeError, AttributeError):
        return a == b


def reconcile_espn_schedule(games: list[dict], sport: str, espn: list[dict], d: dt.date, days: int = 2) -> list[dict]:
    """Action Network can list a rescheduled game on a different day from ESPN (the schedule of record).
    Move that Action Network-only row to ESPN's time, and merge copies of the same game."""
    out = []
    for original in games:
        g = original
        if original.get("sport") == sport.upper():
            parts = _teams_of(original.get("game", ""))
            if parts and "TBD" not in parts:
                away, home = parts
                matches = []
                for e in espn:
                    if _same_team(away, e["away"]) and _same_team(home, e["home"]):
                        tip = _pt_iso(e.get("start_utc", ""))
                        if tip and not any(_same_instant(tip, m) for m in matches):
                            matches.append(tip)
                if len(matches) == 1 and not _same_instant(original.get("tip_time", ""), matches[0]):
                    a, b = tip_date(original.get("tip_time", "")), tip_date(matches[0])
                    try:
                        near = abs((dt.date.fromisoformat(a) - dt.date.fromisoformat(b)).days) <= 1
                    except ValueError:
                        near = False
                    if near:
                        if not in_slate_window(matches[0], d, days):
                            continue
                        g = {**original, "tip_time": matches[0]}
        out.append(g)
    return out


def _teams_of(game: str):
    parts = str(game).split(" at ")
    return (parts[0].strip(), parts[1].strip()) if len(parts) == 2 else None


def merge_same_game_rows(games: list[dict]) -> list[dict]:
    """After correcting names and times, keep one row per sport, game and start, preserving every book's lines."""
    out, index = [], {}
    for original in games:
        g = dict(original)
        parts = _teams_of(g.get("game", ""))
        key = (g.get("sport"), g.get("game"), g.get("tip_time"))
        if not parts or "TBD" in parts or key not in index:
            if parts and "TBD" not in parts:
                index[key] = len(out)
            out.append(g)
            continue
        i = index[key]
        a = out[i]
        base, other = (a, g) if _richness(a) >= _richness(g) else (g, a)
        merged = dict(base)
        lines = list(base.get("lines") or [])
        have = {(l.get("book"), l.get("via")) for l in lines}
        lines += [l for l in other.get("lines") or [] if (l.get("book"), l.get("via")) not in have]
        merged["lines"] = lines
        for f, v in other.items():
            if not merged.get(f) and v:
                merged[f] = v
        severity = {"agree": 0, "books split": 1, "source conflict": 2}
        worst = max((base, other), key=lambda r: severity.get(r.get("status"), 0))
        if worst.get("status"):
            merged["status"] = worst["status"]
        if worst.get("status") == "source conflict":
            for f in ("spread_range", "total_range"):
                merged[f] = _fmt(max(_finite(base.get(f)) or 0, _finite(other.get(f)) or 0))
        merged["note"] = "; ".join(dict.fromkeys(n for r in (base, other) for n in split_odds_notes(r.get("note"))))
        merged["books_quoted"] = str(len({l.get("book") for l in lines})) if lines else str(
            max(int(a.get("books_quoted") or 0), int(g.get("books_quoted") or 0)))
        out[i] = merged
    return out


_DIFF_NOTE = re.compile(r"^books differ on the (?:spread|total) by ")


def split_odds_notes(note) -> list[str]:
    """Split note fields while preserving the semicolon inside the side-flip explanation."""
    flip = "books list both sides of the same spread or puck line; consensus uses the more common side"
    text = str(note or "").replace(flip, "\x00")
    return list(dict.fromkeys(n.replace("\x00", flip) for n in text.split("; ") if n))


def conflicting_markets(g: dict, sport: str | None = None) -> set[str] | None:
    """Markets affected by a game-level 'books split' or 'source conflict'.
    None means the affected market cannot be determined; callers must then block every market."""
    sport = str(sport or g.get("sport") or "").lower()
    status = str(g.get("status") or "")
    if status not in ("books split", "source conflict"):
        return set()
    from .market_join import _spread_for_home, _teams
    affected = set()
    notes = split_odds_notes(g.get("note"))
    public = False
    for n in notes:
        m = re.search(r" (spread|total): .* on .* vs .*", n)
        if status == "source conflict" and m:
            affected.add(m.group(1))
        m = re.match(r"public (spread|total|moneyline) tickets differ:", n)
        if status == "source conflict" and m:
            affected.add(m.group(1))
            public = True

    ranges = {}
    for market in ("spread", "total"):
        ranges[market] = _finite(g.get(f"{market}_range"))

    teams = _teams(g.get("game", ""))
    if teams and sport in SPLIT_SPREAD:
        away, home = teams
        cs = _finite(_spread_for_home(g.get("consensus_spread", ""), home, away)) if g.get("consensus_spread") else None
        ct = _finite(g.get("consensus_total"))
        parsed = []
        for l in g.get("lines") or []:
            sp = _finite(_spread_for_home(l.get("spread", ""), home, away)) if l.get("spread") else None
            tot = _finite(l.get("total"))
            parsed.append((l, sp, tot))
            if cs is not None and sp is not None:
                aligned = cs if an.is_side_flip(sp, cs) else sp
                if abs(aligned - cs) >= SPLIT_SPREAD[sport]:
                    affected.add("spread")
            if ct is not None and tot is not None and abs(tot - ct) >= SPLIT_TOTAL[sport]:
                affected.add("total")

    for market, thresholds in (("spread", SPLIT_SPREAD), ("total", SPLIT_TOTAL)):
        rng = ranges[market]
        if rng is not None and rng >= thresholds.get(sport, 1.5):
            affected.add(market)

    # A legacy row may have lost its individual lines. Use the recorded range at the pick-gate limit.
    if not affected:
        cons_sp = _finite(str(g.get("consensus_spread") or "").rpartition(" ")[2])
        for market in ("spread", "total"):
            rng = ranges[market]
            lim = market_split_limit(sport, market, cons_sp if market == "spread" else None)
            if rng is not None and rng + 1e-9 >= lim:
                affected.add(market)
    if not affected and not public:
        return None
    return affected


def status_blocks_market(g: dict | None, market: str, sport: str | None = None) -> bool:
    if not g or str(g.get("status") or "") not in ("books split", "source conflict"):
        return False
    market = str(market or "").lower()
    market = "spread" if market == "puck line" else market
    affected = conflicting_markets(g, sport)
    if affected is None:
        return True
    if market == "moneyline":
        return bool(affected & {"moneyline", "spread"})
    if market not in ("spread", "total"):
        return True
    return market in affected


def books_split_blocks_market(g: dict | None, market: str, sport: str | None = None) -> bool:
    return bool(g) and str(g.get("status") or "") == "books split" and status_blocks_market(g, market, sport)


def reconcile_published_odds(doc: dict) -> int:
    """Final cross-check of the book lines actually published in odds_check.json.
    Runs after duplicate-game merges, book deduplication, partial-line removal and saved Odds API enrichment.
    Reference-only lines (Pinnacle/Bovada) are not sportsbook lines in this comparison. Idempotent."""
    from .market_join import _spread_for_home, _teams
    changed = 0
    for g in doc.get("games", []) or []:
        sport = str(g.get("sport", "")).lower()
        teams = _teams(g.get("game", ""))
        if sport not in SPLIT_SPREAD or not teams:
            continue
        away, home = teams
        lines = g.get("lines") or []
        if not lines and not g.get("consensus_spread") and not g.get("consensus_total"):
            continue
        before = dict(g)
        spreads, totals, off = [], [], []
        parsed = []
        for l in lines:
            sp = _finite(_spread_for_home(l.get("spread", ""), home, away)) if l.get("spread") else None
            tot = _finite(l.get("total"))
            parsed.append((l, sp, tot))
            if sp is not None:
                spreads.append(sp)
            if tot is not None:
                totals.append(tot)
        cs = _finite(_spread_for_home(g.get("consensus_spread", ""), home, away)) if g.get("consensus_spread") else None
        ct = _finite(g.get("consensus_total"))
        if cs is None and spreads:
            cs = an.mode_spread(spreads)
            g["consensus_spread"] = f"{home} {_fmt(cs, True)}"
        if ct is None and totals:
            ct = an._mode_line(totals)
            g["consensus_total"] = _fmt(ct)
        sr = an.spread_range(spreads) if spreads else 0.0
        tr = max(totals) - min(totals) if totals else 0.0
        status = str(g.get("status") or "agree")
        # Deduplication can remove a conflicting second copy of one book. Keep the disagreement already recorded.
        if status == "source conflict":
            sr = max(sr, _finite(g.get("spread_range")) or 0.0)
            tr = max(tr, _finite(g.get("total_range")) or 0.0)
        for l, sp, tot in parsed:
            book = str(l.get("book") or "")
            if cs is not None and sp is not None:
                aligned = cs if an.is_side_flip(sp, cs) else sp
                if abs(aligned - cs) >= SPLIT_SPREAD[sport]:
                    off.append(f"{book} {sp:g}")
            if ct is not None and tot is not None and abs(tot - ct) >= SPLIT_TOTAL[sport]:
                off.append(f"{book} {tot:g}")
        notes = split_odds_notes(g.get("note"))
        notes = [n for n in notes if not _DIFF_NOTE.match(n)]
        off = list(dict.fromkeys(off))
        if off and status == "agree":
            status = "books split"
        if off and not any(n.startswith("books off the consensus:") for n in notes):
            notes.append("books off the consensus: " + ", ".join(off))

        # The same sportsbook reported by two sources.
        for i, (x, xs, xt) in enumerate(parsed):
            for y, ys, yt in parsed[i + 1:]:
                if str(x.get("book") or "").lower() != str(y.get("book") or "").lower():
                    continue
                for xv, yv, market in ((xs, ys, "spread"), (xt, yt, "total")):
                    if xv is None or yv is None:
                        continue
                    if market == "spread" and an.is_side_flip(xv, yv):
                        continue
                    if abs(xv - yv) >= CONFLICT[sport]:
                        status = "source conflict"
                        note = (f"{x.get('book')} {market}: {xv:g} on {x.get('via', '')} vs "
                                f"{yv:g} on {y.get('via', '')}")
                        if not any(n.startswith(f"{x.get('book')} {market}: ") for n in notes):
                            notes.append(note)

        flip_note = "books list both sides of the same spread or puck line; consensus uses the more common side"
        if spreads and max(spreads) - min(spreads) > an.spread_range(spreads) + 1e-9 and flip_note not in notes:
            notes.append(flip_note)
        # Smaller differences still cause picks on that market to be skipped by the existing book gate.
        for market, rng in (("spread", sr), ("total", tr)):
            if rng + 1e-9 >= CONFLICT[sport]:
                unit = "goal" if sport == "nhl" else "point"
                notes.append(f"books differ on the {market} by {rng:g} {unit}{'' if rng <= 1 else 's'}")
        g["spread_range"] = _fmt(sr)
        g["total_range"] = _fmt(tr)
        g["status"] = status
        g["note"] = "; ".join(notes)
        if lines:
            g["books_quoted"] = str(len({str(l.get("book") or "").lower() for l in lines}))
        if g != before:
            changed += 1
    return changed


def document(sports=("nba", "nhl", "ncaab", "nfl", "ncaaf"), d: dt.date | None = None, days: int = 2) -> dict:
    """odds_check.json for the Pacific slate of `d` and the next day (default). Football payloads from Action
    Network cover the whole week; only games whose Pacific kickoff date is in the window are kept."""
    d = d or dt.datetime.now(PT).date()
    fetch_days = [d + dt.timedelta(days=i) for i in range(days)]
    games, seen = [], {}
    for s in sports:
        for day in fetch_days:
            try:
                rows = build(s, day, today=d)
            except Exception as e:
                FAILURES.append({"source": f"source_merge {s}", "url": "", "error": repr(e)[:80]})
                rows = []
            for g in rows:
                if not in_slate_window(g.get("tip_time", ""), d, days):
                    continue
                key = (g["sport"], g["game"], g["tip_time"])
                if key in seen:
                    i = seen[key]
                    if not ("TBD" in g["game"].split(" at ")) and _richness(g) > _richness(games[i]):
                        games[i] = g
                    continue
                seen[key] = len(games)
                games.append(g)
    for s in sports:
        schedule = []
        for day in fetch_days:
            try:
                schedule.extend(espn_slate(s, day))   # cached by the fetch layer
            except Exception as e:
                FAILURES.append({"source": f"source_merge {s}", "url": "", "error": repr(e)[:80]})
        games = reconcile_espn_schedule(games, s, schedule, d, days)
    games = merge_same_game_rows(games)
    games = drop_swapped_duplicates(games)
    reconcile_published_odds({"games": games})
    games.sort(key=lambda g: (g["tip_time"], g["sport"], g["game"]))
    return {"updated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "games": games}
