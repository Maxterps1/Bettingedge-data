"""Fill blank market_spread / market_total in games.json (and football_week.json) from odds_check.json.

The model only carries a market line when its own Action Network / ESPN feed has one. odds_check.json merges more
sources (FanDuel direct, ESPN DraftKings), so games can have odds there while games.json says "no market".

Rules:
  * match on sport + both team names, in either away/home order (tip dates within one day when both are known)
  * spread strings in odds_check name the team they belong to ("Houston Cougars -10.5"); the number is converted to
    the games.json home team (home-perspective spread, negative = home favoured)
  * prefer the consensus line; fall back to the median of the per-book lines when the consensus is blank
  * never overwrite a market value that is already present; never write a blank over anything
  * agreement is recomputed only for rows that received a spread

  python -m betting_model.market_join [--repo /workspace/bettingedge-data-repo]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
from pathlib import Path

_SPREAD = re.compile(r"^(?P<team>.+?)\s+(?P<num>[+-]?\d+(?:\.\d+)?|PK)$")


def _teams(game: str) -> tuple[str, str] | None:
    s = re.sub(r"\s+@\s+", " at ", str(game))
    parts = s.split(" at ")
    if len(parts) != 2:
        return None
    return parts[0].strip(), parts[1].strip()


def _blank(v) -> bool:
    return v is None or (isinstance(v, str) and v.strip() == "")


def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f else None


def _spread_for_home(text: str, home: str, away: str) -> float | None:
    """Home-perspective spread from an odds_check spread string that names its team."""
    m = _SPREAD.match(str(text or "").strip())
    if not m:
        return None
    team = m.group("team").strip()
    val = 0.0 if m.group("num") == "PK" else float(m.group("num"))
    if team == home:
        return val
    if team == away:
        return -val
    return None


def _row_market(row: dict, home: str, away: str) -> tuple[float | None, float | None, int]:
    """(home spread, total, priority) for one odds_check row, oriented to `home`. priority 2 = consensus,
    1 = per-book fallback, 0 = nothing."""
    sp = _spread_for_home(row.get("consensus_spread", ""), home, away)
    tot = _num(row.get("consensus_total"))
    prio = 2 if (sp is not None or tot is not None) else 0
    if sp is None:
        vals = [v for v in (_spread_for_home(l.get("spread", ""), home, away) for l in row.get("lines", []))
                if v is not None]
        if vals:
            sp = float(statistics.median(vals))
            prio = max(prio, 1)
    if tot is None:
        vals = [v for v in (_num(l.get("total")) for l in row.get("lines", [])) if v is not None]
        if vals:
            tot = float(statistics.median(vals))
            prio = max(prio, 1)
    return sp, tot, prio


def _tip_day(tip: str) -> str:
    return str(tip or "")[:10]


def _days_apart(a: str, b: str) -> int | None:
    import datetime as dt
    try:
        return abs((dt.date.fromisoformat(a) - dt.date.fromisoformat(b)).days)
    except Exception:
        return None


def fill_markets(games_doc: dict, odds_doc: dict) -> dict:
    """Fill blank market fields in place. Returns counts."""
    index: dict[tuple, list[dict]] = {}
    for row in (odds_doc or {}).get("games", []):
        t = _teams(row.get("game", ""))
        if not t or "TBD" in t:
            continue
        index.setdefault((str(row.get("sport", "")).upper(), frozenset(t)), []).append(row)
    stats = {"games": 0, "had_market": 0, "filled_spread": 0, "filled_total": 0, "still_blank": 0}
    for g in games_doc.get("games", []):
        stats["games"] += 1
        t = _teams(g.get("game", ""))
        need_sp, need_tot = _blank(g.get("market_spread")), _blank(g.get("market_total"))
        if not need_sp and not need_tot:
            stats["had_market"] += 1
            continue
        if not t or "TBD" in t:
            stats["still_blank"] += 1
            continue
        cands = index.get((str(g.get("sport", "")).upper(), frozenset(t)), [])
        best = None  # (priority, spread, total)
        for row in cands:
            gap = _days_apart(_tip_day(g.get("tip_time")), _tip_day(row.get("tip_time")))
            if gap is not None and gap > 1:
                continue
            sp, tot, prio = _row_market(row, t[1], t[0])
            if prio == 0:
                continue
            key = (prio, int(str(row.get("books_quoted") or "0") or 0))
            if best is None or key > best[0]:
                best = (key, sp, tot)
            else:  # same priority: take a field the best row lacks
                b = list(best)
                if b[1] is None and sp is not None:
                    b[1] = sp
                if b[2] is None and tot is not None:
                    b[2] = tot
                best = tuple(b)
        if best is None:
            stats["still_blank"] += 1
            continue
        _, sp, tot = best
        if need_sp and sp is not None:
            g["market_spread"] = f"{sp:+.1f}"
            stats["filled_spread"] += 1
            g["agreement"] = _agreement(g)
        if need_tot and tot is not None:
            g["market_total"] = f"{tot:.1f}"
            stats["filled_total"] += 1
        if _blank(g.get("market_spread")) and _blank(g.get("market_total")):
            stats["still_blank"] += 1
    return stats


# feed team name -> the name games.json uses (the site matches on sport + both team names)
TEAM_ALIASES = {"Albany Great Danes": "UAlbany Great Danes",
                "Grand Canyon Antelopes": "Grand Canyon Lopes",   # Action Network name vs the ESPN name games.json uses
                "St Xavier": "Saint Xavier Cougars", "St. Xavier": "Saint Xavier Cougars",
                # 2026-12-22: Action Network spellings that source_merge did not match to the ESPN game, so odds_check
                # listed the same game twice (the board-name row kept only FanDuel/ESPN lines, the AN row had 8-9 books)
                "North Carolina State Wolfpack": "NC State Wolfpack",
                # 2026-12-29: keep Miami (FL) separate from Miami (OH) RedHawks
                "Miami (FL) Hurricanes": "Miami Hurricanes",
                "Delaware Fightin Blue Hens": "Delaware Blue Hens",
                "West Virginia Tech": "WVU Tech Golden Bears",
                # 2026-12-22 evening: Action Network spellings in public.json / moves.json that games.json spells
                # differently, so the site could not join those rows (watchdog join warnings)
                "Los Angeles Clippers": "LA Clippers", "Connecticut Huskies": "UConn Huskies",
                "N.J.I.T. Highlanders": "NJIT Highlanders", "Southeastern Louisiana Lions": "SE Louisiana Lions",
                # 2026-12-29 evening: public.json / moves.json spellings the site could not join to games.json
                "American Eagles": "American University Eagles",
                "Loyola (MD) Greyhounds": "Loyola Maryland Greyhounds",
                "California Bears": "California Golden Bears",
                "SIU-Edwardsville Cougars": "SIU Edwardsville Cougars",
                "Lincoln Tigers": "Lincoln (MO) Blue Tigers"}


def _flip_pct(v):
    m = re.fullmatch(r"(\d{1,3})%", str(v or ""))
    return f"{100 - int(m.group(1))}%" if m else v


def _board_keys(repo: Path) -> set:
    keys = set()
    for name in ("games.json", "football_week.json"):
        p = Path(repo) / name
        if p.exists():
            for g in json.loads(p.read_text()).get("games", []):
                keys.add((str(g.get("sport", "")).upper(), re.sub(r"\s+", " ", str(g.get("game", "")).replace(" @ ", " at ")).strip().lower()))
    return keys


def orient_to_board(repo: Path) -> dict:
    """Make odds_check.json and public.json use the same away/home order as games.json (the order the site shows).
    Action Network and ESPN sometimes disagree on which team is home (neutral sites, tournaments). When the reversed
    name is the one on the board, swap the game name, the moneyline home/away prices, and flip every home percentage.
    Spread strings already name their team, so they stay as they are. Returns {'odds_check': n, 'public': n}."""
    repo = Path(repo)
    board = _board_keys(repo)
    out = {"odds_check": 0, "public": 0}
    if not board:
        return out

    def reversed_name(sport, game, keep_separator=False):
        """Board name for a feed game when it differs: (new name, swapped?) or None. Applies TEAM_ALIASES first.
        keep_separator: keep the row's own ' @ ' / ' at ' separator (model.json flags use ' @ ')."""
        a, _, h = str(game).replace(" @ ", " at ").partition(" at ")
        a, h = TEAM_ALIASES.get(a.strip(), a.strip()), TEAM_ALIASES.get(h.strip(), h.strip())
        sp = str(sport).upper()
        sep = " @ " if keep_separator and " @ " in str(game) else " at "
        key = lambda x, y: (sp, f"{x} at {y}".lower())
        same = f"{a}{sep}{h}"
        if key(a, h) in board:
            return (same, False) if same != str(game) else None
        if key(h, a) in board:
            return f"{h}{sep}{a}", True
        return None

    p = repo / "odds_check.json"
    if p.exists():
        doc = json.loads(p.read_text())
        for g in doc.get("games", []):
            res = reversed_name(g.get("sport"), g.get("game"))
            if not res:
                continue
            g["game"], swapped = res
            if swapped:
                for l in g.get("lines", []):
                    l["moneyline_home"], l["moneyline_away"] = l.get("moneyline_away", ""), l.get("moneyline_home", "")
                for pub in g.get("public", []):
                    pub["home_tickets"], pub["home_money"] = _flip_pct(pub.get("home_tickets")), _flip_pct(pub.get("home_money"))
            out["odds_check"] += 1
        aliased = apply_team_aliases(doc)
        merged = _merge_duplicate_rows(doc)
        dedup = dedupe_book_lines(doc)
        out["odds_check_partial_game_lines_blanked"] = blank_partial_game_lines(doc)
        empty = drop_duplicate_empty_games(doc, board)
        from .source_merge import reconcile_published_odds
        checked = reconcile_published_odds(doc)
        out["odds_check_reconciled"] = checked
        out["odds_check"] += aliased
        out["odds_check_book_rows_removed"] = dedup
        out["odds_check_empty_duplicates_removed"] = empty
        if out["odds_check"] or merged or dedup or empty or checked or out.get("odds_check_partial_game_lines_blanked"):
            _write(p, doc)
    p = repo / "public.json"
    if p.exists():
        doc = json.loads(p.read_text())
        for g in doc.get("games", []):
            res = reversed_name(g.get("sport"), g.get("game"))
            if not res:
                continue
            g["game"], swapped = res
            if swapped:
                for k in ("spread_tickets_home", "spread_money_home", "ml_tickets_home", "ml_money_home"):
                    g[k] = _flip_pct(g.get(k))
            out["public"] += 1
        if out["public"]:
            _write(p, doc)
    # every other feed with game rows: same away/home order and team spelling as games.json (display only; rows are
    # matched by sport + both teams, and tracking settles by an_id, so grading does not change)
    for name, keys in OTHER_FEED_LISTS.items():
        p = repo / name
        if not p.exists():
            continue
        try:
            doc = json.loads(p.read_text())
        except Exception:
            continue
        n = 0
        for key in keys:
            for row in doc.get(key) or []:
                if not isinstance(row, dict) or not row.get("game"):
                    continue
                res = reversed_name(row.get("sport"), row.get("game"), keep_separator=True)
                if res:
                    row["game"] = res[0]
                    n += 1
        if n:
            _write(p, doc)
        if n or name in OTHER_FEED_LISTS:
            out[name] = n
    return out


OTHER_FEED_LISTS = {"moves.json": ["moves", "opening_value"], "model.json": ["flags", "totals_leans"],
                    "injuries.json": ["games"], "player_props.json": ["props"], "results.json": ["recent", "open_bet_alerts"],
                    "picks.json": ["picks", "moneylines"]}


def _merge_duplicate_rows(doc: dict) -> int:
    """If renaming made two odds_check rows for one game, keep one: the row with more book lines, plus any book line
    (book + via) the other row had, and its consensus fields when the kept row has none. Returns rows removed."""
    seen, out, removed = {}, [], 0
    for g in doc.get("games", []):
        k = (g.get("sport"), g.get("game"))
        if k not in seen:
            seen[k] = g
            out.append(g)
            continue
        a, b = seen[k], g
        base, other = (a, b) if len(a.get("lines", [])) >= len(b.get("lines", [])) else (b, a)
        have = {(l["book"], l["via"]) for l in base.get("lines", [])}
        base["lines"] = base.get("lines", []) + [l for l in other.get("lines", []) if (l["book"], l["via"]) not in have]
        conflict_ranges = [r for r in (base, other) if r.get("status") == "source conflict"]
        for f in ("consensus_spread", "consensus_total", "spread_range", "total_range", "books_quoted"):
            if not base.get(f) and other.get(f):
                base[f] = other[f]
        severity = {"agree": 0, "books split": 1, "source conflict": 2}
        if severity.get(other.get("status"), 0) > severity.get(base.get("status"), 0):
            base["status"] = other["status"]
        for r in conflict_ranges:
            for f in ("spread_range", "total_range"):
                base[f] = f"{max(_num(base.get(f)) or 0, _num(r.get(f)) or 0):g}"
        if other.get("note"):
            from .source_merge import split_odds_notes
            base["note"] = "; ".join(dict.fromkeys(split_odds_notes(base.get("note")) + split_odds_notes(other["note"])))
        if not base.get("public"):
            base["public"] = other.get("public", [])
        seen[k] = base
        out = [base if (x.get("sport"), x.get("game")) == k else x for x in out]
        removed += 1
    doc["games"] = out
    return removed


_PRICE_KEYS = ("spread_odds", "over_odds", "moneyline_home", "moneyline_away")
_LINE_KEYS = ("spread", "total")


def _has_price(line: dict) -> bool:
    return any(str(line.get(k) or "").strip() for k in _PRICE_KEYS)


def _book_line_rank(line: dict) -> tuple:
    """Higher is better: a row with prices first, then the book's own direct feed, then Action Network, then ESPN."""
    via = str(line.get("via") or "").lower()
    src = 2 if "direct" in via else (1 if "action" in via else 0)
    filled = sum(1 for k in _PRICE_KEYS + _LINE_KEYS if str(line.get(k) or "").strip())
    return (_has_price(line), src, filled)


def dedupe_book_lines(doc: dict) -> int:
    """odds_check.json: one row per sportsbook per game. FanDuel can appear 'via Action Network' and 'via FanDuel
    direct', DraftKings 'via Action Network' and 'via ESPN'. Keep the best row (prices first, then direct), and fill any
    blank field in it from the dropped rows. books_quoted is recounted. Returns book rows removed."""
    removed = 0
    for g in doc.get("games", []):
        lines = g.get("lines") or []
        order, groups = [], {}
        for l in lines:
            b = str(l.get("book") or "").strip().lower()
            if b not in groups:
                groups[b] = []
                order.append(b)
            groups[b].append(l)
        out = []
        for b in order:
            rows = groups[b]
            if len(rows) == 1:
                out.append(rows[0])
                continue
            best = max(rows, key=_book_line_rank)
            best = dict(best)
            for other in rows:
                if other is best:
                    continue
                # Check before removing duplicate book rows: a conflicting copy must remain a conflict.
                from .source_merge import reconcile_published_odds
                pair = {**g, "lines": [best, other]}
                reconcile_published_odds({"games": [pair]})
                if pair.get("status") == "source conflict":
                    for f in ("status", "note"):
                        g[f] = pair.get(f, "")
                    for f in ("spread_range", "total_range"):
                        g[f] = f"{max(_num(g.get(f)) or 0, _num(pair.get(f)) or 0):g}"
                original = dict(best)
                for k in _LINE_KEYS + _PRICE_KEYS:
                    if not str(best.get(k) or "").strip() and str(other.get(k) or "").strip():
                        market = "spread" if k == "spread_odds" else "total" if k == "over_odds" else None
                        if market and str(original.get(market) or "").strip() and original.get(market) != other.get(market):
                            continue   # never attach another line's price
                        best[k] = other[k]
            removed += len(rows) - 1
            out.append(best)
        if len(out) != len(lines):
            g["lines"] = out
            g["books_quoted"] = str(len({str(l.get("book") or "").lower() for l in out}))
    return removed



_SPREAD_NUM = re.compile(r"^(?P<team>.*?)\s*(?P<num>[+-]\d+(?:\.\d+)?|PK)?$")


def _tail_num(text) -> float | None:
    m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*$", str(text or ""))
    if m:
        return float(m.group(1))
    return 0.0 if str(text or "").strip().upper().endswith("PK") else None


def blank_partial_game_lines(doc: dict) -> int:
    """odds_check.json: blank a book's spread / total that is not a full-game main line (Action Network sometimes puts a
    partial-game line in a book's 'event' market, e.g. BetMGM NBA total 13.5 or spread -1.5 at +290 while the other books
    have 217.5 and +8.5). Uses the same rules as actionnetwork.drop_partial_game_lines. Spread strings name their team,
    so they are compared on one team's view. Returns fields blanked."""
    from .actionnetwork import FULL_GAME_TOTAL, SPREAD_MAX_DEV, canonicalize_spreads
    n = 0
    for g in doc.get("games", []):
        sport = str(g.get("sport", "")).lower()
        lines = g.get("lines") or []
        teams = _teams(g.get("game", ""))
        if not teams or not lines:
            continue
        away, home = teams
        rng = FULL_GAME_TOTAL.get(sport)
        totals = {i: _num(l.get("total")) for i, l in enumerate(lines) if _num(l.get("total")) is not None}
        for i, t in totals.items():
            others = [v for j, v in totals.items() if j != i]
            bad = bool(rng) and not (rng[0] <= t <= rng[1])
            if not bad and len(others) >= 2:
                med = statistics.median(others)
                bad = med > 0 and (t < 0.6 * med or t > 1.5 * med)
            if bad:
                lines[i]["total"] = ""
                lines[i]["over_odds"] = ""
                n += 1
        dev = SPREAD_MAX_DEV.get(sport)
        if not dev:
            continue

        def home_view(text):
            v = _spread_for_home(text, home, away)
            return v

        spreads = {i: home_view(l.get("spread")) for i, l in enumerate(lines) if home_view(l.get("spread")) is not None}
        for i, sv in spreads.items():
            others = [v for j, v in spreads.items() if j != i]
            if len(others) < 2:
                continue
            med = statistics.median(canonicalize_spreads(others))
            if min(abs(sv - med), abs(-sv - med)) > dev:
                lines[i]["spread"] = ""
                lines[i]["spread_odds"] = ""
                n += 1
    return n


def _alias_game(game: str) -> str:
    a, _, h = str(game).replace(" @ ", " at ").partition(" at ")
    a, h = TEAM_ALIASES.get(a.strip(), a.strip()), TEAM_ALIASES.get(h.strip(), h.strip())
    return re.sub(r"\s+", " ", f"{a} at {h}").strip()


def apply_team_aliases(doc: dict) -> int:
    """Rename teams in odds_check/public game names with TEAM_ALIASES even when the game is not on the board."""
    n = 0
    for g in doc.get("games", []):
        new = _alias_game(g.get("game", ""))
        if new != g.get("game"):
            g["game"] = new
            n += 1
        # spread / consensus strings name their team too ("Grand Canyon Antelopes -24.5")
        for obj, k in [(g, "consensus_spread")] + [(l, "spread") for l in g.get("lines", [])]:
            v = str(obj.get(k) or "")
            for old_name, new_name in TEAM_ALIASES.items():
                if v.startswith(old_name + " "):
                    obj[k] = new_name + v[len(old_name):]
    return n


DROP_EMPTY_OFF_BOARD = {("NCAAB", "saint xavier cougars at valparaiso beacons")}   # NAIA exhibition, no lines, not on the board


def drop_duplicate_empty_games(odds_doc: dict, board: set | None = None) -> int:
    """odds_check.json: drop a game row with no book lines when another row for the same two teams and tip time exists
    (e.g. 'Saint Xavier Cougars at Valparaiso Beacons' listed twice, or an empty copy of a game that has lines)."""
    rows = odds_doc.get("games", [])

    def key(g):
        parts = frozenset(x.strip().lower() for x in _alias_game(g.get("game", "")).split(" at "))
        return (str(g.get("sport", "")).upper(), parts, str(g.get("tip_time", ""))[:16])

    groups: dict = {}
    for g in rows:
        groups.setdefault(key(g), []).append(g)
    drop = set()
    for k, grp in groups.items():
        if len(grp) < 2 or len(k[1]) < 2:
            continue
        with_lines = [g for g in grp if g.get("lines")]
        keep = with_lines[0] if with_lines else grp[0]
        for g in grp:
            if g is not keep and not g.get("lines"):
                drop.add(id(g))
    kept = [g for g in rows if id(g) not in drop]
    if board:
        keep2 = []
        for g in kept:
            k = (str(g.get("sport", "")).upper(), _alias_game(g.get("game", "")).lower())
            if not g.get("lines") and k in DROP_EMPTY_OFF_BOARD and k not in board:
                drop.add(id(g))
                continue
            keep2.append(g)
        kept = keep2
    odds_doc["games"] = kept
    return len(drop)


def _write(path: Path, doc: dict):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _model_margin_home(g: dict) -> float | None:
    """proj_margin (home perspective). In the string layout locksai_margin is '<home> <-proj_margin>'."""
    v = g.get("locksai_margin")
    if isinstance(v, (int, float)):
        return float(v)
    m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*$", str(v or ""))
    return -float(m.group(1)) if m else None


def _agreement(g: dict) -> str:
    from .feed import agreement
    sport = str(g.get("sport", "")).lower()
    return agreement(sport, _model_margin_home(g), _num(g.get("market_spread")))


def fill_file(path: Path, odds_path: Path) -> dict | None:
    path, odds_path = Path(path), Path(odds_path)
    if not path.exists() or not odds_path.exists():
        return None
    doc = json.loads(path.read_text())
    odds = json.loads(odds_path.read_text())
    before = json.dumps(doc.get("games"), sort_keys=True)
    stats = fill_markets(doc, odds)
    if json.dumps(doc.get("games"), sort_keys=True) != before:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
        stats["changed"] = True
    else:
        stats["changed"] = False
    return stats


def sync_current_markets(repo: Path, now=None) -> dict:
    """Align displayed pregame market lines with a newer odds_check consensus.
    Do not change started games, posted picks, or games matched only approximately."""
    import datetime as dt
    repo = Path(repo)
    now = now or dt.datetime.now(dt.timezone.utc)
    op = repo / "odds_check.json"
    if not op.exists():
        return {}

    def parse(v):
        try:
            t = dt.datetime.fromisoformat(str(v).replace("Z", "+00:00"))
            return t if t.tzinfo else None
        except (ValueError, TypeError):
            return None

    odds = json.loads(op.read_text())
    odds_at = parse(odds.get("updated_at"))
    if odds_at is None:
        return {}
    index = {}
    for o in odds.get("games", []):
        t = _teams(o.get("game", ""))
        if t and "TBD" not in t:
            k = (str(o.get("sport", "")).upper(), frozenset(t))
            index.setdefault(k, []).append(o)

    stats = {}
    for name in ("games.json", "football_week.json"):
        p = repo / name
        if not p.exists():
            continue
        doc = json.loads(p.read_text())
        feed_at = parse(doc.get("updated_at"))
        changed = 0
        if feed_at is None or odds_at < feed_at:
            stats[name] = 0
            continue
        for g in doc.get("games", []):
            t = _teams(g.get("game", ""))
            tip = parse(g.get("tip_time"))
            if not t or "TBD" in t or tip is None or tip <= now:
                continue
            away, home = t
            rows = [o for o in index.get((str(g.get("sport", "")).upper(), frozenset(t)), [])
                    if parse(o.get("tip_time")) == tip]
            if len(rows) != 1:
                continue
            o = rows[0]
            try:
                if int(o.get("books_quoted") or 0) <= 0:
                    continue
            except (ValueError, TypeError):
                continue
            sp = _spread_for_home(o.get("consensus_spread", ""), home, away)
            tot = _num(o.get("consensus_total"))
            row_changed = False
            if sp is not None and _num(g.get("market_spread")) != sp:
                g["market_spread"] = f"{sp:+.1f}"
                g["agreement"] = _agreement(g)
                row_changed = True
            if tot is not None and _num(g.get("market_total")) != tot:
                g["market_total"] = f"{tot:.1f}"
                row_changed = True
            if row_changed:
                changed += 1
        if changed:
            _write(p, doc)
        stats[name] = changed
    if any(stats.values()):
        from .feed import suppress_implausible_football_totals, refresh_extra_flags
        suppress_implausible_football_totals(repo)
        refresh_extra_flags(repo)
    return stats


def fill_repo(repo: Path) -> dict:
    repo = Path(repo)
    out = {}
    for name in ("games.json", "football_week.json"):
        try:
            out[name] = fill_file(repo / name, repo / "odds_check.json")
        except Exception as e:  # never break a feed write over the market join
            out[name] = {"error": repr(e)[:160]}
    try:
        out["orient"] = orient_to_board(repo)
    except Exception as e:
        out["orient"] = {"error": repr(e)[:160]}
    try:
        out["synced_current_markets"] = sync_current_markets(repo)
    except Exception as e:
        out["synced_current_markets"] = {"error": repr(e)[:160]}
    try:  # markets and names may have changed: recompute games.json edge_* and model.json totals_leans
        from .feed import refresh_edge_and_leans
        out["edge"] = refresh_edge_and_leans(repo)
    except Exception as e:
        out["edge"] = {"error": repr(e)[:160]}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=__import__("os").environ.get("BE_DATA_REPO", "/workspace/bettingedge-data-repo"))
    a = ap.parse_args()
    print(json.dumps(fill_repo(Path(a.repo)), indent=1))
