"""Results tracking: every locksAI flagged play, every daily 10 AM pick and every big-move / opening-value signal.

Store: history/tracking.sqlite, table tracked (one row per play or signal). Settled nightly by `results.py settle`
from Action Network final scores and closing consensus lines (public scoreboard JSON).

CLV (closing line value):
  spread/total : points gained vs the closing consensus number (e.g. took +5.5, closed +3.5 -> +2.0 pts)
  moneyline    : closing no-vig probability / break-even probability of the price taken - 1 (in %)
Units: 1 unit risked per play at the price taken (-110 when no price was recorded).
"""
from __future__ import annotations

import datetime as dt
import difflib
import json
import re
import sqlite3
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from .actionnetwork import _n
from .config import ROOT
from .markets import day_snapshots
from .odds import american_to_decimal, implied_prob

TZ = ZoneInfo("America/Los_Angeles")
DB = ROOT / "history" / "tracking.sqlite"
PICKS_LOG = Path(__import__("os").environ.get("BE_PICKS_LOG", "/workspace/betting-picks-log"))
FEED_PICKS = Path(__import__("os").environ.get("BE_DATA_REPO", "/workspace/bettingedge-data-repo")) / "picks.json"
FROZEN_TRIAL_COLS = ("ev_value", "trial_keep", "smg_keep", "trial_stake", "trial_frozen_at", "trial_rules_ver")
COLS = ["key", "source", "date", "sport", "an_id", "game", "market", "toward", "side_text", "line", "price",
        "detected_at", "tags", "close_line", "close_price", "close_p", "clv", "clv_text", "result", "units",
        "settled_at", "note", "origin", "ev_value", "trial_keep", "smg_keep", "trial_stake", "trial_frozen_at",
        "trial_rules_ver"]
BACKUP_PICK_SOURCES = ("github-backup", "auto (github-actions)")   # picks.json "source" of the GitHub Actions backup cards


def connect() -> sqlite3.Connection:
    DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE IF NOT EXISTS tracked (key TEXT PRIMARY KEY, source TEXT, date TEXT, sport TEXT,
        an_id INTEGER, game TEXT, market TEXT, toward TEXT, side_text TEXT, line REAL, price REAL, detected_at TEXT,
        tags TEXT, close_line REAL, close_price REAL, close_p REAL, clv REAL, clv_text TEXT, result TEXT, units REAL,
        settled_at TEXT, note TEXT, origin TEXT)""")
    existing_cols = {r[1] for r in con.execute("PRAGMA table_info(tracked)")}
    migrations = [
        ("origin", "TEXT"),
        ("ev_value", "REAL"),
        ("trial_keep", "INTEGER"),
        ("smg_keep", "INTEGER"),
        ("trial_stake", "REAL"),
        ("trial_frozen_at", "TEXT"),
        ("trial_rules_ver", "TEXT"),
    ]
    for cname, ctype in migrations:
        if cname not in existing_cols:
            con.execute(f"ALTER TABLE tracked ADD COLUMN {cname} {ctype}")
    return con


def _compute_frozen_trial_fields(row: dict, rules_override: dict | None = None, rules_ver: str | None = None) -> dict:
    """Compute as-lived trial/control decisions and stake at recording time so later rule changes never rewrite history."""
    if row.get("source") not in ("daily_pick", "bet_alert", "locksai_flag"):
        return {}
    ev = row.get("ev_value")
    if ev is None:
        try:
            tags = json.loads(row["tags"]) if isinstance(row.get("tags"), str) and row["tags"].startswith("{") else (row.get("tags") if isinstance(row.get("tags"), dict) else {})
            if isinstance(tags, dict) and tags.get("ev") is not None:
                ev = float(tags["ev"])
        except Exception:
            ev = None
    price = row.get("price")
    stake = row.get("trial_stake")
    if stake is None and ev is not None:
        try:
            from . import sizing
            stake = float(sizing.units_for(float(ev), float(price) if price is not None else -110.0, force=True))
        except Exception:
            stake = None
    keep = 1
    if ev is not None:
        try:
            from . import learn
            if rules_override is not None:
                # Evaluate against historical rules snapshot
                st = "pass"
                sp = str(row.get("sport") or "").lower()
                for rname, rcfg in (rules_override.get("adopted") or {}).items():
                    bname, scope = learn.base_name(rname)
                    if scope not in ("all", sp):
                        continue
                    params = rcfg.get("params") or {}
                    if bname == "flag_min_ev" and float(ev) < float(params.get("flag_min_ev", 0.0)):
                        st = "fail"
                        break
            else:
                st, _ = learn.check(str(row.get("sport") or "").lower(), row.get("market"), row.get("toward"),
                                    row.get("line"), price, float(ev))
            keep = 0 if st == "fail" else 1
        except Exception:
            keep = 1
    smg = 1
    try:
        from . import pick_gates
        if ev is not None:
            ok, _ = pick_gates.trial_gate_keep(row.get("sport"), row.get("market"), price, float(ev))
            smg = 1 if ok else 0
        else:
            mk_l = str(row.get("market") or "").lower()
            sp_l = str(row.get("sport") or "").lower()
            smg = 0 if (mk_l == "total" or sp_l == "nfl") else 1
    except Exception:
        smg = keep
    ver = rules_ver
    if ver is None:
        try:
            from . import learn
            ver = str((rules_override or learn.load_rules()).get("updated") or dt.date.today().isoformat())
        except Exception:
            ver = dt.date.today().isoformat()
    return {
        "ev_value": (round(float(ev), 5) if ev is not None else None),
        "trial_keep": int(keep),
        "smg_keep": int(smg),
        "trial_stake": (round(float(stake), 4) if stake is not None else None),
        "trial_frozen_at": dt.datetime.now(TZ).isoformat(timespec="seconds"),
        "trial_rules_ver": str(ver),
    }


def backfill_frozen_trials(db_path: Path | None = None, pre_cutoff_rules: dict | None = None,
                           cutoff_ts: str = "2026-12-29T13:17:43-08:00", force_before_cutoff: bool = False) -> dict:
    """Freeze as-lived trial_keep, smg_keep, and trial_stake for existing tracked rows that lack them."""
    from . import scorecard
    p = Path(db_path or DB)
    con = sqlite3.connect(p)
    con.row_factory = sqlite3.Row
    existing_cols = {r[1] for r in con.execute("PRAGMA table_info(tracked)")}
    for cname, ctype in [("ev_value", "REAL"), ("trial_keep", "INTEGER"), ("smg_keep", "INTEGER"),
                         ("trial_stake", "REAL"), ("trial_frozen_at", "TEXT"), ("trial_rules_ver", "TEXT")]:
        if cname not in existing_cols:
            con.execute(f"ALTER TABLE tracked ADD COLUMN {cname} {ctype}")
    flags, picks = scorecard._flag_ev(), scorecard._pick_ev()
    rows = con.execute("""SELECT key, source, date, sport, game, market, toward, line, price, detected_at, tags, note,
                                 ev_value, trial_keep, smg_keep, trial_stake, trial_frozen_at
                          FROM tracked WHERE source IN ('daily_pick', 'bet_alert', 'locksai_flag')""").fetchall()
    updated = 0
    for r in rows:
        d = dict(r)
        det = str(d.get("detected_at") or "")
        is_pre = (str(d.get("date") or "") < cutoff_ts[:10]) or (det != "" and det < cutoff_ts)
        if d.get("trial_frozen_at") and not (force_before_cutoff and is_pre):
            continue
        ev = d.get("ev_value")
        stake = d.get("trial_stake")
        if d["source"] == "locksai_flag" and ev is None:
            m = re.search(r"id (\d+)", str(d.get("note") or ""))
            if m and int(m.group(1)) in flags:
                ev, pr = flags[int(m.group(1))]
                from . import sizing
                stake = sizing.units_for(ev, pr, force=True)
        elif d["source"] == "daily_pick" and stake is None:
            stake = picks.get((str(d["date"]), " ".join(str(d["game"]).lower().split())))
        d["ev_value"] = ev
        d["trial_stake"] = stake
        rules_use = pre_cutoff_rules if (is_pre and pre_cutoff_rules is not None) else None
        ver_use = str((rules_use or {}).get("updated") or "2026-12-14") if rules_use is not None else None
        fr = _compute_frozen_trial_fields(d, rules_override=rules_use, rules_ver=ver_use)
        con.execute("""UPDATE tracked
                       SET ev_value=?, trial_keep=?, smg_keep=?, trial_stake=?, trial_frozen_at=?, trial_rules_ver=?
                       WHERE key=?""",
                    [fr["ev_value"], fr["trial_keep"], fr["smg_keep"], fr["trial_stake"],
                     fr["trial_frozen_at"], fr["trial_rules_ver"], d["key"]])
        updated += 1
    con.commit()
    con.close()
    return {"checked": len(rows), "updated": updated}


def add(row: dict) -> bool:
    """Insert once (keyed); returns True when new. Freezes as-lived trial fields on insert."""
    con = connect()
    r = {c: row.get(c) for c in COLS}
    if r.get("source") in ("daily_pick", "bet_alert", "locksai_flag") and not r.get("trial_frozen_at"):
        r.update(_compute_frozen_trial_fields(r))
    existing = {c[1] for c in con.execute("PRAGMA table_info(tracked)")}
    use_cols = [c for c in COLS if c in existing]
    cur = con.execute(f"INSERT OR IGNORE INTO tracked ({','.join(use_cols)}) VALUES ({','.join('?' * len(use_cols))})",
                      [r[c] for c in use_cols])
    con.commit()
    new = cur.rowcount > 0
    con.close()
    return new


def correct_unsupported_public_moves(lines_db=None) -> int:
    """Correct tracked moves whose public-side label came from Action Network's missing 0%/0% split.
    Uses two bulk reads; rows without their original snapshot are left unchanged."""
    from pathlib import Path as _Path
    from . import linehistory
    lines_db = _Path(lines_db or linehistory.DB)
    if not lines_db.exists() or not DB.exists():
        return 0
    fields = {"spread": ("spread_tickets_home", "spread_money_home"),
              "puck line": ("spread_tickets_home", "spread_money_home"),
              "moneyline": ("ml_tickets_home", "ml_money_home"),
              "total": ("total_over_tickets", "total_over_money")}
    con = connect()
    try:
        rows = con.execute("SELECT key, detected_at, sport, an_id, market, tags FROM tracked "
                           "WHERE source='big_move' AND tags LIKE '%public_side%'").fetchall()
        if not rows:
            return 0
        src = sqlite3.connect(f"file:{lines_db}?mode=ro", uri=True)
        src.row_factory = sqlite3.Row
        try:
            snaps = {(r["ts"], r["sport"], r["an_id"]): r for r in src.execute(
                "SELECT ts, sport, an_id, spread_tickets_home, spread_money_home, ml_tickets_home, ml_money_home, "
                "total_over_tickets, total_over_money FROM cons WHERE "
                "(spread_tickets_home=0 AND spread_money_home=0) OR (ml_tickets_home=0 AND ml_money_home=0) OR "
                "(total_over_tickets=0 AND total_over_money=0)")}
        finally:
            src.close()
        updates = []
        for key, ts, sport, aid, market, raw in rows:
            s = snaps.get((ts, sport, aid))
            f = fields.get(market)
            if s is None or not f or s[f[0]] != 0 or s[f[1]] != 0:
                continue
            try:
                data = json.loads(raw)
                tags = data.get("tags", [])
            except (ValueError, AttributeError):
                continue
            if "public_side" not in tags:
                continue
            data["original_tags"] = list(tags)
            data["tags"] = [t for t in tags if t != "public_side"]
            updates.append((json.dumps(data), key))
        if updates:
            con.executemany("UPDATE tracked SET tags=? WHERE key=?", updates)
            con.commit()
        return len(updates)
    finally:
        con.close()


def load() -> pd.DataFrame:
    con = connect()
    df = pd.read_sql("SELECT * FROM tracked", con)
    con.close()
    return df


# ------------------------------------------------------------------------------------------ pick parsing
def _sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, _n(a), _n(b)).ratio()


def find_game(snaps: list[dict], game_text: str, sport: str | None = None) -> dict | None:
    """Match 'Away at Home' / 'Away @ Home' / 'AWY at HOM' text to an Action Network game snapshot."""
    parts = re.split(r"\s+(?:at|@|vs\.?|v)\s+", str(game_text), maxsplit=1, flags=re.I)
    if len(parts) != 2:
        return None
    a, h = parts
    best, bs = None, 0.0
    for s in snaps:
        if sport and s.get("sport") != sport:
            continue
        sc = max(_sim(a, s["away"]), 1.0 if a.strip().upper() == str(s.get("away_abbr")).upper() else 0) + \
             max(_sim(h, s["home"]), 1.0 if h.strip().upper() == str(s.get("home_abbr")).upper() else 0)
        if sc > bs:
            best, bs = s, sc
    if bs >= 1.4:
        return best
    # Home and away reversed between sources (neutral sites, e.g. Sam Houston / Denver, Santa Clara / Murray State on Dec 9-12):
    # same two teams in the other order is still that game. Callers only use it for totals and name-based picks.
    best, bs = None, 0.0
    for s in snaps:
        if sport and s.get("sport") != sport:
            continue
        sc = max(_sim(a, s["home"]), 1.0 if a.strip().upper() == str(s.get("home_abbr")).upper() else 0) + \
             max(_sim(h, s["away"]), 1.0 if h.strip().upper() == str(s.get("away_abbr")).upper() else 0)
        if sc > bs:
            best, bs = s, sc
    return best if bs >= 1.7 else None


def parse_pick(text: str, g: dict) -> dict | None:
    """'Miami Heat -10.5 (spread)', 'MIA -10.5', 'Over 228.5', 'Utah ML' -> market, toward, line."""
    t = str(text)
    low = t.lower()
    num = re.findall(r"[+-]?\d+(?:\.\d+)?", t.replace("(", " ").replace(")", " "))
    if re.search(r"\b(over|under)\b", low) or re.match(r"^\s*[ou]\s*\d", low):
        tow = "over" if re.search(r"\bover\b|^\s*o\s*\d", low) else "under"
        line = float(num[-1].lstrip("+")) if num else None
        return {"market": "total", "toward": tow, "line": line}
    name = re.sub(r"[+-]?\d+(?:\.\d+)?|\(.*?\)|\bml\b|moneyline|spread|puck line", " ", t, flags=re.I).strip()
    sh = max(_sim(name, g["home"]), 1.0 if name.upper() == str(g.get("home_abbr")).upper() else 0,
             1.0 if _n(name) and _n(name) in _n(g["home"]) else 0)
    sa = max(_sim(name, g["away"]), 1.0 if name.upper() == str(g.get("away_abbr")).upper() else 0,
             1.0 if _n(name) and _n(name) in _n(g["away"]) else 0)
    if max(sh, sa) < 0.5:
        return None
    tow = "home" if sh >= sa else "away"
    if re.search(r"\bml\b|moneyline", low) or not num:
        return {"market": "moneyline", "toward": tow, "line": None}
    return {"market": "spread", "toward": tow, "line": float(num[0])}


def _pick_files() -> list[tuple[str, dict]]:
    out = []
    if PICKS_LOG.exists():
        for p in sorted(PICKS_LOG.glob("*.json")):
            try:
                out.append((p.name, json.loads(p.read_text())))
            except Exception:
                continue
        for p in sorted(PICKS_LOG.glob("*.csv")):
            try:
                df = pd.read_csv(p)
                out.append((p.name, {"date": str(df["date"].iloc[0]) if "date" in df and len(df) else p.stem[:10],
                                     "picks": df.to_dict("records")}))
            except Exception:
                continue
    if FEED_PICKS.exists():
        try:
            out.append(("picks.json (data repo)", json.loads(FEED_PICKS.read_text())))
        except Exception:
            pass
    return out


SPORT_KEYS = {"NBA": "nba", "NHL": "nhl", "NCAAB": "ncaab", "CBB": "ncaab", "NFL": "nfl", "NCAAF": "ncaaf", "CFB": "ncaaf"}


def _price(v) -> float:
    """picks.json price may be text like '-110' or '-110 (Caesars, 10:24 AM PT)': keep the leading American price (-110 if none)."""
    m = re.match(r"\s*([+-]?\d{3,4})", str(v)) if v is not None else None
    return float(m.group(1)) if m else -110.0


def pick_origin(fname: str, doc: dict) -> str:
    """github-backup for the GitHub Actions backup cards (<date>.auto.json or a backup "source"), else locksai-box."""
    if str(doc.get("source", "")) in BACKUP_PICK_SOURCES or fname.endswith(".auto.json"):
        return "github-backup"
    return "locksai-box"


def import_picks(today: dt.date) -> dict:
    """Log every daily pick found in /workspace/betting-picks-log/*.json|*.csv and the repo's picks.json.
    Expected pick fields (same as picks.json): sport, game, pick, line, price.
    A backup card for a date the box also posted a card for is skipped (the box card is the daily card)."""
    stats = {"files": 0, "picks": 0, "new": 0, "unparsed": 0}
    cache = {}
    files = _pick_files()
    box_dates = {str(d.get("date") or f[:10]) for f, d in files
                 if isinstance(d, dict) and (d.get("picks") or d.get("moneylines")) and pick_origin(f, d) == "locksai-box" and not f.startswith("picks.json")
                 and "_" not in Path(f).stem}
    for fname, doc in files:
        stats["files"] += 1
        if not isinstance(doc, dict):  # e.g. page_rows_<date>.json is a list: not a picks file
            continue
        date = str(doc.get("date") or fname[:10])
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
            continue
        origin = pick_origin(fname, doc)
        if origin == "github-backup" and date in box_dates:
            stats["skipped_backup"] = stats.get("skipped_backup", 0) + 1
            continue
        for p in list(doc.get("picks") or []) + list(doc.get("moneylines") or []):
            stats["picks"] += 1
            sport = SPORT_KEYS.get(str(p.get("sport", "")).upper(), str(p.get("sport", "")).lower())
            if sport not in ("nba", "nhl", "ncaab", "nfl", "ncaaf"):
                stats["unparsed"] += 1
                continue
            d = dt.date.fromisoformat(date)
            if (sport, d) not in cache:
                cache[(sport, d)] = day_snapshots(sport, d, today) + day_snapshots(sport, d + dt.timedelta(days=1), today)
            g = find_game(cache[(sport, d)], p.get("game", ""), sport)
            pr = parse_pick(p.get("pick", ""), g) if g else None
            key = f"pick|{date}|{sport}|{_n(p.get('game', ''))}|{_n(p.get('pick', ''))}"
            row = {"key": key, "source": "daily_pick", "date": date, "sport": sport, "game": str(p.get("game", "")),
                   "side_text": str(p.get("pick", "")), "price": _price(p.get("price")),
                   "detected_at": date, "note": fname, "origin": origin}
            if g and pr:
                line = p.get("line") if isinstance(p.get("line"), (int, float)) else pr["line"]
                row.update(an_id=g["an_id"], market=pr["market"], toward=pr["toward"], line=line)
                if pr["market"] in ("spread", "puck line") and line is not None:
                    rng = p.get("spread_range") if p.get("spread_range") is not None else g.get("spread_range")
                    if rng is not None:
                        try:
                            from .source_merge import CONFLICT, LARGE_SPREAD_PTS, SPLIT_SPREAD
                            rv = float(rng)
                            relaxed = abs(float(line)) >= LARGE_SPREAD_PTS and CONFLICT.get(sport, 1.0) <= rv < SPLIT_SPREAD.get(sport, 1.5)
                            row["tags"] = json.dumps({"book_range": round(rv, 2), "large_spread_relaxed": bool(relaxed)})
                        except (TypeError, ValueError):
                            pass
            else:
                row.update(result="unparsed")
                stats["unparsed"] += 1
            stats["new"] += 1 if add(row) else 0
    return stats


BET_ALERT_LOG = ROOT / "alerts" / "bet_alerts_log.json"


def import_bet_alerts(path: Path | None = None) -> int:
    """Bet alerts raised by bet_alerts.py (alerts/bet_alerts_log.json): one tracked row each, 1 unit at the alerted price.
    Settled by the same code as every other play (line and price as alerted; CLV vs the closing number)."""
    log = {}
    try:
        log = json.loads((path or BET_ALERT_LOG).read_text())
    except Exception:
        return 0
    n = 0
    for k, a in log.items():
        if not isinstance(a, dict) or a.get("toward") not in ("home", "away", "over", "under"):
            continue
        line = a.get("line")
        n += add({"key": f"alert|{k}", "source": "bet_alert", "date": str(a.get("date", ""))[:10],
                  "sport": str(a.get("sport", "")).lower(), "game": a.get("game", ""), "market": a.get("market"),
                  "toward": a.get("toward"), "side_text": a.get("bet", ""),
                  "line": float(line) if line is not None else None, "price": float(a.get("price") or -110),
                  "detected_at": a.get("alerted_at", ""), "note": f"bet alert ({a.get('kind', '')})",
                  "origin": a.get("origin") or "locksai-box"})
    return n


def import_totals_leans(path: Path | None = None) -> int:
    """Totals leans logged by totals_leans.py (alerts/totals_leans_log.json): one tracked row each, 1 unit at -110.
    Unproven, tracking only: graded by the same code as every other play (closing total gives the CLV)."""
    from .totals_leans import LOG_FILE
    try:
        log = json.loads((path or LOG_FILE).read_text())
    except Exception:
        return 0
    n = 0
    for k, a in log.items():
        if not isinstance(a, dict) or a.get("toward") not in ("over", "under") or a.get("line") is None:
            continue
        n += add({"key": f"lean|{k}", "source": "totals_lean", "date": str(a.get("date", ""))[:10],
                  "sport": str(a.get("sport", "")).lower(), "game": a.get("game", ""), "market": "total",
                  "toward": a["toward"], "side_text": a.get("bet", ""), "line": float(a["line"]),
                  "price": float(a.get("price") or -110), "detected_at": a.get("logged_at", ""),
                  "tags": json.dumps({"gap": a.get("gap"), "model_total": a.get("model_total")}),
                  "note": "totals lean (unproven, tracking only)"})
    return n


def import_flags() -> int:
    """locksAI flagged plays logged as paper bets in bets/bets.sqlite (run_daily.py --log-paper)."""
    from . import betlog
    con = betlog.connect()
    b = pd.read_sql("SELECT * FROM bets WHERE kind='paper'", con)
    n = 0
    for r in b.itertuples(index=False):
        n += add({"key": f"flag|{r.id}", "source": "locksai_flag", "date": r.date, "sport": r.sport,
                  "game": str(r.matchup).replace(" @ ", " at "), "market": "spread" if r.market == "puck line" else r.market,
                  "side_text": f"{r.side} {'' if pd.isna(r.line) else r.line}".strip(), "line": r.line, "price": r.price,
                  "detected_at": r.placed_at, "note": f"paper bet id {r.id}", "toward": None})
    return n


# ------------------------------------------------------------------------------------------ settlement
def _units(result: str, price: float) -> float:
    if result == "W":
        if not price or abs(float(price)) < 100:   # not American odds (Dec 12-13 rows held -2.5): grade at the standard -110
            price = -110
        return round(american_to_decimal(price) - 1, 3)
    return -1.0 if result == "L" else 0.0


def _close_price(v):
    """Closing American price for the bet's side, or None when missing or not a real American price."""
    try:
        f = float(v)
        return f if f == f and abs(f) >= 100 else None
    except (TypeError, ValueError):
        return None


def settle_row(r: pd.Series, g: dict) -> dict | None:
    if g.get("home_score") is None:
        return None
    hs, as_ = float(g["home_score"]), float(g["away_score"])
    tow, m, line = r["toward"], r["market"], r["line"]
    if r["price"] is not None and not pd.isna(r["price"]) and abs(float(r["price"])) < 100:
        r = r.copy(); r["price"] = -110.0
    out = {}
    if m == "total":
        sg = 1 if tow == "over" else -1
        v = sg * ((hs + as_) - line)
        cl = g.get("total")
        if cl is not None:
            from .clv import no_vig_prob
            out["close_line"] = cl
            oo, uo = g.get("over_odds"), g.get("under_odds")
            _cp = _close_price(oo if tow == "over" else uo)
            if _cp is not None:
                out["close_price"] = _cp
            _nv = no_vig_prob(oo, uo) if tow == "over" else no_vig_prob(uo, oo)
            if _nv is not None:
                out["close_p"] = round(_nv, 4)
            out["clv"] = round(sg * (cl - line), 2)
            out["clv_text"] = f"{out['clv']:+.1f} pts"
    elif m == "moneyline":
        v = (hs - as_) if tow == "home" else (as_ - hs)
        ph = g.get("p_home")
        if ph:
            p = ph if tow == "home" else 1 - ph
            out["close_p"] = round(p, 4)
            _cp = _close_price(g.get("ml_home") if tow == "home" else g.get("ml_away"))
            if _cp is not None:
                out["close_price"] = _cp
            out["clv"] = round(100 * (p / implied_prob(r["price"] or -110) - 1), 2)
            out["clv_text"] = f"{out['clv']:+.1f}%"
    else:
        sg = 1 if tow == "home" else -1
        v = sg * (hs - as_) + line
        cl = g.get("spread_home")
        if cl is not None:
            from .clv import no_vig_prob
            close_side = cl if tow == "home" else -cl
            out["close_line"] = close_side
            soh, soa = g.get("spread_odds_home"), g.get("spread_odds_away")
            _cp = _close_price(soh if tow == "home" else soa)
            if _cp is not None:
                out["close_price"] = _cp
            _nv = no_vig_prob(soh, soa) if tow == "home" else no_vig_prob(soa, soh)
            if _nv is not None:
                out["close_p"] = round(_nv, 4)
            out["clv"] = round(line - close_side, 2)
            out["clv_text"] = f"{out['clv']:+.1f} pts"
    res = "P" if abs(v) < 1e-9 else ("W" if v > 0 else "L")
    out.update(result=res, units=_units(res, r["price"]),
               settled_at=dt.datetime.now(TZ).isoformat(timespec="seconds"))
    return out


def _missing(v) -> bool:
    """None or NaN (pandas reads SQL NULL as NaN)."""
    if v is None:
        return True
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def _with_espn_final(g: dict, sport: str, d: dt.date, today: dt.date, cache: dict) -> dict:
    """Action Network's scoreboard can keep a finished game as 'scheduled' with no box score (seen for Dec 3 games
    on Dec 7). Fall back to ESPN's final score for the same two teams, keeping the Action Network closing lines.
    Returns a copy; never mutates the cached snapshots."""
    try:
        from . import source_merge as sm
        for dd in (d, d + dt.timedelta(days=1), d - dt.timedelta(days=1)):
            if dd > today:
                continue
            k = ("espn_finals", sport, dd)
            if k not in cache:
                cache[k] = sm.espn_finals(sport, dd)
            for f in cache[k]:
                same = sm._same_team(f["home"], g.get("home", ""), f.get("home_abbr", ""), g.get("home_abbr", "")) and \
                    sm._same_team(f["away"], g.get("away", ""), f.get("away_abbr", ""), g.get("away_abbr", ""))
                if same:
                    return {**g, "home_score": f["home_score"], "away_score": f["away_score"],
                            "score_source": "ESPN"}
                # neutral sites: ESPN and Action Network can disagree on which team is home. Match the swapped order and
                # put each score on the Action Network side, so 'toward' (Action Network home/away) stays correct.
                swapped = sm._same_team(f["away"], g.get("home", ""), f.get("away_abbr", ""), g.get("home_abbr", "")) and \
                    sm._same_team(f["home"], g.get("away", ""), f.get("home_abbr", ""), g.get("away_abbr", ""))
                if swapped:
                    return {**g, "home_score": f["away_score"], "away_score": f["home_score"],
                            "score_source": "ESPN (swapped home/away)"}
    except Exception as e:  # a failed fallback must not block grading of other rows
        print(f"espn finals fallback skipped: {e!r}")
    return g


def settle(today: dt.date) -> int:
    """Settle every open row whose game is final. Flags with no AN id are matched by game text."""
    con = connect()
    df = pd.read_sql("SELECT * FROM tracked WHERE result IS NULL", con)
    cache, n = {}, 0
    for _, r in df.iterrows():
        if r["source"] in ("props_under_lean", "props_spotlight_lean", "first_half_lean"):     # player props: box scores (props_under.settle); first-half leans: first_half_leans.settle
            continue
        d = dt.date.fromisoformat(str(r["date"])[:10])
        if d >= today + dt.timedelta(days=1):
            continue
        k = (r["sport"], d)
        if k not in cache:
            cache[k] = day_snapshots(r["sport"], d, today) + day_snapshots(r["sport"], d + dt.timedelta(days=1), today)
        snaps = cache[k]
        g = next((s for s in snaps if pd.notna(r["an_id"]) and r["an_id"] and s["an_id"] == int(r["an_id"])), None) or find_game(snaps, r["game"], r["sport"])
        if g is None:
            continue
        if g.get("home_score") is None:
            g = _with_espn_final(g, r["sport"], d, today, cache)
        if _missing(r["toward"]) and r["source"] == "locksai_flag":
            pr = parse_pick(r["side_text"], g)
            if not pr:
                continue
            r["toward"] = pr["toward"]
            con.execute("UPDATE tracked SET toward=?, an_id=? WHERE key=?", (pr["toward"], g["an_id"], r["key"]))
        if r["line"] is None or pd.isna(r["line"]):
            if r["market"] != "moneyline":
                continue
        try:
            s = settle_row(r, g)
        except Exception as e:  # one malformed row must never block grading of the rest
            print(f"settle skipped row {r['key']}: {e!r}")
            continue
        if not s:
            continue
        q = ", ".join(f"{c}=?" for c in s)
        con.execute(f"UPDATE tracked SET {q} WHERE key=?", (*s.values(), r["key"]))
        n += 1
    con.commit()
    con.close()
    return n


# ------------------------------------------------------------------------------------------ summaries
def _rec(d: pd.DataFrame) -> dict:
    w, l, p = int((d.result == "W").sum()), int((d.result == "L").sum()), int((d.result == "P").sum())
    u = float(d.units.fillna(0).sum())
    risked = w + l
    return {"wins": w, "losses": l, "pushes": p, "units": f"{u:+.2f}",
            "roi": f"{100 * u / risked:+.1f}%" if risked else ""}


CATEGORIES = {  # tracked.source -> (feed key, short label used in results.json)
    "daily_pick": ("daily_picks", "daily pick"),
    "locksai_flag": ("flagged_plays", "flagged play"),
    "big_move": ("move_signals", "move signal"),
    "opening_value": ("opening_value_signals", "opening-line signal"),
    "bet_alert": ("bet_alerts", "bet alert"),
    "totals_lean": ("totals_leans", "totals lean, unproven"),
}
CATEGORY_ORDER = {src: i for i, src in enumerate(CATEGORIES)}  # daily picks first, then flags, then signals
RECENT_DAYS = 7


def _norm_game(g: str) -> str:
    return _n(str(g).replace(" @ ", " at "))


def _overlaps(df: pd.DataFrame) -> set:
    """Keys of flagged plays that bet the same game, market and side as a daily pick (one bet logged twice)."""
    picks = df[df.source == "daily_pick"]
    seen = {(r.date, _norm_game(r.game), r.market, r.toward) for r in picks.itertuples(index=False)}
    return {r.key for r in df[df.source == "locksai_flag"].itertuples(index=False)
            if (r.date, _norm_game(r.game), r.market, r.toward) in seen}


def category_rows(df: pd.DataFrame, today: dt.date, days: int = RECENT_DAYS) -> list[dict]:
    """Every settled row (play or signal) from the last `days` days, labelled with its category.
    Order: daily picks, flagged plays, move signals, opening-line signals; newest date first inside each."""
    s = df[df.result.isin(["W", "L", "P"]) & df.source.isin(list(CATEGORIES))].copy()
    if s.empty:
        return []
    recent_mask = pd.to_datetime(s.date) > pd.Timestamp(today - dt.timedelta(days=days))
    parts = [s[recent_mask]]
    # Keep daily_pick and bet_alert visible in recent_all even if no play settled in the last `days` days
    for keep_src in ("daily_pick", "bet_alert"):
        if not parts[0][parts[0].source == keep_src].shape[0]:
            older = s[s.source == keep_src].sort_values(["date", "settled_at"], ascending=False).head(12)
            if not older.empty:
                parts.append(older)
    s = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
    dup = _overlaps(df)
    s["_o"] = s.source.map(CATEGORY_ORDER)
    s = s.sort_values(["_o", "date", "settled_at"], ascending=[True, False, False])
    out = []
    for r in s.itertuples(index=False):
        key, label = CATEGORIES[r.source]
        row = {"date": r.date[:10], "sport": r.sport.upper(), "game": r.game,
               "pick": f"{r.side_text} ({label})",
               "result": {"W": "Win", "L": "Loss", "P": "Push"}[r.result], "clv": r.clv_text or "",
               "category": key, "units": f"{float(r.units or 0):+.2f}"}
        row["close_line"] = "" if pd.isna(r.close_line) else (f"{float(r.close_line):g}" if r.market == "total" else f"{float(r.close_line):+g}")
        row["close_price"] = "" if pd.isna(r.close_price) else f"{int(round(float(r.close_price))):+d}"
        if r.key in dup:
            row["note"] = "same game and side as a daily pick; counted in both lists"
        out.append(row)
    return out


def clv_market(market) -> str:
    m = str(market or "").strip().lower()
    if m in ("moneyline", "ml", "h2h"):
        return "moneyline"
    if m in ("spread", "puck line", "spreads"):
        return "spread"
    if m in ("total", "totals", "first_half_total"):
        return "total"
    return ""


def clv_breakdown(df: pd.DataFrame) -> dict:
    """Closing line value per bet type. Points and percentages are never averaged together."""
    out = {}
    if df is None or len(df) == 0:
        return out
    markets = df["market"].map(clv_market)
    values = pd.to_numeric(df["clv"], errors="coerce")
    for m in ("spread", "total", "moneyline"):
        v = values[(markets == m) & values.notna()]
        if len(v) == 0:
            continue
        beat, worse = int((v > 0).sum()), int((v < 0).sum())
        out[m] = {"average": round(float(v.mean()), 2), "median": round(float(v.median()), 2),
                  "plays": int(len(v)), "unit": "%" if m == "moneyline" else "points",
                  "beat_close_pct_excluding_ties": round(100 * beat / (beat + worse), 1) if beat + worse else None}
    return out


def clv_display(df: pd.DataFrame) -> str:
    d = clv_breakdown(df)
    labels = {"spread": "spreads", "total": "totals", "moneyline": "moneylines"}
    return "; ".join(
        f"{labels[m]} {v['average']:+.2f}" + ("%" if v["unit"] == "%" else " pts") + f" ({v['plays']})"
        for m, v in d.items())


def clv_ev_pct_summary(df: pd.DataFrame) -> dict:
    """Unified percent CLV (EV % vs no-vig closing line) across spreads, totals, and moneylines."""
    if df is None or len(df) == 0:
        return {"average": None, "median": None, "plays": 0, "by_market": {},
                "note": "Expected value % vs the no-vig close (unchanged -110 is -4.55%, break-even 0.0%)."}
    from .clv import row_clv_ev_pct, normalize_market
    vals, by_m = [], {}
    for r in df.to_dict("records"):
        v = row_clv_ev_pct(r)
        if v is None:
            continue
        vals.append(v)
        m = normalize_market(r.get("market"))
        by_m.setdefault(m, []).append(v)
    import statistics as _st
    return {
        "average": round(sum(vals) / len(vals), 2) if vals else None,
        "median": round(float(_st.median(vals)), 2) if vals else None,
        "plays": len(vals),
        "by_market": {m: {"average": round(sum(xs) / len(xs), 2), "median": round(float(_st.median(xs)), 2), "plays": len(xs)}
                      for m, xs in by_m.items()},
        "unchanged_minus110_baseline_pct": -4.55,
        "note": ("Expected value % at the bet price vs the no-vig closing line. "
                 "An unchanged -110 line scores -4.55% because the sportsbook cut is included; 0% is break-even and +1.5% to +3.0% is the pro target."),
    }


def clv_rate_note(df: pd.DataFrame) -> str:
    if df is None or len(df) == 0:
        return ""
    v = pd.to_numeric(df["clv"], errors="coerce").dropna()
    beat, worse = int((v > 0).sum()), int((v < 0).sum())
    if not beat + worse:
        return "No closing line changed." if len(v) else ""
    return (f"Got a better number than the close on {round(100 * beat / (beat + worse))}% of {beat + worse} plays whose line changed; "
            f"{int(len(v)) - beat - worse} unchanged.")


def summary(today: dt.date) -> dict:
    df = load()
    settled = df[df.result.isin(["W", "L", "P"])]
    plays = settled[settled.source.isin(["daily_pick", "locksai_flag"])]
    last7 = plays[pd.to_datetime(plays.date) > pd.Timestamp(today - dt.timedelta(days=7))]
    by_sport = {s.upper(): _rec(g) for s, g in plays.groupby("sport")}
    by_source = {s: _rec(g) for s, g in settled.groupby("source")}
    by_category = {}
    for src, (key, label) in CATEGORIES.items():
        g = settled[settled.source == src]
        r = _rec(g)
        r["plays"] = int(len(g))
        r["last7"] = _rec(g[pd.to_datetime(g.date) > pd.Timestamp(today - dt.timedelta(days=7))]) if len(g) else _rec(g)
        by_category[key] = r
    clv = plays.clv.dropna()
    recent = []
    for r in settled.sort_values(["date", "settled_at"], ascending=False).head(15).itertuples(index=False):
        recent.append({"date": r.date[:10], "sport": r.sport.upper(), "game": r.game,
                       "pick": f"{r.side_text}" if r.source != "big_move" else f"{r.side_text} (move signal)",
                       "result": {"W": "Win", "L": "Loss", "P": "Push"}[r.result], "clv": r.clv_text or ""})
    return {"record": _rec(plays), "last7": _rec(last7), "by_sport": by_sport, "by_source": by_source,
            "by_category": by_category, "recent_all": category_rows(df, today),
            "overlap_plays": int(len(_overlaps(df) & set(plays.key))),
            "clv_avg": clv_display(plays), "clv_samples": int(len(clv)),
            "clv_breakdown": clv_breakdown(plays), "clv_ev_pct": clv_ev_pct_summary(plays), "clv_rate_note": clv_rate_note(plays),
            "recent": recent, "n_settled_plays": int(len(plays)), "n_settled_signals": int(len(settled) - len(plays)),
            "n_open": int(df.result.isna().sum()), "n_unparsed": int((df.result == "unparsed").sum())}


def model_record(today: dt.date) -> dict:
    """Season and last-7 W-L-P of daily picks + flagged plays (the same plays results.json 'record' counts),
    in the shape model.json wants: {wins, losses, pushes, last7: {wins, losses, pushes}}."""
    s = summary(today)
    pick = lambda r: {k: int(r[k]) for k in ("wins", "losses", "pushes")}
    return {**pick(s["record"]), "last7": pick(s["last7"])}


def live_move_samples() -> list[dict]:
    """Settled monitor signals in the shape movebook.build_playbook expects."""
    from .config import MOVE_THRESHOLDS
    df = load()
    d = df[(df.source == "big_move") & df.result.isin(["W", "L", "P"])]
    out = []
    for r in d.itertuples(index=False):
        tags = json.loads(r.tags or "{}")
        out.append({"sport": r.sport, "market": r.market, "size_ratio": tags.get("size_ratio", 1.0),
                    "tags": tags.get("tags", []), "follow": r.result, "open_side": tags.get("open_result", r.result),
                    "p_close": r.close_p or 0.5})
    return out


def recalibrate(today: dt.date, min_n: int = 100) -> dict:
    """Walk-forward self-check on accumulated outcomes (never in-sample): for each month after the first, choose the
    confidence/threshold rule using only earlier months, then score it on that month. Proposes a change only when the
    out-of-sample months beat the current rule. Returns a dict for results.json lessons and the changelog."""
    df = load()
    plays = df[df.source.isin(["daily_pick", "locksai_flag"]) & df.result.isin(["W", "L", "P"])].copy()
    if len(plays) < min_n:
        return {"status": "insufficient data", "n": int(len(plays)), "need": min_n,
                "text": f"Self-calibration waits for {min_n} settled plays (have {len(plays)}); no thresholds changed."}
    plays["month"] = plays.date.str[:7]
    months = sorted(plays.month.unique())
    oos_cur, oos_new = [], []
    for i in range(1, len(months)):
        train, test = plays[plays.month < months[i]], plays[plays.month == months[i]]
        # candidate rule: only plays with positive CLV history in that sport/market keep full weight
        good = train.groupby(["sport", "market"]).clv.mean()
        keep = test.apply(lambda r: good.get((r.sport, r.market), 0) > 0, axis=1)
        oos_cur.append(test.units.sum())
        oos_new.append(test[keep].units.sum())
    cur, new = sum(oos_cur), sum(oos_new)
    return {"status": "evaluated", "n": int(len(plays)), "oos_units_current": round(cur, 2),
            "oos_units_filtered": round(new, 2), "adopt": new > cur,
            "text": (f"Walk-forward check over {len(months) - 1} months: keeping only sport/market pairs with positive "
                     f"past CLV would have made {new:+.2f}u vs {cur:+.2f}u for all plays; "
                     + ("filter recommended." if new > cur else "no change."))}


def board_game_name(sport: str, game: str, board: list[dict]) -> str | None:
    """Board (games.json / football_week.json) name for a tracked game when the stored 'Away at Home' order is reversed
    or uses another team spelling. None when it already matches or there is no board match."""
    from .market_join import TEAM_ALIASES
    parts = re.split(r"\s+(?:at|@)\s+", str(game).replace(" @ ", " at "), maxsplit=1, flags=re.I)
    if len(parts) != 2:
        return None
    a, h = (TEAM_ALIASES.get(x.strip(), x.strip()) for x in parts)
    sp = str(sport).upper()
    names = {}
    for g in board:
        bp = re.split(r"\s+(?:at|@)\s+", str(g.get("game", "")), maxsplit=1, flags=re.I)
        if len(bp) != 2 or str(g.get("sport", "")).upper() != sp:
            continue
        names[(bp[0].strip().lower(), bp[1].strip().lower())] = g["game"]
    if (a.lower(), h.lower()) in names:
        return None if names[(a.lower(), h.lower())] == game else names[(a.lower(), h.lower())]
    return names.get((h.lower(), a.lower()))


def align_tracked_games_to_board(board: list[dict]) -> int:
    """Rewrite tracked.game to the board's 'Away at Home' order (display only). 'toward' stays in the Action Network
    orientation that settlement uses (settle finds the game by an_id), so grading does not change. Returns rows changed."""
    if not board:
        return 0
    con = connect()
    n = 0
    for key, sport, game in con.execute("SELECT key, sport, game FROM tracked WHERE result IS NULL").fetchall():
        new = board_game_name(sport, game, board)
        if new and new != game:
            con.execute("UPDATE tracked SET game=? WHERE key=?", (new, key))
            n += 1
    con.commit()
    con.close()
    return n
