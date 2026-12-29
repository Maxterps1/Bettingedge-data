#!/usr/bin/env python3
"""Best bets right now, from the live Betting Edge feeds plus the local locksAI model outputs.

  python best_bets.py                          # every not-yet-started game in the feeds, top 10
  python best_bets.py --sport nhl --top 5      # one sport
  python best_bets.py --date 2026-12-08        # games whose tip is on that Pacific date (or 'today' / 'tomorrow')
  python best_bets.py --offline                # read /workspace/bettingedge-data-repo instead of the raw URLs

How it works (all numbers are estimates, not guarantees):
  1. Pull games.json, odds_check.json, model.json, picks.json, moves.json, injuries.json (raw GitHub URLs, local
     repo copy as the fallback) and the newest local model run (reports/<date>/all_markets_<date>.csv).
  2. Drop games that have started, games the live feed does not list, and games where the books are split.
  3. For every side and total: model probability vs the no-vig market probability, blended with the fitted weight
     (edges.py), EV at the best available price, then the same flag rules as edges.py (EV >= 2.5%, points gap, etc.).
     Rows come from the local model run when it has the game; otherwise from the feed's own projection ("feed screen":
     fair probability assumed 50% at the consensus line, opposite-side price assumed -110 when only one side is quoted).
  4. Drop stale lines (the line is no longer quoted by any book) and stale feeds.
  5. Rank by EV, then confidence. Print a plain table with the book, line, price, model vs market and the risks.
Closing lines have beaten locksAI in every sport in the backtests. "Nothing worth betting" is a normal result.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import statistics
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from betting_model.config import REPORTS, SPORTS  # noqa: E402
from betting_model.edges import flag, market_rows  # noqa: E402
from betting_model.market_join import _row_market, _spread_for_home, _teams  # noqa: E402
from betting_model.model import load_params  # noqa: E402
from betting_model import market_rules, pick_gates, sizing  # noqa: E402
from betting_model.odds import no_vig, parse_american  # noqa: E402

PT = ZoneInfo("America/Los_Angeles")
RAW = "https://raw.githubusercontent.com/Maxterps1/Bettingedge-data/main/"
LOCAL_REPO = Path(__import__("os").environ.get("BE_DATA_REPO", "/workspace/bettingedge-data-repo"))
FEEDS = ["games", "odds_check", "model", "picks", "moves", "injuries", "public"]
CONF_RANK = {"medium": 3, "lean": 2, "low": 1}
MAX_FEED_AGE_H = {"games": 6.0, "odds_check": 6.0, "model": 6.0, "moves": 3.0, "injuries": 12.0}
MIN_EV_DEFAULT = 0.025


def weather_notes(offline: bool = False, repo: Path = LOCAL_REPO) -> dict:
    """norm(game) -> 'Weather: ...' note for NFL/NCAAF games, from football_week.json / lookahead.json weather_note
    (written by betting_model/weather.py). Read-only, never raises, never calls The Odds API."""
    out: dict[str, str] = {}
    import re as _re
    for name in ("lookahead", "football_week"):
        doc = None
        try:   # local repo copy first (freshest on the box), raw GitHub copy as the fallback
            doc = json.loads((repo / f"{name}.json").read_text())
        except Exception:
            doc = None
        if doc is None:
            try:
                import requests
                rr = requests.get(f"{RAW}{name}.json", timeout=15, headers={"Cache-Control": "no-cache"})
                if rr.status_code == 200:
                    doc = rr.json()
            except Exception:
                continue
        for g in (doc or {}).get("games", []) or []:
            if not isinstance(g, dict) or str(g.get("sport", "")).upper() not in ("NFL", "NCAAF"):
                continue
            m = _re.search(r"Weather: [^|]+", str(g.get("weather_note") or ""))
            if m:
                key = norm(str(g.get("game", "")).replace(" at ", " @ "))
                out.setdefault(key, m.group(0).strip())
    return out


# ----------------------------------------------------------------------------------------------- loading
def load_feeds(offline: bool = False, repo: Path = LOCAL_REPO, timeout: int = 20) -> tuple[dict, dict]:
    """Returns (docs, where) where where[name] says 'raw' or 'local' or 'missing'."""
    docs, where = {}, {}
    for name in FEEDS:
        doc = None
        if not offline:
            try:
                import requests
                r = requests.get(f"{RAW}{name}.json", timeout=timeout, headers={"Cache-Control": "no-cache"})
                if r.status_code == 200:
                    doc, where[name] = r.json(), "raw"
            except Exception:
                doc = None
        if doc is None:
            p = repo / f"{name}.json"
            if p.exists():
                doc, where[name] = json.loads(p.read_text()), "local"
        if doc is None:
            where[name] = "missing"
            doc = {}
        docs[name] = doc
    return docs, where


def parse_ts(s) -> dt.datetime | None:
    try:
        t = dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return t if t.tzinfo else t.replace(tzinfo=PT)


def norm(game: str) -> str:
    s = str(game).replace(" @ ", " at ").strip().lower()
    return " ".join(s.split())


def load_model_run(now: dt.datetime, reports: Path | None = None, repo: Path | None = None) -> pd.DataFrame:
    """Newest full-model rows for yesterday..tomorrow, shared by the box and GitHub Actions backups."""
    use_shared = reports is None or repo is not None
    reports = REPORTS if reports is None else reports
    shared = {}
    if use_shared:
        from betting_model import top10_shared
        target = Path(repo) if repo is not None else top10_shared.default_repo()
        shared = top10_shared.read(target)
    frames = []
    for off in (-1, 0, 1):
        d = (now.astimezone(PT) + dt.timedelta(days=off)).strftime("%Y-%m-%d")
        f = reports / d / f"all_markets_{d}.csv"
        entry = (shared.get("runs") or {}).get(d)
        local_ts = f.stat().st_mtime if f.exists() else 0
        if entry and (not f.exists() or float(entry.get("generated_at", 0)) > local_ts):
            import io
            df = pd.read_csv(io.StringIO(entry["csv"]))
            df["run_file"] = f"shared model run {d}"
            frames.append(df)
        elif f.exists():
            df = pd.read_csv(f)
            df["run_file"] = str(f)
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ------------------------------------------------------------------------------- feed-based projection rows
def parse_model_margin(text: str, home: str, away: str) -> float | None:
    """games.json 'locksai_margin' is spread notation for a named team ('Indiana Pacers +2.9' = Indiana is a 2.9-point
    underdog). Returns the projected HOME margin (positive = home wins)."""
    t = str(text or "").strip()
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


def feed_rows(sport: str, game: dict, odds: dict, prm: dict) -> tuple[list[dict], str]:
    """Priced sides for one game from games.json (projection) + odds_check.json (per-book quotes)."""
    t = _teams(game["game"])
    if not t:
        return [], "bad game name"
    away, home = t
    mm = parse_model_margin(game.get("locksai_margin"), home, away)
    try:
        mt = float(game.get("locksai_total"))
    except (TypeError, ValueError):
        mt = None
    if mm is None or mt is None:
        return [], "no locksAI projection in games.json"
    sh, tot, _ = _row_market(odds, home, away)
    if sh is None and tot is None:
        return [], "no consensus line in odds_check"
    best = {}   # key -> (price, book)

    def keep(key, price, book):
        p = parse_american(price)
        if p is not None and (key not in best or p > best[key][0]):
            best[key] = (p, book)

    ml_probs = []
    for l in odds.get("lines", []):
        v = _spread_for_home(l.get("spread", ""), home, away)
        if sh is not None and v is not None and abs(v - sh) < 1e-9:
            team = str(l.get("spread", "")).rsplit(" ", 1)[0].strip()
            keep("sp_home" if team == home else "sp_away", l.get("spread_odds"), l.get("book"))
            if l.get("spread_other_odds") not in (None, "") and team in (home, away):   # other side (Odds API rows)
                keep("sp_away" if team == home else "sp_home", l.get("spread_other_odds"), l.get("book"))
        try:
            if tot is not None and abs(float(l.get("total")) - tot) < 1e-9:
                keep("over", l.get("over_odds"), l.get("book"))
        except (TypeError, ValueError):
            pass
        h, a = parse_american(l.get("moneyline_home")), parse_american(l.get("moneyline_away"))
        keep("ml_home", l.get("moneyline_home"), l.get("book"))
        keep("ml_away", l.get("moneyline_away"), l.get("book"))
        if h is not None and a is not None:
            ml_probs.append(no_vig(h, a)[0])
    assumed = []

    def price(key, label):
        if key in best:
            return best[key][0], best[key][1]
        assumed.append(label)
        return -110.0, "assumed -110"

    row = {"game_id": game["game"], "date": str(game.get("tip_time", ""))[:10], "start_utc": game.get("tip_time"),
           "away_name": away, "home_name": home, "market_source": "odds_check consensus",
           "proj_margin": mm, "proj_total": mt, "spread_home": sh if sh is not None else float("nan"),
           "total": tot if tot is not None else float("nan"),
           "p_spread_home_mkt": 0.5 if sh is not None else float("nan"),
           "p_over_mkt": 0.5 if tot is not None else float("nan"),
           "p_ml_home_mkt": statistics.median(ml_probs) if ml_probs else float("nan")}
    if sh is not None:
        row["best_spread_home_odds"], row["best_spread_home_book"] = price("sp_home", "spread side")
        row["best_spread_away_odds"], row["best_spread_away_book"] = price("sp_away", "spread side")
        row["spread_odds_home"], row["spread_odds_away"] = row["best_spread_home_odds"], row["best_spread_away_odds"]
    if tot is not None:
        row["best_over_odds"], row["best_over_book"] = price("over", "total over")
        for l in odds.get("lines", []):   # under prices when a book lists them (Odds API rows carry under_odds)
            try:
                if tot is not None and abs(float(l.get("total")) - tot) < 1e-9 and l.get("under_odds") not in (None, ""):
                    keep("under", l.get("under_odds"), l.get("book"))
            except (TypeError, ValueError):
                pass
        if "under" in best:
            row["best_under_odds"], row["best_under_book"] = best["under"]
        else:
            row["best_under_odds"], row["best_under_book"] = -110.0, "assumed -110"
            if "over" in best:
                assumed.append("total under")
        row["over_odds"], row["under_odds"] = row["best_over_odds"], row["best_under_odds"]
    if ml_probs:
        row["best_ml_home_odds"], row["best_ml_home_book"] = price("ml_home", "moneyline")
        row["best_ml_away_odds"], row["best_ml_away_book"] = price("ml_away", "moneyline")
        row["ml_home"], row["ml_away"] = row["best_ml_home_odds"], row["best_ml_away_odds"]
    if sport == "nhl":
        row["lam_home"], row["lam_away"] = (mt + mm) / 2, (mt - mm) / 2
    g = pd.Series(row)
    rows = market_rows(sport, g, prm)
    for r in rows:
        note = "feed screen: fair probability assumed 50% at the consensus line (moneyline uses the books' no-vig price)"
        if str(r.get("book", "")).startswith("assumed"):
            note += "; price assumed -110 because the books' price for this side is not in odds_check"
        r["warnings"] = note
        r["row_source"] = "feed screen"
    return rows, ""


# ------------------------------------------------------------------------------------------ line checks
def current_quote(odds: dict, r: dict) -> tuple[bool, float | None, str | None]:
    """(line still quoted?, best current price for this side if the feed shows one, book)."""
    t = _teams(r["matchup"].replace(" @ ", " at "))
    if not t or not odds:
        return False, None, None
    away, home = t
    best, book, quoted = None, None, False
    for l in odds.get("lines", []):
        if r["market"] in ("spread", "puck line"):
            txt = str(l.get("spread", ""))
            v = _spread_for_home(txt, home, away)
            if v is None:
                continue
            team = txt.rsplit(" ", 1)[0].strip()
            side_line = v if r["side"] == home else -v
            if abs(side_line - float(r["line_value"])) > 1e-9:
                continue
            quoted = True
            if team == r["side"]:
                p = parse_american(l.get("spread_odds"))
            elif l.get("spread_other_odds") not in (None, "") and r["side"] in (home, away):
                p = parse_american(l.get("spread_other_odds"))   # the other side's price (Odds API rows carry both)
            else:
                p = None
            if p is not None and (best is None or p > best):
                best, book = p, l.get("book")
        elif r["market"] == "total":
            try:
                if abs(float(l.get("total")) - float(r["line_value"])) > 1e-9:
                    continue
            except (TypeError, ValueError):
                continue
            quoted = True
            if r["side"] == "Over":
                p = parse_american(l.get("over_odds"))
            elif r["side"] == "Under" and l.get("under_odds") not in (None, ""):
                p = parse_american(l.get("under_odds"))
            else:
                p = None
            if p is not None and (best is None or p > best):
                best, book = p, l.get("book")
        else:  # moneyline
            p = parse_american(l.get("moneyline_home" if r["side"] == home else "moneyline_away"))
            if p is not None:
                quoted = True
                if best is None or p > best:
                    best, book = p, l.get("book")
    return quoted, best, book


# -------------------------------------------------------------------------------------------------- core
def build_candidates(docs: dict, model_run: pd.DataFrame, now: dt.datetime, sport: str | None = None,
                     date: str | None = None, min_ev: float = MIN_EV_DEFAULT, *,
                     record: bool = True, include_staking: bool = True,
                     repo: Path | None = None) -> tuple[list[dict], list[dict], list[str]]:
    """Returns (ranked candidates, exclusions, header warnings). Pure function of its inputs."""
    from betting_model.odds import expected_value
    warns: list[str] = []
    games = (docs.get("games") or {}).get("games", [])
    odds_doc = docs.get("odds_check") or {}
    try:   # 2026-12-22: saved Odds API rows (history/sharp_lines.sqlite odds_api; no API call): Pinnacle reference where
        # odds_check has none, missing US books / away-spread / under prices for shopping. In memory only.
        from betting_model import odds_api_lines
        odds_doc, _oa_stats = odds_api_lines.enrich_copy(odds_doc, now=now)
    except Exception:
        pass
    odds_by = {norm(g["game"]): g for g in odds_doc.get("games", [])}
    inj_by = {norm(g["game"]): g for g in (docs.get("injuries") or {}).get("games", [])}
    wx_by = weather_notes(offline=True, repo=Path(repo)) if repo is not None else weather_notes()
    pub_by = {norm(g["game"]): g for g in (docs.get("public") or {}).get("games", []) if isinstance(g, dict) and g.get("game")}
    mv_by: dict[str, list] = {}
    for m in (docs.get("moves") or {}).get("moves", []):
        mv_by.setdefault(norm(m["game"]), []).append(m)
    flagged_feed = {norm(f["game"]) for f in (docs.get("model") or {}).get("flags", []) if "flagged play" in f.get("note", "")
                    and "not a flagged" not in f.get("note", "")}
    for name, lim in MAX_FEED_AGE_H.items():
        ts = parse_ts((docs.get(name) or {}).get("updated_at"))
        if ts is None:
            warns.append(f"{name}.json: no updated_at, treat as stale")
        elif (now - ts).total_seconds() / 3600 > lim:
            warns.append(f"{name}.json is {(now - ts).total_seconds() / 3600:.1f} h old (limit {lim:g} h); lines may have moved")
    picks_ts = parse_ts((docs.get("picks") or {}).get("updated_at"))
    if picks_ts is not None and picks_ts.astimezone(PT).date() != now.astimezone(PT).date():
        warns.append(f"picks.json is from {(docs['picks'].get('date') or picks_ts.astimezone(PT).date())}, not today: ignore it")

    inj_age_h = pick_gates.injuries_age_hours(docs, now)
    exclusions: list[dict] = []
    cands: list[dict] = []
    in_run = set()
    run_games: dict[str, pd.DataFrame] = {}
    if not model_run.empty:
        model_run = model_run.copy()
        model_run["_k"] = model_run["matchup"].map(norm)
        run_games = {k: v for k, v in model_run.groupby("_k")}
    model_ts = parse_ts((docs.get("model") or {}).get("updated_at"))
    run_ok = model_ts is not None and (now - model_ts).total_seconds() / 3600 <= MAX_FEED_AGE_H["model"]

    for g in games:
        sp = str(g.get("sport", "")).lower()
        if sport and sp != sport.lower():
            continue
        if sp not in SPORTS:
            continue
        tip = parse_ts(g.get("tip_time"))
        label = g["game"]
        if tip is None:
            exclusions.append({"game": label, "why": "no tip time"})
            continue
        if tip <= now:
            continue   # started: not listed, to keep the exclusion list short
        if date and tip.astimezone(PT).strftime("%Y-%m-%d") != date:
            continue
        k = norm(label)
        odds = odds_by.get(k)
        if odds is None or str(odds.get("books_quoted", "0")) in ("0", ""):
            exclusions.append({"game": label, "why": "no live book lines in odds_check (or the game name differs between feeds)"})
            continue
        if odds.get("status") == "books split":
            from betting_model.source_merge import books_split_blocks_market
            if all(books_split_blocks_market(odds, mk, sp) for mk in ("spread", "total", "moneyline")):
                exclusions.append({"game": label, "why": "books are split on the line (odds_check status)"})
                continue
        prm = load_params(sp)
        rows = []
        if run_ok and k in run_games:
            df = run_games[k]
            rows = [dict(r, row_source="model run") for r in df.to_dict("records")]
            in_run.add(k)
        else:
            rows, why = feed_rows(sp, g, odds, prm)
            if not rows:
                exclusions.append({"game": label, "why": why})
                continue
        df = pd.DataFrame(rows)
        if "warnings" not in df:
            df["warnings"] = ""
        df["warnings"] = df["warnings"].fillna("")
        if rows and rows[0].get("row_source") == "model run":
            df = df.drop(columns=[c for c in ("flagged", "confidence") if c in df.columns])
        df = flag(df, sp)
        for r in df.to_dict("records"):
            if not r.get("flagged") or r["ev_best"] < min_ev:
                continue
            r["matchup"] = str(r["matchup"]).replace(" @ ", " at ")
            if odds.get("status") == "books split":
                from betting_model.source_merge import books_split_blocks_market
                if books_split_blocks_market(odds, str(r["market"]), sp):
                    exclusions.append({"game": label, "why": f"{r['market']}: books are split on the line (odds_check status)"})
                    continue
            if r["row_source"] == "model run" and r["market"] in ("spread", "total") and \
                    f"books split on {r['market']}" in str(r.get("warnings", "")):
                exclusions.append({"game": label, "why": f"{r['market']}: books split (model run warning)"})
                continue
            quoted, cur_price, cur_book = current_quote(odds, r)
            if not quoted:
                exclusions.append({"game": label, "why": f"{r['side']} {r['line']}: line no longer quoted by any book (stale)"})
                continue
            if cur_price is not None and cur_price > r["price"]:
                r["price"], r["book"] = cur_price, cur_book
                p_push = float(r.get("p_push") or 0.0)
                r["ev_best"] = round(expected_value(r["p_blended"], cur_price, p_push), 4)
                if r["ev_best"] < min_ev:
                    continue
            if r["ev_best"] > SPORTS[sp].extra.get("max_ev", 0.15):
                exclusions.append({"game": label, "why": "claimed EV above 15%, treated as bad data"})
                continue
            risks = []
            if r.get("warnings"):
                risks.append(str(r["warnings"]))
            if sp in ("nfl", "ncaaf") and r.get("market") == "total":   # 2026-12-22 outdoor weather totals trial note
                wn = wx_by.get(k)
                if wn and wn not in str(r.get("warnings", "")):
                    risks.append(wn)
            inj = inj_by.get(k)
            if not inj:
                risks.append("no injury data in injuries.json for this game: check the injury report")
            if inj:
                bad = [f"{n['player']} ({n['team']}, {n['status']})" for n in inj.get("notes", [])
                       if str(n.get("status", "")).upper() in ("OUT", "GTD", "DOUBTFUL", "QUESTIONABLE", "DAY-TO-DAY")][:3]
                if bad:
                    risks.append("injuries: " + "; ".join(bad))
            if sp == "nhl":
                risks.append("goalie: check the confirmed starter before betting")
            if k in mv_by:
                risks.append("line moved: " + "; ".join(f"{m['market']} {m['from']} to {m['to']}" for m in mv_by[k][:2]))
            r["tip"] = tip
            r["sport_up"] = sp.upper()
            r["gates"] = pick_gates.candidate_gates(r, odds, inj, now, inj_age_h)     # shared cross-check gates (pick_gates.py)
            r["gates_ok"] = pick_gates.all_pass(r["gates"])
            for gname, gwhy in pick_gates.failed(r["gates"]) + pick_gates.warned(r["gates"]):
                risks.append(f"gate {gname}: {gwhy}")
            r["mkt_flags"] = market_rules.live_flags(r, mv_by.get(k, []), pub_by.get(k))     # market-behavior trial rules
            if r["mkt_flags"]:
                risks.append("market rules: " + market_rules.flag_text(r["mkt_flags"]))
            r["risks"] = " | ".join(risks) or "none listed"
            r["in_model_json"] = k in flagged_feed
            cands.append(r)
    cands.sort(key=lambda r: (-r["ev_best"], -CONF_RANK.get(str(r.get("confidence")), 0)))   # control ranking
    try:   # 2026-12-15 trial signals + trial ranking (betting_model/pick_signals.py); control rank kept as rank_control
        from betting_model import pick_signals
        cands = pick_signals.apply(cands, odds_by, norm, now) if record else pick_signals.apply(cands, odds_by, norm, now, record=False)
    except Exception as e:
        warns.append(f"trial pick signals skipped: {e!r}"[:160])
    # 2026-12-21 sport & market-aware trial gates (control gates kept in r["gates"] / r["gates_ok"])
    for r in cands:
        k = norm(r.get("matchup", ""))
        r["gates_trial"] = pick_gates.candidate_gates_trial(
            r, odds_by.get(k), inj_by.get(k), now, inj_age_h, ev_vs_pinnacle=r.get("ev_vs_pinnacle")
        )
        r["gates_trial_ok"] = pick_gates.all_pass(r["gates_trial"])
        if r["gates_trial_ok"] != r.get("gates_ok"):
            sigs = [s for s in str(r.get("trial_signals") or "").split(",") if s]
            if "sport_market_gates" not in sigs:
                sigs.append("sport_market_gates")
                r["trial_signals"] = ",".join(sigs)
            sm_why = (r["gates_trial"].get("sport_market") or {}).get("why", "")
            note = (f"Sport/market trial gates: PASS ({sm_why})" if r["gates_trial_ok"]
                    else f"Sport/market trial gates: FAIL ({pick_gates.short_fail(r['gates_trial'])})")
            r["signal_notes"] = " | ".join(x for x in (r.get("signal_notes"), note) if x)
    if include_staking:
        add_staking(cands)
    try:
        from betting_model import trials as _tr
        from ci import early_picks as _ep
        _smg_live = _tr.is_live("sport_market_gates")
        _ml_live = _tr.is_live("daily_card_moneylines")
        for r in cands:
            _odds = odds_by.get(norm(r.get("matchup", "")))
            _why = _ep.house_rule_reason(r, _odds, now)
            _use_trial = _smg_live or (_ml_live and r.get("market") == "moneyline")
            _active_gates = (r.get("gates_trial") or r.get("gates")) if _use_trial else r.get("gates")
            _active_ok = r.get("gates_trial_ok", r.get("gates_ok")) if _use_trial else r.get("gates_ok")
            if _why:
                r["daily_card_ok"] = False
                r["daily_card_why"] = _why
            elif _active_gates and not _active_ok:
                r["daily_card_ok"] = False
                r["daily_card_why"] = pick_gates.short_fail(_active_gates)
            else:
                r["daily_card_ok"] = True
                r["daily_card_why"] = ""
            r["daily_card_control_ok"] = bool(r.get("market") != "moneyline" and not _why and r.get("gates_ok"))
    except Exception as e:
        warns.append(f"daily_card_ok check failed: {type(e).__name__}: {e}"[:160])
        for r in cands:
            r.setdefault("daily_card_ok", False)
            r.setdefault("daily_card_why", "daily card check error")
            r.setdefault("daily_card_control_ok", False)
    return cands, exclusions, warns


def add_staking(cands: list[dict]) -> None:
    """2026-12-22 Part 3: conservative quarter-Kelly units on every candidate (recommended only for PASS plays).
    Additive keys: recommended_units, staking_tier, staking_note. Never raises."""
    try:
        from betting_model import staking
        sc = staking.clv_scorecard()
    except Exception:
        return
    for r in cands:
        try:
            sport = str(r.get("sport") or r.get("sport_up") or "").lower()
            passed = bool(r.get("gates_trial_ok", r.get("gates_ok"))) if (r.get("gates_trial") or r.get("gates")) else False
            k = staking.kelly_units(r.get("p_blended"), r.get("price"), confidence=r.get("confidence"),
                                    risk_flag=staking.risk_flagged(r),
                                    sample_verified=staking.sport_sample_verified(sport, sc), qualifying=passed)
            r["recommended_units"] = k["units"]
            r["staking_tier"] = k["tier"]
            r["staking_note"] = k["note"]
        except Exception:
            continue


def clv_summary_lines() -> list[str]:
    try:
        from betting_model import staking
        return ["", staking.summary_text(staking.clv_scorecard())]
    except Exception:
        return []


# ------------------------------------------------------------------------------------------------ output
def fmt_price(p) -> str:
    p = float(p)
    return f"{p:+.0f}"


def gates_label(r: dict) -> str:
    g = r.get("gates")
    if not g:
        return ""
    bad = [k for k, _ in pick_gates.failed(g)]
    base = "PASS" if not bad else "FAIL " + ",".join(bad)
    gt = r.get("gates_trial")
    if gt and r.get("gates_trial_ok") != r.get("gates_ok"):
        tbad = [k for k, _ in pick_gates.failed(gt)]
        base += " -> trial " + ("PASS" if not tbad else "FAIL " + ",".join(tbad))
    return base


def render(cands: list[dict], exclusions: list[dict], warns: list[str], top: int, now: dt.datetime,
           where: dict | None = None, docs: dict | None = None) -> str:
    out = [f"locksAI best bets as of {now.astimezone(PT).strftime('%b %d, %Y %I:%M %p PT')} (estimates, not guarantees)"]
    if where:
        out.append("feeds: " + ", ".join(f"{k}={v}" for k, v in where.items()))
    if docs:
        ages = []
        for n in ("games", "odds_check", "model", "moves", "injuries"):
            ts = parse_ts((docs.get(n) or {}).get("updated_at"))
            if ts:
                ages.append(f"{n} {ts.astimezone(PT).strftime('%b %d %I:%M %p')} PT")
        out.append("updated_at: " + "; ".join(ages))
    for w in warns:
        out.append(f"WARNING: {w}")
    out.append("")
    if not cands:
        out.append("Nothing worth betting right now: no unstarted game passes the flag rules with a quoted line.")
        out.append("That is a normal result; in backtests the closing market beat locksAI in every sport.")
    else:
        hdr = ["#", "Sport", "Tip PT", "Game", "Bet", "Price", "Book", "Model", "Market", "Blend", "EV", "Units", "Conf", "Source", "Gates", "Kelly"]
        rows = [hdr]
        for i, r in enumerate(cands[:top], 1):
            bet = f"{r['side']} {r['line']}" if r["market"] != "moneyline" else f"{r['side']} ML"
            rows.append([str(i), r["sport_up"], r["tip"].astimezone(PT).strftime("%a %I:%M %p"), r["matchup"], bet,
                         fmt_price(r["price"]), str(r["book"]), f"{100 * r['p_model_raw']:.1f}%",
                         f"{100 * r['p_market_fair']:.1f}%", f"{100 * r['p_blended']:.1f}%", f"{100 * r['ev_best']:+.1f}%",
                         sizing.units_text(market_rules.adjust_units(sizing.units_for(r["ev_best"], r["price"]), r.get("mkt_flags"))) or "-",
                         str(r.get("confidence", "")), r["row_source"], gates_label(r),
                         (f"{r['recommended_units']:.2f}" if "recommended_units" in r else "-")])
        w = [max(len(row[c]) for row in rows) for c in range(len(hdr))]
        for j, row in enumerate(rows):
            out.append("  ".join(cell.ljust(w[c]) for c, cell in enumerate(row)).rstrip())
            if j == 0:
                out.append("  ".join("-" * w[c] for c in range(len(hdr))))
        out.append("")
        out.append("Model = raw locksAI probability; Market = no-vig market probability; Blend = model shrunk toward market "
                   "(the number EV uses).")
        out.append("")
        for i, r in enumerate(cands[:top], 1):
            out.append(f"{i}. Risks: {r['risks']}" + ("  [also flagged in model.json]" if r["in_model_json"] else ""))
            if r.get("gates"):
                out.append(f"   Gates: {pick_gates.summary(r['gates'])}")
            if r.get("trial_signals") or r.get("signal_notes"):
                out.append(f"   Trial signals (rank {r.get('rank_trial')}, old rank {r.get('rank_control')}): "
                           f"{r.get('trial_signals') or 'none'}" + (f" | {r['signal_notes']}" if r.get("signal_notes") else "")
                           + (f" | bet timing: {r['bet_timing']}" if r.get("bet_timing") else ""))
            if r.get("trial_features"):
                out.append(f"   Model: {r.get('model_version', '')} [{r['trial_features']}], old-model home margin "
                           f"{r.get('model_margin_home_control')}")
            if r.get("staking_note"):
                out.append(f"   Stake: {r['staking_note']} [{r.get('staking_tier', '')}]"
                           + ("" if r.get("recommended_units") else " (not a PASS play: no stake recommended)"))
        if len(cands) > top:
            out.append(f"({len(cands) - top} more passed the rules; use --top to see them)")
    if exclusions:
        out.append("")
        out.append(f"Excluded ({len(exclusions)}):")
        seen = set()
        for e in exclusions:
            key = (e["game"], e["why"])
            if key in seen:
                continue
            seen.add(key)
            out.append(f"  - {e['game']}: {e['why']}")
            if len(seen) >= 12:
                out.append("  - ... more not shown")
                break
    out.append("")
    out.append("Gates (pick_gates.py) decide what the unattended backup may publish: PASS = cleared agreement, books, other models, "
               "injury, goalie and price checks; the table still shows every flagged play so you can see why one was skipped.")
    out.extend(clv_summary_lines())
    out.append("Confidence is the edge-finder label (lean/medium/low), not a win chance. Check lines, injuries and goalies "
               "again before acting; nothing here places a bet.")
    return "\n".join(out)


def resolve_date(s: str | None, now: dt.datetime) -> str | None:
    if not s or s == "all":
        return None
    today = now.astimezone(PT).date()
    if s == "today":
        return today.isoformat()
    if s == "tomorrow":
        return (today + dt.timedelta(days=1)).isoformat()
    return dt.date.fromisoformat(s).isoformat()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sport", help="nba, nhl, ncaab, nfl or ncaaf")
    ap.add_argument("--date", help="Pacific date YYYY-MM-DD, today, tomorrow or all (default all)")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--min-ev", type=float, default=MIN_EV_DEFAULT)
    ap.add_argument("--offline", action="store_true", help="read the local data repo, not the raw URLs")
    ap.add_argument("--json", action="store_true", help="print the ranked rows (with gates and quarter-Kelly staking) as JSON")
    args = ap.parse_args(argv)
    now = dt.datetime.now(dt.timezone.utc)
    docs, where = load_feeds(args.offline)
    run = load_model_run(now)
    cands, excl, warns = build_candidates(docs, run, now, args.sport, resolve_date(args.date, now), args.min_ev)
    if any(v == "missing" for v in where.values()):
        warns.append("missing feeds: " + ", ".join(k for k, v in where.items() if v == "missing"))
    if args.json:
        rows = []
        for r in cands[:args.top]:
            d = {k: v for k, v in r.items() if isinstance(v, (str, int, float, bool, type(None), list, dict))}
            d["tip"] = r["tip"].isoformat() if r.get("tip") else None
            d["gates_label"] = gates_label(r)
            rows.append(d)
        try:
            from betting_model import staking
            sc = staking.clv_scorecard()
        except Exception:
            sc = None
        try:
            from betting_model import trials as _tr
            _ml_live = _tr.is_live("daily_card_moneylines")
        except Exception:
            _ml_live = False
        print(json.dumps({"as_of": now.isoformat(), "daily_card_moneylines_live": _ml_live, "rows": rows, "clv_scorecard": sc}, indent=1, default=str))
        return 0
    print(render(cands, excl, warns, args.top, now, where, docs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
