#!/usr/bin/env python3
"""Sharp / offshore reference lines (added 2026-12-15): adds "reference_lines" to each odds_check.json game from free,
public, no-login JSON endpoints:
  * Pinnacle (the sharp market reference): guest.api.arcadia.pinnacle.com matchups + straight markets (full game, main lines)
  * Bovada: www.bovada.lv public event coupons
Both are offshore books, so they are REFERENCE ONLY: never used as the best price for a pick (US legal books from Action
Network stay the line-shopping set) and never change a pick. Pinnacle's no-vig home win chance is added as
"pinnacle_no_vig_home" for comparison with locksAI.
  python ci/reference_lines.py [--repo DATA_REPO]    (fail-soft: a source outage leaves the feed as it was)
"""
from __future__ import annotations

import argparse
import datetime as dt
import difflib
import json
import os
import re
import sys
from pathlib import Path

import requests

UA = {"User-Agent": "Mozilla/5.0 (locksAI data; contact via github Maxterps1)", "Accept": "application/json"}
PIN = "https://guest.api.arcadia.pinnacle.com/0.1/leagues/{lg}/{what}"
PIN_LEAGUES = {"NBA": 487, "NHL": 1456, "NCAAB": 493, "NFL": 889, "NCAAF": 880}
BOV = "https://www.bovada.lv/services/sports/event/coupon/events/A/description/{path}?marketFilterId=def&lang=en"
BOV_PATHS = {"NBA": "basketball/nba", "NHL": "hockey/nhl", "NCAAB": "basketball/college-basketball",
             "NFL": "football/nfl", "NCAAF": "football/college-football"}
KEYS = ["book", "via", "spread", "spread_odds", "total", "over_odds", "under_odds", "moneyline_home", "moneyline_away"]


def _n(s: str) -> str:
    s = re.sub(r"\(.*?\)", "", str(s).lower()).replace("&", "and").replace("st.", "state").replace("univ.", "")
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s).split())


def same(a: str, b: str) -> bool:
    a, b = _n(a), _n(b)
    if not a or not b:
        return False
    if a == b or a.startswith(b + " ") or b.startswith(a + " "):
        return True
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.86


def _am(p) -> str:
    try:
        p = int(round(float(str(p).replace("+", ""))))
    except (TypeError, ValueError):
        return ""
    return f"{p:+d}"


def _num(v) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return ""
    return f"{f:g}" if f != int(f) else f"{int(f)}"


def _dec(p: str):
    try:
        p = float(p)
    except ValueError:
        return None
    return 1 + p / 100 if p > 0 else 1 + 100 / abs(p)


def pinnacle(sport: str, get=requests.get) -> list[dict]:
    lg = PIN_LEAGUES[sport]
    mus = get(PIN.format(lg=lg, what="matchups"), headers=UA, timeout=20).json()
    mks = get(PIN.format(lg=lg, what="markets/straight"), headers=UA, timeout=20).json()
    out = []
    for m in mus:
        if m.get("type") != "matchup" or m.get("parentId") or m.get("isLive"):
            continue
        teams = {p.get("alignment"): p.get("name") for p in m.get("participants", [])}
        if not teams.get("home") or not teams.get("away"):
            continue
        row = {"home": teams["home"], "away": teams["away"], "start": m.get("startTime", ""), "book": "Pinnacle",
               "via": "Pinnacle public odds (reference, offshore)"}
        for k in mks:
            if k.get("matchupId") != m["id"] or k.get("period") != 0 or k.get("isAlternate") or k.get("status") != "open":
                continue
            pr = {p.get("designation"): p for p in k.get("prices", [])}
            if k.get("type") == "spread" and "home" in pr and "away" in pr:
                row["spread"] = f"{teams['home']} {float(pr['home']['points']):+g}"
                row["spread_odds"], row["spread_other_odds"] = _am(pr["home"]["price"]), _am(pr["away"]["price"])
            elif k.get("type") == "total" and "over" in pr and "under" in pr:
                row["total"] = _num(pr["over"].get("points"))
                row["over_odds"], row["under_odds"] = _am(pr["over"]["price"]), _am(pr["under"]["price"])
            elif k.get("type") == "moneyline" and "home" in pr and "away" in pr:
                row["moneyline_home"], row["moneyline_away"] = _am(pr["home"]["price"]), _am(pr["away"]["price"])
        out.append(row)
    return out


def bovada(sport: str, get=requests.get) -> list[dict]:
    js = get(BOV.format(path=BOV_PATHS[sport]), headers=UA, timeout=20).json()
    out = []
    for grp in js if isinstance(js, list) else []:
        for ev in grp.get("events", []):
            if ev.get("live"):
                continue
            comp = {c.get("home"): c.get("name") for c in ev.get("competitors", [])}
            home, away = comp.get(True), comp.get(False)
            if not home or not away:
                a, _, h = str(ev.get("description", "")).partition(" @ ")
                home, away = h, a
            row = {"home": home, "away": away, "start": ev.get("startTime"), "book": "Bovada",
                   "via": "Bovada public odds (reference, offshore)"}
            for dg in ev.get("displayGroups", []):
                for mk in dg.get("markets", []):
                    if str((mk.get("period") or {}).get("description", "")) not in ("Game", "Match", "Regulation Time"):
                        continue
                    if (mk.get("period") or {}).get("description") == "Regulation Time":
                        continue
                    o = {x.get("type"): x.get("price", {}) for x in mk.get("outcomes", [])}
                    d = str(mk.get("description", ""))
                    if d in ("Point Spread", "Puck Line", "Spread") and "H" in o and "A" in o and "spread" not in row:
                        row["spread"] = f"{home} {float(o['H'].get('handicap')):+g}"
                        row["spread_odds"], row["spread_other_odds"] = _am(o["H"].get("american")), _am(o["A"].get("american"))
                    elif d == "Total" and "O" in o and "U" in o and "total" not in row:
                        row["total"] = _num(o["O"].get("handicap"))
                        row["over_odds"], row["under_odds"] = _am(o["O"].get("american")), _am(o["U"].get("american"))
                    elif d == "Moneyline" and "H" in o and "A" in o and "moneyline_home" not in row:
                        row["moneyline_home"], row["moneyline_away"] = _am(o["H"].get("american")), _am(o["A"].get("american"))
            out.append(row)
    return out


def attach(doc: dict, by_sport: dict[str, list[dict]]) -> int:
    n = 0
    for g in doc.get("games", []):
        away, _, home = str(g.get("game", "")).replace(" @ ", " at ").partition(" at ")
        refs = []
        for r in by_sport.get(str(g.get("sport", "")).upper(), []):
            if same(r["home"], home) and same(r["away"], away):
                line = {k: r.get(k, "") for k in KEYS}
                line["spread_other_odds"] = r.get("spread_other_odds", "")
                refs.append(line)
        g["reference_lines"] = refs
        pin = next((r for r in refs if r["book"] == "Pinnacle" and r.get("moneyline_home") and r.get("moneyline_away")), None)
        g["pinnacle_no_vig_home"] = ""
        if pin:
            dh, da = _dec(pin["moneyline_home"]), _dec(pin["moneyline_away"])
            if dh and da:
                g["pinnacle_no_vig_home"] = f"{100 * (1 / dh) / (1 / dh + 1 / da):.0f}%"
        n += bool(refs)
    return n


def _enrich_odds_api(doc: dict) -> None:
    """2026-12-22: fill missing Pinnacle reference lines and US book quotes from the saved Odds API rows in
    history/sharp_lines.sqlite (table odds_api). Reads the database only; never calls The Odds API."""
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from betting_model import odds_api_lines
        st = odds_api_lines.enrich_odds_doc(doc)
        print("odds_api enrichment:", {k: v for k, v in st.items() if k != "snapshots"})
    except Exception as e:
        print(f"odds_api enrichment skipped ({type(e).__name__})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get("BE_DATA_REPO", "/workspace/bettingedge-data-repo"))
    a = ap.parse_args()
    path = Path(a.repo) / "odds_check.json"
    try:
        doc = json.loads(path.read_text())
    except Exception as e:
        print("reference_lines: no odds_check.json:", e)
        return 0
    sports = sorted({str(g.get("sport", "")).upper() for g in doc.get("games", [])} & set(PIN_LEAGUES))
    by: dict[str, list[dict]] = {}
    status = []
    for sp in sports:
        for name, fn in (("Pinnacle", pinnacle), ("Bovada", bovada)):
            try:
                rows = fn(sp)
                by.setdefault(sp, []).extend(rows)
                status.append(f"{name} {sp} {len(rows)}")
            except Exception as e:
                status.append(f"{name} {sp} failed ({type(e).__name__})")
    if not any(by.values()):
        print("reference_lines: every source failed, odds_check.json left as is:", "; ".join(status))
        _enrich_odds_api(doc)
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from betting_model.source_merge import reconcile_published_odds
        reconcile_published_odds(doc)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
        tmp.replace(path)
        return 0
    n = attach(doc, by)
    try:   # 2026-12-29: log the free public Pinnacle/Bovada snapshot BEFORE Odds API enrichment, so table ref keeps
        # only free-feed quotes (the backup source) and Odds API rows stay identifiable by their odds_api timestamp.
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from betting_model.book_intel import log_reference
        log_reference(doc)
    except Exception as e:
        print("reference_lines: sharp line log skipped:", repr(e)[:120])
    _enrich_odds_api(doc)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from betting_model.source_merge import reconcile_published_odds
    reconcile_published_odds(doc)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    print(f"reference_lines: {n} of {len(doc.get('games', []))} games matched; " + "; ".join(status))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
