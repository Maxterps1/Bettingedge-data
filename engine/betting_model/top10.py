"""Website Top 10 from the same full model, trial ranking and gates as best_bets.py.

Adds an optional top-level "top10" object to games.json. Existing per-game fields stay unchanged for older site
versions (including the backup site). Reads saved data only; never calls The Odds API.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import sys
from pathlib import Path

import pandas as pd

from . import top10_shared
from .config import ROOT, SPORTS
from .feed import plain

PT = top10_shared.PT

GATE_NAMES = {
    "started": "game start", "books": "sportsbook agreement", "agreement": "model and market agreement",
    "other_models": "other models", "injury": "injuries", "goalie": "starting goalies",
    "price": "price", "learned": "past results", "sport_market": "sport and market rules",
}


def num(v):
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def txt(v) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return ""
    return str(v).strip()


def clean(v, limit: int = 320) -> str:
    from .health import no_file_names
    s = txt(v)
    replacements = {
        "odds_check": "sportsbook lines", "injuries.json": "injury report",
        "model run: ": "", "feed screen: ": "", "no-vig": "fair",
    }
    s = s.replace(" (odds_check status)", "").replace("odds_check", "sportsbook lines")
    s = no_file_names(s)
    for a, b in replacements.items():
        s = s.replace(a, b)
    s = s.replace(">=", " at least ").replace("<=", " at most ").replace("<", " under ").replace(">", " over ")
    s = s.replace("->", " to ")
    s = re.sub(r"_+", " ", s)
    s = plain(s)
    if len(s) > limit:
        s = s[:limit].rsplit(" ", 1)[0].rstrip(" ,;:") + "."
    return s


def _bb():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import best_bets
    return best_bets


def load(repo: Path, name: str) -> dict:
    try:
        d = json.loads((repo / f"{name}.json").read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def active_trial() -> bool:
    try:
        from . import trials
        return bool(trials.is_live("sport_market_gates"))
    except Exception:
        return True


def selection(r: dict) -> str:
    side = txt(r.get("side"))
    if r.get("market") == "moneyline":
        return f"{side} moneyline"
    if r.get("market") == "total":
        line = num(r.get("line_value"))
        return f"{side} {line:g}" if line is not None else side
    return f"{side} {txt(r.get('line'))}".strip()


def kenpom_for_game(g: dict, K: dict, klg: dict | None) -> tuple[dict | None, float | None, float | None]:
    if not K:
        return None, None, None
    from .ncaab_backup import _kp_team, KP_HCA
    from . import kenpom
    away, sep, home = txt(g.get("game")).replace(" @ ", " at ").partition(" at ")
    if not sep:
        return None, None, None
    def find(name):
        # The board uses full display names ("Duke Blue Devils"); KenPom uses school names.
        words = name.split()
        for drop in range(0, min(3, len(words) - 1) + 1):
            candidate = " ".join(words[:len(words) - drop])
            found = _kp_team(K, [candidate])
            if found:
                return found
        return None
    h, a = find(home), find(away)
    if not h or not a:
        return None, None, None
    try:
        return (h, a), kenpom.project_margin(h, a, klg, hca=KP_HCA), kenpom.project_total(h, a, klg)
    except (KeyError, TypeError, ValueError):
        return None, None, None


# ------------------------------------------------------------------------------------------------ plain English
def _pct(v: str) -> str:
    try:
        return f"{float(v):+.1f}%"
    except ValueError:
        return v


def plain_detail(text_in: str) -> list[str]:
    """Turn one stored reason, warning or risk into short plain-English sentences (possibly several)."""
    s = txt(text_in)
    if not s:
        return []
    out: list[str] = []
    # Weather appears twice in football notes; keep one plain version.
    weather = re.search(r"kickoff weather (-?\d+)F, wind (\d+) mph, precip ([\d.]+) mm", s)
    if weather:
        temp, wind, precip = weather.groups()
        rain = "no rain" if float(precip) == 0 else "rain expected"
        out.append(f"Kickoff weather: {temp}\u00b0F, wind {wind} mph, {rain}.")
        s = re.sub(r";?\s*kickoff weather [^;]*", "", s)
        s = re.sub(r";?\s*Weather: [^;]*", "", s)
    parts: list[str] = []
    for piece in [x.strip() for x in s.split(";") if x.strip()]:
        # Keep lists together ("injuries: A (X, Out); B (Y, Out)", "line moved: spread ...; moneyline ...").
        if parts and ((parts[-1].lower().startswith(("injuries:", "line moved:")) or "college injury reports are limited" in parts[-1].lower()) or "questionable:" in parts[-1].lower()) \
                and not piece.lower().startswith(("goalie", "situational", "injury model", "tz shift", "market rules", "line moved", "injuries:")):
            parts[-1] += "; " + piece
        else:
            parts.append(piece)
    for part in parts:
        low = part.lower()
        m = re.match(r"tz shift ([+-][\d.]+) pts", part)
        if m:
            v = float(m.group(1))
            out.append(f"Travel across time zones shifts the projection by {abs(v):.1f} points.")
            continue
        m = re.match(r"injury model ([+-][\d.]+) pts", part)
        if m:
            v = float(m.group(1))
            out.append("Injuries make little difference to the projection." if abs(v) < 0.05 else
                       f"Injuries move the projection by {abs(v):.1f} points toward the {'home' if v > 0 else 'away'} team.")
            continue
        m = re.match(r"situational factors ([+-][\d.]+)", part)
        if m:
            v = float(m.group(1))
            out.append("Schedule and travel factors make little difference." if abs(v) < 0.05 else
                       f"Schedule and travel factors move the projection by {abs(v):.1f} points toward the {'home' if v > 0 else 'away'} team.")
            continue
        if "goalie" in low:
            out.append("Starting goalies are not both confirmed yet.")
            continue
        m = re.match(r"books differ by ([\d.]+) on the (\w+)", part.split(": ", 1)[-1])
        if m:
            amount = m.group(1)
            unit = "point" if amount in ("1", "1.0") else "points"
            out.append(f"Sportsbooks disagree on the {m.group(2)} by {amount} {unit}.")
            continue
        if "books split" in low or "books are split" in low:
            out.append("Sportsbooks are split on the line.")
            continue
        m = re.search(r"totals tightened: EV ([+-][\d.]+%) is under the ([\d.]+%) bar", part)
        if m:
            out.append(f"Totals need at least {m.group(2)} value; this one has {_pct(m.group(1).rstrip('%'))}.")
            continue
        m = re.search(r"soft-market EV ([+-][\d.]+%) is under ([\d.]+%)", part)
        if m:
            out.append(f"This market needs at least {m.group(2)} value; this play has {_pct(m.group(1).rstrip('%'))}.")
            continue
        m = re.search(r"edge ([\d.]+)% is under the learned ([\d.]+)% bar(?: for (\w+))?", part)
        if m:
            sport = f" for {m.group(3).upper()}" if m.group(3) else ""
            out.append(f"Past results say edges under {m.group(2)}%{sport} have not held up; this edge is {m.group(1)}%.")
            continue
        m = re.search(r"(\w+) (\w+) (\w+) has lost on our own record", part)
        if m and part.startswith("Past results"):
            names = {"ncaab": "College basketball", "nba": "NBA", "nhl": "NHL", "nfl": "NFL", "ncaaf": "College football"}
            kind = {"spread": "spreads", "total": "totals", "moneyline": "moneylines"}.get(m.group(2), m.group(2))
            role = {"fav": "favorites", "dog": "underdogs", "over": "overs", "under": "unders"}.get(m.group(3), m.group(3))
            out.append(f"{names.get(m.group(1), m.group(1).upper())} {role} on {kind} have lost money on our own record.")
            continue
        if part.startswith("Other models"):
            rest = part.split(":", 2)[-1].strip()
            out.append("Other rating systems side with the market: " + rest.replace("sides with market", "sides with the market") + ".")
            continue
        if low.startswith("after calibration"):
            m = re.search(r"([+-][\d.]+%)", part)
            out.append(f"After adjusting for past results, the value is {m.group(1)}." if m else part)
            continue
        if low.startswith("injuries:"):
            out.append("Injuries: " + part.split(":", 1)[1].strip().replace("Day-To-Day", "day-to-day") + ".")
            continue
        if low.startswith("line moved:"):
            out.append("Line moved since opening: " + part.split(":", 1)[1].strip().replace(" (fair)", "").replace("  ", " ") + ".")
            continue
        if "bigger bettors are on the other side" in low:
            out.append("Bigger bettors are backing the other side.")
            continue
        if "college injury reports are limited" in low:
            out.append("College injury reports are limited, so check injuries before betting.")
            continue
        m = re.search(r"questionable: (.+)$", part)
        if m and ":" in part and not low.startswith("injuries"):
            out.append(f"{part.split(' questionable:')[0]} has a questionable player: {m.group(1)}.")
            continue
        cleaned = part.replace(" (adopted)", "").replace(" (probation)", "").replace(" (home view)", "")
        cleaned = cleaned[0].upper() + cleaned[1:]
        if not cleaned.endswith("."):
            cleaned += "."
        out.append(cleaned)
    return out


def plain_kenpom(note: str) -> str:
    s = txt(note)
    s = re.sub(r"This comparison uses saved KenPom ratings from ([\d.]+) days ago\.",
               lambda m: f"KenPom ratings are from {float(m.group(1)):.0f} days ago.", s)
    return s


def dedupe(items: list[str]) -> list[str]:
    seen, out = set(), []
    for x in items:
        key = re.sub(r"[^a-z0-9]", "", x.lower())
        if key and key not in seen:
            seen.add(key)
            out.append(x)
    return out


def shown_value(p: dict) -> float | None:
    return p["calibrated_ev"] if p.get("calibrated_ev") is not None else p.get("ev")


def value_text(v: float | None) -> str:
    return "Value unavailable" if v is None else f"{v * 100:+.1f}% value"


def summarize(p: dict) -> str:
    """One short plain-English sentence for the card."""
    if p["qualified"]:
        v = shown_value(p)
        if p["negative_value"] or (v is not None and v <= 0):
            return "Passed every check, but the value turns negative after adjusting for past results."
        return "Passed every model check."
    if p.get("primary") and p.get("control_qualified") and not p.get("qualified"):
        first = "The current model's checks did not clear this play."
    else:
        first = ""
    reasons = p.get("reasons") or []
    plain = []
    for r in reasons:
        plain.extend(plain_detail(r))
    plain = dedupe(plain)
    if not plain:
        return first or "Did not clear every model check."
    text_out = " ".join(plain[:2])
    return (first + " " + text_out).strip()


def build(repo: Path | str, now: dt.datetime | None = None, model_run: pd.DataFrame | None = None) -> dict:
    from . import kenpom, odds_api_lines, pick_gates, pick_signals
    from .model import load_params
    from .ncaab_backup import kenpom_index

    repo = Path(repo)
    now = now or dt.datetime.now(dt.timezone.utc)
    bb = _bb()
    docs = {name: load(repo, name) for name in bb.FEEDS}
    if model_run is None:
        model_run = bb.load_model_run(now, repo=repo)

    cands, exclusions, warns = bb.build_candidates(
        docs, model_run, now, record=False, include_staking=False, repo=repo
    )
    today = now.astimezone(PT).date()
    days = {today.isoformat(), (today + dt.timedelta(days=1)).isoformat()}
    games = (docs.get("games") or {}).get("games", [])
    board = {}
    for g in games:
        board[(txt(g.get("sport")).lower(), bb.norm(g.get("game", "")))] = g

    model_by = {}
    if model_run is not None and not model_run.empty:
        for r in model_run.to_dict("records"):
            model_by.setdefault((txt(r.get("sport")).lower(), bb.norm(r.get("matchup", ""))), []).append(r)

    try:
        odds_doc, _ = odds_api_lines.enrich_copy(docs.get("odds_check") or {}, now=now)
    except Exception:
        odds_doc = docs.get("odds_check") or {}
    odds_by = {bb.norm(g.get("game", "")): g for g in odds_doc.get("games", [])}
    inj_by = {bb.norm(g.get("game", "")): g for g in (docs.get("injuries") or {}).get("games", [])}

    # Load shared source data once for the whole slate. No network or paid API calls here.
    previous_kenpom = {}
    for old_play in ((docs.get("games") or {}).get("top10") or {}).get("plays", []) or []:
        if isinstance(old_play, dict) and old_play.get("kenpom"):
            previous_kenpom[(txt(old_play.get("sport")).upper(), txt(old_play.get("game")), txt(old_play.get("selection")))] = txt(old_play.get("kenpom"))
    kp_doc = kenpom.cached()
    kp_age = kenpom.age_h(kp_doc) if kp_doc else None
    kp_teams = kp_doc.get("teams") or {}
    K = kenpom_index(kp_teams)
    klg = kenpom.league_averages(kp_teams) if kp_teams else None
    trial = active_trial()
    state = pick_signals._state()
    params = {}
    model_ts = bb.parse_ts((docs.get("model") or {}).get("updated_at"))
    run_ok = model_ts is not None and (now - model_ts).total_seconds() / 3600 <= bb.MAX_FEED_AGE_H["model"]
    core_stale = []
    for name in ("games", "odds_check", "model", "injuries"):
        ts = bb.parse_ts((docs.get(name) or {}).get("updated_at"))
        if ts is None or (now - ts).total_seconds() / 3600 > bb.MAX_FEED_AGE_H[name]:
            core_stale.append({"games": "games", "odds_check": "sportsbook lines", "model": "model projections",
                               "injuries": "injury reports"}[name])

    def serialize(r: dict, g: dict, primary: bool, reason_override: str = "") -> dict:
        sp = txt(g.get("sport")).lower()
        gates = (r.get("gates_trial") or r.get("gates") or {}) if trial else (r.get("gates") or {})
        qualified = bool(r.get("gates_trial_ok", r.get("gates_ok"))) if trial and r.get("gates_trial") else bool(r.get("gates_ok"))
        qualified = primary and qualified and bool(gates)
        control = bool(r.get("gates_ok")) if primary else False
        failures = []
        warnings = []
        for name, gate in gates.items():
            why = clean(gate.get("why", ""))
            label = GATE_NAMES.get(name, clean(name))
            if gate.get("status") == "fail":
                failures.append(f"{label[0].upper() + label[1:]}: {why}" if why else f"Did not clear the {label} check.")
            elif gate.get("status") == "warn" and why:
                warnings.append(f"{label[0].upper() + label[1:]}: {why}")
        if reason_override:
            failures.insert(0, clean(reason_override))

        price = num(r.get("price"))
        book = txt(r.get("book"))
        assumed = book.startswith("assumed")
        ev = num(r.get("ev_best"))
        ev_cal = num(r.get("ev_calibrated"))
        p_cal = num(r.get("p_calibrated"))
        negative = (ev is not None and ev <= 0) or (ev_cal is not None and ev_cal <= 0)
        sources = ["locksAI projections", "sportsbook lines"]
        ext = txt(r.get("external_check"))
        if ext:
            for src, label in (("T-Rank", "BartTorvik T-Rank"), ("ESPN", "ESPN"), ("Haslametrics", "Haslametrics"),
                               ("KenPom", "KenPom")):
                if src.lower() in ext.lower():
                    sources.append(label)
        features = txt(r.get("trial_features"))
        if "barttorvik_player" in features:
            sources.append("BartTorvik player stats")
        if "player" in features or "lineup" in features:
            sources.append("player data")
        inj = inj_by.get(bb.norm(g.get("game", "")))
        if inj:
            sources.append("injury reports")
            if sp == "nhl":
                sources.append("starting goalie reports")
        if num(r.get("ev_vs_pinnacle")) is not None:
            sources.append("Pinnacle reference line")
        odds = odds_by.get(bb.norm(g.get("game", ""))) or {}
        if any(l.get("via") for l in odds.get("lines", []) if isinstance(l, dict) and "Odds API" in str(l.get("via"))):
            sources.append("The Odds API")

        kp_note = ""
        if sp == "ncaab":
            teams, margin, total = kenpom_for_game(g, K, klg)
            if teams and margin is not None:
                away, _, home = txt(g["game"]).replace(" @ ", " at ").partition(" at ")
                leader = home if margin >= 0 else away
                kp_note = f"KenPom favors {leader} by {abs(margin):.1f} points and projects {total:.1f} total points."
                line = num(r.get("line_value"))
                if r.get("market") == "spread" and line is not None:
                    side_margin = margin if txt(r.get("side")) == home else -margin
                    diff = side_margin + line
                    kp_note += (" KenPom supports this spread." if diff > 0.05 else
                                " KenPom does not support this spread." if diff < -0.05 else " KenPom is level with this spread.")
                elif r.get("market") == "total" and line is not None:
                    diff = total - line if txt(r.get("side")) == "Over" else line - total
                    kp_note += (" KenPom supports this total." if diff > 0.05 else
                                " KenPom does not support this total." if diff < -0.05 else " KenPom is level with this total.")
                elif r.get("market") == "moneyline":
                    supports = (margin > 0) == (txt(r.get("side")) == home)
                    kp_note += " KenPom supports this winner." if supports else " KenPom favors the other team."
                if kp_age is not None and kp_age >= kenpom.TTL_H:
                    kp_note += f" This comparison uses saved KenPom ratings from {kp_age / 24:.1f} days ago."
                sources.append("KenPom saved ratings" if kp_age is not None and kp_age >= kenpom.TTL_H else "KenPom")

        risks = []
        if negative and ev_cal is not None and ev_cal <= 0:
            risks.append(f"After calibration, the expected return is {ev_cal * 100:+.1f}%. The apparent edge may be gone.")
        elif negative:
            risks.append("The expected return at this price is not positive.")
        for part in txt(r.get("risks")).split(" | "):
            part = part.strip()
            if not part or part == "none listed" or part.startswith("gate "):
                continue
            part = re.sub(r"feed screen: fair probability assumed 50% at the consensus line \(moneyline uses the books' no-vig price\);?\s*", "", part)
            if part:
                c = clean(part)
                if c and c not in risks:
                    risks.append(c)

        confidence = txt(r.get("confidence"))
        conf_label = {"low": "Low confidence", "lean": "Slight lean", "medium": "Medium confidence"}.get(confidence, clean(confidence))
        market = txt(r.get("market"))
        market_label = {"spread": "Spread", "puck line": "Puck line", "total": "Total", "moneyline": "Moneyline"}.get(market, clean(market))
        if qualified:
            label = "Cleared model checks, weak value" if negative else "Cleared model checks"
        else:
            label = "Skip"
        score = None
        if qualified and not negative and ev is not None and ev > 0:
            effective = min(ev, ev_cal) if ev_cal is not None else ev
            score = int(round(100 * min(1.0, max(0.0, effective) / 0.05)))
        tip = bb.parse_ts(g.get("tip_time"))
        signals = []
        for s in txt(r.get("trial_signals")).split(","):
            base = s.rstrip("+-")
            labels = {
                "sharp_pinnacle": "", "soft_book_lag": "Better price at this sportsbook",
                "move_timing_now": "Line expected to move toward this side", "move_timing_wait": "Line may improve later",
                "ncaab_mid_major": "Mid-major college game",
            }
            if s == "sharp_pinnacle-":
                value = "Sharp market disagrees"
            else:
                value = labels.get(base)
            if value and value not in signals:
                signals.append(value)

        if not kp_note and sp == "ncaab" and not kp_teams:
            # GitHub Actions has no saved KenPom ratings file. Keep the comparison text already published for this
            # same play instead of dropping it; no raw ratings are published.
            kp_note = previous_kenpom.get((sp.upper(), txt(g.get("game")), clean(selection(r))), "")
        play = {
            "sport": sp.upper(), "game": txt(g.get("game")),
            "tip_time": tip.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if tip else "",
            "selection": clean(selection(r)), "market": market_label,
            "price": (f"{price:+.0f}" if price is not None and not assumed else ""),
            "book": "" if assumed else clean(book),
            "qualified": qualified, "label": label, "control_qualified": control,
            "primary": primary, "negative_value": bool(negative), "score": score,
            "confidence": conf_label,
            "model_probability": num(r.get("p_model_raw")),
            "market_probability": num(r.get("p_market_fair")),
            "blended_probability": num(r.get("p_blended")),
            "calibrated_probability": p_cal,
            "ev": ev, "calibrated_ev": ev_cal,
            "model_rank": r.get("rank_trial") if primary else None,
            "control_rank": r.get("rank_control") if primary else None,
            "full_model": r.get("row_source") == "model run",
            "reasons": failures, "warnings": warnings[:3], "risks": risks[:4],
            "signals": signals, "other_models": clean(ext), "kenpom": clean(kp_note),
            "sources": list(dict.fromkeys(sources)),
        }
        play["value"] = shown_value(play)
        play["value_label"] = value_text(play["value"])
        play["thin"] = bool(qualified and (negative or (play["value"] is not None and play["value"] <= 0)))
        play["summary"] = summarize(play)
        details = []
        for group in (failures, warnings, risks):
            for item in group:
                details.extend(plain_detail(item))
        details.extend(x if x.endswith(".") else x + "." for x in signals)
        if ext:
            details.append("Other rating systems: " + clean(ext).replace("sides with market", "sides with the market") + ".")
        if kp_note:
            details.append(plain_kenpom(clean(kp_note)))
        summary_parts = {re.sub(r"[^a-z0-9]", "", x.lower()) for x in re.split(r"(?<=\.)\s+", play["summary"])}
        listed = " ".join(d for d in details if d.startswith("Injuries:"))
        details = [d for d in details if not ("questionable player:" in d and d.rsplit(": ", 1)[-1].rstrip(".") in listed)]
        play["details"] = [d for d in dedupe(details) if re.sub(r"[^a-z0-9]", "", d.lower()) not in summary_parts]
        return play

    try:
        from . import trials as _tr_t10
        totals_tracking = _tr_t10.is_live("totals_tracking_only")
    except Exception:
        totals_tracking = False
    plays = []
    ml_plays = []
    seen_games = set()
    seen_ml_games = set()
    for r in cands:
        if totals_tracking and txt(r.get("market")).lower() == "total":
            continue
        sp = txt(r.get("sport_up") or r.get("sport")).lower()
        key = (sp, bb.norm(r.get("matchup", "")))
        g = board.get(key)
        if g is None:
            continue
        tip = bb.parse_ts(g.get("tip_time"))
        if tip is None or tip <= now or tip.astimezone(PT).date().isoformat() not in days:
            continue
        item = serialize(r, g, True)
        if txt(r.get("market")).lower() == "moneyline":
            ml_plays.append(item)
            seen_ml_games.add(key)
        else:
            plays.append(item)
            seen_games.add(key)

    # Fill thin slates and sport filters with other games, always marked Skip because best_bets did not select them.
    excl = {}
    for e in exclusions:
        excl.setdefault(bb.norm(e.get("game", "")), txt(e.get("why")))
    market_exclusions = {}
    for e in exclusions:
        market_exclusions.setdefault(bb.norm(e.get("game", "")), []).append(txt(e.get("why")))
    extras = []
    for key, g in board.items():
        sp, k = key
        if key in seen_games or sp not in SPORTS:
            continue
        tip = bb.parse_ts(g.get("tip_time"))
        if tip is None or tip <= now or tip.astimezone(PT).date().isoformat() not in days:
            continue
        odds = odds_by.get(k)
        if not odds or str(odds.get("books_quoted", "0")) in ("0", ""):
            continue
        try:
            if sp not in params:
                params[sp] = load_params(sp)
            if run_ok and key in model_by:
                rows = [dict(r, row_source="model run") for r in model_by[key]]
            else:
                rows, _ = bb.feed_rows(sp, g, odds, params[sp])
            if not rows:
                continue
            # Choose the highest expected-return side that still has a quoted price.
            best = None
            fallback = None
            # Supplemental games show spreads (and totals only when totals_tracking_only is not active).
            allowed_supp = ("spread", "puck line") if totals_tracking else ("spread", "puck line", "total")
            rows = [r for r in rows if r.get("market") in allowed_supp]
            for r0 in sorted(rows, key=lambda r: -(num(r.get("ev_best")) if num(r.get("ev_best")) is not None else -999)):
                ev = num(r0.get("ev_best"))
                if ev is None:
                    continue
                r = dict(r0)
                r["matchup"] = txt(g["game"])
                r["tip"] = tip
                if fallback is None:
                    fallback = r
                if ev > SPORTS[sp].extra.get("max_ev", 0.15):
                    continue
                try:
                    quoted, cur, book = bb.current_quote(odds, r)
                except (KeyError, TypeError, ValueError):
                    quoted = False
                if quoted:
                    if cur is not None and num(r.get("price")) is not None and cur > float(r["price"]):
                        from .odds import expected_value
                        r["price"], r["book"] = cur, book
                        r["ev_best"] = round(expected_value(float(r["p_blended"]), cur, num(r.get("p_push")) or 0.0), 4)
                    best = r
                    break
            available = best is not None
            r = best if best is not None else fallback
            if r is None:
                continue
            r["warnings"] = txt(r.get("warnings"))
            if r.get("row_source") == "model run":
                r["confidence"] = ""
            pick_signals.calibrate_candidate(r, state)
            reason = excl.get(k, "")
            selected_market = "spread" if r.get("market") == "puck line" else r.get("market")
            def excluded_market(why):
                prefix = why.split(":", 1)[0]
                if prefix in ("spread", "puck line", "total", "moneyline") and "split" in why.lower():
                    return "spread" if prefix == "puck line" else prefix
                return None
            if excluded_market(reason) not in (None, selected_market):
                reason = next((w for w in market_exclusions.get(k, []) if excluded_market(w) in (None, selected_market)), "")
            if not available:
                reason = reason or "There is no current usable price for this play."
            if not reason:
                ev = num(r.get("ev_best"))
                cfg = SPORTS[sp]
                if ev is not None and ev < cfg.min_edge_ev:
                    reason = f"Expected return is {ev * 100:+.1f}%, below the model's {cfg.min_edge_ev * 100:.1f}% minimum."
                else:
                    reason = "The model and market do not differ enough for this play to qualify."
            extras.append(serialize(r, g, False, reason))
        except (KeyError, TypeError, ValueError, IndexError):
            continue

    def extra_key(p):
        ev = p["calibrated_ev"] if p["calibrated_ev"] is not None else p["ev"]
        # Implausibly large edges are treated as unreliable.
        raw = p["ev"]
        bad = raw is None or raw > 0.15 or ("books are split" in " ".join(p["reasons"]).lower())
        return (bad, -(ev if ev is not None else 999), p["tip_time"], p["game"])

    extras.sort(key=extra_key)
    # Keep enough filler for the All view and each sport filter.
    counts: dict = {}
    kept = []
    for p in extras:
        day = bb.parse_ts(p["tip_time"]).astimezone(PT).date().isoformat()
        sport_key = (day, p["sport"])
        all_key = (day, "ALL")
        if counts.get(sport_key, 0) >= 10 and counts.get(all_key, 0) >= 20:
            continue
        counts[sport_key] = counts.get(sport_key, 0) + 1
        counts[all_key] = counts.get(all_key, 0) + 1
        kept.append(p)
    kept.sort(key=extra_key)
    plays.extend(kept)
    # Plays that cleared every check come first; within each group, highest value (after adjusting for past
    # results) first. Same order for the previous-model view, using its own qualification decisions.
    def shown(p):
        v = shown_value(p)
        return v if v is not None else -999.0

    # Keep published daily picks from today's picks.json visible as skips if they later stop qualifying.
    picks_doc = load(repo, "picks")
    if txt(picks_doc.get("date")) == today.isoformat():
        for grp_key, target_list in (("picks", plays), ("moneylines", ml_plays)):
            for pub in picks_doc.get(grp_key) or []:
                if not isinstance(pub, dict):
                    continue
                pub_game = txt(pub.get("game"))
                pub_sp = txt(pub.get("sport")).upper()
                pub_tip = bb.parse_ts(pub.get("tip_time"))
                if not pub_game or (pub_tip is not None and pub_tip <= now):
                    continue
                match = next((x for x in target_list if x["sport"] == pub_sp and bb.norm(x["game"]) == bb.norm(pub_game)), None)
                if match is not None:
                    match["published_today"] = True
                    if not match.get("qualified"):
                        match["label"] = "Published pick — now skipped"
                else:
                    pub_sel = clean(txt(pub.get("pick")))
                    pub_line = txt(pub.get("line"))
                    is_ml = grp_key == "moneylines" or pub_line.upper() == "ML"
                    skip_why = "Published earlier today, but line or price movement means it no longer clears every check."
                    target_list.append({
                        "sport": pub_sp, "game": pub_game,
                        "tip_time": pub_tip.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if pub_tip else "",
                        "selection": pub_sel, "market": "Moneyline" if is_ml else ("Total" if pub_sel.lower().startswith(("over ", "under ")) else "Spread"),
                        "price": txt(pub.get("price")), "book": clean(txt(pub.get("book"))),
                        "qualified": False, "published_today": True,
                        "label": "Published pick — now skipped", "control_qualified": False,
                        "primary": False, "negative_value": False, "score": None,
                        "confidence": clean(txt(pub.get("confidence"))) or "Low",
                        "model_probability": None, "market_probability": None, "blended_probability": None,
                        "calibrated_probability": None, "ev": None, "calibrated_ev": None,
                        "model_rank": None, "control_rank": None, "full_model": True,
                        "reasons": [skip_why], "warnings": [], "risks": [], "signals": [],
                        "other_models": "", "kenpom": "", "sources": [],
                        "value": None, "value_label": "Value unavailable", "thin": False,
                        "summary": skip_why, "details": [skip_why],
                    })

    def order_group(items, flag):
        return sorted(items, key=lambda p: (not p[flag], not p.get("published_today", False), -shown(p), p["tip_time"], p["game"], p["selection"]))

    plays = order_group(plays, "qualified")
    for i, p in enumerate(plays, 1):
        p["model_order"] = i
    for i, p in enumerate(order_group(plays, "control_qualified"), 1):
        p["control_order"] = i

    ml_plays = order_group(ml_plays, "qualified")
    for i, p in enumerate(ml_plays, 1):
        p["model_order"] = i
    for i, p in enumerate(order_group(ml_plays, "control_qualified"), 1):
        p["control_order"] = i

    source_rows = (load(repo, "health").get("sources") or [])
    sources = []
    for s in source_rows:
        if not isinstance(s, dict) or not s.get("name"):
            continue
        if str(s.get("status", "")).lower() in ("not needed", "not_needed", "unused"):
            continue
        sources.append({"name": clean(s.get("name")), "status": clean(s.get("status"))})
    if kp_teams and not any(s["name"] == "KenPom" for s in sources):
        sources.append({"name": "KenPom", "status": "ok" if kp_age is not None and kp_age < kenpom.TTL_H else "degraded"})

    return {
        "version": 1,
        "updated_at": now.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "ok",
        "stale": bool(core_stale),
        "notice": ("Some information is out of date: " + ", ".join(core_stale) + ". Check current lines before betting.") if core_stale else "",
        "plays": plays,
        "moneylines": ml_plays,
        "sources": sources,
    }


def refresh(repo: Path | str | None = None, now: dt.datetime | None = None) -> dict:
    repo = Path(repo) if repo is not None else top10_shared.default_repo()
    now = now or dt.datetime.now(dt.timezone.utc)
    p = repo / "games.json"
    if not p.exists():
        return {"status": "missing"}
    try:
        shared = top10_shared.save(repo, now)
        # Conference tiers are shared so a cold backup ranks college games the same way.
        from . import ncaab_tiers
        if shared.get("conferences"):
            try:
                current = ncaab_tiers.conference_map()
            except Exception:
                current = {}
            if not current:
                ncaab_tiers.use_shared_conferences(shared["conferences"])
        result = build(repo, now)
    except Exception as e:
        print(f"Top 10 ranking failed: {type(e).__name__}: {e}", file=sys.stderr)
        result = {
            "version": 1,
            "updated_at": now.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "status": "unavailable", "stale": True,
            "notice": "The model checks could not be completed. Ranked plays will return after the next successful update.",
            "plays": [], "sources": [],
        }
    doc = json.loads(p.read_text())
    doc["top10"] = result
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, p)
    return {"status": result["status"], "plays": len(result["plays"]),
            "qualified": sum(1 for x in result["plays"] if x["qualified"])}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", default=None)
    a = ap.parse_args()
    print("Top 10:", json.dumps(refresh(a.repo)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
