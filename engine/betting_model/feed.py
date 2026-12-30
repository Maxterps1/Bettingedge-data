"""JSON feed for the bettingedge.grok.me data repo: picks.json, model.json and games.json.

Plain text only (no markdown/HTML), no secrets, no credentials. This module only WRITES FILES; it never runs git,
commits or pushes (the user's routines do that)."""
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

MODEL_NAME = "locksAI"
TZ = ZoneInfo("America/Los_Angeles")
DEFAULT_DIR = Path(__import__("os").environ.get("BE_DATA_REPO", "/workspace/bettingedge-data-repo"))
SPORT_LABEL = {"nba": "NBA", "nhl": "NHL", "ncaab": "NCAAB", "nfl": "NFL", "ncaaf": "NCAAF"}

PICK_KEYS = ["sport", "game", "tip_time", "pick", "line", "price", "book", "checked_at", "confidence", "edge", "reasoning", "risk"]
PICK_OPTIONAL = ["units", "sharp_signal", "bet_timing", "trial_features", "signal_notes", "recommended_units", "staking_note"]   # 2026-12-15/16: optional, after PICK_KEYS, in this order (PICKS_FORMAT.md)
RESULTS_OPTIONAL = ("scorecard", "trials", "model_compare", "timing_guide", "market_study", "calibration", "pinnacle_anchor", "clv_scorecard", "market_groups", "clv_breakdown", "clv_ev_pct", "overlap", "warnings", "props_under_split")            # 2026-12-15: optional trailing results.json keys (PICKS_FORMAT.md)
PREGAME_KEYS = ["date", "sport", "game", "pick", "tip_time", "status", "reason", "checked_at"]
FLAG_KEYS = ["sport", "game", "model_line", "market_line", "gap", "note"]
GAME_KEYS = ["sport", "game", "tip_time", "locksai_margin", "locksai_total", "locksai_win_prob_home",
             "market_spread", "market_total", "agreement"]
RECORD_KEYS = ["wins", "losses", "pushes"]
# new optional per-game fields written by edge_rank.py (all six or none)
EDGE_KEYS = ["edge_rank", "edge_score", "edge_market", "edge_side", "edge_points", "edge_note"]
LEAN_KEYS = ["sport", "game", "tip_time", "side", "line", "price", "book", "model_total", "market_total", "gap",
             "confidence", "status"]


# ----------------------------------------------------------------------------- small helpers
def _num(x, nd=2):
    """Finite float rounded, else None (JSON null)."""
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else round(f, nd)


_TAGS = re.compile(r"<[^>]*>")
_MD = re.compile(r"[*`#|>\[\]]")
_ITALIC = re.compile(r"(?<!\w)_([^_\n]+)_(?!\w)")
_SECRETISH = re.compile(r"(gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|x-access-token:[^@\s]+|"
                        r"(?i:api[_-]?key|token|secret|password)\s*[:=]\s*\S+)")


def plain(s) -> str:
    """Plain text: strip HTML tags, markdown control characters, anything secret-looking, collapse whitespace."""
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return ""
    s = _TAGS.sub("", str(s))
    s = _SECRETISH.sub("[removed]", s)
    s = _MD.sub("", s)
    s = _ITALIC.sub(r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


PROB_MIN, PROB_MAX = 0.02, 0.98  # no feed shows a model chance outside this range (a 100% leg is never real)


def clip_prob(p, lo: float = PROB_MIN, hi: float = PROB_MAX):
    """Clip a probability to [lo, hi]; None/NaN stay None."""
    try:
        f = float(p)
    except (TypeError, ValueError):
        return None
    if math.isnan(f):
        return None
    return min(hi, max(lo, f))


def now_utc_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def cap_text(s, n: int = 280) -> str:
    """Trim to about n characters at a sentence or word boundary. Never append '...'."""
    s = plain(s)
    if len(s) <= n:
        return s
    cut = s[:n].rstrip()
    for sep in (". ", "; ", ", ", " "):
        i = cut.rfind(sep)
        if i >= int(n * 0.55):
            return cut[: i + (1 if sep == ". " else 0)].rstrip()
    return cut


def american_price_text(v) -> str:
    """American odds as text: '-110', '+165'. Empty string if missing."""
    try:
        n = int(round(float(v)))
    except (TypeError, ValueError):
        return ""
    if abs(n) < 100:
        return ""
    return f"{n:+d}"


def line_text(v) -> str:
    """A spread/total number as text ('-1.5', '+2', '230.5'); empty if none."""
    n = _num(v, 2)
    if n is None:
        return ""
    if n == int(n):
        n = int(n)
    if n > 0:
        return f"+{n}"
    return str(n)


def checked_at_text(when=None) -> str:
    t = when or dt.datetime.now(TZ)
    return t.strftime("%-I:%M %p PT")


def clamp_checked_at(doc: dict) -> dict:
    """A pick cannot have been checked after the file that contains it was written.

    The Dec 29 midnight card was saved at 12:21 AM PT with checked_at "12:30 AM PT" (the scheduled slot,
    not the actual check). For newly written cards, replace a later checked_at with the file's updated_at.
    """
    try:
        written = dt.datetime.fromisoformat(str(doc.get("updated_at", "")).replace("Z", "+00:00")).astimezone(TZ)
    except ValueError:
        return doc
    for p in list(doc.get("picks") or []) + list(doc.get("moneylines") or []):
        if not isinstance(p, dict):
            continue
        raw = str(p.get("checked_at") or "")
        try:
            checked = dt.datetime.strptime(raw.replace(" PT", "").strip(), "%I:%M %p").time()
        except ValueError:
            continue
        checked_dt = written.replace(hour=checked.hour, minute=checked.minute, second=0, microsecond=0)
        if checked_dt > written + dt.timedelta(minutes=1):
            p["checked_at"] = checked_at_text(written)
    return doc


def tip_time(start_utc) -> str | None:
    """ISO 8601 in Pacific time with offset, e.g. 2026-12-03T19:00:00-08:00."""
    try:
        return pd.Timestamp(start_utc).tz_convert(TZ).isoformat(timespec="minutes")
    except Exception:
        return None


def game_name(away: str, home: str) -> str:
    return plain(f"{away} @ {home}")


def agreement(sport: str, model_margin, market_spread) -> str:
    """How close locksAI's margin is to the market's: agree / lean / disagree (scaled by the sport's edge size)."""
    m, s = _num(model_margin, 3), _num(market_spread, 3)
    if m is None or s is None:
        return "no market"
    gap = abs(m + s)                       # spread is home-perspective (negative = home favoured)
    unit = SPORTS[sport].min_edge_points if sport in SPORTS else 1.0
    if gap < unit:
        return "agree"
    if gap < 2.5 * unit:
        return "lean"
    return "disagree"


# ----------------------------------------------------------------------------- builders
NO_BET_NOTE = ("Nothing worth betting on this card: no play cleared every check. "
               "locksAI does not force picks; passing is a normal, good result.")


def build_picks(flagged: pd.DataFrame, date: str) -> dict:
    """The 10 AM routine owns published picks.json; this builder matches that format so tests stay honest.

    pick is the team (and the number once, never repeated). line is the number as text (empty for a moneyline).
    price is only the American price. book and checked_at are separate fields. edge/reasoning/risk are plain
    text, complete, and at most about 280 characters with no trailing '...'.
    """
    picks = []
    if flagged is not None and not flagged.empty:
        for _, r in flagged.sort_values("ev_best", ascending=False).iterrows():
            lt = line_text(r.get("line_value")) if str(r.get("line")) != "ML" else ""
            pick = f"{r['side']} {lt}".strip()
            mm = _num(r.get("model_minus_market"), 2)
            units = "goals" if r["sport"] == "nhl" else "points"
            edge = (f"{MODEL_NAME} {100 * r['p_model_raw']:.1f}% vs market no-vig {100 * r['p_market_fair']:.1f}%; "
                    f"blended {100 * r['p_blended']:.1f}% (weight {r['model_weight']:.2f})")
            if mm is not None:
                edge += f"; model is {mm:+.2f} {units} off the market"
            reasoning = (f"Best price {american_price_text(r['price'])} at {r['book']}, "
                         f"median {american_price_text(r['price_median'])}.")
            if r.get("external_check"):
                reasoning += f" Other systems: {r['external_check']}."
            risk = ("Suggested stake is a suggestion only. Backtests show the closing market beats the model; "
                    "no edge is guaranteed.")
            if r.get("warnings"):
                risk += f" Warnings: {r['warnings']}."
            picks.append({
                "sport": SPORT_LABEL.get(r["sport"], str(r["sport"]).upper()),
                "game": plain(r["matchup"]).replace(" @ ", " at "),
                "tip_time": tip_time(r["start_utc"]),
                "pick": plain(pick),
                "line": lt,
                "price": american_price_text(r["price"]),
                "book": plain(r.get("book") or ""),
                "checked_at": checked_at_text(),
                "confidence": plain(r["confidence"]),
                "edge": cap_text(edge),
                "reasoning": cap_text(reasoning),
                "risk": cap_text(risk),
            })
            try:   # 2026-12-22 Part 3: conservative quarter-Kelly stake (additive optional keys)
                from . import staking
                k = staking.kelly_units(r.get("p_blended"), r.get("price"), confidence=r.get("confidence"),
                                        risk_flag="injur" in str(r.get("warnings") or "").lower(),
                                        sample_verified=staking.sport_sample_verified(r.get("sport")))
                picks[-1]["recommended_units"] = f"{k['units']:.2f}"
                picks[-1]["staking_note"] = plain(k["note"])[:280]
            except Exception:
                pass
    doc = {"date": date, "updated_at": now_utc_iso(), "picks": picks}
    if not picks:
        doc["no_bet_note"] = NO_BET_NOTE
    return doc


FOOTBALL_SPORTS = ("NFL", "NCAAF")
FOOTBALL_TOTAL_MAX_GAP = 12.0   # a football total gap bigger than this is treated as implausible and hidden
HIDDEN_TOTAL_TEXT = "not shown"
HIDDEN_TOTAL_NOTE = ("total: locksAI total not shown, it is more than 12 points from the market, which is implausible "
                     "for football; informational only, not a flagged play")


def signed_spread(x) -> str:
    """Home-perspective spread as signed text: '-0.9', '+5.5', 'PK'. Negative = home favoured."""
    v = _num(x, 1)
    if v is None:
        return ""
    return "PK" if v == 0 else f"{v:+.1f}"


def football_total_implausible(sport, model_total, market_total) -> bool:
    if str(sport).upper() not in FOOTBALL_SPORTS:
        return False
    a, b = _num(model_total, 2), _num(market_total, 2)
    return a is not None and b is not None and abs(a - b) > FOOTBALL_TOTAL_MAX_GAP


def build_flags(all_markets: pd.DataFrame, flagged: pd.DataFrame, limit: int = 15,
                now: dt.datetime | None = None) -> list[dict]:
    """Biggest model-vs-market line gaps (spreads and totals, one row per game/market), flagged plays first.
    Games that have already started are dropped."""
    if all_markets is None or all_markets.empty:
        return []
    if "start_utc" in all_markets:
        now_ts = pd.Timestamp(now or dt.datetime.now(dt.timezone.utc))
        if now_ts.tzinfo is None:
            now_ts = now_ts.tz_localize("UTC")
        st = pd.to_datetime(all_markets["start_utc"], utc=True, errors="coerce")
        all_markets = all_markets[~(st <= now_ts)]
        if all_markets.empty:
            return []
    d = all_markets[all_markets.market.isin(["spread", "total"]) & all_markets.model_minus_market.notna()].copy()
    d = d[d.model_minus_market > 0]  # the side the model prefers
    d["unit"] = d.sport.map(lambda s: SPORTS[s].min_edge_points)
    d = d[d.model_minus_market >= d.unit]
    d = d.sort_values(["flagged", "model_minus_market"], ascending=[False, False]).head(limit)
    out = []
    for _, r in d.iterrows():
        sport_label = SPORT_LABEL.get(r.sport, r.sport.upper())
        if r.market == "spread":
            model_line = -float(r.model_margin_home)          # model margin expressed as a home spread
            market_line = float(r.line_value) if r.side == r.matchup.split(" @ ")[-1] else -float(r.line_value)
            note = f"spread (home view): model likes {r.side}"
            model_out, market_out = signed_spread(model_line), signed_spread(market_line)
        else:
            model_line, market_line = float(r.model_total), float(r.line_value)
            note = f"total: model likes the {r.side.lower()}"
            model_out, market_out = _num(model_line, 1), _num(market_line, 1)
        note += "; flagged play" if r.flagged else "; informational only, not a flagged play"
        gap_out = _num(r.model_minus_market, 1)
        if r.market == "total" and football_total_implausible(sport_label, model_line, market_line):
            model_out, gap_out, note = HIDDEN_TOTAL_TEXT, None, HIDDEN_TOTAL_NOTE
        out.append({"sport": sport_label, "game": plain(r.matchup),
                    "model_line": model_out, "market_line": market_out,
                    "gap": gap_out, "note": plain(note)})
    return out


def build_model(all_markets: pd.DataFrame, flagged: pd.DataFrame, record: dict) -> dict:
    rec = {k: int(record.get(k, 0)) for k in RECORD_KEYS}
    rec["last7"] = {k: int(record.get("last7", {}).get(k, 0)) for k in RECORD_KEYS}
    return {"updated_at": now_utc_iso(), "model": MODEL_NAME, "record": rec,
            "flags": build_flags(all_markets, flagged)}


NOTE_KEYS = ["injury_adj", "injury_notes", "weather_note", "model_trial"]   # optional, appended after the standard keys


def trial_label(sport_label: str) -> str:
    """'trial: ...' text for a feed row when a trial adjustment is live for that sport (calibration flags), else ''."""
    import json
    from .config import ROOT
    try:
        cal = json.loads((ROOT / "calibration.json").read_text())
    except Exception:
        return ""
    s = {"NFL": "nfl", "NCAAF": "ncaaf", "NBA": "nba", "NHL": "nhl", "NCAAB": "ncaab"}.get(str(sport_label).upper())
    c = cal.get(s, {}) if s else {}
    parts = []
    if s == "nfl":
        if (c.get("qb_value") or {}).get("adopted") and not (c.get("qb_value") or {}).get("rolled_back"):
            parts.append("QB injury")
        pi = c.get("pos_injury") or {}
        if pi.get("trial") and not pi.get("rolled_back"):
            parts.append("non-QB injuries")
    elif s == "ncaaf":
        wm = c.get("weather_margin") or {}
        if wm.get("adopted") and not wm.get("rolled_back"):
            parts.append("wind spread")
    else:
        ij = c.get("injury") or {}
        if s == "nba":
            try:
                from .trial_model import live_features
                if "nba_player_lineup" in live_features("nba"):
                    return "trial adjustments live: NBA lineup ratings (includes injuries); shadow control tracked"
            except Exception:
                pass
        if ij.get("trial") and ij.get("adopted") and not ij.get("rolled_back"):
            parts.append("injuries/goalies" if s == "nhl" else "injuries")
    return ("trial adjustments live: " + ", ".join(parts) + "; shadow control tracked") if parts else ""


def build_games(proj: pd.DataFrame, drop_started: bool = False, now: dt.datetime | None = None,
                note_cols: bool = False) -> dict:
    """games.json rows, earliest first. drop_started=True removes games whose tip time has already passed."""
    games = []
    now_ts = pd.Timestamp(now or dt.datetime.now(dt.timezone.utc))
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")
    if proj is not None and not proj.empty:
        for _, g in proj.sort_values("start_utc").iterrows():
            if drop_started:
                try:
                    if pd.Timestamp(g["start_utc"]).tz_convert("UTC") <= now_ts:
                        continue
                except Exception:
                    pass
            games.append({
                "sport": SPORT_LABEL.get(g["sport"], str(g["sport"]).upper()),
                "game": game_name(g["away_name"], g["home_name"]),
                "tip_time": tip_time(g["start_utc"]),
                "locksai_margin": _num(g["proj_margin"], 2),
                "locksai_total": _num(g["proj_total"], 2),
                "locksai_win_prob_home": _num(clip_prob(g["p_home_win"]), 4),
                "market_spread": _num(g.get("spread_home"), 1),
                "market_total": _num(g.get("total"), 1),
                "agreement": agreement(g["sport"], g["proj_margin"], g.get("spread_home")),
            })
            if note_cols:   # optional trailing note fields (football_week.json): only when the projection carries them
                row = games[-1]
                for c in NOTE_KEYS:
                    v = g.get(c)
                    missing = v is None or (not isinstance(v, str) and pd.isna(v))
                    if c == "model_trial":
                        row[c] = trial_label(row["sport"])
                    elif c == "injury_adj":
                        row[c] = "" if missing else f"{float(v):+.1f}"
                    else:
                        _t = "" if missing else plain(str(v))
                        row[c] = _t if len(_t) <= 600 else _t[:597].rstrip() + "..."
    return {"updated_at": now_utc_iso(), "games": games}


# ----------------------------------------------------------------------------- validation and writing
def _check(cond, msg, errs):
    if not cond:
        errs.append(msg)


def validate(name: str, doc: dict) -> list[str]:
    """Schema check; returns a list of problems (empty = valid)."""
    e: list[str] = []
    _check(isinstance(doc.get("updated_at"), str) and doc["updated_at"].endswith("Z"), f"{name}: updated_at", e)
    if name == "picks":
        _check(re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(doc.get("date", ""))) is not None, "picks: date", e)
        _check(isinstance(doc.get("picks"), list), "picks: picks list", e)
        if "moneylines" in doc:
            _check(isinstance(doc.get("moneylines"), list), "picks: moneylines list", e)
        for grp_name in ("picks", "moneylines"):
            for i, p in enumerate(doc.get(grp_name, []) or []):
                _check(list(p)[:len(PICK_KEYS)] == PICK_KEYS and list(p)[len(PICK_KEYS):] == [k for k in PICK_OPTIONAL if k in p],
                       f"{grp_name}[{i}]: keys {list(p)}", e)
                _check(p.get("bet_timing", "") in ("now", "wait", ""), f"{grp_name}[{i}]: bet_timing", e)
                _check("trial_features" not in p or (isinstance(p["trial_features"], str) and re.fullmatch(r"[a-z0-9_]+(,[a-z0-9_]+)*", p["trial_features"]) is not None),
                       f"{grp_name}[{i}]: trial_features comma list", e)
                _check("signal_notes" not in p or (isinstance(p["signal_notes"], str) and plain(p["signal_notes"]) == p["signal_notes"]
                                                   and len(p["signal_notes"]) <= 280 and "..." not in p["signal_notes"]),
                       f"{grp_name}[{i}]: signal_notes plain text, 280 max", e)
                _check("units" not in p or re.fullmatch(r"|\d+(?:\.\d+)?", str(p.get("units"))) is not None, f"{grp_name}[{i}]: units", e)
                _check("recommended_units" not in p or re.fullmatch(r"\d+(?:\.\d+)?", str(p.get("recommended_units"))) is not None,
                       f"{grp_name}[{i}]: recommended_units", e)
                _check("staking_note" not in p or (isinstance(p["staking_note"], str) and plain(p["staking_note"]) == p["staking_note"]
                                                 and len(p["staking_note"]) <= 280), f"{grp_name}[{i}]: staking_note", e)
                _check("sharp_signal" not in p or (isinstance(p["sharp_signal"], str) and plain(p["sharp_signal"]) == p["sharp_signal"]),
                       f"{grp_name}[{i}]: sharp_signal plain text", e)
                _check(isinstance(p.get("price"), str) and re.fullmatch(r"[+-]\d+", str(p.get("price") or "")), f"{grp_name}[{i}]: price", e)
                _check(isinstance(p.get("line"), str) and re.fullmatch(r"|ML|[+-]?\d+(?:\.\d+)?", str(p.get("line") or "")), f"{grp_name}[{i}]: line", e)
                for k in ("sport", "game", "pick", "book", "checked_at", "confidence", "edge", "reasoning", "risk"):
                    _check(isinstance(p.get(k), str) and plain(p[k]) == p[k], f"{grp_name}[{i}]: {k} plain text", e)
                for k in ("edge", "reasoning", "risk"):
                    _check(len(p.get(k) or "") <= 280, f"{grp_name}[{i}]: {k} length", e)
                    _check("..." not in (p.get(k) or ""), f"{grp_name}[{i}]: {k} ellipsis", e)
                _check("PT" in (p.get("checked_at") or ""), f"{grp_name}[{i}]: checked_at PT", e)
    elif name == "model":
        _check(doc.get("model") == MODEL_NAME, "model: name", e)
        r = doc.get("record", {})
        for k in RECORD_KEYS:
            _check(isinstance(r.get(k), int), f"model: record.{k}", e)
            _check(isinstance(r.get("last7", {}).get(k), int), f"model: record.last7.{k}", e)
        if "totals_leans" in doc:
            tl = doc["totals_leans"]
            _check(isinstance(tl, list) and len(tl) <= 40, "model: totals_leans list", e)
            for i, f in enumerate(tl if isinstance(tl, list) else []):
                _check(list(f) == LEAN_KEYS, f"totals_leans[{i}]: keys", e)
                for k in LEAN_KEYS:
                    _check(isinstance(f.get(k), str) and plain(f[k]) == f[k], f"totals_leans[{i}]: {k} plain text", e)
            _check(isinstance(doc.get("totals_leans_note"), str) and plain(doc["totals_leans_note"]) == doc["totals_leans_note"],
                   "model: totals_leans_note", e)
        for i, f in enumerate(doc.get("flags", [])):
            _check(list(f) == FLAG_KEYS, f"flags[{i}]: keys", e)
            for k in ("sport", "game", "note"):
                _check(isinstance(f.get(k), str) and plain(f[k]) == f[k], f"flags[{i}]: {k} plain text", e)
    elif name == "games":
        _check(isinstance(doc.get("games"), list), "games: games list", e)
        for i, g in enumerate(doc.get("games", [])):
            keys = list(g)
            base_ok = keys in (GAME_KEYS, GAME_KEYS + EDGE_KEYS)
            noted = keys[-len(NOTE_KEYS):] == NOTE_KEYS and keys[:-len(NOTE_KEYS)] in (GAME_KEYS, GAME_KEYS + EDGE_KEYS)
            _check(base_ok or noted, f"games[{i}]: keys", e)
            if noted:
                for k in NOTE_KEYS:
                    _check(isinstance(g.get(k), str) and plain(g[k]) == g[k] and len(g[k]) <= 600, f"games[{i}]: {k} plain text", e)
            if "edge_rank" in g:
                _check(isinstance(g["edge_rank"], int) and g["edge_rank"] >= 1, f"games[{i}]: edge_rank", e)
                _check(isinstance(g.get("edge_score"), int) and 0 <= g["edge_score"] <= 100, f"games[{i}]: edge_score", e)
                _check(g.get("edge_market") in ("spread", "total"), f"games[{i}]: edge_market", e)
                _check(isinstance(g.get("edge_points"), (int, float)) and not isinstance(g.get("edge_points"), bool), f"games[{i}]: edge_points", e)
                for k in ("edge_side", "edge_note"):
                    v = g.get(k)
                    _check(isinstance(v, str) and v and plain(v) == v and len(v) <= 280, f"games[{i}]: {k}", e)
            p = g.get("locksai_win_prob_home")
            _check(p is None or (isinstance(p, (int, float)) and PROB_MIN - 1e-9 <= p <= PROB_MAX + 1e-9)
                   or (isinstance(p, str) and re.fullmatch(r"\d{1,3}%", p) is not None
                       and round(100 * PROB_MIN) <= int(p[:-1]) <= round(100 * PROB_MAX)),
                   f"games[{i}]: win prob range", e)
            _check(g.get("agreement") in ("agree", "lean", "disagree", "no market"), f"games[{i}]: agreement", e)
    blob = json.dumps(doc)
    _check(not _SECRETISH.search(blob), f"{name}: secret-looking text", e)
    _check("<" not in blob, f"{name}: HTML", e)
    return e


def write_feed(out_dir: Path, docs: dict[str, dict]) -> dict[str, Path]:
    """Validate, then write each doc atomically as <name>.json. Raises ValueError if any doc is invalid.
    Never touches git."""
    out_dir = Path(out_dir)
    problems = [p for n, d in docs.items() for p in validate(n, d)]
    if problems:
        raise ValueError("feed failed validation: " + "; ".join(problems))
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, doc in docs.items():
        p = out_dir / f"{name}.json"
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
        os.replace(tmp, p)
        paths[name] = p
    return paths


def export(date: str, reports_dir: Path, record: dict, out_dir: Path = DEFAULT_DIR,
           include_picks: bool = False) -> dict[str, Path]:
    """Build model.json and games.json (and picks.json only when include_picks=True: the 10 AM routine owns
    picks.json) from the CSVs that run_daily.py wrote for `date`."""
    d = Path(reports_dir) / date

    def rd(name):
        p = d / f"{name}_{date}.csv"
        try:
            return pd.read_csv(p) if p.exists() and p.stat().st_size > 1 else pd.DataFrame()
        except pd.errors.EmptyDataError:
            return pd.DataFrame()
    flagged, allm, proj = rd("flagged"), rd("all_markets"), rd("projections")
    docs = {"model": build_model(allm, flagged, record), "games": build_games(proj, drop_started=True)}
    if include_picks:
        docs["picks"] = build_picks(flagged, date)
    return write_feed(out_dir, docs)


# ============================================================================= post-processing that every pipeline run keeps
def _tip_dt(tip: str):
    try:
        t = dt.datetime.fromisoformat(str(tip))
        return t if t.tzinfo else t.replace(tzinfo=TZ)
    except (TypeError, ValueError):
        return None


def _game_key(sport: str, game: str) -> tuple[str, str]:
    return str(sport).upper(), re.sub(r"\s+", " ", str(game).replace(" @ ", " at ")).strip().lower()


def _write_json(path: Path, doc: dict):
    tmp = Path(path).with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def prune_started_feeds(out_dir: Path = DEFAULT_DIR, now: dt.datetime | None = None) -> dict:
    """Remove games that have started or finished from games.json and football_week.json, then drop model.json flags
    whose game is no longer in games.json. updated_at is left alone (it is the model run time, not the prune time).
    Safe to run every hour; writes a file only when something changed. Returns counts."""
    out_dir = Path(out_dir)
    now = now or dt.datetime.now(dt.timezone.utc)
    stats = {"games_dropped": 0, "football_dropped": 0, "flags_dropped": 0}
    tips = _board_tips(out_dir)   # before games.json / football_week.json lose their started rows
    kept_games = None
    kept_football = set()
    for name, stat in (("games.json", "games_dropped"), ("football_week.json", "football_dropped")):
        p = out_dir / name
        if not p.exists():
            continue
        doc = json.loads(p.read_text())
        rows = doc.get("games", [])
        keep = []
        fixed = 0
        for g in rows:
            t = _tip_dt(g.get("tip_time"))
            if t is not None and t <= now:
                continue
            m = re.fullmatch(r"(\d{1,3})%", str(g.get("locksai_win_prob_home", "")))
            if m:  # never show a chance outside 2% to 98%
                clipped = f"{min(round(100 * PROB_MAX), max(round(100 * PROB_MIN), int(m.group(1))))}%"
                if clipped != g["locksai_win_prob_home"]:
                    g = {**g, "locksai_win_prob_home": clipped}
                    fixed += 1
            keep.append(g)
        if fixed:
            rows = rows + [None]  # force a rewrite below
        if name == "football_week.json":
            new_es = football_empty_state(keep)
            if new_es != doc.get("empty_state"):
                doc["empty_state"] = new_es
                rows = rows + [None]  # force a rewrite below
        if len(keep) != len(rows) or any(r is None for r in rows):
            stats[stat] = len([r for r in rows if r is not None]) - len(keep)
            doc["games"] = keep
            _write_json(p, doc)
        if name == "games.json":
            kept_games = {_game_key(g.get("sport"), g.get("game")) for g in keep}
        else:
            kept_football = {_game_key(g.get("sport"), g.get("game")) for g in keep}
    p = out_dir / "model.json"
    if p.exists() and kept_games is not None:
        doc = json.loads(p.read_text())
        flags = doc.get("flags", [])
        keep = [f for f in flags if str(f.get("sport", "")).upper() == "UFC"
                or _game_key(f.get("sport"), f.get("game")) in kept_games | kept_football]
        if len(keep) != len(flags):
            stats["flags_dropped"] = len(flags) - len(keep)
            doc["flags"] = keep
            _write_json(p, doc)
    stats.update(prune_started_side_feeds(out_dir, now, tips))
    return stats


ODDS_CHECK_GRACE_H = 2   # odds_check keeps a game this long after its start (Pinnacle close logging); the board feeds drop it at the start
_PUBLIC_TIP_FMT = "%a %b %d, %I:%M %p"


def _tip_any(tip, now: dt.datetime):
    """Tip time from an ISO string (naive = Pacific) or the public.json text 'Tue Dec 15, 2:30 PM PT'."""
    t = _tip_dt(tip)
    if t is not None:
        return t
    m = re.fullmatch(r"\s*(\w{3} \w{3} \d{1,2}, \d{1,2}:\d{2} [AP]M) PT\s*", str(tip or ""))
    if m:
        try:
            for yr in (now.astimezone(TZ).year, now.astimezone(TZ).year + 1):
                x = dt.datetime.strptime(f"{m.group(1)} {yr}", _PUBLIC_TIP_FMT + " %Y").replace(tzinfo=TZ)
                if x.strftime("%a") == m.group(1)[:3] and abs((x - now).days) < 200:
                    return x
        except ValueError:
            return None
    return None


def prune_started_side_feeds(out_dir: Path, now: dt.datetime, tips: dict | None = None) -> dict:
    """Started or finished games also leave injuries.json, player_props.json, public.json, moves.json (moves and
    opening_value) and, two hours after the start, odds_check.json. games.json only drops them on a rebuild, so between
    refreshes the Dec 14 NBA props and injury notes stayed on the board after those games were final (found Dec 15).
    Tip time = the row's own tip_time, else the game's tip time in games / football_week / lookahead / odds_check
    (rows with no known tip time are kept). Writes a file only when something changed; updated_at is left alone."""
    out_dir = Path(out_dir)
    if tips is None:
        tips = _board_tips(out_dir)
    stats = {}

    def started(row, grace_h=0):
        t = _tip_any(row.get("tip_time"), now) if isinstance(row, dict) else None
        if t is None and isinstance(row, dict):
            t = tips.get(_game_key(row.get("sport"), row.get("game")))
        return t is not None and t + dt.timedelta(hours=grace_h) <= now

    for name, keys, grace in (("public.json", ["games"], 0), ("moves.json", ["moves", "opening_value"], 0),
                              ("odds_check.json", ["games"], ODDS_CHECK_GRACE_H)):
        p = out_dir / name
        if not p.exists():
            continue
        try:
            doc = json.loads(p.read_text())
        except ValueError:
            continue
        dropped = 0
        for k in keys:
            rows = doc.get(k)
            if not isinstance(rows, list):
                continue
            keep = [r for r in rows if not started(r, grace)]
            if len(keep) != len(rows):
                dropped += len(rows) - len(keep)
                doc[k] = keep
        if dropped:
            _write_json(p, doc)
            stats[name.replace(".json", "") + "_started_dropped"] = dropped
    try:  # Dec 22 2026: injuries.json / player_props.json keep today's started games until the end of the Pacific day
        from .side_feeds import retain_same_day
        stats.update(retain_same_day(out_dir, now, tips))
    except Exception as e:
        stats["side_feeds_retain"] = f"skipped: {e!r}"[:160]
    return stats


def _board_tips(out_dir: Path) -> dict:
    tips = {}
    for name in ("odds_check.json", "lookahead.json", "football_week.json", "games.json"):
        p = Path(out_dir) / name
        if not p.exists():
            continue
        try:
            rows = json.loads(p.read_text()).get("games", [])
        except ValueError:
            continue
        for g in rows:
            t = _tip_dt(g.get("tip_time")) if isinstance(g, dict) else None
            if t is not None:
                tips[_game_key(g.get("sport"), g.get("game"))] = t
    return tips


def sync_model_record(out_dir: Path, record: dict) -> bool:
    """Write the season / last-7 record into model.json (what the board and /locksai show as 'Season ... Last 7 days').
    record = {wins, losses, pushes, last7: {wins, losses, pushes}}. Returns True when the file changed."""
    p = Path(out_dir) / "model.json"
    if not p.exists():
        return False
    doc = json.loads(p.read_text())
    rec = {k: int(record.get(k, 0)) for k in RECORD_KEYS}
    rec["last7"] = {k: int(record.get("last7", {}).get(k, 0)) for k in RECORD_KEYS}
    if doc.get("record") == rec:
        return False
    doc["record"] = rec
    problems = validate("model", doc)
    if problems:
        raise ValueError("model.json failed validation: " + "; ".join(problems))
    _write_json(p, doc)
    return True


EXTRA_FLAG_SPORTS = ("NFL", "NCAAF", "UFC")
EXTRA_FLAG_CAP = {"NFL": 8, "NCAAF": 6, "UFC": 8}


def football_flags(fw_doc: dict) -> list[dict]:
    """model.json flags for NFL / NCAAF games in football_week.json: model line vs market line (home view for spreads),
    same layout as build_flags. All are informational (the football model has no adopted edge rule yet)."""
    out = []
    for g in fw_doc.get("games", []):
        sp = str(g.get("sport", "")).upper()
        if sp not in ("NFL", "NCAAF"):
            continue
        unit = SPORTS[sp.lower()].min_edge_points
        away, _, home = str(g["game"]).partition(" at ")
        m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*$", str(g.get("locksai_margin", "")))
        try:
            mod_sp, mkt_sp = float(m.group(1)), float(g["market_spread"])
            gap = abs(mod_sp - mkt_sp)
            if gap >= unit:
                out.append({"sport": sp, "game": g["game"].replace(" at ", " @ "), "model_line": signed_spread(mod_sp),
                            "market_line": signed_spread(mkt_sp), "gap": _num(gap, 1),
                            "note": f"spread (home view): model likes {home if mod_sp < mkt_sp else away}; informational only, not a flagged play"})
        except (AttributeError, TypeError, ValueError):
            pass
        if str(g.get("locksai_total", "")).strip().lower() == HIDDEN_TOTAL_TEXT and \
                str(g.get("sport", "")).upper() in FOOTBALL_SPORTS:
            try:
                mkt_t = float(g["market_total"])
            except (TypeError, ValueError, KeyError):
                mkt_t = None
            out.append({"sport": sp, "game": g["game"].replace(" at ", " @ "), "model_line": HIDDEN_TOTAL_TEXT,
                        "market_line": _num(mkt_t, 1), "gap": None, "note": HIDDEN_TOTAL_NOTE})
            continue
        try:
            mod_t, mkt_t = float(g["locksai_total"]), float(g["market_total"])
            gap = abs(mod_t - mkt_t)
            if gap >= unit * 2:
                if gap > FOOTBALL_TOTAL_MAX_GAP:   # implausible football total: hide the model number, keep a note
                    out.append({"sport": sp, "game": g["game"].replace(" at ", " @ "), "model_line": HIDDEN_TOTAL_TEXT,
                                "market_line": _num(mkt_t, 1), "gap": None, "note": HIDDEN_TOTAL_NOTE})
                    continue
                out.append({"sport": sp, "game": g["game"].replace(" at ", " @ "), "model_line": _num(mod_t, 1),
                            "market_line": _num(mkt_t, 1), "gap": _num(gap, 1),
                            "note": f"total: model likes the {'over' if mod_t > mkt_t else 'under'}; informational only, not a flagged play"})
        except (TypeError, ValueError):
            pass
    return out


def _price_to_prob(a, b):
    from .odds import no_vig
    try:
        return no_vig(float(a), float(b))[0]
    except Exception:
        return None


def ufc_flags(ufc_doc: dict) -> list[dict]:
    """model.json flags for UFC fights in ufc.json. model_line and market_line are win chances in percent (market is the
    no-vig chance from the median book prices); gap is in percentage points. Paper picks first, then fights where the
    raw model and the market differ by 15 points or more (informational)."""
    picks = {(p["fighter"], p["opponent"]) for p in ufc_doc.get("picks", [])}
    out = []
    for e in ufc_doc.get("events", []):
        for f in e.get("fights", []):
            pm_a = _price_to_prob(f["market_a"], f["market_b"]) if f["market_a"] not in ("-", "") else None
            try:
                pa = int(str(f["a_win_prob"]).rstrip("%")) / 100
            except ValueError:
                continue
            if pm_a is None:
                continue
            a_side = pa - pm_a >= 0
            name, opp = (f["fighter_a"], f["fighter_b"]) if a_side else (f["fighter_b"], f["fighter_a"])
            mp, kp = (pa, pm_a) if a_side else (1 - pa, 1 - pm_a)
            is_pick = (name, opp) in picks
            if not is_pick and abs(mp - kp) < 0.15:
                continue
            out.append({"sport": "UFC", "game": f"{f['fighter_a']} vs {f['fighter_b']}", "model_line": _num(100 * mp, 0),
                        "market_line": _num(100 * kp, 0), "gap": _num(100 * (mp - kp), 0),
                        "note": plain(f"moneyline win chance in percent: model likes {name}; "
                                      + ("paper pick, low confidence (see the UFC picks list)" if is_pick
                                         else "informational only, not a flagged play; a gap this large usually means missing information"))})
    out.sort(key=lambda x: (not x["note"].count("paper pick"), -abs(x["gap"])))
    return out[:EXTRA_FLAG_CAP["UFC"]]


_FILE_REF = re.compile(r"\s*\((?:see\s+)?[\w./-]+\.json[^)]*\)")


MOVE_MARKET_LABEL = {"total": "Total", "moneyline": "Moneyline", "spread": "Spread", "puck line": "Spread"}


def _pct_num(v):
    if v is None or v == "":
        return None
    try:
        return float(str(v).strip().rstrip("%"))
    except ValueError:
        return None


def move_public_from_public_feed(move: dict, pub: dict) -> str | None:
    """public_vs_sharp text for a move, built from the public.json row of the same game and the market that moved
    (total moves -> over/under split, moneyline moves -> moneyline split, spread / puck line -> spread split).
    None when the public feed has no row for the game (caller keeps the published text)."""
    away, _, home = str(move.get("game", "")).partition(" at ")
    market = str(move.get("market", "")).lower()
    label = MOVE_MARKET_LABEL.get(market)
    if not label or not home:
        return None
    if market == "total":
        from .movebook import posted_split
        t, m = _pct_num(pub.get("total_over_tickets")), _pct_num(pub.get("total_over_money"))
        if not posted_split(t, m):
            return "No public split for the total"
        t = t if t is not None else m
        txt = f"Total: {t:.0f}% of tickets and {(m if m is not None else t):.0f}% of money on the over"
        if m is not None:
            if m - t >= 10:
                txt += " (money heavier than tickets: bigger bettors lean the over)"
            elif t - m >= 10:
                txt += " (tickets heavier than money: bigger bettors lean the under)"
        return txt
    key = "ml" if market == "moneyline" else "spread"
    from .movebook import posted_split
    t, m = _pct_num(pub.get(f"{key}_tickets_home")), _pct_num(pub.get(f"{key}_money_home"))
    if not posted_split(t, m):
        return f"No public split for the {market}"
    t = t if t is not None else m
    m = m if m is not None else t
    fav, oth = (home, away) if t >= 50 else (away, home)
    tt = t if t >= 50 else 100 - t
    mm = m if t >= 50 else 100 - m
    txt = f"{label}: {tt:.0f}% of tickets and {mm:.0f}% of money on {fav}"
    if mm - tt >= 10:
        txt += " (money heavier than tickets: bigger bettors agree)"
    elif tt - mm >= 10:
        txt += f" (tickets heavier than money: bigger bettors lean {oth})"
    return txt


def fix_moves_public_text(out_dir: Path = DEFAULT_DIR) -> int:
    """moves.json hygiene on every run: public_vs_sharp describes the market that moved (a total move no longer shows
    the spread split), and 'Reason unknown' becomes a plain sentence. Uses public.json; idempotent.
    Also removes public-betting explanations unsupported by that market, here and in the week-ahead feed."""
    from .movebook import posted_split, reconcile_published_move
    out_dir = Path(out_dir)
    mp, pp = out_dir / "moves.json", out_dir / "public.json"
    pubs = {}
    if pp.exists():
        for g in json.loads(pp.read_text()).get("games", []):
            pubs[(str(g.get("sport", "")).upper(), g.get("game"))] = g
    pb_rows = None

    def playbook():
        nonlocal pb_rows
        if pb_rows is None:
            from .config import ROOT
            try:
                pb_rows = json.loads((ROOT / "history" / "playbook.json").read_text()).get("rows", [])
            except (OSError, ValueError, AttributeError):
                pb_rows = []
        return pb_rows

    count = 0
    for path in (mp, out_dir / "lookahead.json"):
        if not path.exists():
            continue
        raw = path.read_text()
        try:
            doc = json.loads(raw)
        except ValueError:
            if path == mp:
                raise
            continue
        n = 0
        keys = ["moves"] if path == mp else ["moves", "ufc_moves"]
        for key in keys:
            for mv in doc.get(key, []) or []:
                before = (mv.get("public_vs_sharp", ""), mv.get("why"), mv.get("play_note"))
                old = mv.get("public_vs_sharp", "") or ""
                if str(mv.get("why", "")).strip().lower() in ("reason unknown", "unknown"):
                    from .movebook import UNKNOWN_REASON
                    mv["why"] = UNKNOWN_REASON
                market = str(mv.get("market", "")).lower()
                label = MOVE_MARKET_LABEL.get(market)
                pub = pubs.get((str(mv.get("sport", "")).upper(), mv.get("game"))) if path == mp else None
                wrong_market = bool(label) and old.startswith(("Spread:", "Total:", "Moneyline:")) and not old.startswith(label + ":")
                if pub is None and label and path == mp and old == "Public split not available":
                    pub = {}
                if pub is not None and (wrong_market or old in ("Public split not available", "")):
                    new = move_public_from_public_feed(mv, pub)
                    if new and new != old:
                        mv["public_vs_sharp"] = new
                why = str(mv.get("why") or "")
                if any(k in why for k in ("public side", "reverse line movement", "sharp-money signal")):
                    # An explicit public.json row for this game and market takes precedence when it says no split.
                    if pub and label:
                        f = {"total": ("total_over_tickets", "total_over_money"),
                             "moneyline": ("ml_tickets_home", "ml_money_home")}.get(market, ("spread_tickets_home", "spread_money_home"))
                        if f[0] in pub and f[1] in pub and not posted_split(pub[f[0]], pub[f[1]]):
                            mv["public_vs_sharp"] = move_public_from_public_feed(
                                mv, {**pub, f[0]: "", f[1]: ""}) or mv.get("public_vs_sharp", "")
                        elif f[0] in pub and f[1] in pub and posted_split(pub[f[0]], pub[f[1]]):
                            # If the saved move lost its split but the public feed now has one, show that same-market split.
                            cur = str(mv.get("public_vs_sharp") or "")
                            if not cur.startswith(label + ":"):
                                mv["public_vs_sharp"] = move_public_from_public_feed(mv, pub) or cur
                    import copy
                    probe = copy.copy(mv)
                    # Load history only if a correction is actually needed.
                    reconcile_published_move(probe, [])
                    if probe != mv:
                        reconcile_published_move(mv, playbook())
                if (mv.get("public_vs_sharp", ""), mv.get("why"), mv.get("play_note")) != before:
                    n += 1
        if n:
            m = re.search(r"\n( +)\"", raw)
            indent = len(m.group(1)) if m else 2
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text(json.dumps(doc, indent=indent, ensure_ascii=False) + ("\n" if raw.endswith("\n") else ""))
            os.replace(tmp, path)
            count += n
    return count


def clean_health_text(out_dir: Path = DEFAULT_DIR) -> int:
    """health.json is shown on the site: remove internal file names (games.json, *.py) from its text. Idempotent."""
    p = Path(out_dir) / "health.json"
    if not p.exists():
        return 0
    from .health import no_file_names, plain_change
    doc = json.loads(p.read_text())
    n = 0
    for c in doc.get("changes", []) if isinstance(doc.get("changes"), list) else []:
        if isinstance(c, dict) and isinstance(c.get("change"), str):
            nc, nr = plain_change(no_file_names(c["change"]), no_file_names(str(c.get("reason", ""))))
            if (nc, nr) != (c["change"], c.get("reason", "")):
                c["change"], c["reason"] = nc, nr
                n += 1

    def walk(o):
        nonlocal n
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(v, str) and (".json" in v or ".py" in v):
                    nv = no_file_names(v)
                    if nv != v:
                        o[k] = nv
                        n += 1
                else:
                    walk(v)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                if isinstance(v, str) and (".json" in v or ".py" in v):
                    nv = no_file_names(v)
                    if nv != v:
                        o[i] = nv
                        n += 1
                else:
                    walk(v)
    walk(doc)
    if n:
        _write_json(p, doc)
    return n


def normalize_model_flags(flags: list[dict]) -> list[dict]:
    """model.json flags hygiene, applied on every run: spread flags (every sport) get signed home-view text for
    model_line and market_line ('-0.9', '+5.5'); internal file names such as '(see ufc.json picks)' are removed from
    notes. Returns new list (input unchanged)."""
    out = []
    for f in flags:
        f = dict(f)
        if str(f.get("note", "")).startswith("spread"):
            for k in ("model_line", "market_line"):
                if f.get(k) not in (None, "") and not isinstance(f.get(k), str):
                    f[k] = signed_spread(f[k])
                elif isinstance(f.get(k), str) and re.fullmatch(r"\d+(?:\.\d+)?", f[k]):
                    f[k] = "+" + f[k]   # a positive spread written without its sign
        note = str(f.get("note", ""))
        if ".json" in note:
            new = _FILE_REF.sub("", note)
            if ".json" in new:
                new = new.replace("ufc.json picks", "the UFC picks list")
                new = re.sub(r"\b\w+\.json\b", "the feed", new)
            f["note"] = plain(new).replace(" ;", ";").strip()
        out.append(f)
    return out


def suppress_implausible_football_totals(out_dir: Path = DEFAULT_DIR) -> dict:
    """football_week.json / games.json: when a football (NFL, NCAAF) locksAI total is more than 12 points from the market
    total, replace locksai_total with 'not shown'. Example: Navy at Army Dec 12, locksAI 55.2 vs market 37.5. The ratings
    are fine (league scoring average about 26 points a team; both academies score near that), but the market prices this
    rivalry far lower, and the NCAAF total model has no market blend (calibration total_weight 0), so the number is hidden
    rather than shown as a signal. Idempotent; writes only on change."""
    out_dir = Path(out_dir)
    stats = {}
    for name in ("football_week.json", "games.json"):
        p = out_dir / name
        if not p.exists():
            continue
        doc = json.loads(p.read_text())
        n = 0
        for g in doc.get("games", []):
            if football_total_implausible(g.get("sport"), g.get("locksai_total"), g.get("market_total")):
                g["locksai_total"] = HIDDEN_TOTAL_TEXT
                n += 1
        if n:
            _write_json(p, doc)
        stats[name] = n
    return stats


def refresh_extra_flags(out_dir: Path = DEFAULT_DIR) -> dict:
    """Rewrite the NFL / NCAAF / UFC part of model.json flags from football_week.json and ufc.json (the NBA, NHL and NCAAB
    flags from the model run are kept as they are). Idempotent. Returns counts per sport."""
    out_dir = Path(out_dir)
    p = out_dir / "model.json"
    if not p.exists():
        return {}
    doc = json.loads(p.read_text())
    keep = [f for f in doc.get("flags", []) if str(f.get("sport", "")).upper() not in EXTRA_FLAG_SPORTS]
    new = []
    fwp, up = out_dir / "football_week.json", out_dir / "ufc.json"
    if fwp.exists():
        ff = sorted(football_flags(json.loads(fwp.read_text())), key=lambda x: -(x["gap"] or 0))
        for sp in ("NFL", "NCAAF"):
            new += [f for f in ff if f["sport"] == sp][:EXTRA_FLAG_CAP[sp]]
    if up.exists():
        new += ufc_flags(json.loads(up.read_text()))
    final = normalize_model_flags(keep + new)
    if doc.get("flags") == final:
        return {sp: sum(1 for f in new if f["sport"] == sp) for sp in EXTRA_FLAG_SPORTS}
    doc["flags"] = final
    problems = validate("model", doc)
    if problems:
        raise ValueError("model.json failed validation: " + "; ".join(problems))
    _write_json(p, doc)
    return {sp: sum(1 for f in new if f["sport"] == sp) for sp in EXTRA_FLAG_SPORTS}


def refresh_edge_and_leans(out_dir: Path = DEFAULT_DIR, now: dt.datetime | None = None) -> dict:
    """Recompute games.json edge_* fields (edge_rank.py) and model.json totals_leans (totals_leans.py). Each part fails
    softly: a ranking problem must never stop the feeds. Leans are logged for tracking only for the real data repo."""
    out_dir = Path(out_dir)
    stats = {}
    try:
        from .edge_rank import rank_feed
        stats["edge_rank"] = rank_feed(out_dir, now)
    except Exception as e:
        stats["edge_rank"] = f"skipped: {e!r}"[:160]
    try:
        from . import totals_leans
        real = out_dir.resolve() == Path(DEFAULT_DIR).resolve()
        stats["totals_leans"] = totals_leans.refresh_totals_leans(out_dir, totals_leans.LOG_FILE if real else None, now)
    except Exception as e:
        stats["totals_leans"] = f"skipped: {e!r}"[:160]
    try:  # player-props Under check (tracking only): log today's props as Unders for nightly box-score grading
        from . import props_under
        real = out_dir.resolve() == Path(DEFAULT_DIR).resolve()
        stats["props_under"] = props_under.refresh(out_dir, props_under.LOG_FILE if real else None, now)
    except Exception as e:
        stats["props_under"] = f"skipped: {e!r}"[:160]
    return stats



def align_injury_coverage(out_dir: Path) -> int:
    """health.json injury coverage used monitor tilt files named by the run date. After today's games start, the board
    can be tomorrow-only while those tilt files still list today, so coverage showed 0 even when injuries.json had notes
    for the board. Count board games whose injuries.json row has notes, and raise the published count to that."""
    out_dir = Path(out_dir)
    hp, gp, ip = out_dir / "health.json", out_dir / "games.json", out_dir / "injuries.json"
    if not (hp.exists() and gp.exists() and ip.exists()):
        return 0
    try:
        health = json.loads(hp.read_text())
        board = json.loads(gp.read_text()).get("games", [])
        injuries = json.loads(ip.read_text()).get("games", [])
    except (OSError, ValueError):
        return 0
    cov = health.get("coverage")
    if not isinstance(cov, dict) or not board:
        return 0
    keys = {_game_key(g.get("sport"), g.get("game")) for g in board}
    noted = set()
    for row in injuries:
        if not isinstance(row, dict) or not row.get("notes"):
            continue
        key = _game_key(row.get("sport"), row.get("game"))
        if key in keys:
            noted.add(key)
    current = int(cov.get("games_with_injury_data") or 0)
    fixed = min(len(noted), len(board))
    if fixed <= current:
        return 0
    cov["games_with_injury_data"] = fixed
    _write_json(hp, health)
    return fixed - current


def finalize_feeds(out_dir: Path = DEFAULT_DIR, now: dt.datetime | None = None) -> dict:
    """What every pipeline run does last: drop started games, started UFC picks, re-derive the NFL / NCAAF / UFC model
    flags. Returns the prune counts plus 'extra_flags' counts."""
    out_dir = Path(out_dir)
    now = now or dt.datetime.now(dt.timezone.utc)
    stats = prune_started_feeds(out_dir, now)
    up = out_dir / "ufc.json"
    if up.exists():
        doc = json.loads(up.read_text())
        picks = doc.get("picks")
        if picks:
            keep = [x for x in picks if (_tip_dt(x.get("fight_time")) or now + dt.timedelta(days=1)) > now]
            if len(keep) != len(picks):
                doc["picks"] = keep
                if not keep:
                    doc["picks_note"] = "No UFC pick: every earlier pick has started and nothing else passes the edge checks."
                _write_json(up, doc)
                stats["ufc_picks_dropped"] = len(picks) - len(keep)
    stats["injury_coverage_fixed"] = align_injury_coverage(out_dir)
    stats["moves_public_text_fixed"] = fix_moves_public_text(out_dir)
    stats["health_text_cleaned"] = clean_health_text(out_dir)
    stats["hidden_football_totals"] = suppress_implausible_football_totals(out_dir)
    stats["extra_flags"] = refresh_extra_flags(out_dir)
    stats.update(refresh_edge_and_leans(out_dir, now))
    try:  # tracking DB game names follow the board's away/home order (real data repo only)
        if out_dir.resolve() == Path(DEFAULT_DIR).resolve():
            from . import tracking
            board = []
            for name in ("games.json", "football_week.json"):
                bp = out_dir / name
                if bp.exists():
                    board += json.loads(bp.read_text()).get("games", [])
            stats["tracked_renamed"] = tracking.align_tracked_games_to_board(board)
    except Exception as e:
        stats["tracked_renamed"] = f"skipped: {e!r}"[:160]
    return stats


EMPTY_STATE_TEXT = {
    "NFL": "No NFL games with a locksAI projection in this window. The next slate appears here once the books post lines.",
    "NCAAF": "No NCAAF games with a locksAI projection in this window (bowl season: many bowl games are not rated or priced "
             "until closer to kickoff). Check back, or see the board for scores.",
}


def football_empty_state(games: list[dict]) -> dict:
    """{'NFL': text or '', 'NCAAF': text or ''}: a message for each football league that has no game in the window."""
    have = {str(g.get("sport", "")).upper() for g in games}
    return {sp: ("" if sp in have else txt) for sp, txt in EMPTY_STATE_TEXT.items()}


# ============================================================================= extra feeds (plain-text strings)
# injuries.json, moves.json, results.json, public.json, health.json. Every value the site renders is a plain string;
# counts are integers. validate_extra() enforces the key layout, plain text, no HTML and nothing secret-looking.
INJ_GAME_KEYS = ["sport", "game", "notes"]
INJ_NOTE_KEYS = ["team", "player", "status", "play_prob", "impact"]
MOVE_KEYS = ["sport", "game", "detected_at", "tip_time", "market", "from", "to", "change", "why", "public_vs_sharp",
             "model_view", "play_note"]
OPEN_KEYS = ["sport", "game", "tip_time", "side", "open_line", "current_line", "locksai_line", "gap", "price",
             "still_available", "note"]
PUBLIC_KEYS = ["sport", "game", "tip_time", "spread_tickets_home", "spread_money_home", "ml_tickets_home",
               "ml_money_home", "total_over_tickets", "total_over_money", "note"]
REC_KEYS = ["wins", "losses", "pushes", "units", "roi"]
CLOSING_KEYS = ["sport", "game", "start_time", "snapshot_at", "minutes_before_start", "books_quoted", "close_spread_home",
                "close_spread_odds_home", "close_spread_odds_away", "close_total", "close_over_odds", "close_under_odds",
                "close_ml_home", "close_ml_away", "close_win_prob_home"]
RECENT_KEYS = ["date", "sport", "game", "pick", "result", "clv", "category", "units"]
RECENT_OPTIONAL = ("note", "close_line", "close_price")   # close_line / close_price added 2026-12-15 (PICKS_FORMAT.md)
RESULTS_BASE_KEYS = ["updated_at", "record", "last7", "by_sport", "clv_avg", "recent", "lessons", "move_playbook"]
RESULTS_NEW_KEYS = ["record_label", "records"]
RESULTS_ALERT_KEY = ["open_bet_alerts"]
SCORE_KEYS = ["plays", "wins", "losses", "pushes", "units", "roi", "clv_pct", "clv_plays", "units_sized", "staked_sized"]
SCORE_OPTIONAL = ("clv_pct_excl_ties", "clv_unchanged", "avg_clv_ev_pct")
OPEN_ALERT_KEYS = ["sport", "game", "tip_time", "bet", "line", "price", "book", "reason", "confidence", "alerted_at"]
RECORD_CATEGORIES = ("daily_picks", "flagged_plays", "move_signals", "opening_value_signals", "bet_alerts", "totals_leans")
CAT_KEYS = ["label", "plays", "wins", "losses", "pushes", "units", "roi", "last7"]
PLAYBOOK_KEYS = ["type", "sport", "samples", "follow_win_pct", "fade_win_pct", "note"]
SOURCE_KEYS = ["name", "status", "last_ok", "note"]
COVERAGE_KEYS = ["games_total", "games_with_injury_data", "games_with_opening_line", "games_with_public_split",
                 "games_with_goalie_or_lineup_info", "note"]
COVERAGE_INTS = ("games_total", "games_with_injury_data", "games_with_opening_line", "games_with_public_split",
                 "games_with_goalie_or_lineup_info")
HISTORY_KEYS = ["backtest_games", "seasons", "settled_picks", "settled_moves"]
CHANGE_KEYS = ["date", "change", "reason"]
PROP_KEYS_OLD = ["sport", "game", "player", "stat", "projection", "market_line", "edge", "note"]
PROP_KEYS = ["sport", "game", "player", "stat", "projection", "market_line", "line", "side", "price", "book",
             "model_projection", "edge", "label", "note"]
PROP_STRS = [k for k in PROP_KEYS if k not in ("line", "model_projection")]
CAPS = {"props": 1500, "moves": 40, "opening_value": 20, "recent": 120, "lessons": 16, "move_playbook": 80, "games": 400}


def _is_plain(v) -> bool:
    return isinstance(v, str) and plain(v) == v


def _strs(obj: dict, keys: list[str], where: str, e: list, ints: tuple = ()):
    _check(isinstance(obj, dict) and list(obj) == keys, f"{where}: keys {list(obj) if isinstance(obj, dict) else obj}", e)
    if not isinstance(obj, dict):
        return
    for k in keys:
        if k in ints:
            _check(isinstance(obj.get(k), int) and not isinstance(obj.get(k), bool), f"{where}.{k} int", e)
        else:
            _check(_is_plain(obj.get(k)), f"{where}.{k} plain string", e)


def validate_extra(name: str, doc: dict) -> list[str]:
    e: list[str] = []
    _check(isinstance(doc.get("updated_at"), str) and doc["updated_at"].endswith("Z"), f"{name}: updated_at", e)
    if name == "injuries":
        _check(list(doc) == ["updated_at", "games"], "injuries: top keys", e)
        _check(len(doc.get("games", [])) <= CAPS["games"], "injuries: too many games", e)
        for i, g in enumerate(doc.get("games", [])):
            _check(list(g) == INJ_GAME_KEYS, f"injuries.games[{i}] keys", e)
            for k in ("sport", "game"):
                _check(_is_plain(g.get(k)), f"injuries.games[{i}].{k}", e)
            for j, n in enumerate(g.get("notes", [])):
                _strs(n, INJ_NOTE_KEYS, f"injuries.games[{i}].notes[{j}]", e)
    elif name == "moves":
        _check(list(doc) == ["updated_at", "moves", "opening_value"], "moves: top keys", e)
        _check(len(doc.get("moves", [])) <= CAPS["moves"], "moves: cap", e)
        _check(len(doc.get("opening_value", [])) <= CAPS["opening_value"], "opening_value: cap", e)
        for i, m in enumerate(doc.get("moves", [])):
            _strs(m, MOVE_KEYS, f"moves[{i}]", e)
        for i, m in enumerate(doc.get("opening_value", [])):
            _strs(m, OPEN_KEYS, f"opening_value[{i}]", e)
    elif name == "public":
        _check(list(doc) == ["updated_at", "games"], "public: top keys", e)
        for i, g in enumerate(doc.get("games", [])):
            _strs(g, PUBLIC_KEYS, f"public.games[{i}]", e)
            for k in PUBLIC_KEYS[3:9]:
                _check(g.get(k) == "" or re.fullmatch(r"\d{1,3}%", str(g.get(k, "x"))) is not None, f"public.games[{i}].{k} pct", e)
    elif name == "results":
        _keys = [k for k in doc if k not in RESULTS_OPTIONAL]
        _check(_keys in (RESULTS_BASE_KEYS, RESULTS_BASE_KEYS + RESULTS_NEW_KEYS,
                                  RESULTS_BASE_KEYS + RESULTS_NEW_KEYS + RESULTS_ALERT_KEY),
               f"results: top keys {list(doc)}", e)
        for _k in ("trials", "model_compare"):
            _check(_k not in doc or (isinstance(doc[_k], dict) and _is_plain(doc[_k].get("model_version"))), f"results.{_k}", e)
        if "timing_guide" in doc:
            _check(isinstance(doc["timing_guide"], list) and len(doc["timing_guide"]) <= 24, "results.timing_guide", e)
            for i, g in enumerate(doc["timing_guide"] if isinstance(doc["timing_guide"], list) else []):
                _strs(g, ["sport", "market", "when", "why", "confidence"], f"results.timing_guide[{i}]", e)
        if "market_study" in doc:
            ms = doc["market_study"]
            _check(isinstance(ms, dict) and list(ms) == ["asof", "note", "live_rules", "tested", "line_accuracy"], "results.market_study keys", e)
            if isinstance(ms, dict):
                _check(_is_plain(ms.get("asof")) and _is_plain(ms.get("note")), "results.market_study text", e)
                _check(isinstance(ms.get("live_rules"), list) and len(ms["live_rules"]) <= 16, "results.market_study.live_rules", e)
                for i, g in enumerate(ms.get("live_rules") or []):
                    _strs(g, ["key", "label", "effect", "status", "sports", "text", "evidence"], f"results.market_study.live_rules[{i}]", e)
                _check(isinstance(ms.get("tested"), list) and len(ms["tested"]) <= 60, "results.market_study.tested", e)
                for i, g in enumerate(ms.get("tested") or []):
                    _strs(g, ["rule", "sport", "bets", "record", "units", "roi", "verdict"], f"results.market_study.tested[{i}]", e)
                for i, g in enumerate(ms.get("line_accuracy") or []):
                    _strs(g, ["sport", "games", "spread_error_open", "spread_error_close", "avg_move_points"], f"results.market_study.line_accuracy[{i}]", e)
        if "scorecard" in doc:
            sc = doc["scorecard"]
            _check(isinstance(sc, dict) and list(sc) == ["note", "categories"], "results.scorecard keys", e)
            for c, v in ((sc.get("categories") or {}) if isinstance(sc, dict) else {}).items():
                _check(list(v) == ["label", "status", "status_note", "combined", "by_sport"], f"results.scorecard.{c} keys", e)
                _check(v.get("status") in ("picks", "tracking only", "trial"), f"results.scorecard.{c}.status", e)
                for s, rr in [("combined", v.get("combined") or {})] + list((v.get("by_sport") or {}).items()):
                    base_rr = {k: val for k, val in (rr or {}).items() if k not in SCORE_OPTIONAL}
                    _strs(base_rr, SCORE_KEYS, f"results.scorecard.{c}.{s}", e, ints=("plays", "wins", "losses", "pushes", "clv_plays"))
        if "calibration" in doc:
            _cal = doc["calibration"]
            _check(isinstance(_cal, dict) and isinstance(_cal.get("sports"), dict) and _is_plain(_cal.get("note"))
                   and isinstance(_cal.get("summary"), dict) and _is_plain(_cal["summary"].get("verdict")), "results.calibration", e)
            for _s, _v in (_cal.get("sports") or {}).items() if isinstance(_cal, dict) else []:
                _check(isinstance(_v, dict) and _is_plain(_v.get("summary")) and isinstance(_v.get("markets"), dict), f"results.calibration.sports.{_s}", e)
        if "open_bet_alerts" in doc:
            _check(isinstance(doc["open_bet_alerts"], list) and len(doc["open_bet_alerts"]) <= 12, "results.open_bet_alerts", e)
            for i, r in enumerate(doc["open_bet_alerts"] if isinstance(doc["open_bet_alerts"], list) else []):
                _strs(r, OPEN_ALERT_KEYS, f"results.open_bet_alerts[{i}]", e)
        if "records" in doc:
            _check(_is_plain(doc.get("record_label")) and doc.get("record_label"), "results.record_label", e)
            _check(list(doc["records"]) == list(RECORD_CATEGORIES), "results.records: categories", e)
            for c, r in doc["records"].items():
                _strs(r, CAT_KEYS, f"results.records.{c}", e, ints=("plays", "wins", "losses", "pushes"))
        _strs(doc.get("record", {}), REC_KEYS, "results.record", e, ints=("wins", "losses", "pushes"))
        _strs(doc.get("last7", {}), REC_KEYS, "results.last7", e, ints=("wins", "losses", "pushes"))
        for s, r in (doc.get("by_sport") or {}).items():
            _strs(r, REC_KEYS, f"results.by_sport.{s}", e, ints=("wins", "losses", "pushes"))
        _check(_is_plain(doc.get("clv_avg")), "results.clv_avg", e)
        _check(len(doc.get("recent", [])) <= CAPS["recent"], "results.recent cap", e)
        for i, r in enumerate(doc.get("recent", [])):
            base = {k: v for k, v in r.items() if k not in RECENT_OPTIONAL}
            if "category" in r:
                _strs(base, RECENT_KEYS, f"results.recent[{i}]", e)
                _check(r["category"] in RECORD_CATEGORIES, f"results.recent[{i}].category", e)
                for k in RECENT_OPTIONAL:
                    _check(k not in r or _is_plain(r[k]), f"results.recent[{i}].{k}", e)
            else:
                _strs(base, RECENT_KEYS[:6], f"results.recent[{i}]", e)
        _check(all(_is_plain(x) for x in doc.get("lessons", [])) and len(doc.get("lessons", [])) <= CAPS["lessons"],
               "results.lessons", e)
        _check(len(doc.get("move_playbook", [])) <= CAPS["move_playbook"], "results.move_playbook cap", e)
        for i, r in enumerate(doc.get("move_playbook", [])):
            _strs(r, PLAYBOOK_KEYS, f"results.move_playbook[{i}]", e, ints=("samples",))
    elif name == "closing":
        _check(list(doc) == ["updated_at", "note", "games"], "closing: top keys", e)
        _check(isinstance(doc.get("games"), list) and len(doc["games"]) <= 400, "closing: games cap", e)
        _check(_is_plain(doc.get("note")), "closing.note", e)
        for i, g in enumerate(doc.get("games", []) if isinstance(doc.get("games"), list) else []):
            _check(list(g) == CLOSING_KEYS, f"closing.games[{i}] keys {list(g)}", e)
            for k in ("sport", "game", "start_time", "snapshot_at"):
                _check(_is_plain(g.get(k)), f"closing.games[{i}].{k}", e)
            for k in CLOSING_KEYS[4:]:
                _check(g.get(k) is None or (isinstance(g.get(k), (int, float)) and not isinstance(g.get(k), bool)), f"closing.games[{i}].{k} number", e)
    elif name == "pregame":
        _check(list(doc) == ["updated_at", "checks"], "pregame: top keys", e)
        _check(len(doc.get("checks", [])) <= 60, "pregame: cap", e)
        for i, c in enumerate(doc.get("checks", [])):
            _strs(c, PREGAME_KEYS, f"pregame.checks[{i}]", e)
            _check(c.get("status") in ("ok", "pulled", "downgraded"), f"pregame.checks[{i}].status", e)
    elif name == "health":
        _check(list(doc) == ["updated_at", "sources", "coverage", "history", "clv", "changes", "next_improvements"],
               f"health: top keys {list(doc)}", e)
        for i, s in enumerate(doc.get("sources", [])):
            _keys = SOURCE_KEYS + (["status_label"] if isinstance(s, dict) and "status_label" in s else [])
            _strs(s, _keys, f"health.sources[{i}]", e)
            _check(s.get("status") in ("ok", "degraded", "down", "unavailable", "Using saved data"), f"health.sources[{i}].status", e)
        _strs(doc.get("coverage", {}), COVERAGE_KEYS, "health.coverage", e, ints=COVERAGE_INTS)
        _strs(doc.get("history", {}), HISTORY_KEYS, "health.history", e,
              ints=("backtest_games", "settled_picks", "settled_moves"))
        _strs(doc.get("clv", {}), ["avg", "samples", "note"], "health.clv", e, ints=("samples",))
        _check(len(doc.get("changes", [])) <= 10, "health.changes cap", e)
        for i, c in enumerate(doc.get("changes", [])):
            _strs(c, CHANGE_KEYS, f"health.changes[{i}]", e)
        _check(all(_is_plain(x) for x in doc.get("next_improvements", [])), "health.next_improvements", e)
    elif name == "player_props":
        _check(list(doc) == ["updated_at", "props"], "player_props: top keys", e)
        _check(len(doc.get("props", [])) <= CAPS["props"], "player_props: cap", e)
        for i, p in enumerate(doc.get("props", [])):
            if list(p) == PROP_KEYS_OLD:
                _strs(p, PROP_KEYS_OLD, f"player_props[{i}]", e)
            else:
                _check(list(p) == PROP_KEYS, f"player_props[{i}]: keys {list(p)}", e)
                for k in PROP_STRS:
                    _check(_is_plain(p.get(k)), f"player_props[{i}].{k} plain string", e)
                for k in ("line", "model_projection"):
                    _check(p.get(k) is None or (isinstance(p.get(k), (int, float)) and not isinstance(p.get(k), bool)),
                           f"player_props[{i}].{k} number", e)
                _check(p.get("side") in ("Over", "Under", ""), f"player_props[{i}].side", e)
                _check((p.get("line") is None) == (p.get("side") == ""), f"player_props[{i}] line/side pair", e)
                _check(p.get("price") == "" or re.fullmatch(r"[+-]\d{3,4}", str(p.get("price"))) is not None,
                       f"player_props[{i}].price", e)
                _check(bool(p.get("label")) and bool(p.get("edge")), f"player_props[{i}] label/edge", e)
            _check(re.fullmatch(r"-?\d+(\.\d)?", str(p.get("projection", "x"))) is not None, f"player_props[{i}].projection number text", e)
    elif name == "lookahead":
        from . import lookahead as la
        _check(list(doc) == la.TOP_KEYS, f"lookahead: top keys {list(doc)}", e)
        _check(_is_plain(doc.get("note")), "lookahead.note", e)
        for k in ("horizon_days", "games_by_sport"):
            _check(isinstance(doc.get(k), dict) and all(_is_plain(v) for v in doc[k].values()), f"lookahead.{k}", e)
        _check(len(doc.get("games", [])) <= la.MAX_GAMES, "lookahead.games cap", e)
        for i, g in enumerate(doc.get("games", [])):
            if isinstance(g, dict) and list(g) == la.GAME_KEYS + la.NOTE_KEYS:
                _strs({k: g[k] for k in la.GAME_KEYS}, la.GAME_KEYS, f"lookahead.games[{i}]", e)
                for k in la.NOTE_KEYS:
                    _check(_is_plain(g.get(k)) and len(g.get(k) or "") <= 600, f"lookahead.games[{i}].{k} plain string", e)
            else:
                _strs(g, la.GAME_KEYS, f"lookahead.games[{i}]", e)
            _check(g.get("lookahead") == "yes", f"lookahead.games[{i}].lookahead marker", e)
        for i, g in enumerate(doc.get("ufc", [])):
            _strs(g, la.UFC_KEYS, f"lookahead.ufc[{i}]", e)
            _check(g.get("lookahead") == "yes", f"lookahead.ufc[{i}].lookahead marker", e)
        for sec, keys in (("moves", MOVE_KEYS + ["days_ahead"]), ("ufc_moves", MOVE_KEYS), ("opening_value", OPEN_KEYS)):
            for i, m in enumerate(doc.get(sec, [])):
                _strs(m, keys, f"lookahead.{sec}[{i}]", e)
    else:
        e.append(f"unknown feed {name}")
    blob = json.dumps(doc)
    _check(not _SECRETISH.search(blob), f"{name}: secret-looking text", e)
    _check("<" not in blob and ">" not in blob, f"{name}: HTML", e)
    return e


def write_extra(out_dir: Path, docs: dict[str, dict]) -> dict[str, Path]:
    """Validate then atomically write extra feeds. Raises ValueError (writing nothing) if any doc is invalid."""
    problems = [p for n, d in docs.items() for p in validate_extra(n, d)]
    if problems:
        raise ValueError("extra feed failed validation: " + "; ".join(problems[:20]))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, doc in docs.items():
        p = out_dir / f"{name}.json"
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
        os.replace(tmp, p)
        paths[name] = p
    return paths
