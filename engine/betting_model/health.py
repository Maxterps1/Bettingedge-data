"""health.json: source status, data coverage, history size, CLV and recent algorithm changes (plain text)."""
from __future__ import annotations

import datetime as dt
import json
import re
from zoneinfo import ZoneInfo

from .config import REPORTS, ROOT
from .fetch import FAILURES, SUCCESSES

TZ = ZoneInfo("America/Los_Angeles")
STATE = ROOT / "history" / "source_status.json"
CHANGELOG = ROOT / "CHANGELOG.md"
# display name -> substrings of fetch source labels that belong to it
SOURCES = {
    "ESPN scoreboards and scores": ["scoreboard"],
    "ESPN injury reports (NBA, NHL)": ["injuries"],
    "ESPN box scores (player minutes)": ["box score"],
    "ESPN game summaries (goalie stats, BPI)": ["summary", "BPI"],
    "Action Network odds, openers and public splits": ["Action Network"],
    "Daily Faceoff starting goalies": ["Daily Faceoff"],
    "NHL official API": ["NHL official", "nhl_api"],
    "MoneyPuck expected goals": ["MoneyPuck"],
    "BartTorvik T-Rank": ["T-Rank", "BartTorvik", "barttorvik"],
    "bettingedge.grok.me public pages": ["bettingedge"],
    "FanDuel Sportsbook direct (lines and props)": ["FanDuel Sportsbook direct"],
    "NBA official injury report": ["NBA official injury"],
    "stats.nba.com (NBA pace and efficiency)": ["stats.nba.com"],
    "ScoresAndOdds public splits (cross-check)": ["ScoresAndOdds"],
    "Open-Meteo weather and geocoding (football)": ["Open-Meteo"],
    "ESPN UFC fight cards and results": ["ESPN UFC"],
}
# Intentionally unused (blocked, paid, or not depended on). Status is 'unavailable'
# so the site only alerts on degraded/down for sources we actually need.
ALWAYS_DOWN = {"Caesars Sportsbook direct feed": "blocks scripts (HTTP 403); Caesars game lines come via Action Network instead",
               "DraftKings Sportsbook direct feed": "blocks scripts (HTTP 403); DraftKings lines come via Action Network and ESPN",
               "VSIN DraftKings betting splits": "blocks scripts (HTTP 403); Action Network splits are used",
               "KenPom": "paywalled; not used"}


def _now_pt() -> str:
    return dt.datetime.now(TZ).strftime("%b %-d, %-I:%M %p PT")


def update_status(extra_ok: list[str] = (), extra_fail: dict[str, str] | None = None) -> dict:
    """Merge this run's fetch successes/failures into history/source_status.json."""
    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    now_iso = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    oks = list(SUCCESSES) + list(extra_ok)
    fails = [(f["source"], str(f["error"])) for f in FAILURES] + list((extra_fail or {}).items())
    for name, keys in SOURCES.items():
        s = st.setdefault(name, {})
        hit_ok = any(any(k.lower() in o.lower() for k in keys) for o in oks)
        hit_fail = [err for src, err in fails if any(k.lower() in src.lower() for k in keys)]
        if hit_ok:
            s["last_ok"], s["last_ok_pt"] = now_iso, _now_pt()
        if hit_fail:
            s["last_fail"], s["last_error"] = now_iso, hit_fail[0][:80]
        elif hit_ok:
            s.pop("last_error", None)
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, indent=1))
    return st


def _status(s: dict) -> tuple[str, str]:
    now = dt.datetime.now(dt.timezone.utc)
    ok = s.get("last_ok")
    age_h = (now - dt.datetime.fromisoformat(ok)).total_seconds() / 3600 if ok else None
    failed_last = s.get("last_fail") and (not ok or s["last_fail"] >= ok)
    if age_h is None:
        return "down", "no successful fetch recorded yet"
    if failed_last:
        return ("degraded" if age_h < 24 else "down"), f"latest fetch failed ({s.get('last_error', 'error')}); cached copy used"
    if age_h > 36:
        return "degraded", "not refreshed in the last 36 hours"
    return "ok", "cached between runs; refreshed when stale"


def changes(limit: int = 10) -> list[dict]:
    """CHANGELOG.md lines of the form '- YYYY-MM-DD | change | reason', newest first."""
    out = []
    if CHANGELOG.exists():
        for line in CHANGELOG.read_text().splitlines():
            m = re.match(r"^- (\d{4}-\d{2}-\d{2}) \| (.+?) \| (.+)$", line.strip())
            if m:
                out.append({"date": m.group(1), "change": _clean(m.group(2)), "reason": _clean(m.group(3))})
    return sorted(out, key=lambda c: c["date"], reverse=True)[:limit]


FEED_WORDS = {"games": "the games feed", "model": "the model feed", "results": "the results feed",
              "ufc": "the UFC feed", "football_week": "the football week feed", "odds_check": "the odds check feed",
              "picks": "the picks feed", "moves": "the line moves feed", "public": "the public money feed",
              "injuries": "the injuries feed", "player_props": "the player props feed", "health": "the health feed",
              "status": "the status feed", "manifest": "the manifest", "calibration": "the calibration file"}


def no_file_names(s: str) -> str:
    """Replace internal file and script names (games.json, betting_model/edge_rank.py, best_bets.py) with plain words.
    health.json is shown on the site's health page."""
    s = re.sub(r"\b(?:[\w.-]+/)*(\w+)\.json\b", lambda m: FEED_WORDS.get(m.group(1).lower(), "the data feed"), s)
    s = re.sub(r"\b(?:betting_model|ci|tests|history|alerts|bets|inputs|reports|engine)/", "", s)   # code folder prefixes
    s = re.sub(r"\b(\w+)\.py\b", lambda m: m.group(1).replace("_", " "), s)
    s = re.sub(r"\b(?:[\w-]+/)*(\w+)\.sqlite\b", "the tracking database", s)
    s = re.sub(r"\bthe the\b", "the", s)
    for k, w in FEED_WORDS.items():          # bare 'odds_check notes' style mentions of a feed
        if "_" in k:
            s = re.sub(rf"\b{k}\b(?!\.\w)(?!\s+(?:feed|money))", w, s)
    return s


def _clean(s: str) -> str:
    from .feed import plain
    s = no_file_names(s)
    s = s.replace("->", "to").replace(">=", "at least ").replace("<", "under ").replace(">", "over ")
    s = s.replace("not-a-number", "a missing number").replace("NaN", "a missing number")
    s = re.sub(r"\bpandas\b", "the data table", s, flags=re.I)
    return plain(s)


def _coverage_block(coverage: dict) -> dict:
    from .feed import plain
    n = int(coverage.get("games_total", 0) or 0)
    note = coverage.get("note") or (
        f"{n} games in games.json (today and tomorrow, Pacific). "
        "The other counts are how many of those games have each kind of data.")
    out = {k: int(coverage.get(k, 0) or 0) for k in
           ("games_total", "games_with_injury_data", "games_with_opening_line",
            "games_with_public_split", "games_with_goalie_or_lineup_info")}
    out["note"] = plain(no_file_names(note))
    return out


def backtest_games() -> tuple[int, str]:
    n = 0
    files = sorted(REPORTS.glob("backtest_*.json"))
    if files:
        res = json.loads(files[-1].read_text()).get("results", {})
        for r in res.values():
            for k in ("tuning_season", "test_season"):
                v = r.get(k, {})
                n += int(v.get("games", v.get("n", 0)) or 0) if isinstance(v, dict) else 0
    if n == 0:
        files = sorted(REPORTS.glob("injury_backtest_*.json"))
        if files:
            for r in json.loads(files[-1].read_text()).values():
                if isinstance(r, dict) and "train_without" in r:
                    n += r["train_without"]["n"] + r["test_without"]["n"]
    return n, "2025-26 (tuning) and 2026-27 to date (out-of-sample test)"


def build(coverage: dict, summary: dict, next_improvements: list[str]) -> dict:
    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    sources = []
    for name in SOURCES:
        status, note = _status(st.get(name, {}))
        sources.append({"name": name, "status": status, "last_ok": st.get(name, {}).get("last_ok_pt", ""), "note": _clean(note)})
    for name, note in ALWAYS_DOWN.items():
        sources.append({"name": name, "status": "unavailable", "last_ok": "", "note": note})
    bt, seasons = backtest_games()
    clv_n = int(summary.get("clv_samples", 0))
    return {
        "updated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sources": sources,
        "coverage": _coverage_block(coverage),
        "history": {"backtest_games": int(bt), "seasons": seasons, "settled_picks": int(summary.get("n_settled_plays", 0)),
                    "settled_moves": int(summary.get("n_settled_signals", 0))},
        "clv": {"avg": str(summary.get("clv_avg", "")), "samples": clv_n,
                "note": ("No settled plays with a closing line yet." if clv_n == 0 else
                         "Average points (spreads/totals) or percent (moneylines) beaten vs the closing line. "
                         "Needs a few hundred samples before it means much." if clv_n < 300 else
                         "Average closing line value over settled plays.")},
        "changes": changes(10),
        "next_improvements": [_clean(x) for x in next_improvements][:8],
    }
