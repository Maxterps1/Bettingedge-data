"""Covers.com college basketball injury report (NCAAB), added Dec 22 2026.

College basketball has no official league injury report and ESPN publishes none for NCAAB (its NCAAB injuries API
returns an empty list). Covers publishes a free, structured NCAAB injury page
(https://www.covers.com/sport/basketball/ncaab/injuries, HTTP 200) with team, player (full name in the player link),
position, status (Out / Questionable / Doubtful / Probable ...), injury and the date the note was posted.

Used as the NCAAB injury report in injuries.live_reports("ncaab"): statuses replace the "missed recent games"
estimates for matched roster players, except when the player has played since the note was posted (stale note).
Cached 30 minutes. Any HTTP error, bot check or layout change returns [] and NCAAB falls back to the estimates.
"""
from __future__ import annotations

import datetime as dt
import gzip
import html as html_lib
import logging
import re
import time
import unicodedata

import requests

from .config import CACHE
from .fetch import FAILURES, SUCCESSES

log = logging.getLogger("covers_injuries")
SRC = "Covers NCAAB injury report"
URL = "https://www.covers.com/sport/basketball/ncaab/injuries"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"}
MAX_AGE_S = 1800
CACHE_FILE = CACHE / "covers_ncaab_injuries.html.gz"
LAST_INFO: dict = {}

_TEAM = re.compile(r'href="/sport/basketball/ncaab/teams/main/([a-z0-9\-]+)"')
_ROW = re.compile(r"/ncaab/players/(\d+)/([a-z0-9\-]+)'.*?class='player-link'.*?</a>\s*</td>\s*<td>([^<]*)</td>\s*"
                  r"<td><b>(.*?)</b><br>\(\s*([^)]*?)\s*\)", re.S)
_SUFFIX = {"jr", "sr", "ii", "iii", "iv"}


def slug_key(s: str) -> str:
    """'Texas A&M Aggies' / 'texas-am-aggies' -> 'texasamaggies' (accent, case and punctuation insensitive)."""
    s = unicodedata.normalize("NFKD", html_lib.unescape(str(s))).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower().replace("&", ""))


def name_from_slug(slug: str) -> str:
    parts = [p for p in slug.split("-") if p]
    return " ".join(p.upper() if p in _SUFFIX else p.capitalize() for p in parts)


def parse_note_date(s: str, today: dt.date | None = None) -> str:
    """'Tue, Dec 15' -> 'YYYY-MM-DD' (year inferred: a month ahead of today belongs to last year). '' if unparseable."""
    today = today or dt.datetime.now(dt.timezone(dt.timedelta(hours=-8))).date()
    m = re.search(r"([A-Z][a-z]{2})\s+(\d{1,2})(?:,\s*(\d{4}))?", s or "")
    if not m:
        return ""
    try:
        mon = dt.datetime.strptime(m.group(1), "%b").month
        if m.group(3):
            return dt.date(int(m.group(3)), mon, int(m.group(2))).isoformat()
        year = today.year - 1 if mon > today.month + 1 else today.year
        return dt.date(year, mon, int(m.group(2))).isoformat()
    except ValueError:
        return ""


def parse_html(text: str, today: dt.date | None = None) -> list[dict]:
    """Covers NCAAB injuries page -> [{team_slug, player, covers_pid, pos, status, detail, note_date}]."""
    out = []
    parts = re.split(r'<a id="[^"]*"></a>', text)
    for sec in parts:
        m = _TEAM.search(sec)
        if not m:
            continue
        team = m.group(1)
        for pm in _ROW.finditer(sec):
            st = " ".join(html_lib.unescape(re.sub(r"<[^>]+>", " ", pm.group(4))).split())
            status, _, detail = st.partition(" - ")
            out.append({"team_slug": team, "player": name_from_slug(pm.group(2)), "covers_pid": pm.group(1),
                        "pos": " ".join(pm.group(3).split()), "status": status.strip(), "detail": detail.strip(),
                        "note_date": parse_note_date(pm.group(5), today)})
    # de-duplicate (team, player)
    seen, uniq = set(), []
    for r in out:
        k = (r["team_slug"], r["covers_pid"])
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    return uniq


def page_is_report(text: str) -> bool:
    return "covers-CoversSeasonInjuries" in text and "ncaab" in text.lower()


def fetch_page(max_age_s: float = MAX_AGE_S) -> str:
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    if CACHE_FILE.exists() and time.time() - CACHE_FILE.stat().st_mtime < max_age_s:
        try:
            with gzip.open(CACHE_FILE, "rt") as f:
                text = f.read()
            if page_is_report(text):
                SUCCESSES[SRC] = SUCCESSES.get(SRC, 0) + 1
                return text
        except Exception:
            pass
    try:
        r = requests.get(URL, headers=UA, timeout=30)
    except Exception as e:
        FAILURES.append({"source": SRC, "url": URL, "error": repr(e)[:80]})
        return _stale_cache()
    if r.status_code != 200 or not page_is_report(r.text):
        FAILURES.append({"source": SRC, "url": URL, "error": f"HTTP {r.status_code}" if r.status_code != 200
                         else "page is not the injuries report (layout change or bot check)"})
        return _stale_cache()
    with gzip.open(CACHE_FILE, "wt") as f:
        f.write(r.text)
    SUCCESSES[SRC] = SUCCESSES.get(SRC, 0) + 1
    return r.text


def _stale_cache(max_stale_s: float = 12 * 3600) -> str:
    """A recent saved copy (<= 12 h) if the live fetch failed; else ''."""
    if CACHE_FILE.exists() and time.time() - CACHE_FILE.stat().st_mtime < max_stale_s:
        try:
            with gzip.open(CACHE_FILE, "rt") as f:
                return f.read()
        except Exception:
            return ""
    return ""


def ncaab_reports(today: dt.date | None = None) -> list[dict]:
    """Parsed Covers NCAAB injury rows; [] (never raises) when unavailable."""
    LAST_INFO.clear()
    text = ""
    try:
        text = fetch_page()
        rows = parse_html(text, today) if text else []
    except Exception as e:
        log.warning("Covers NCAAB injuries unavailable: %r", e)
        rows = []
    LAST_INFO.update(rows=len(rows), teams=len({r["team_slug"] for r in rows}), ok=bool(rows))
    if text and not rows:
        FAILURES.append({"source": SRC, "url": URL, "error": "injuries page parsed to 0 rows (layout change?)"})
    return rows
